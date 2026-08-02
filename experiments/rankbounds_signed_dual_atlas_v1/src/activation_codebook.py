"""Deterministic residual product-codebooks with fail-closed residual bounds.

Nearest-codeword search is deliberately treated as a proposal mechanism.  An
encoding is sound because it recomputes an interval for the exact residual

    activation - sum(selected stored codewords)

after every stage.  No property of the search objective is used as a proof.
All codewords and activations are interpreted as exact stored binary64 values.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dual_reference import (
    IntervalVector,
    adjacent_rounding_radius,
    block_l2_radii,
    subtract_exact_floats,
)


def _finite_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite vector")
    return result


def _freeze(value: np.ndarray, *, dtype: np.dtype | type = np.float64) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.flags.writeable = False
    return result


def _freeze_interval(value: IntervalVector, *, name: str) -> IntervalVector:
    center = np.asarray(value.center, dtype=np.float64)
    radius = np.asarray(value.radius, dtype=np.float64)
    if (
        center.ndim != 1
        or radius.shape != center.shape
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(radius))
        or np.any(radius < 0.0)
    ):
        raise ValueError(f"{name} must be one finite interval vector")
    return IntervalVector(_freeze(center), _freeze(radius), str(value.method))


def _radius_sum(*values: np.ndarray) -> np.ndarray:
    if not values:
        raise ValueError("at least one radius is required")
    broadcast = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in values)
    )
    if any(np.any(value < 0.0) or not np.all(np.isfinite(value)) for value in broadcast):
        raise ValueError("radii must be finite and nonnegative")
    result = np.zeros_like(broadcast[0])
    for value in broadcast:
        nominal = result + value
        result = np.where(
            (result == 0.0) & (value == 0.0),
            0.0,
            np.nextafter(nominal, np.inf),
        )
    if not np.all(np.isfinite(result)):
        raise OverflowError("radius accumulation overflowed")
    return result


def _absolute_interval_upper(interval: IntervalVector) -> np.ndarray:
    nominal = np.abs(interval.center) + interval.radius
    result = np.where(
        (interval.center == 0.0) & (interval.radius == 0.0),
        0.0,
        np.nextafter(nominal, np.inf),
    )
    if not np.all(np.isfinite(result)):
        raise OverflowError("interval magnitude overflowed")
    return result


def _add_exact_vector(
    center: np.ndarray,
    radius: np.ndarray,
    exact_addend: np.ndarray,
) -> IntervalVector:
    """Enclose an interval vector plus one exact stored binary64 vector."""

    left = _finite_vector(center, name="center")
    old_radius = _finite_vector(radius, name="radius")
    addend = _finite_vector(exact_addend, name="exact_addend")
    if left.shape != old_radius.shape or left.shape != addend.shape:
        raise ValueError("addition vector shapes differ")
    if np.any(old_radius < 0.0):
        raise ValueError("radius must be nonnegative")
    new_center = np.asarray(left + addend, dtype=np.float64)
    if not np.all(np.isfinite(new_center)):
        raise OverflowError("decoded codeword sum overflowed")
    rounding = adjacent_rounding_radius(new_center)
    # Adding zero is exact, including signed-zero cases.
    rounding = np.where((left == 0.0) | (addend == 0.0), 0.0, rounding)
    return IntervalVector(
        new_center,
        _radius_sum(old_radius, rounding),
        "codeword_sum_outward",
    )


def _add_intervals(left: IntervalVector, right: IntervalVector) -> IntervalVector:
    if left.center.shape != right.center.shape:
        raise ValueError("interval shapes differ")
    combined = _add_exact_vector(left.center, left.radius, right.center)
    return IntervalVector(
        combined.center,
        _radius_sum(combined.radius, right.radius),
        "interval_sum_outward",
    )


@dataclass(frozen=True)
class ProductCodebookStage:
    """One residual-VQ stage with one codebook per coordinate block."""

    stage_index: int
    codewords: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.stage_index, bool) or int(self.stage_index) < 0:
            raise ValueError("stage_index must be nonnegative")
        value = np.asarray(self.codewords, dtype=np.float64)
        if (
            value.ndim != 3
            or value.shape[0] <= 0
            or value.shape[1] <= 0
            or value.shape[2] <= 0
            or not np.all(np.isfinite(value))
        ):
            raise ValueError(
                "codewords must have finite shape [blocks, codewords, width]"
            )
        object.__setattr__(self, "stage_index", int(self.stage_index))
        object.__setattr__(self, "codewords", _freeze(value))

    @property
    def block_count(self) -> int:
        return int(self.codewords.shape[0])

    @property
    def codebook_size(self) -> int:
        return int(self.codewords.shape[1])

    @property
    def block_size(self) -> int:
        return int(self.codewords.shape[2])


@dataclass(frozen=True)
class ResidualVQModel:
    """Immutable sequence of product-codebook residual refinements."""

    dimension: int
    block_size: int
    stages: tuple[ProductCodebookStage, ...]
    training_seed: int = 20260730
    training_iterations: int = 0
    representation: str = "residual_product_vq_binary64_v1"

    def __post_init__(self) -> None:
        dimension = int(self.dimension)
        block_size = int(self.block_size)
        if dimension <= 0 or block_size <= 0 or dimension % block_size:
            raise ValueError("dimension must be a positive multiple of block_size")
        stages = tuple(self.stages)
        if not stages:
            raise ValueError("at least one residual-VQ stage is required")
        expected_indices = tuple(range(len(stages)))
        if tuple(stage.stage_index for stage in stages) != expected_indices:
            raise ValueError("stage indices must be contiguous from zero")
        block_count = dimension // block_size
        for stage in stages:
            if (
                stage.block_count != block_count
                or stage.block_size != block_size
            ):
                raise ValueError("codebook stage geometry differs from model")
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "training_seed", int(self.training_seed))
        object.__setattr__(
            self, "training_iterations", int(self.training_iterations)
        )

    @property
    def block_count(self) -> int:
        return self.dimension // self.block_size

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.representation.encode("utf-8") + b"\0")
        digest.update(
            f"{self.dimension},{self.block_size},{len(self.stages)}\0".encode(
                "ascii"
            )
        )
        for stage in self.stages:
            value = np.ascontiguousarray(stage.codewords.astype("<f8", copy=False))
            digest.update(
                f"{stage.stage_index},{value.shape[1]}\0".encode("ascii")
            )
            digest.update(memoryview(value).cast("B"))
        return digest.hexdigest()


@dataclass(frozen=True)
class ActivationVQStage:
    """Proof state after applying one additional residual codebook."""

    stage_index: int
    proposed_indices: np.ndarray
    selected_codewords: np.ndarray
    decoded: IntervalVector
    residual: IntervalVector
    residual_block_l2_upper: np.ndarray
    residual_l2_upper: float

    def __post_init__(self) -> None:
        indices = np.asarray(self.proposed_indices, dtype=np.int64)
        selected = np.asarray(self.selected_codewords, dtype=np.float64)
        norms = np.asarray(self.residual_block_l2_upper, dtype=np.float64)
        decoded = _freeze_interval(self.decoded, name="decoded")
        residual = _freeze_interval(self.residual, name="residual")
        if indices.ndim != 1 or np.any(indices < 0):
            raise ValueError("one proposed codeword index is required per block")
        if (
            selected.ndim != 2
            or selected.shape[0] != indices.size
            or not np.all(np.isfinite(selected))
        ):
            raise ValueError("selected codeword geometry is invalid")
        if (
            norms.shape != (indices.size,)
            or not np.all(np.isfinite(norms))
            or np.any(norms < 0.0)
        ):
            raise ValueError("residual block norms are invalid")
        if (
            decoded.center.shape != residual.center.shape
            or decoded.center.size != selected.size
        ):
            raise ValueError("decoded/residual dimensions differ")
        if not math.isfinite(float(self.residual_l2_upper)) or self.residual_l2_upper < 0:
            raise ValueError("residual_l2_upper must be finite and nonnegative")
        object.__setattr__(self, "stage_index", int(self.stage_index))
        object.__setattr__(self, "proposed_indices", _freeze(indices, dtype=np.int64))
        object.__setattr__(self, "selected_codewords", _freeze(selected))
        object.__setattr__(self, "decoded", decoded)
        object.__setattr__(self, "residual", residual)
        object.__setattr__(
            self, "residual_block_l2_upper", _freeze(norms)
        )
        object.__setattr__(self, "residual_l2_upper", float(self.residual_l2_upper))

    @property
    def scalar_lookup_count(self) -> int:
        return int(self.proposed_indices.size)

    def reconstruction_interval(self) -> IntervalVector:
        return _add_intervals(self.decoded, self.residual)

    def contains_activation(self, activation: np.ndarray) -> bool:
        value = _finite_vector(activation, name="activation")
        if value.shape != self.decoded.center.shape:
            return False
        return bool(np.all(self.reconstruction_interval().contains(value)))


@dataclass(frozen=True)
class ActivationEncoding:
    """Progressive residual-VQ path and its mathematical residual proofs."""

    model_sha256: str
    activation: np.ndarray
    stages: tuple[ActivationVQStage, ...]

    def __post_init__(self) -> None:
        if len(self.model_sha256) != 64:
            raise ValueError("model_sha256 must be a SHA-256 digest")
        value = _finite_vector(self.activation, name="activation")
        stages = tuple(self.stages)
        if not stages:
            raise ValueError("activation encoding requires at least one stage")
        if tuple(stage.stage_index for stage in stages) != tuple(range(len(stages))):
            raise ValueError("activation stage indices are invalid")
        if any(stage.decoded.center.shape != value.shape for stage in stages):
            raise ValueError("activation/codebook dimensions differ")
        object.__setattr__(self, "activation", _freeze(value))
        object.__setattr__(self, "stages", stages)

    def stage(self, depth: int) -> ActivationVQStage:
        if not 1 <= int(depth) <= len(self.stages):
            raise IndexError("residual-VQ depth is outside the encoding")
        return self.stages[int(depth) - 1]

    @property
    def final_stage(self) -> ActivationVQStage:
        return self.stages[-1]


def propose_codeword_indices(
    residual_center: np.ndarray,
    stage: ProductCodebookStage,
) -> np.ndarray:
    """Return deterministic nearest-codeword proposals.

    These indices carry no correctness authority.  Ties select the lowest
    codeword index via :func:`numpy.argmin`.
    """

    residual = _finite_vector(residual_center, name="residual_center")
    if residual.size != stage.block_count * stage.block_size:
        raise ValueError("residual/codebook dimensions differ")
    blocks = residual.reshape(stage.block_count, stage.block_size)
    indices = np.empty(stage.block_count, dtype=np.int64)
    for block in range(stage.block_count):
        difference = stage.codewords[block] - blocks[block][None, :]
        distance = np.sum(difference * difference, axis=1, dtype=np.float64)
        if not np.all(np.isfinite(distance)):
            raise OverflowError("nearest-codeword distance overflowed")
        indices[block] = int(np.argmin(distance))
    return indices


def encode_activation(
    model: ResidualVQModel,
    activation: np.ndarray,
    *,
    depth: int | None = None,
) -> ActivationEncoding:
    """Encode one exact activation and recompute proof residuals at each stage."""

    x = _finite_vector(activation, name="activation")
    if x.shape != (model.dimension,):
        raise ValueError("activation has the wrong dimension")
    selected_depth = len(model.stages) if depth is None else int(depth)
    if not 1 <= selected_depth <= len(model.stages):
        raise ValueError("depth is outside the codebook schedule")

    decoded = IntervalVector(
        np.zeros(model.dimension, dtype=np.float64),
        np.zeros(model.dimension, dtype=np.float64),
        "zero_decoded_activation",
    )
    residual = IntervalVector(
        np.array(x, copy=True),
        np.zeros(model.dimension, dtype=np.float64),
        "exact_input_activation",
    )
    records: list[ActivationVQStage] = []
    for stage in model.stages[:selected_depth]:
        indices = propose_codeword_indices(residual.center, stage)
        selected = np.stack(
            [
                stage.codewords[block, int(indices[block])]
                for block in range(stage.block_count)
            ],
            axis=0,
        )
        correction = selected.reshape(-1)
        decoded = _add_exact_vector(
            decoded.center, decoded.radius, correction
        )

        central_difference = subtract_exact_floats(x, decoded.center)
        residual = IntervalVector(
            central_difference.center,
            _radius_sum(central_difference.radius, decoded.radius),
            "activation_minus_decoded_codewords_outward",
        )
        absolute_upper = _absolute_interval_upper(residual)
        block_norms = block_l2_radii(absolute_upper, model.block_size)
        total_norm = float(block_l2_radii(absolute_upper, model.dimension)[0])
        record = ActivationVQStage(
            stage_index=stage.stage_index,
            proposed_indices=indices,
            selected_codewords=selected,
            decoded=decoded,
            residual=residual,
            residual_block_l2_upper=block_norms,
            residual_l2_upper=total_norm,
        )
        if not record.contains_activation(x):
            raise AssertionError("activation reconstruction interval lost input")
        records.append(record)
    return ActivationEncoding(model.sha256, x, tuple(records))


def _initial_centers(
    points: np.ndarray, codebook_size: int, seed: int
) -> np.ndarray:
    count = points.shape[0]
    if codebook_size > count:
        raise ValueError("codebook_size exceeds independent training samples")
    selected: list[int] = [int(seed % count)]
    minimum = np.full(count, np.inf, dtype=np.float64)
    while len(selected) < codebook_size:
        latest = points[selected[-1]]
        difference = points - latest[None, :]
        distance = np.sum(difference * difference, axis=1, dtype=np.float64)
        minimum = np.minimum(minimum, distance)
        minimum[np.asarray(selected, dtype=np.int64)] = -1.0
        selected.append(int(np.argmax(minimum)))
    return np.array(points[np.asarray(selected)], dtype=np.float64, copy=True)


def _deterministic_kmeans(
    points: np.ndarray,
    codebook_size: int,
    iterations: int,
    seed: int,
) -> np.ndarray:
    data = np.asarray(points, dtype=np.float64)
    if (
        data.ndim != 2
        or data.shape[0] <= 0
        or data.shape[1] <= 0
        or not np.all(np.isfinite(data))
    ):
        raise ValueError("k-means points must be a finite nonempty matrix")
    if codebook_size <= 0 or iterations <= 0:
        raise ValueError("codebook_size and iterations must be positive")
    centers = _initial_centers(data, int(codebook_size), int(seed))
    for _ in range(int(iterations)):
        difference = data[:, None, :] - centers[None, :, :]
        distance = np.sum(difference * difference, axis=2, dtype=np.float64)
        labels = np.argmin(distance, axis=1)
        updated = centers.copy()
        for cluster in range(int(codebook_size)):
            members = data[labels == cluster]
            if members.size:
                updated[cluster] = np.mean(members, axis=0, dtype=np.float64)
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers


def train_residual_product_vq(
    samples: np.ndarray,
    *,
    block_size: int,
    codebook_size: int,
    stage_count: int,
    iterations: int = 20,
    seed: int = 20260730,
) -> ResidualVQModel:
    """Train deterministic product codebooks on progressively updated residuals.

    Training quality is not part of the proof.  Soundness is established only
    when :func:`encode_activation` recomputes its explicit residual intervals.
    """

    data = np.asarray(samples, dtype=np.float64)
    if (
        data.ndim != 2
        or data.shape[0] <= 0
        or data.shape[1] <= 0
        or not np.all(np.isfinite(data))
    ):
        raise ValueError("training samples must be one finite nonempty matrix")
    width = int(block_size)
    if width <= 0 or data.shape[1] % width:
        raise ValueError("sample dimension must be divisible by block_size")
    if stage_count <= 0:
        raise ValueError("stage_count must be positive")
    if codebook_size > data.shape[0]:
        raise ValueError("codebook_size exceeds training sequence support")

    residual = np.array(data, copy=True)
    block_count = data.shape[1] // width
    stages: list[ProductCodebookStage] = []
    for stage_index in range(int(stage_count)):
        codewords = np.empty(
            (block_count, int(codebook_size), width), dtype=np.float64
        )
        for block in range(block_count):
            start = block * width
            stop = start + width
            codewords[block] = _deterministic_kmeans(
                residual[:, start:stop],
                int(codebook_size),
                int(iterations),
                int(seed) + stage_index * 1_000_003 + block,
            )
        stage = ProductCodebookStage(stage_index, codewords)
        stages.append(stage)
        # This ordinary training update affects only future proposals.
        for block in range(block_count):
            start = block * width
            stop = start + width
            points = residual[:, start:stop]
            difference = points[:, None, :] - stage.codewords[block][None, :, :]
            distance = np.sum(difference * difference, axis=2, dtype=np.float64)
            labels = np.argmin(distance, axis=1)
            residual[:, start:stop] = (
                points - stage.codewords[block, labels]
            )
    return ResidualVQModel(
        dimension=int(data.shape[1]),
        block_size=width,
        stages=tuple(stages),
        training_seed=int(seed),
        training_iterations=int(iterations),
    )


STUDY_RUN_ID = "activation_codebooks"
STUDY_SCHEMA = "rankbounds-signed-dual-activation-codebook-study-v1"
AUTHORITATIVE_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
STUDY_SEED = 20260730
ACTIVATION_DIMENSION = 512
SELECTED_EXPERTS = 8
TRAIN_SEQUENCE_IDS = (
    "code_train_01",
    "dialogue_train_01",
    "instruction_train_01",
    "long_context_train_01",
    "math_train_01",
    "prose_train_01",
    "structured_train_01",
    "technical_train_01",
)
VALIDATION_SEQUENCE_IDS = (
    "instruction_val_01",
    "math_val_01",
    "prose_val_01",
    "structured_val_01",
)


@dataclass(frozen=True)
class ActivationSample:
    """One selected-expert captured down input with label-free metadata."""

    split: str
    sequence: str
    sample_id: str
    token_position: int
    slot: int
    expert: int
    route_signature: str
    trace_sha256: str
    vector: np.ndarray

    def __post_init__(self) -> None:
        if self.split not in {"train", "validation"}:
            raise ValueError("activation sample split must be train or validation")
        if "_test_" in self.sequence or self.sequence.endswith("_test"):
            raise ValueError("test activation access is forbidden")
        if not 0 <= int(self.slot) < SELECTED_EXPERTS:
            raise ValueError("selected-expert slot is invalid")
        if int(self.expert) < 0:
            raise ValueError("expert ID is invalid")
        if len(str(self.trace_sha256)) != 64:
            raise ValueError("trace SHA-256 is invalid")
        value = _finite_vector(self.vector, name="activation sample")
        if value.shape != (ACTIVATION_DIMENSION,):
            raise ValueError("activation sample must have width 512")
        object.__setattr__(self, "token_position", int(self.token_position))
        object.__setattr__(self, "slot", int(self.slot))
        object.__setattr__(self, "expert", int(self.expert))
        object.__setattr__(self, "vector", _freeze(value))


@dataclass(frozen=True)
class CodebookStudyConfiguration:
    block_size: int
    codebook_size: int
    stage_count: int
    iterations: int
    seed: int = STUDY_SEED

    def __post_init__(self) -> None:
        for name in ("block_size", "codebook_size", "stage_count", "iterations"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "seed", int(self.seed))
        if ACTIVATION_DIMENSION % self.block_size:
            raise ValueError("activation dimension is not divisible by block size")
        if self.codebook_size > 512:
            raise ValueError("codebook exceeds the frozen training-vector count")

    @property
    def model_id(self) -> str:
        return (
            f"activation_rpq_b{self.block_size:03d}"
            f"_k{self.codebook_size:04d}"
            f"_s{self.stage_count:02d}"
            f"_i{self.iterations:02d}"
            f"_seed{self.seed}"
        )


def study_configurations() -> tuple[CodebookStudyConfiguration, ...]:
    """Frozen modest pilot grid requested for the genuine study."""

    return (
        CodebookStudyConfiguration(8, 16, 4, 6),
        CodebookStudyConfiguration(16, 16, 4, 6),
        CodebookStudyConfiguration(32, 16, 4, 6),
        CodebookStudyConfiguration(64, 16, 4, 6),
        CodebookStudyConfiguration(16, 64, 4, 6),
        CodebookStudyConfiguration(16, 256, 2, 4),
    )


def _attribute(record: object, name: str) -> Any:
    try:
        return getattr(record, name)
    except AttributeError as exc:
        raise ValueError(f"token record is missing {name}") from exc


def extract_activation_samples(
    tokens: Iterable[object],
    *,
    strict_frozen_counts: bool = True,
) -> tuple[tuple[ActivationSample, ...], tuple[ActivationSample, ...]]:
    """Extract only routing identity and ``x_down`` from allowlisted records.

    The implementation intentionally names every field it reads.  In
    particular it never reads authoritative targets, candidate tokens, logits,
    exact expert outputs, or any other label-like field.
    """

    records = tuple(tokens)
    allowed = {
        "train": set(TRAIN_SEQUENCE_IDS),
        "validation": set(VALIDATION_SEQUENCE_IDS),
    }
    samples: dict[str, list[ActivationSample]] = {
        "train": [],
        "validation": [],
    }
    token_keys: set[tuple[str, str, int]] = set()
    observed_sequences: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
    }
    for token in records:
        split = str(_attribute(token, "split"))
        if split not in samples:
            raise ValueError("only train/validation token records are permitted")
        sequence = str(_attribute(token, "sequence_id"))
        if "_test_" in sequence or sequence.endswith("_test"):
            raise ValueError("test token record is forbidden")
        if strict_frozen_counts and sequence not in allowed[split]:
            raise ValueError(f"sequence {sequence} is outside the frozen {split} allowlist")
        position = int(_attribute(token, "token_position"))
        token_key = (split, sequence, position)
        if token_key in token_keys:
            raise ValueError("duplicate split/sequence/token position")
        token_keys.add(token_key)
        observed_sequences[split].add(sequence)
        selected = np.asarray(_attribute(token, "selected_experts"), dtype=np.int64)
        x_down = np.asarray(_attribute(token, "x_down"), dtype=np.float64)
        if selected.shape != (SELECTED_EXPERTS,):
            raise ValueError("selected expert list must have length eight")
        if x_down.shape != (SELECTED_EXPERTS, ACTIVATION_DIMENSION):
            raise ValueError("x_down must have shape [8, 512]")
        if np.any(selected < 0) or not np.all(np.isfinite(x_down)):
            raise ValueError("selected experts/x_down are invalid")
        route_signature = ",".join(str(int(expert)) for expert in selected)
        trace_sha = str(_attribute(token, "trace_manifest_sha256")).lower()
        sample_id = str(_attribute(token, "sample_id"))
        for slot, expert in enumerate(selected):
            samples[split].append(
                ActivationSample(
                    split=split,
                    sequence=sequence,
                    sample_id=sample_id,
                    token_position=position,
                    slot=slot,
                    expert=int(expert),
                    route_signature=route_signature,
                    trace_sha256=trace_sha,
                    vector=x_down[slot],
                )
            )

    if observed_sequences["train"] & observed_sequences["validation"]:
        raise ValueError("train/validation sequence overlap")
    if strict_frozen_counts:
        if observed_sequences["train"] != set(TRAIN_SEQUENCE_IDS):
            raise ValueError("train sequence allowlist is incomplete")
        if observed_sequences["validation"] != set(VALIDATION_SEQUENCE_IDS):
            raise ValueError("validation sequence allowlist is incomplete")
        if len(records) != 96 or len(samples["train"]) != 512 or len(samples["validation"]) != 256:
            raise ValueError("frozen token/activation counts do not reproduce")
        positions_by_sequence: dict[tuple[str, str], set[int]] = {}
        for split, sequence, position in token_keys:
            positions_by_sequence.setdefault((split, sequence), set()).add(position)
        if any(len(positions) != 8 for positions in positions_by_sequence.values()):
            raise ValueError("a frozen sequence does not have eight token positions")

    order = {
        "train": {name: index for index, name in enumerate(TRAIN_SEQUENCE_IDS)},
        "validation": {
            name: index for index, name in enumerate(VALIDATION_SEQUENCE_IDS)
        },
    }
    for split in ("train", "validation"):
        samples[split].sort(
            key=lambda sample: (
                order[split].get(sample.sequence, 1_000_000),
                sample.sequence,
                sample.token_position,
                sample.slot,
            )
        )
    return tuple(samples["train"]), tuple(samples["validation"])


def activation_pool_sha256(samples: Sequence[ActivationSample]) -> str:
    digest = hashlib.sha256()
    digest.update(b"activation-pool-binary64-v1\0")
    for sample in samples:
        metadata = (
            f"{sample.split}\0{sample.sequence}\0{sample.sample_id}\0"
            f"{sample.token_position}\0{sample.slot}\0{sample.expert}\0"
            f"{sample.route_signature}\0{sample.trace_sha256}\0"
        ).encode("utf-8")
        digest.update(metadata)
        values = np.ascontiguousarray(sample.vector.astype("<f8", copy=False))
        digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def samples_matrix(samples: Sequence[ActivationSample]) -> np.ndarray:
    if not samples:
        raise ValueError("activation sample pool is empty")
    matrix = np.stack([sample.vector for sample in samples], axis=0)
    if matrix.shape[1] != ACTIVATION_DIMENSION or not np.all(np.isfinite(matrix)):
        raise ValueError("activation sample matrix is invalid")
    return np.ascontiguousarray(matrix, dtype=np.float64)


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _require_work_path(work_dir: Path, path: Path) -> Path:
    work = Path(work_dir).resolve()
    resolved = Path(path).resolve()
    if resolved != work and work not in resolved.parents:
        raise ValueError(f"output path escapes WORK_DIR: {resolved}")
    return resolved


def _atomic_write_bytes(work_dir: Path, path: Path, payload: bytes) -> None:
    target = _require_work_path(work_dir, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, target)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def persist_residual_vq_model(
    model: ResidualVQModel,
    model_dir: Path,
    *,
    work_dir: Path,
    configuration: CodebookStudyConfiguration,
    training_pool_sha256: str,
    build_seconds: float,
    serialization_seconds: float,
) -> dict[str, Any]:
    """Write immutable raw stage shards plus deterministic checksums."""

    directory = _require_work_path(work_dir, model_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stage_records: list[dict[str, Any]] = []
    for stage in model.stages:
        file_name = f"stage_{stage.stage_index:02d}.f64"
        path = directory / file_name
        value = np.ascontiguousarray(stage.codewords.astype("<f8", copy=False))
        _atomic_write_bytes(work_dir, path, memoryview(value).cast("B").tobytes())
        stage_records.append(
            {
                "stage_index": stage.stage_index,
                "file": file_name,
                "shape": list(value.shape),
                "dtype": "little_endian_float64",
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    metadata = {
        "schema": "residual-product-vq-model-v1",
        "model_id": configuration.model_id,
        "codebook_sha256": model.sha256,
        "authoritative_model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "training_pool_sha256": training_pool_sha256,
        "training_split": "train_only",
        "training_vectors": 512,
        "validation_vectors_used_for_training": 0,
        "test_vectors_used": 0,
        "dimension": model.dimension,
        "block_size": model.block_size,
        "block_count": model.block_count,
        "codebook_size": model.stages[0].codebook_size,
        "stage_count": len(model.stages),
        "seed": model.training_seed,
        "iterations": model.training_iterations,
        "representation": model.representation,
        "build_seconds": float(build_seconds),
        "serialization_seconds": float(serialization_seconds),
        "stages": stage_records,
        "resumability": "verify metadata, every shard checksum, and codebook SHA",
    }
    metadata_path = directory / "model.json"
    _atomic_write_bytes(work_dir, metadata_path, _canonical_json(metadata))
    checksums = {
        "schema": "residual-product-vq-checksums-v1",
        "model.json": _file_sha256(metadata_path),
        **{record["file"]: record["sha256"] for record in stage_records},
    }
    _atomic_write_bytes(
        work_dir,
        directory / "checksums.json",
        _canonical_json(checksums),
    )
    return metadata


def load_persisted_residual_vq_model(
    model_dir: Path,
    *,
    configuration: CodebookStudyConfiguration,
    training_pool_sha256: str,
) -> tuple[ResidualVQModel, dict[str, Any]]:
    directory = Path(model_dir).resolve()
    metadata_path = directory / "model.json"
    checksums_path = directory / "checksums.json"
    if not metadata_path.is_file() or not checksums_path.is_file():
        raise FileNotFoundError("persisted codebook metadata/checksums are incomplete")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    if checksums.get("model.json") != _file_sha256(metadata_path):
        raise ValueError("persisted codebook metadata checksum mismatch")
    expected = {
        "model_id": configuration.model_id,
        "training_pool_sha256": training_pool_sha256,
        "dimension": ACTIVATION_DIMENSION,
        "block_size": configuration.block_size,
        "codebook_size": configuration.codebook_size,
        "stage_count": configuration.stage_count,
        "seed": configuration.seed,
        "iterations": configuration.iterations,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"persisted codebook {field} mismatch")
    stages: list[ProductCodebookStage] = []
    records = metadata.get("stages")
    if not isinstance(records, list) or len(records) != configuration.stage_count:
        raise ValueError("persisted codebook stage inventory is incomplete")
    for expected_index, record in enumerate(records):
        if int(record.get("stage_index", -1)) != expected_index:
            raise ValueError("persisted codebook stage order mismatch")
        path = directory / str(record.get("file", ""))
        if (
            not path.is_file()
            or checksums.get(path.name) != _file_sha256(path)
            or record.get("sha256") != checksums.get(path.name)
        ):
            raise ValueError("persisted codebook shard checksum mismatch")
        shape = tuple(int(value) for value in record.get("shape", []))
        expected_shape = (
            ACTIVATION_DIMENSION // configuration.block_size,
            configuration.codebook_size,
            configuration.block_size,
        )
        if shape != expected_shape or path.stat().st_size != math.prod(shape) * 8:
            raise ValueError("persisted codebook shard geometry mismatch")
        values = np.frombuffer(path.read_bytes(), dtype="<f8").reshape(shape)
        stages.append(ProductCodebookStage(expected_index, values))
    model = ResidualVQModel(
        ACTIVATION_DIMENSION,
        configuration.block_size,
        tuple(stages),
        training_seed=configuration.seed,
        training_iterations=configuration.iterations,
    )
    if model.sha256 != metadata.get("codebook_sha256"):
        raise ValueError("reconstructed codebook SHA mismatch")
    return model, metadata


def _directory_bytes(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


COMMON_ROW_COLUMNS = (
    "run_id",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "route_signature",
    "candidate",
    "competitor_or_vocabulary_node",
    "expert",
    "evidence_grade",
    "representation",
    "precision_stage",
    "block_size",
    "codebook",
    "atlas_cell",
    "tree_depth",
    "static_database_bytes",
    "runtime_bytes",
    "containment_status",
)


def _common_row(
    *,
    trace_sha: str,
    split: str,
    sequence: str,
    token_position: int | str,
    route_signature: str,
    expert: int | str,
    model: ResidualVQModel,
    depth: int,
    model_id: str,
    database_bytes: int,
    runtime_bytes: int,
    containment_status: str,
) -> dict[str, Any]:
    return {
        "run_id": STUDY_RUN_ID,
        "model_sha": AUTHORITATIVE_MODEL_SHA256,
        "trace_sha": trace_sha,
        "split": split,
        "sequence": sequence,
        "token_position": token_position,
        "route_signature": route_signature,
        "candidate": "",
        "competitor_or_vocabulary_node": "",
        "expert": expert,
        "evidence_grade": "GRADE_B_nominal_activation_geometry",
        "representation": model.representation,
        "precision_stage": f"rvq_stage_{depth}",
        "block_size": model.block_size,
        "codebook": model_id,
        "atlas_cell": "",
        "tree_depth": "",
        "static_database_bytes": database_bytes,
        "runtime_bytes": runtime_bytes,
        "containment_status": containment_status,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("quantile values are empty or nonfinite")
    return float(np.quantile(array, probability))


def evaluate_codebook_model(
    model: ResidualVQModel,
    samples: Sequence[ActivationSample],
    *,
    configuration: CodebookStudyConfiguration,
    model_id: str,
    database_bytes: int,
    build_seconds: float,
    serialization_seconds: float,
    resumed: bool,
    validation_pool_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate validation reconstruction only; no token labels are consumed."""

    if len(samples) != 256 or any(sample.split != "validation" for sample in samples):
        raise ValueError("evaluation requires exactly 256 validation activations")
    bits_per_index = max(1, math.ceil(math.log2(configuration.codebook_size)))
    residual_rows: list[dict[str, Any]] = []
    previous_upper: dict[tuple[str, int, int], float] = {}
    for sample in samples:
        encoding = encode_activation(model, sample.vector)
        activation_norm = float(np.linalg.norm(sample.vector))
        if not math.isfinite(activation_norm) or activation_norm <= 0.0:
            raise ValueError("validation activation has a zero/nonfinite norm")
        for record in encoding.stages:
            depth = record.stage_index + 1
            nominal_residual = sample.vector - record.decoded.center
            nominal_l2 = float(np.linalg.norm(nominal_residual))
            block_nominal = np.linalg.norm(
                nominal_residual.reshape(model.block_count, model.block_size),
                axis=1,
            )
            reconstruction_contained = record.contains_activation(sample.vector)
            residual_contained = bool(
                np.all(record.residual.contains(nominal_residual))
            )
            norm_contained = bool(
                record.residual_l2_upper >= nominal_l2
                and np.all(record.residual_block_l2_upper >= block_nominal)
            )
            contained = reconstruction_contained and residual_contained and norm_contained
            if not contained:
                raise AssertionError(
                    f"activation residual containment failed for {sample.sample_id} "
                    f"slot {sample.slot} depth {depth}"
                )
            logical_index_bytes = math.ceil(
                model.block_count * bits_per_index * depth / 8
            )
            observed_index_bytes = model.block_count * 8 * depth
            key = (sample.sequence, sample.token_position, sample.slot)
            prior = previous_upper.get(key)
            monotone = prior is None or record.residual_l2_upper <= prior
            previous_upper[key] = record.residual_l2_upper
            row = _common_row(
                trace_sha=sample.trace_sha256,
                split=sample.split,
                sequence=sample.sequence,
                token_position=sample.token_position,
                route_signature=sample.route_signature,
                expert=sample.expert,
                model=model,
                depth=depth,
                model_id=model_id,
                database_bytes=database_bytes,
                runtime_bytes=logical_index_bytes,
                containment_status="contained",
            )
            row.update(
                {
                    "sample_id": sample.sample_id,
                    "selected_expert_slot": sample.slot,
                    "codebook_sha256": model.sha256,
                    "codebook_size": configuration.codebook_size,
                    "configured_stages": configuration.stage_count,
                    "training_iterations": configuration.iterations,
                    "training_seed": configuration.seed,
                    "rvq_depth": depth,
                    "block_count": model.block_count,
                    "bits_per_index": bits_per_index,
                    "scalar_lookup_count": model.block_count * depth,
                    "logical_index_bytes": logical_index_bytes,
                    "observed_index_array_bytes": observed_index_bytes,
                    "activation_l2": activation_norm,
                    "residual_l2_nominal": nominal_l2,
                    "residual_l2_upper": record.residual_l2_upper,
                    "residual_ratio_nominal": nominal_l2 / activation_norm,
                    "residual_ratio_upper": record.residual_l2_upper
                    / activation_norm,
                    "max_block_residual_l2_upper": float(
                        np.max(record.residual_block_l2_upper)
                    ),
                    "decoded_interval_radius_max": float(
                        np.max(record.decoded.radius)
                    ),
                    "reconstruction_contained": reconstruction_contained,
                    "residual_contained": residual_contained,
                    "norm_contained": norm_contained,
                    "containment_failure": False,
                    "residual_upper_monotone_from_previous": monotone,
                }
            )
            residual_rows.append(row)

    progression: list[dict[str, Any]] = []
    for depth in range(1, configuration.stage_count + 1):
        rows = [row for row in residual_rows if row["rvq_depth"] == depth]
        if len(rows) != 256:
            raise AssertionError("validation progression row count changed")
        logical_index_bytes = int(rows[0]["logical_index_bytes"])
        aggregate = _common_row(
            trace_sha=validation_pool_sha256,
            split="validation",
            sequence="aggregate_4_sequences",
            token_position="",
            route_signature="aggregate",
            expert="aggregate",
            model=model,
            depth=depth,
            model_id=model_id,
            database_bytes=database_bytes,
            runtime_bytes=logical_index_bytes,
            containment_status="contained",
        )
        residual_upper = [float(row["residual_l2_upper"]) for row in rows]
        nominal_ratio = [float(row["residual_ratio_nominal"]) for row in rows]
        upper_ratio = [float(row["residual_ratio_upper"]) for row in rows]
        aggregate.update(
            {
                "codebook_sha256": model.sha256,
                "codebook_size": configuration.codebook_size,
                "configured_stages": configuration.stage_count,
                "training_iterations": configuration.iterations,
                "training_seed": configuration.seed,
                "rvq_depth": depth,
                "block_count": model.block_count,
                "validation_sequences": 4,
                "validation_tokens": 32,
                "validation_activation_vectors": 256,
                "train_activation_vectors": 512,
                "validation_vectors_used_for_training": 0,
                "test_vectors_used": 0,
                "scalar_lookup_count_per_vector": model.block_count * depth,
                "logical_index_bytes_per_vector": logical_index_bytes,
                "observed_index_array_bytes_per_vector": int(
                    rows[0]["observed_index_array_bytes"]
                ),
                "mean_residual_l2_upper": float(np.mean(residual_upper)),
                "median_residual_l2_upper": _quantile(residual_upper, 0.5),
                "p95_residual_l2_upper": _quantile(residual_upper, 0.95),
                "mean_residual_ratio_nominal": float(np.mean(nominal_ratio)),
                "median_residual_ratio_nominal": _quantile(
                    nominal_ratio, 0.5
                ),
                "p95_residual_ratio_nominal": _quantile(nominal_ratio, 0.95),
                "mean_residual_ratio_upper": float(np.mean(upper_ratio)),
                "median_residual_ratio_upper": _quantile(upper_ratio, 0.5),
                "p95_residual_ratio_upper": _quantile(upper_ratio, 0.95),
                "containment_failures": sum(
                    bool(row["containment_failure"]) for row in rows
                ),
                "nonmonotone_vector_count_from_previous": sum(
                    not bool(row["residual_upper_monotone_from_previous"])
                    for row in rows
                ),
                "database_build_seconds": build_seconds,
                "database_serialization_seconds": serialization_seconds,
                "model_resumed": resumed,
                "certificate_claim": False,
                "scalar_d_tables_built": False,
            }
        )
        progression.append(aggregate)
    return residual_rows, progression


def _write_csv(
    work_dir: Path,
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    extra_columns: Sequence[str],
) -> None:
    if not rows:
        raise ValueError("refusing to write an empty results table")
    columns = list(COMMON_ROW_COLUMNS) + [
        column for column in extra_columns if column not in COMMON_ROW_COLUMNS
    ]
    for row in rows:
        missing = [column for column in COMMON_ROW_COLUMNS if column not in row]
        if missing:
            raise ValueError(f"result row lacks common metadata: {missing}")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=columns,
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(work_dir, path, output.getvalue().encode("utf-8"))


def _failure_record(work_dir: Path, error: BaseException) -> None:
    try:
        payload = {
            "schema": f"{STUDY_SCHEMA}-failure",
            "run_id": STUDY_RUN_ID,
            "status": "blocked",
            "error_type": type(error).__name__,
            "message": str(error),
            "test_opened": False,
            "certificate_claim": False,
        }
        _atomic_write_bytes(
            work_dir,
            Path(work_dir)
            / "runs"
            / STUDY_RUN_ID
            / "failures"
            / "failure.json",
            _canonical_json(payload),
        )
    except Exception:
        pass


def run_genuine_activation_codebook_study(
    *,
    repo_root: Path,
    work_dir: Path,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run the frozen genuine train-only/validation-only reconstruction grid."""

    repo = Path(repo_root).resolve()
    work = Path(work_dir).resolve()
    expected_work = (
        repo / "experiments" / "rankbounds_signed_dual_atlas_v1"
    ).resolve()
    if work != expected_work:
        raise ValueError("activation study outputs are restricted to WORK_DIR")
    trace_source = (
        repo / "experiments" / "rankbounds_token_certification_v1"
    ).resolve()
    if not trace_source.is_dir():
        raise FileNotFoundError(trace_source)

    # Import only the WORK_DIR loader.  That loader owns the explicit frozen
    # train/validation allowlist and authenticates source records read-only.
    from folded_head import load_allowed_train_validation

    started_utc = datetime.now(timezone.utc).isoformat()
    total_started = time.perf_counter()
    tokens, graph_audits = load_allowed_train_validation(trace_source)
    train_samples, validation_samples = extract_activation_samples(tokens)
    train_matrix = samples_matrix(train_samples)
    training_sha = activation_pool_sha256(train_samples)
    validation_sha = activation_pool_sha256(validation_samples)
    configurations = study_configurations()

    all_residual_rows: list[dict[str, Any]] = []
    all_progression_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []
    for configuration in configurations:
        model_dir = work / "codebooks" / configuration.model_id
        resumed = False
        build_seconds = 0.0
        serialization_seconds = 0.0
        if model_dir.is_dir() and not force_rebuild:
            model, persisted = load_persisted_residual_vq_model(
                model_dir,
                configuration=configuration,
                training_pool_sha256=training_sha,
            )
            resumed = True
            build_seconds = float(persisted.get("build_seconds", 0.0))
            serialization_seconds = float(
                persisted.get("serialization_seconds", 0.0)
            )
        else:
            build_started = time.perf_counter()
            model = train_residual_product_vq(
                train_matrix,
                block_size=configuration.block_size,
                codebook_size=configuration.codebook_size,
                stage_count=configuration.stage_count,
                iterations=configuration.iterations,
                seed=configuration.seed,
            )
            build_seconds = time.perf_counter() - build_started
            serialization_started = time.perf_counter()
            persist_residual_vq_model(
                model,
                model_dir,
                work_dir=work,
                configuration=configuration,
                training_pool_sha256=training_sha,
                build_seconds=build_seconds,
                serialization_seconds=0.0,
            )
            serialization_seconds = time.perf_counter() - serialization_started
            # Rewrite metadata once to record measured serialization time,
            # then refresh its checksum deterministically.
            persist_residual_vq_model(
                model,
                model_dir,
                work_dir=work,
                configuration=configuration,
                training_pool_sha256=training_sha,
                build_seconds=build_seconds,
                serialization_seconds=serialization_seconds,
            )
        database_bytes = _directory_bytes(model_dir)
        residual_rows, progression = evaluate_codebook_model(
            model,
            validation_samples,
            configuration=configuration,
            model_id=configuration.model_id,
            database_bytes=database_bytes,
            build_seconds=build_seconds,
            serialization_seconds=serialization_seconds,
            resumed=resumed,
            validation_pool_sha256=validation_sha,
        )
        all_residual_rows.extend(residual_rows)
        all_progression_rows.extend(progression)
        final = progression[-1]
        model_records.append(
            {
                **final,
                "model_directory": str(model_dir),
                "model_file_count": sum(
                    path.is_file() for path in model_dir.rglob("*")
                ),
            }
        )

    if any(int(row["containment_failures"]) for row in all_progression_rows):
        raise AssertionError("a genuine activation-codebook containment failure occurred")

    run_dir = work / "runs" / STUDY_RUN_ID
    table_dir = run_dir / "tables"
    for directory in ("plots", "checkpoints", "logs", "failures"):
        _atomic_write_bytes(
            work,
            run_dir / directory / "README.md",
            (
                f"# {directory}\n\n"
                "No additional payload was required for this reconstruction study.\n"
            ).encode("utf-8"),
        )

    residual_extras = (
        "sample_id",
        "selected_expert_slot",
        "codebook_sha256",
        "codebook_size",
        "configured_stages",
        "training_iterations",
        "training_seed",
        "rvq_depth",
        "block_count",
        "bits_per_index",
        "scalar_lookup_count",
        "logical_index_bytes",
        "observed_index_array_bytes",
        "activation_l2",
        "residual_l2_nominal",
        "residual_l2_upper",
        "residual_ratio_nominal",
        "residual_ratio_upper",
        "max_block_residual_l2_upper",
        "decoded_interval_radius_max",
        "reconstruction_contained",
        "residual_contained",
        "norm_contained",
        "containment_failure",
        "residual_upper_monotone_from_previous",
    )
    progression_extras = (
        "codebook_sha256",
        "codebook_size",
        "configured_stages",
        "training_iterations",
        "training_seed",
        "rvq_depth",
        "block_count",
        "validation_sequences",
        "validation_tokens",
        "validation_activation_vectors",
        "train_activation_vectors",
        "validation_vectors_used_for_training",
        "test_vectors_used",
        "scalar_lookup_count_per_vector",
        "logical_index_bytes_per_vector",
        "observed_index_array_bytes_per_vector",
        "mean_residual_l2_upper",
        "median_residual_l2_upper",
        "p95_residual_l2_upper",
        "mean_residual_ratio_nominal",
        "median_residual_ratio_nominal",
        "p95_residual_ratio_nominal",
        "mean_residual_ratio_upper",
        "median_residual_ratio_upper",
        "p95_residual_ratio_upper",
        "containment_failures",
        "nonmonotone_vector_count_from_previous",
        "database_build_seconds",
        "database_serialization_seconds",
        "model_resumed",
        "certificate_claim",
        "scalar_d_tables_built",
    )
    _write_csv(
        work,
        table_dir / "activation_residual_results.csv",
        all_residual_rows,
        residual_extras,
    )
    _write_csv(
        work,
        table_dir / "residual_vq_progression.csv",
        all_progression_rows,
        progression_extras,
    )
    _write_csv(
        work,
        table_dir / "activation_codebook_results.csv",
        model_records,
        (*progression_extras, "model_directory", "model_file_count"),
    )

    best = min(
        model_records,
        key=lambda row: (
            float(row["median_residual_ratio_upper"]),
            int(row["runtime_bytes"]),
            str(row["codebook"]),
        ),
    )
    elapsed = time.perf_counter() - total_started
    resolved_config = {
        "schema": f"{STUDY_SCHEMA}-resolved-config",
        "run_id": STUDY_RUN_ID,
        "seed": STUDY_SEED,
        "loader": "folded_head.load_allowed_train_validation",
        "trace_source_dir": str(trace_source),
        "train_sequence_allowlist": list(TRAIN_SEQUENCE_IDS),
        "validation_sequence_allowlist": list(VALIDATION_SEQUENCE_IDS),
        "test_opened": False,
        "label_fields_used": [],
        "configurations": [
            {
                "model_id": item.model_id,
                "block_size": item.block_size,
                "codebook_size": item.codebook_size,
                "stage_count": item.stage_count,
                "iterations": item.iterations,
                "seed": item.seed,
            }
            for item in configurations
        ],
    }
    provenance = {
        "schema": f"{STUDY_SCHEMA}-provenance",
        "run_id": STUDY_RUN_ID,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "train_pool_sha256": training_sha,
        "validation_pool_sha256": validation_sha,
        "train_vectors": len(train_samples),
        "validation_vectors": len(validation_samples),
        "test_vectors": 0,
        "graph_audit_records": len(graph_audits),
        "source_access": "read_only_explicit_train_validation_allowlist",
        "test_opened": False,
        "label_fields_used": [],
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", ""),
    }
    summary = {
        "schema": STUDY_SCHEMA,
        "run_id": STUDY_RUN_ID,
        "status": "pass",
        "evidence_grade": "GRADE_B_nominal_activation_geometry",
        "certificate_claim": False,
        "scalar_d_tables_built": False,
        "test_opened": False,
        "labels_used": False,
        "train_sequences": 8,
        "train_tokens": 64,
        "train_activation_vectors": 512,
        "validation_sequences": 4,
        "validation_tokens": 32,
        "validation_activation_vectors": 256,
        "models": len(model_records),
        "progression_rows": len(all_progression_rows),
        "activation_residual_rows": len(all_residual_rows),
        "containment_failures": 0,
        "false_certificates": 0,
        "database_static_bytes": sum(
            int(row["static_database_bytes"]) for row in model_records
        ),
        "database_build_seconds": sum(
            float(row["database_build_seconds"]) for row in model_records
        ),
        "elapsed_seconds": elapsed,
        "best_reconstruction_only": {
            "codebook": best["codebook"],
            "block_size": int(best["block_size"]),
            "codebook_size": int(best["codebook_size"]),
            "rvq_depth": int(best["rvq_depth"]),
            "median_residual_ratio_upper": float(
                best["median_residual_ratio_upper"]
            ),
            "p95_residual_ratio_upper": float(
                best["p95_residual_ratio_upper"]
            ),
            "logical_index_bytes_per_vector": int(
                best["logical_index_bytes_per_vector"]
            ),
            "static_database_bytes": int(best["static_database_bytes"]),
        },
        "interpretation": (
            "Genuine train-only residual product-VQ reconstruction geometry. "
            "Nearest-codeword lookup is proposal-only; explicit residual intervals "
            "provide containment. No dual scalar table, token margin, vocabulary "
            "elimination, or certificate was evaluated."
        ),
    }
    report = f"""# Genuine activation residual-PQ/RVQ study

This run trained six pooled selected-expert activation codebooks on exactly
512 genuine train `x_down` vectors and evaluated 256 genuine validation
vectors. The explicit folded-head allowlist was used; test was not opened and
no target/candidate/competitor label field was consumed.

- Models: {len(model_records)}
- Validation residual rows: {len(all_residual_rows)}
- Progressive aggregate rows: {len(all_progression_rows)}
- Containment failures: 0
- Static codebook database bytes: {summary["database_static_bytes"]}
- Measured first-build seconds (sum by model): {summary["database_build_seconds"]:.6f}
- Total run seconds: {elapsed:.6f}

The lowest validation median residual upper-ratio in this frozen grid was
`{best["codebook"]}` at RVQ depth {best["rvq_depth"]}:
median `{float(best["median_residual_ratio_upper"]):.8f}`, p95
`{float(best["p95_residual_ratio_upper"]):.8f}`, with
{best["logical_index_bytes_per_vector"]} compact logical index bytes/vector.

This is Grade-B nominal activation reconstruction geometry only. Nearest
codewords are proposals; correctness comes from explicit residual intervals.
No D-row scalar lookup tables were built, no token margins or full-vocabulary
bounds were evaluated, and no certificate claim is made.
"""
    status = f"""# Status

- Run: `{STUDY_RUN_ID}`
- Status: `PASS`
- Train activations: `512`
- Validation activations: `256`
- Test opened: `no`
- Labels used: `no`
- Containment failures: `0`
- Certificate claim: `none`
"""
    _atomic_write_bytes(
        work, run_dir / "resolved_config.json", _canonical_json(resolved_config)
    )
    _atomic_write_bytes(
        work, run_dir / "provenance.json", _canonical_json(provenance)
    )
    _atomic_write_bytes(work, run_dir / "summary.json", _canonical_json(summary))
    _atomic_write_bytes(work, run_dir / "REPORT.md", report.encode("utf-8"))
    _atomic_write_bytes(work, run_dir / "STATUS.md", status.encode("utf-8"))
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate the genuine allowlisted activation codebook grid."
    )
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        summary = run_genuine_activation_codebook_study(
            repo_root=args.repo_root,
            work_dir=args.work_dir,
            force_rebuild=args.force_rebuild,
        )
    except Exception as error:
        _failure_record(args.work_dir, error)
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": summary["status"],
                "models": summary["models"],
                "activation_residual_rows": summary[
                    "activation_residual_rows"
                ],
                "containment_failures": summary["containment_failures"],
                "test_opened": summary["test_opened"],
                "certificate_claim": summary["certificate_claim"],
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = [
    "ActivationSample",
    "ActivationEncoding",
    "ActivationVQStage",
    "CodebookStudyConfiguration",
    "ProductCodebookStage",
    "ResidualVQModel",
    "activation_pool_sha256",
    "encode_activation",
    "evaluate_codebook_model",
    "extract_activation_samples",
    "load_persisted_residual_vq_model",
    "persist_residual_vq_model",
    "propose_codeword_indices",
    "run_genuine_activation_codebook_study",
    "samples_matrix",
    "study_configurations",
    "train_residual_product_vq",
]


if __name__ == "__main__":
    raise SystemExit(main())
