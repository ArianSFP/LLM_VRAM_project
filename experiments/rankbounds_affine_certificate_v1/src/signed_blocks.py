"""Signed uncertainty blocks with explicit shared-symbol semantics.

Each :class:`SignedBlock` maps one globally identified latent symbol into an
output vector.  Equal :class:`SymbolBlockId` values mean the *same* uncertain
variable.  They must therefore be algebraically merged before absolute values
or norms are taken.  Independent uncertainty is represented by fresh IDs.

Two latent domains are supported:

``box``
    Every latent coordinate lies in ``[-1, 1]``.  Directional support is
    ``||G.T @ a||_1``.

``l2``
    The latent vector lies in the Euclidean unit ball.  Directional support is
    ``||G.T @ a||_2``.

The module also provides exact-rational reference interval matvecs, including
entrywise uncertainty around a quantized matrix centre.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np

from blockwise_bounds import (
    _fraction,
    _fraction_to_lower,
    _fraction_to_upper,
    _sum_upper,
    _transpose_matvec_abs_upper,
    vector_l1_upper,
    vector_l2_upper,
)


Domain = Literal["box", "l2"]

__all__ = [
    "Domain",
    "IntervalVector",
    "MergedBlocks",
    "QuantizedBlockEnclosure",
    "SignedBlock",
    "SymbolBlockId",
    "SymbolFactory",
    "coordinate_radius_upper",
    "freshen_blocks",
    "merge_shared_blocks",
    "quantize_block",
    "quantized_signed_matvec_interval",
    "signed_linear_form_interval",
    "signed_matvec_interval",
    "split_signed",
    "support_upper",
]


def _finite_matrix(value: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_vector(value: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _freeze(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=np.float64, copy=True, order="C")
    result.flags.writeable = False
    return result


@dataclass(frozen=True, order=True)
class SymbolBlockId:
    """Global semantic identity of one latent uncertainty block."""

    namespace: str
    ordinal: int

    def __post_init__(self) -> None:
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("symbol namespace must be nonempty")
        if int(self.ordinal) < 0:
            raise ValueError("symbol ordinal must be nonnegative")
        object.__setattr__(self, "ordinal", int(self.ordinal))


class SymbolFactory:
    """Deterministic allocator for independent symbol identities."""

    def __init__(self, namespace: str, start: int = 0) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("symbol namespace must be nonempty")
        if int(start) < 0:
            raise ValueError("symbol start must be nonnegative")
        self.namespace = namespace
        self._next = int(start)

    def allocate(self) -> SymbolBlockId:
        result = SymbolBlockId(self.namespace, self._next)
        self._next += 1
        return result


@dataclass(frozen=True)
class SignedBlock:
    """Linear generator map for one box or L2 latent symbol."""

    symbol_id: SymbolBlockId
    generator: np.ndarray
    domain: Domain

    def __post_init__(self) -> None:
        if not isinstance(self.symbol_id, SymbolBlockId):
            raise TypeError("symbol_id must be a SymbolBlockId")
        value = _finite_matrix(self.generator, "generator")
        if value.shape[1] <= 0:
            raise ValueError("generator latent dimension must be positive")
        if self.domain not in ("box", "l2"):
            raise ValueError("block domain must be 'box' or 'l2'")
        object.__setattr__(self, "generator", _freeze(value))

    @property
    def output_dim(self) -> int:
        return self.generator.shape[0]

    @property
    def latent_dim(self) -> int:
        return self.generator.shape[1]

    def negated(self) -> "SignedBlock":
        return SignedBlock(self.symbol_id, -self.generator, self.domain)

    def with_symbol(self, symbol_id: SymbolBlockId) -> "SignedBlock":
        return SignedBlock(symbol_id, self.generator, self.domain)


def support_upper(
    block: SignedBlock,
    direction: np.ndarray | Sequence[float],
) -> float:
    """Outward upper bound on one block's directional support."""

    vector = _finite_vector(direction, "direction")
    if vector.size != block.output_dim:
        raise ValueError("direction has incompatible output dimension")
    projected_abs = _transpose_matvec_abs_upper(block.generator, vector)
    if block.domain == "box":
        return vector_l1_upper(projected_abs)
    return vector_l2_upper(projected_abs)


def coordinate_radius_upper(block: SignedBlock) -> np.ndarray:
    """Outward coordinate hull radius contributed by one block."""

    result = np.empty(block.output_dim, dtype=np.float64)
    for row in range(block.output_dim):
        if block.domain == "box":
            result[row] = vector_l1_upper(block.generator[row])
        else:
            result[row] = vector_l2_upper(block.generator[row])
    return result


def _rounded_fraction(value: Fraction) -> tuple[float, float]:
    """Round an exact rational to nearest binary64 and bound the error."""

    try:
        decoded = float(value)
    except OverflowError as exc:
        raise ValueError("shared block merge overflows float64") from exc
    if not math.isfinite(decoded):
        raise ValueError("shared block merge overflows float64")
    error = _fraction_to_upper(abs(value - _fraction(decoded)))
    return decoded, error


def _error_coordinate_radius(error: np.ndarray, domain: Domain) -> np.ndarray:
    result = np.empty(error.shape[0], dtype=np.float64)
    for row in range(error.shape[0]):
        result[row] = (
            vector_l1_upper(error[row])
            if domain == "box"
            else vector_l2_upper(error[row])
        )
    return result


@dataclass(frozen=True)
class MergedBlocks:
    blocks: tuple[SignedBlock, ...]
    coordinate_rounding_radius: np.ndarray


def merge_shared_blocks(blocks: Iterable[SignedBlock]) -> MergedBlocks:
    """Merge equal IDs before norms, accounting for coefficient rounding."""

    grouped: dict[SymbolBlockId, list[SignedBlock]] = {}
    output_dim: int | None = None
    for block in blocks:
        if not isinstance(block, SignedBlock):
            raise TypeError("all blocks must be SignedBlock instances")
        if output_dim is None:
            output_dim = block.output_dim
        elif block.output_dim != output_dim:
            raise ValueError("block output dimensions differ")
        grouped.setdefault(block.symbol_id, []).append(block)
    if output_dim is None:
        return MergedBlocks((), np.zeros(0, dtype=np.float64))

    merged: list[SignedBlock] = []
    total_error = np.zeros(output_dim, dtype=np.float64)
    for symbol_id in sorted(grouped):
        group = grouped[symbol_id]
        reference = group[0]
        if any(
            item.domain != reference.domain
            or item.latent_dim != reference.latent_dim
            for item in group[1:]
        ):
            raise ValueError(
                "shared symbol reused with incompatible domain or dimension"
            )
        decoded = np.empty_like(reference.generator)
        entry_error = np.empty_like(reference.generator)
        for row in range(reference.output_dim):
            for column in range(reference.latent_dim):
                exact = sum(
                    (
                        _fraction(item.generator[row, column])
                        for item in group
                    ),
                    Fraction(0),
                )
                decoded[row, column], entry_error[row, column] = (
                    _rounded_fraction(exact)
                )
        error_radius = _error_coordinate_radius(
            entry_error, reference.domain
        )
        total_error = np.array(
            [
                _sum_upper((old, new))
                for old, new in zip(total_error, error_radius)
            ],
            dtype=np.float64,
        )
        if np.any(decoded != 0.0):
            merged.append(
                SignedBlock(symbol_id, decoded, reference.domain)
            )
    total_error.flags.writeable = False
    return MergedBlocks(tuple(merged), total_error)


def freshen_blocks(
    blocks: Iterable[SignedBlock],
    factory: SymbolFactory,
) -> tuple[SignedBlock, ...]:
    """Replace each distinct source ID by one fresh independent ID."""

    if not isinstance(factory, SymbolFactory):
        raise TypeError("factory must be a SymbolFactory")
    mapping: dict[SymbolBlockId, SymbolBlockId] = {}
    result: list[SignedBlock] = []
    for block in blocks:
        if block.symbol_id not in mapping:
            mapping[block.symbol_id] = factory.allocate()
        new_id = mapping[block.symbol_id]
        result.append(block.with_symbol(new_id))
    return tuple(result)


@dataclass(frozen=True)
class QuantizedBlockEnclosure:
    """Decoded generator plus coordinate radius enclosing quantization error."""

    block: SignedBlock
    coordinate_error_radius: np.ndarray
    dtype: str


def _entry_difference_upper(original: np.ndarray, decoded: np.ndarray) -> np.ndarray:
    error = np.empty_like(original)
    for index in np.ndindex(original.shape):
        exact = abs(_fraction(original[index]) - _fraction(decoded[index]))
        error[index] = _fraction_to_upper(exact)
    return error


def quantize_block(
    block: SignedBlock,
    dtype: str | np.dtype = np.float32,
) -> QuantizedBlockEnclosure:
    """Quantize a block and return the required containment remainder.

    Underflow to zero is permitted because the full difference is retained in
    ``coordinate_error_radius``.  Overflow/nonfinite decoded values are
    rejected.
    """

    target = np.dtype(dtype)
    if target.kind != "f" or target.itemsize not in (2, 4, 8):
        raise ValueError("quantized block dtype must be float16/32/64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        decoded = block.generator.astype(target).astype(np.float64)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("generator is not representable in requested dtype")
    entry_error = _entry_difference_upper(block.generator, decoded)
    radius = _error_coordinate_radius(entry_error, block.domain)
    radius.flags.writeable = False
    return QuantizedBlockEnclosure(
        block=SignedBlock(block.symbol_id, decoded, block.domain),
        coordinate_error_radius=radius,
        dtype=target.name,
    )


@dataclass(frozen=True)
class IntervalVector:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        lower = _finite_vector(self.lower, "lower")
        upper = _finite_vector(self.upper, "upper")
        if lower.shape != upper.shape or np.any(lower > upper):
            raise ValueError("invalid interval endpoints")
        object.__setattr__(self, "lower", _freeze(lower))
        object.__setattr__(self, "upper", _freeze(upper))

    def contains(self, value: np.ndarray | Sequence[float]) -> bool:
        point = np.asarray(value, dtype=np.float64)
        return point.shape == self.lower.shape and bool(
            np.all(point >= self.lower) and np.all(point <= self.upper)
        )


def split_signed(
    matrix: np.ndarray | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return nonnegative ``positive, negative`` with ``A=positive-negative``."""

    value = _finite_matrix(matrix, "matrix")
    positive = np.maximum(value, 0.0)
    negative = np.maximum(-value, 0.0)
    return positive, negative


def _interval_inputs(
    lower: np.ndarray | Sequence[float],
    upper: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    lo = _finite_vector(lower, "lower")
    hi = _finite_vector(upper, "upper")
    if lo.shape != hi.shape or np.any(lo > hi):
        raise ValueError("invalid interval endpoints")
    return lo, hi


def signed_matvec_interval(
    matrix: np.ndarray | Sequence[Sequence[float]],
    lower: np.ndarray | Sequence[float],
    upper: np.ndarray | Sequence[float],
) -> IntervalVector:
    """Exact-rational sign-aware interval for a fixed matrix times a box."""

    value = _finite_matrix(matrix, "matrix")
    lo, hi = _interval_inputs(lower, upper)
    if value.shape[1] != lo.size:
        raise ValueError("matrix/input interval dimensions differ")
    result_lo = np.empty(value.shape[0], dtype=np.float64)
    result_hi = np.empty(value.shape[0], dtype=np.float64)
    for row in range(value.shape[0]):
        exact_lo = Fraction(0)
        exact_hi = Fraction(0)
        for coefficient, left, right in zip(value[row], lo, hi):
            c = _fraction(coefficient)
            if c >= 0:
                exact_lo += c * _fraction(left)
                exact_hi += c * _fraction(right)
            else:
                exact_lo += c * _fraction(right)
                exact_hi += c * _fraction(left)
        result_lo[row] = _fraction_to_lower(exact_lo)
        result_hi[row] = (
            _fraction_to_upper(exact_hi)
            if exact_hi >= 0
            else -_fraction_to_lower(-exact_hi)
        )
    return IntervalVector(result_lo, result_hi)


def signed_linear_form_interval(
    direction: np.ndarray | Sequence[float],
    matrix: np.ndarray | Sequence[Sequence[float]],
    lower: np.ndarray | Sequence[float],
    upper: np.ndarray | Sequence[float],
) -> tuple[float, float]:
    """Sign-aware interval for ``direction.T @ matrix @ x``."""

    value = _finite_matrix(matrix, "matrix")
    vector = _finite_vector(direction, "direction")
    lo, hi = _interval_inputs(lower, upper)
    if vector.size != value.shape[0] or lo.size != value.shape[1]:
        raise ValueError("linear-form dimensions differ")
    coefficient: list[Fraction] = []
    for column in range(value.shape[1]):
        coefficient.append(
            sum(
                (
                    _fraction(vector[row]) * _fraction(value[row, column])
                    for row in range(value.shape[0])
                ),
                Fraction(0),
            )
        )
    exact_lo = Fraction(0)
    exact_hi = Fraction(0)
    for c, left, right in zip(coefficient, lo, hi):
        if c >= 0:
            exact_lo += c * _fraction(left)
            exact_hi += c * _fraction(right)
        else:
            exact_lo += c * _fraction(right)
            exact_hi += c * _fraction(left)
    return (
        _fraction_to_lower(exact_lo),
        _fraction_to_upper(exact_hi)
        if exact_hi >= 0
        else -_fraction_to_lower(-exact_hi),
    )


def quantized_signed_matvec_interval(
    centre: np.ndarray | Sequence[Sequence[float]],
    entry_radius: np.ndarray | Sequence[Sequence[float]],
    lower: np.ndarray | Sequence[float],
    upper: np.ndarray | Sequence[float],
) -> IntervalVector:
    """Contain ``W @ x`` for ``|W-centre| <= entry_radius`` and box ``x``."""

    value = _finite_matrix(centre, "centre")
    radius = _finite_matrix(entry_radius, "entry_radius")
    lo, hi = _interval_inputs(lower, upper)
    if radius.shape != value.shape or value.shape[1] != lo.size:
        raise ValueError("quantized interval dimensions differ")
    if np.any(radius < 0):
        raise ValueError("entry radii must be nonnegative")

    result_lo = np.empty(value.shape[0], dtype=np.float64)
    result_hi = np.empty(value.shape[0], dtype=np.float64)
    for row in range(value.shape[0]):
        exact_lo = Fraction(0)
        exact_hi = Fraction(0)
        for c, r, x_lo, x_hi in zip(value[row], radius[row], lo, hi):
            w_lo = _fraction(c) - _fraction(r)
            w_hi = _fraction(c) + _fraction(r)
            products = (
                w_lo * _fraction(x_lo),
                w_lo * _fraction(x_hi),
                w_hi * _fraction(x_lo),
                w_hi * _fraction(x_hi),
            )
            exact_lo += min(products)
            exact_hi += max(products)
        result_lo[row] = _fraction_to_lower(exact_lo)
        result_hi[row] = (
            _fraction_to_upper(exact_hi)
            if exact_hi >= 0
            else -_fraction_to_lower(-exact_hi)
        )
    return IntervalVector(result_lo, result_hi)
