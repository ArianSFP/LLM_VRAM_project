"""Deterministic SVD generator compression with independent containment proofs.

SVD (or any other subspace method) may choose retained directions, but it does
not by itself certify the omitted map after factor quantization.  This module
therefore recomputes

``residual = original_generator - decoded_left @ decoded_right``

and builds a fresh certified spectral upper for that actual decoded residual.
The retained map keeps the original symbol identity; the residual becomes an
independent isotropic L2 remainder.

For an L2 source symbol, ``||u||_2 <= 1`` directly gives residual radius
``sigma_upper(residual)``.  A box source is rejected unless the caller supplies
an explicit relaxation at least ``sqrt(latent_dim)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal, Sequence

import numpy as np

from affine_sets import AffineSet
from blockwise_bounds import (
    CertifiedSpectralUpper,
    UnsafeBoundMethodError,
    _fraction,
    _fraction_to_upper,
    _sum_upper,
    certified_spectral_upper,
    matrix_sha256,
    vector_l2_upper,
)
from signed_blocks import Domain, SignedBlock, SymbolBlockId, support_upper


__all__ = [
    "SVDGeneratorEnclosure",
    "UnsafeSVDMethodError",
    "box_to_l2_relaxation",
    "svd_generator_enclosure",
]


class UnsafeSVDMethodError(UnsafeBoundMethodError):
    """Raised when a nominal iterative estimate is requested as containment."""


def _finite_matrix(
    value: np.ndarray | Sequence[Sequence[float]],
    name: str,
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite matrix")
    return result


def _freeze(value: np.ndarray) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True, order="C")
    result.flags.writeable = False
    return result


def box_to_l2_relaxation(latent_dim: int) -> float:
    """Certified binary64 upper for ``sqrt(latent_dim)``."""

    latent_dim = int(latent_dim)
    if latent_dim <= 0:
        raise ValueError("latent_dim must be positive")
    return vector_l2_upper(np.ones(latent_dim, dtype=np.float64))


def _canonicalize_svd(
    left_vectors: np.ndarray,
    right_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.array(left_vectors, dtype=np.float64, copy=True)
    right = np.array(right_vectors, dtype=np.float64, copy=True)
    for index in range(left.shape[1]):
        if left.shape[0]:
            pivot = int(np.argmax(np.abs(left[:, index])))
            sign = 1.0 if left[pivot, index] >= 0 else -1.0
        else:
            sign = 1.0
        left[:, index] *= sign
        right[index, :] *= sign
    return left, right


def _difference_with_error(
    original: np.ndarray,
    decoded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if original.shape != decoded.shape:
        raise ValueError("residual matrix shapes differ")
    residual = np.empty_like(original)
    entry_error = np.empty_like(original)
    for index in np.ndindex(original.shape):
        exact = _fraction(original[index]) - _fraction(decoded[index])
        try:
            rounded = float(exact)
        except OverflowError as exc:
            raise ValueError("residual difference overflows float64") from exc
        if not math.isfinite(rounded):
            raise ValueError("residual difference overflows float64")
        residual[index] = rounded
        entry_error[index] = _fraction_to_upper(
            abs(exact - _fraction(rounded))
        )
    return residual, entry_error


def _frobenius_error_upper(error: np.ndarray) -> float:
    return vector_l2_upper(error.reshape(-1))


@dataclass(frozen=True)
class SVDGeneratorEnclosure:
    """Retained decoded generator plus a certified independent residual ball."""

    original_generator: np.ndarray
    left_factor: np.ndarray
    right_factor: np.ndarray
    retained_generator: np.ndarray
    residual_matrix: np.ndarray
    residual_spectral_proof: CertifiedSpectralUpper
    residual_rounding_frobenius: float
    residual_operator_upper: float
    residual_l2_radius: float
    source_domain: Domain
    box_relaxation: float
    rank: int
    nominal_next_singular_value: float
    factor_dtype: str
    method: str

    def __post_init__(self) -> None:
        for name in (
            "original_generator",
            "left_factor",
            "right_factor",
            "retained_generator",
            "residual_matrix",
        ):
            value = _finite_matrix(getattr(self, name), name)
            object.__setattr__(self, name, _freeze(value))
        if (
            self.left_factor.shape[0] != self.original_generator.shape[0]
            or self.right_factor.shape[1] != self.original_generator.shape[1]
            or self.left_factor.shape[1] != self.right_factor.shape[0]
            or self.retained_generator.shape != self.original_generator.shape
            or self.residual_matrix.shape != self.original_generator.shape
        ):
            raise ValueError("SVD enclosure factor shapes are inconsistent")
        for name in (
            "residual_rounding_frobenius",
            "residual_operator_upper",
            "residual_l2_radius",
            "box_relaxation",
            "nominal_next_singular_value",
        ):
            numeric = float(getattr(self, name))
            if math.isnan(numeric) or numeric < 0:
                raise ValueError(f"{name} must be nonnegative")

    @property
    def output_dim(self) -> int:
        return self.original_generator.shape[0]

    @property
    def latent_dim(self) -> int:
        return self.original_generator.shape[1]

    @property
    def original_sha256(self) -> str:
        return matrix_sha256(self.original_generator)

    def support_upper(
        self,
        direction: np.ndarray | Sequence[float],
    ) -> float:
        """Support of retained source map plus independent residual L2 ball."""

        vector = np.asarray(direction, dtype=np.float64)
        if (
            vector.ndim != 1
            or vector.size != self.output_dim
            or not np.all(np.isfinite(vector))
        ):
            raise ValueError("direction has incompatible shape")
        retained = support_upper(
            SignedBlock(
                SymbolBlockId("svd-support", 0),
                self.retained_generator,
                self.source_domain,
            ),
            vector,
        )
        residual = (
            vector_l2_upper(vector) * self.residual_l2_radius
        )
        return _sum_upper((retained, residual))

    def as_affine_set(self, symbol_id: SymbolBlockId) -> AffineSet:
        """Represent the enclosure as one retained block plus a residual ball."""

        return AffineSet(
            np.zeros(self.output_dim, dtype=np.float64),
            (
                SignedBlock(
                    symbol_id,
                    self.retained_generator,
                    self.source_domain,
                ),
            ),
            np.zeros(self.output_dim, dtype=np.float64),
            self.residual_l2_radius,
        )


def svd_generator_enclosure(
    generator: np.ndarray | Sequence[Sequence[float]],
    rank: int,
    *,
    source_domain: Domain = "l2",
    factor_dtype: str | np.dtype = np.float64,
    method: Literal["full_svd"] | str = "full_svd",
    box_l2_relaxation: float | None = None,
) -> SVDGeneratorEnclosure:
    """Construct a deterministic retained map and certified residual enclosure."""

    value = _finite_matrix(generator, "generator")
    rank = int(rank)
    if rank < 0 or rank > min(value.shape):
        raise ValueError("rank is outside the feasible SVD range")
    if source_domain not in ("box", "l2"):
        raise ValueError("source_domain must be 'box' or 'l2'")
    lowered = str(method).lower()
    if lowered != "full_svd":
        if "power" in lowered or "random" in lowered:
            raise UnsafeSVDMethodError(
                "power/randomized SVD may select directions but is not a "
                "containment proof"
            )
        raise ValueError("only deterministic full_svd is supported")
    target = np.dtype(factor_dtype)
    if target.kind != "f" or target.itemsize not in (2, 4, 8):
        raise ValueError("factor_dtype must be float16/32/64")

    if min(value.shape) == 0:
        singular = np.empty(0, dtype=np.float64)
        left = np.empty((value.shape[0], 0), dtype=np.float64)
        right = np.empty((0, value.shape[1]), dtype=np.float64)
    else:
        u, singular, vt = np.linalg.svd(value, full_matrices=False)
        u, vt = _canonicalize_svd(u, vt)
        left = u[:, :rank] * singular[:rank]
        right = vt[:rank, :]

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        decoded_left = left.astype(target).astype(np.float64)
        decoded_right = right.astype(target).astype(np.float64)
    if not np.all(np.isfinite(decoded_left)) or not np.all(
        np.isfinite(decoded_right)
    ):
        raise ValueError("SVD factors are not representable in factor_dtype")
    retained = decoded_left @ decoded_right
    if not np.all(np.isfinite(retained)):
        raise ValueError("decoded SVD factor product is nonfinite")

    residual, subtraction_error = _difference_with_error(value, retained)
    proof = certified_spectral_upper(residual)
    rounding_frobenius = _frobenius_error_upper(subtraction_error)
    residual_operator = _sum_upper((proof.value, rounding_frobenius))

    if source_domain == "l2":
        relaxation = 1.0
    else:
        required = box_to_l2_relaxation(value.shape[1])
        if box_l2_relaxation is None:
            raise ValueError(
                "box source requires explicit box_l2_relaxation >= sqrt(latent_dim)"
            )
        relaxation = float(box_l2_relaxation)
        if (
            not math.isfinite(relaxation)
            or relaxation < required
        ):
            raise ValueError(
                "box_l2_relaxation is smaller than certified sqrt(latent_dim)"
            )
    residual_radius = (
        residual_operator * relaxation
        if residual_operator == 0.0 or relaxation == 0.0
        else _sum_upper((residual_operator * relaxation,))
    )
    nominal_next = (
        float(singular[rank]) if rank < singular.size else 0.0
    )
    return SVDGeneratorEnclosure(
        original_generator=value,
        left_factor=decoded_left,
        right_factor=decoded_right,
        retained_generator=retained,
        residual_matrix=residual,
        residual_spectral_proof=proof,
        residual_rounding_frobenius=rounding_frobenius,
        residual_operator_upper=residual_operator,
        residual_l2_radius=residual_radius,
        source_domain=source_domain,
        box_relaxation=relaxation,
        rank=rank,
        nominal_next_singular_value=nominal_next,
        factor_dtype=target.name,
        method=lowered,
    )

