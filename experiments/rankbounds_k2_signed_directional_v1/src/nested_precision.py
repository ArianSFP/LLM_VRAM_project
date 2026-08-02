"""Audited nested precision for authoritative Q8_0 code units.

The inherited ``high2_centered`` Q8FP2 codec keeps the two most-significant
bits of the *unsigned byte representation* of an int8 code.  Its centre is
the midpoint of the corresponding 64-code signed cell and its residual is
the low-six-bit symbol minus 31.5.  This module preserves that P2 definition
exactly, then reveals the remaining bits in two-bit bands:

``P2 -> P4 -> P6 -> P8``.

Every stage is a signed cell centre plus an exact unresolved interval.  P8
reconstructs the source int8 code exactly.  The implementation never treats
the low-six-bit residual as a two's-complement integer, which is the source of
the negative-code and carry errors this experiment must avoid.

The byte accounting below is logical stored information for four independent
packed two-bit streams plus one binary16 Q8_0 scale per 32-code block.  Cell
centres, signed corrections, and interval endpoints are derived values and
are not charged as stored payload.  Their arithmetic/runtime cost is *not*
measured here and is not claimed to be free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterable

import numpy as np


SOURCE_CODEC_NAME: Final[str] = "high2_centered"
SOURCE_CODEC_CONTRACT: Final[str] = (
    "raw=int8.view(uint8); prefix=raw>>6; low6=raw&0x3f; "
    "base=signed(prefix*64)+31.5; residual=low6-31.5"
)
PRECISION_ORDER: Final[tuple[str, ...]] = ("P2", "P4", "P6", "P8")


class NestedPrecisionError(ValueError):
    """Raised when a code or precision request violates the codec contract."""


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    total_code_bits: int
    revealed_low_bits: int
    cell_width: int
    remaining_radius_units: float


PRECISION_SPECS: Final[dict[str, PrecisionSpec]] = {
    "P2": PrecisionSpec("P2", 2, 0, 64, 31.5),
    "P4": PrecisionSpec("P4", 4, 2, 16, 7.5),
    "P6": PrecisionSpec("P6", 6, 4, 4, 1.5),
    "P8": PrecisionSpec("P8", 8, 6, 1, 0.0),
}


@dataclass(frozen=True)
class PrecisionStage:
    """One nested signed centre and its exact code-unit enclosure."""

    precision: str
    source_units: np.ndarray
    known_symbol: np.ndarray
    centre_units: np.ndarray
    correction_from_p2_units: np.ndarray
    correction_from_previous_units: np.ndarray
    lower_units: np.ndarray
    upper_units: np.ndarray
    remaining_radius_units: float

    @property
    def exact(self) -> bool:
        return self.precision == "P8"

    def contains_source(self) -> bool:
        return bool(
            np.all(self.lower_units <= self.source_units)
            and np.all(self.source_units <= self.upper_units)
        )


@dataclass(frozen=True)
class StoredInformation:
    """Logical packed information, separate from derived computation."""

    precision: str
    weight_count: int
    q8_block_count: int
    two_bit_stream_count: int
    bytes_per_two_bit_stream: int
    base_code_payload_bytes: int
    refinement_payload_bytes: int
    resident_scale_bytes: int
    cumulative_stored_bytes: int
    incremental_stored_bytes: int
    complete_q8_reference_bytes: int
    derived_centre_bytes_stored: int = 0
    derived_interval_bytes_stored: int = 0
    arithmetic_runtime_measured: bool = False


@dataclass(frozen=True)
class ScaledPrecisionStage:
    """A precision stage after applying one possibly signed scale per block."""

    precision: str
    centre: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    source: np.ndarray

    def contains_source(self) -> bool:
        return bool(np.all(self.lower <= self.source) and np.all(self.source <= self.upper))


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array)
    result.setflags(write=False)
    return result


def _as_q8_codes(codes: np.ndarray | Iterable[int]) -> np.ndarray:
    array = np.asarray(codes)
    if array.dtype.kind not in "iu":
        raise NestedPrecisionError("Q8_0 codes must have an integer dtype")
    if np.any(array < -128) or np.any(array > 127):
        raise NestedPrecisionError("Q8_0 codes must be in [-128, 127]")
    return np.asarray(array, dtype=np.int8).copy()


def precision_spec(precision: str) -> PrecisionSpec:
    try:
        return PRECISION_SPECS[precision]
    except KeyError as exc:
        choices = ", ".join(PRECISION_ORDER)
        raise NestedPrecisionError(
            f"unknown nested precision {precision!r}; choose one of {choices}"
        ) from exc


@dataclass(frozen=True)
class NestedQ8Encoding:
    """Unpacked audit representation of four independently packable streams."""

    source_codes: np.ndarray
    high2: np.ndarray
    low_band_54: np.ndarray
    low_band_32: np.ndarray
    low_band_10: np.ndarray

    def stage(self, precision: str) -> PrecisionStage:
        spec = precision_spec(precision)
        source = self.source_codes.astype(np.float64)

        # This is exactly the inherited high2_centered centre.  The unsigned
        # prefix is converted to the correct signed quadrant before adding the
        # half-integer midpoint.
        unsigned_start = self.high2.astype(np.int16) * 64
        signed_start = np.where(unsigned_start >= 128, unsigned_start - 256, unsigned_start)
        p2_centre = signed_start.astype(np.float64) + 31.5

        # Each correction locates one of four child cells inside its parent.
        # These are centre displacements, not independently signed bit fields;
        # therefore no carry is omitted at negative or quadrant boundaries.
        p4_increment = self.low_band_54.astype(np.float64) * 16.0 - 24.0
        p6_increment = self.low_band_32.astype(np.float64) * 4.0 - 6.0
        p8_increment = self.low_band_10.astype(np.float64) - 1.5
        increments = (p4_increment, p6_increment, p8_increment)

        revealed_bands = (spec.total_code_bits - 2) // 2
        centre = p2_centre.copy()
        for increment in increments[:revealed_bands]:
            centre = centre + increment
        if revealed_bands:
            previous_increment = increments[revealed_bands - 1]
        else:
            previous_increment = np.zeros_like(centre)
        correction_from_p2 = centre - p2_centre

        remaining_bits = 8 - spec.total_code_bits
        raw = self.source_codes.view(np.uint8)
        known_symbol = (raw >> np.uint8(remaining_bits)).astype(np.uint8)
        direct_unsigned_start = known_symbol.astype(np.int16) * spec.cell_width
        direct_signed_start = np.where(
            direct_unsigned_start >= 128,
            direct_unsigned_start - 256,
            direct_unsigned_start,
        )
        direct_centre = direct_signed_start.astype(np.float64) + (
            spec.cell_width - 1
        ) / 2.0
        if not np.array_equal(centre, direct_centre):
            raise AssertionError("incremental signed centres disagree with direct cell centres")

        lower = centre - spec.remaining_radius_units
        upper = centre + spec.remaining_radius_units
        result = PrecisionStage(
            precision=precision,
            source_units=_readonly(source),
            known_symbol=_readonly(known_symbol),
            centre_units=_readonly(centre),
            correction_from_p2_units=_readonly(correction_from_p2),
            correction_from_previous_units=_readonly(previous_increment.copy()),
            lower_units=_readonly(lower),
            upper_units=_readonly(upper),
            remaining_radius_units=spec.remaining_radius_units,
        )
        if not result.contains_source():
            raise AssertionError(f"{precision} enclosure failed to contain its source code")
        return result

    def audit(self) -> dict[str, object]:
        stages = [self.stage(name) for name in PRECISION_ORDER]
        for parent, child in zip(stages, stages[1:]):
            if not (
                np.all(parent.lower_units <= child.lower_units)
                and np.all(child.upper_units <= parent.upper_units)
            ):
                raise AssertionError(
                    f"nested enclosure violation between {parent.precision} and {child.precision}"
                )
        if not np.array_equal(stages[-1].centre_units, stages[-1].source_units):
            raise AssertionError("P8 failed exact Q8_0 code reconstruction")
        if not np.array_equal(stages[-1].lower_units, stages[-1].upper_units):
            raise AssertionError("P8 enclosure is not a singleton")
        return {
            "source_codec": SOURCE_CODEC_NAME,
            "codes": int(self.source_codes.size),
            "precisions": list(PRECISION_ORDER),
            "exact_p8_reconstruction": True,
            "monotone_nested_enclosures": True,
            "negative_code_semantics": "unsigned_byte_prefix_then_signed_quadrant",
            "scientific_candidate_claim": False,
        }


def encode_nested_q8(codes: np.ndarray | Iterable[int]) -> NestedQ8Encoding:
    """Split signed Q8_0 codes into the P2 base and three two-bit bands."""

    q = _as_q8_codes(codes)
    raw = q.view(np.uint8)
    encoding = NestedQ8Encoding(
        source_codes=_readonly(q),
        high2=_readonly((raw >> np.uint8(6)).astype(np.uint8)),
        low_band_54=_readonly(((raw >> np.uint8(4)) & np.uint8(0x03)).astype(np.uint8)),
        low_band_32=_readonly(((raw >> np.uint8(2)) & np.uint8(0x03)).astype(np.uint8)),
        low_band_10=_readonly((raw & np.uint8(0x03)).astype(np.uint8)),
    )
    encoding.audit()
    return encoding


def stored_information(
    precision: str, *, weight_count: int, q8_block_count: int
) -> StoredInformation:
    """Return logical bytes for block-aligned Q8_0 weights.

    The representation uses one separately packed two-bit stream per stage.
    Q8_0 has exactly 32 codes and one binary16 scale per block.  Requiring
    block alignment prevents accidental under-accounting of padding or scales.
    """

    spec = precision_spec(precision)
    if isinstance(weight_count, bool) or isinstance(q8_block_count, bool):
        raise NestedPrecisionError("weight and block counts must be integers")
    if not isinstance(weight_count, int) or not isinstance(q8_block_count, int):
        raise NestedPrecisionError("weight and block counts must be integers")
    if weight_count < 0 or q8_block_count < 0:
        raise NestedPrecisionError("weight and block counts must be nonnegative")
    if weight_count != 32 * q8_block_count:
        raise NestedPrecisionError(
            "Q8_0 accounting requires weight_count == 32 * q8_block_count"
        )

    bytes_per_stream = weight_count // 4
    stream_count = spec.total_code_bits // 2
    scale_bytes = q8_block_count * 2
    base_bytes = bytes_per_stream
    refinement_bytes = (stream_count - 1) * bytes_per_stream
    cumulative = base_bytes + refinement_bytes + scale_bytes
    incremental = (
        base_bytes + scale_bytes if precision == "P2" else bytes_per_stream
    )
    return StoredInformation(
        precision=precision,
        weight_count=weight_count,
        q8_block_count=q8_block_count,
        two_bit_stream_count=stream_count,
        bytes_per_two_bit_stream=bytes_per_stream,
        base_code_payload_bytes=base_bytes,
        refinement_payload_bytes=refinement_bytes,
        resident_scale_bytes=scale_bytes,
        cumulative_stored_bytes=cumulative,
        incremental_stored_bytes=incremental,
        complete_q8_reference_bytes=weight_count + scale_bytes,
    )


def apply_block_scales(
    stage: PrecisionStage, scales: np.ndarray | Iterable[float]
) -> ScaledPrecisionStage:
    """Apply one finite scale per final 32-code axis, including signed scales."""

    if stage.source_units.ndim < 1 or stage.source_units.shape[-1] != 32:
        raise NestedPrecisionError(
            "scaled Q8_0 stages must have a final dimension of 32 codes"
        )
    scale = np.asarray(scales, dtype=np.float64)
    if not np.all(np.isfinite(scale)):
        raise NestedPrecisionError("Q8_0 block scales must be finite")
    if scale.ndim == stage.source_units.ndim - 1:
        scale = scale[..., np.newaxis]
    try:
        centre = stage.centre_units * scale
        endpoint_a = stage.lower_units * scale
        endpoint_b = stage.upper_units * scale
        source = stage.source_units * scale
    except ValueError as exc:
        raise NestedPrecisionError(
            f"scale shape {np.shape(scales)} does not broadcast to "
            f"code shape {stage.source_units.shape}"
        ) from exc
    lower = np.minimum(endpoint_a, endpoint_b)
    upper = np.maximum(endpoint_a, endpoint_b)
    result = ScaledPrecisionStage(
        precision=stage.precision,
        centre=_readonly(centre),
        lower=_readonly(lower),
        upper=_readonly(upper),
        source=_readonly(source),
    )
    if not result.contains_source():
        raise AssertionError("scaled nested enclosure lost source containment")
    return result


def audit_complete_codebook() -> dict[str, object]:
    """Exhaustively audit all 256 int8 values without model inference."""

    codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    result = encode_nested_q8(codes).audit()
    result["complete_int8_codebook"] = True
    return result
