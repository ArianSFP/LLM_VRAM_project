"""Nested signed D4/D6/exact directional-row geometry.

The module is independent of model and trace loaders.  It consumes already
authenticated float64 directional rows ``D[l,e,d,j] = R[l,e].T @ q[l,d,j]``
whose route weight has *not* yet been applied.  Layer evaluation then computes

``sum_e route_weight[e] * D[e, competitor, :].T @ captured_x_down[e]``

and records that the route weight was applied exactly once.

D4 and D6 are independent complete signed row encodings (four or six bits per
coefficient plus one binary64 scale per row), matching the earlier traffic
contract.  Their decoded coefficient intervals are intersected to make the
scientific progression genuinely nested.  The exact fallback stores two
binary64 endpoints per coefficient, matching the existing 16-byte exact-row
accounting.  All interval arithmetic is outward rounded; containment,
reconstruction, nonfinite values, and byte/MAC mismatches fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Mapping

import numpy as np


DIRECTIONAL_STAGES: Final[tuple[str, str, str]] = (
    "D4",
    "D6",
    "exact_directional_row",
)
EXACT_STAGE: Final[str] = "exact_directional_row"


class DirectionalRowError(ValueError):
    """Base class for a malformed directional-row contract."""


class DirectionalContainmentError(ArithmeticError):
    """A purported nested interval failed to contain its exact source."""


class DirectionalReconstructionError(DirectionalRowError):
    """Encoded codes/scales do not reconstruct the declared decoded row."""


class DirectionalAccountingError(DirectionalRowError):
    """Declared bytes or MACs disagree with the row geometry."""


def _finite(value: object, *, label: str) -> np.ndarray:
    original = np.asarray(value)
    if not (
        np.issubdtype(original.dtype, np.number)
        and not np.issubdtype(original.dtype, np.complexfloating)
        and not np.issubdtype(original.dtype, np.bool_)
    ):
        raise DirectionalRowError(f"{label} must be real numeric data")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(original, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise DirectionalRowError(f"{label} must be nonempty and finite")
    return array


def _readonly(value: object, *, dtype: np.dtype | type = np.float64) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _outward(value: object, direction: float, *, label: str) -> np.ndarray:
    array = _finite(value, label=label)
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.where(array == 0.0, 0.0, np.nextafter(array, direction))
    if not np.all(np.isfinite(rounded)):
        raise DirectionalRowError(f"{label} overflowed during outward rounding")
    return rounded


def _down(value: object, *, label: str) -> np.ndarray:
    return _outward(value, -np.inf, label=label)


def _up(value: object, *, label: str) -> np.ndarray:
    return _outward(value, np.inf, label=label)


def _upper_nonnegative(value: object, *, label: str) -> np.ndarray:
    array = _finite(value, label=label)
    if np.any(array < 0.0):
        raise DirectionalRowError(f"{label} must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.where(array == 0.0, 0.0, np.nextafter(array, np.inf))
    if not np.all(np.isfinite(rounded)):
        raise DirectionalRowError(f"{label} overflowed")
    return rounded


def _integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DirectionalRowError(f"{label} must be an integer")
    result = int(value)
    if result < minimum:
        raise DirectionalRowError(f"{label} must be >= {minimum}")
    return result


def directional_payload_bytes_per_row(stage: str, width: int) -> int:
    """Logical complete-row bytes under the inherited D4/D6/exact contract."""

    size = _integer(width, label="directional width", minimum=1)
    if stage == "D4":
        return math.ceil(size * 4 / 8) + 8
    if stage == "D6":
        return math.ceil(size * 6 / 8) + 8
    if stage == EXACT_STAGE:
        return size * 16
    raise DirectionalAccountingError(f"unknown directional stage {stage!r}")


@dataclass(frozen=True)
class DirectionalRowStage:
    """One encoded coefficient stage and its nested decoded enclosure."""

    name: str
    bits: int | None
    codes: np.ndarray | None
    scales: np.ndarray | None
    decoded_values: np.ndarray
    centre: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    incremental_payload_bytes_per_row: int
    macs_per_row: int

    def __post_init__(self) -> None:
        if self.name not in DIRECTIONAL_STAGES:
            raise DirectionalRowError(f"unknown directional stage {self.name!r}")
        decoded = _finite(self.decoded_values, label=f"{self.name} decoded values")
        centre = _finite(self.centre, label=f"{self.name} centre")
        lower = _finite(self.lower, label=f"{self.name} lower endpoint")
        upper = _finite(self.upper, label=f"{self.name} upper endpoint")
        if decoded.ndim < 2 or decoded.shape[-1] <= 0:
            raise DirectionalRowError("directional stages require [..., row_width]")
        if not (decoded.shape == centre.shape == lower.shape == upper.shape):
            raise DirectionalRowError("directional stage array shapes differ")
        if np.any(lower > upper):
            raise DirectionalContainmentError("directional stage has negative width")
        if np.any(centre < lower) or np.any(centre > upper):
            raise DirectionalContainmentError("directional centre lies outside its interval")

        width = decoded.shape[-1]
        expected_bytes = directional_payload_bytes_per_row(self.name, width)
        if self.incremental_payload_bytes_per_row != expected_bytes:
            raise DirectionalAccountingError(
                f"{self.name} row bytes {self.incremental_payload_bytes_per_row} "
                f"!= expected {expected_bytes}"
            )
        if self.macs_per_row != width:
            raise DirectionalAccountingError(
                "directional MAC count must equal one dot MAC per coefficient"
            )

        if self.name == EXACT_STAGE:
            if self.bits is not None or self.codes is not None or self.scales is not None:
                raise DirectionalReconstructionError(
                    "exact directional rows may not carry quantized codes/scales"
                )
            if not np.array_equal(decoded, centre):
                raise DirectionalReconstructionError(
                    "exact decoded row differs from its centre"
                )
            if not np.array_equal(lower, upper) or not np.array_equal(lower, centre):
                raise DirectionalContainmentError(
                    "exact directional coefficient interval is not a singleton"
                )
        else:
            expected_bits = 4 if self.name == "D4" else 6
            if self.bits != expected_bits or self.codes is None or self.scales is None:
                raise DirectionalReconstructionError(
                    f"{self.name} quantized representation is incomplete"
                )
            code_array = np.asarray(self.codes)
            scale_array = _finite(self.scales, label=f"{self.name} scales")
            if code_array.dtype != np.int8 or code_array.shape != decoded.shape:
                raise DirectionalReconstructionError(
                    f"{self.name} codes must be int8 and match the row shape"
                )
            if scale_array.shape != decoded.shape[:-1] or np.any(scale_array < 0.0):
                raise DirectionalReconstructionError(
                    f"{self.name} scale shape/sign is invalid"
                )
            qmax = (1 << (expected_bits - 1)) - 1
            if np.any(code_array < -qmax) or np.any(code_array > qmax):
                raise DirectionalReconstructionError(
                    f"{self.name} code exceeds signed {expected_bits}-bit range"
                )
            reconstructed = code_array.astype(np.float64) * scale_array[..., None]
            if not np.array_equal(reconstructed, decoded):
                raise DirectionalReconstructionError(
                    f"{self.name} code/scale reconstruction mismatch"
                )
            object.__setattr__(self, "codes", _readonly(code_array, dtype=np.int8))
            object.__setattr__(self, "scales", _readonly(scale_array))

        object.__setattr__(self, "decoded_values", _readonly(decoded))
        object.__setattr__(self, "centre", _readonly(centre))
        object.__setattr__(self, "lower", _readonly(lower))
        object.__setattr__(self, "upper", _readonly(upper))

    @property
    def exact(self) -> bool:
        return self.name == EXACT_STAGE


@dataclass(frozen=True)
class ProgressiveDirectionalRows:
    """Authenticated exact rows and their audited D4/D6/exact progression."""

    exact_rows: np.ndarray
    d4: DirectionalRowStage
    d6: DirectionalRowStage
    exact: DirectionalRowStage

    def __post_init__(self) -> None:
        source = _finite(self.exact_rows, label="exact directional rows")
        if source.ndim < 2:
            raise DirectionalRowError("exact directional rows require [..., width]")
        if not (
            source.shape == self.d4.centre.shape
            == self.d6.centre.shape
            == self.exact.centre.shape
        ):
            raise DirectionalRowError("progressive directional stage shapes differ")
        if not np.array_equal(self.exact.centre, source):
            raise DirectionalReconstructionError(
                "exact fallback differs from authenticated directional rows"
            )
        if np.any(self.d4.lower > source) or np.any(self.d4.upper < source):
            raise DirectionalContainmentError("D4 lost exact directional coefficients")
        if np.any(self.d6.lower > source) or np.any(self.d6.upper < source):
            raise DirectionalContainmentError("D6 lost exact directional coefficients")
        if np.any(self.d4.lower > self.d6.lower) or np.any(
            self.d6.upper > self.d4.upper
        ):
            raise DirectionalContainmentError("D6 is not nested inside D4")
        if np.any(self.d6.lower > self.exact.lower) or np.any(
            self.exact.upper > self.d6.upper
        ):
            raise DirectionalContainmentError("exact stage is not nested inside D6")
        object.__setattr__(self, "exact_rows", _readonly(source))

    def stage(self, name: str) -> DirectionalRowStage:
        if name == "D4":
            return self.d4
        if name == "D6":
            return self.d6
        if name == EXACT_STAGE:
            return self.exact
        raise DirectionalRowError(f"unknown directional stage {name!r}")

    def containment_audit(self) -> Mapping[str, object]:
        return {
            "D4_contains_exact": True,
            "D6_contains_exact": True,
            "D6_nested_in_D4": True,
            "exact_nested_in_D6": True,
            "exact_reconstruction": True,
            "stage_order": DIRECTIONAL_STAGES,
        }


def _midpoint(lower: np.ndarray, upper: np.ndarray, *, label: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        centre = lower + 0.5 * (upper - lower)
    if not np.all(np.isfinite(centre)):
        raise DirectionalRowError(f"{label} midpoint became nonfinite")
    return np.minimum(np.maximum(centre, lower), upper)


def _quantized_stage(
    exact: np.ndarray,
    *,
    name: str,
    bits: int,
    parent: DirectionalRowStage | None,
) -> DirectionalRowStage:
    qmax = (1 << (bits - 1)) - 1
    maximum = np.max(np.abs(exact), axis=-1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw_scale = maximum / qmax
    scale = np.where(
        maximum == 0.0,
        0.0,
        _up(raw_scale, label=f"{name} scale"),
    )
    if not np.all(np.isfinite(scale)):
        raise DirectionalRowError(f"{name} scale became nonfinite")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw_codes = np.where(
            scale[..., None] == 0.0,
            0.0,
            np.clip(np.rint(exact / scale[..., None]), -qmax, qmax),
        )
    if not np.all(np.isfinite(raw_codes)):
        raise DirectionalRowError(f"{name} code calculation became nonfinite")
    codes = raw_codes.astype(np.int8)
    decoded = codes.astype(np.float64) * scale[..., None]
    radius = np.where(
        scale == 0.0,
        0.0,
        _upper_nonnegative(scale * 0.5, label=f"{name} half-step radius"),
    )
    distance = np.abs(decoded - exact)
    if np.any(distance > radius[..., None]):
        raise DirectionalContainmentError(f"{name} half-step reconstruction failed")
    lower = np.where(
        radius[..., None] == 0.0,
        decoded,
        _down(decoded - radius[..., None], label=f"{name} lower endpoint"),
    )
    upper = np.where(
        radius[..., None] == 0.0,
        decoded,
        _up(decoded + radius[..., None], label=f"{name} upper endpoint"),
    )
    if parent is not None:
        lower = np.maximum(lower, parent.lower)
        upper = np.minimum(upper, parent.upper)
    if np.any(lower > upper) or np.any(lower > exact) or np.any(upper < exact):
        raise DirectionalContainmentError(f"{name} nested coefficient containment failed")
    centre = _midpoint(lower, upper, label=name)
    return DirectionalRowStage(
        name=name,
        bits=bits,
        codes=codes,
        scales=scale,
        decoded_values=decoded,
        centre=centre,
        lower=lower,
        upper=upper,
        incremental_payload_bytes_per_row=directional_payload_bytes_per_row(
            name, exact.shape[-1]
        ),
        macs_per_row=exact.shape[-1],
    )


def build_progressive_directional_rows(exact_rows: object) -> ProgressiveDirectionalRows:
    """Build and immediately audit exact D4/D6/exact nested row intervals."""

    source = np.asarray(exact_rows)
    if source.dtype != np.float64:
        raise DirectionalRowError(
            "authenticated directional rows must have exact dtype float64"
        )
    exact = _finite(exact_rows, label="exact directional rows")
    if exact.ndim < 2 or exact.shape[-1] <= 0:
        raise DirectionalRowError("exact directional rows require [..., width]")
    d4 = _quantized_stage(exact, name="D4", bits=4, parent=None)
    d6 = _quantized_stage(exact, name="D6", bits=6, parent=d4)
    exact_stage = DirectionalRowStage(
        name=EXACT_STAGE,
        bits=None,
        codes=None,
        scales=None,
        decoded_values=exact,
        centre=exact,
        lower=exact,
        upper=exact,
        incremental_payload_bytes_per_row=directional_payload_bytes_per_row(
            EXACT_STAGE, exact.shape[-1]
        ),
        macs_per_row=exact.shape[-1],
    )
    return ProgressiveDirectionalRows(exact, d4, d6, exact_stage)


def _interval_dot_last(
    lower: np.ndarray,
    upper: np.ndarray,
    vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if lower.shape != upper.shape or lower.shape != vector.shape or lower.ndim < 1:
        raise DirectionalRowError("interval-dot operands do not align")
    lows = np.zeros(lower.shape[:-1], dtype=np.float64)
    highs = np.zeros(upper.shape[:-1], dtype=np.float64)
    for index in range(lower.shape[-1]):
        scalar = vector[..., index]
        low_value = lower[..., index]
        high_value = upper[..., index]
        term_low = np.where(scalar >= 0.0, low_value * scalar, high_value * scalar)
        term_high = np.where(scalar >= 0.0, high_value * scalar, low_value * scalar)
        term_low = _down(term_low, label="directional dot lower product")
        term_high = _up(term_high, label="directional dot upper product")
        lows = _down(lows + term_low, label="directional dot lower reduction")
        highs = _up(highs + term_high, label="directional dot upper reduction")
    return lows, highs


def _sequential_dot_last(values: np.ndarray, vector: np.ndarray) -> np.ndarray:
    if values.shape != vector.shape:
        raise DirectionalRowError("directional centre-dot operands do not align")
    result = np.zeros(values.shape[:-1], dtype=np.float64)
    for index in range(values.shape[-1]):
        with np.errstate(over="ignore", invalid="ignore"):
            result = result + values[..., index] * vector[..., index]
        if not np.all(np.isfinite(result)):
            raise DirectionalRowError("directional centre dot became nonfinite")
    return result


def _scale_nonnegative_interval(
    lower: np.ndarray,
    upper: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        raw_lower = lower * weights
        raw_upper = upper * weights
    return (
        _down(raw_lower, label="route-weighted lower contribution"),
        _up(raw_upper, label="route-weighted upper contribution"),
    )


def _sum_experts_interval(
    lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if lower.ndim != 2 or lower.shape != upper.shape:
        raise DirectionalRowError("expert contribution intervals must be [competitor, expert]")
    low = np.zeros(lower.shape[0], dtype=np.float64)
    high = np.zeros(upper.shape[0], dtype=np.float64)
    for expert in range(lower.shape[1]):
        low = _down(low + lower[:, expert], label="expert lower aggregation")
        high = _up(high + upper[:, expert], label="expert upper aggregation")
    return low, high


def _sum_expert_centres(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2:
        raise DirectionalRowError("expert centre contributions must be a matrix")
    result = np.zeros(values.shape[0], dtype=np.float64)
    for expert in range(values.shape[1]):
        with np.errstate(over="ignore", invalid="ignore"):
            result = result + values[:, expert]
        if not np.all(np.isfinite(result)):
            raise DirectionalRowError("expert centre aggregation became nonfinite")
    return result


@dataclass(frozen=True)
class LayerStageContribution:
    layer: int
    stage: str
    centre: np.ndarray
    radius: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    exact_contribution: np.ndarray
    logical_bytes_per_competitor: int
    macs_per_competitor: int
    selected_experts: int
    width: int
    route_weight_applications: int = 1
    mac_contract: str = "directional_dot_macs_only"

    def __post_init__(self) -> None:
        if self.layer not in {38, 39}:
            raise DirectionalRowError("layer contribution must be for layer 38 or 39")
        if self.stage not in DIRECTIONAL_STAGES:
            raise DirectionalRowError("unknown layer directional stage")
        arrays = {
            name: _finite(getattr(self, name), label=f"layer {self.layer} {name}")
            for name in ("centre", "radius", "lower", "upper", "exact_contribution")
        }
        shape = arrays["centre"].shape
        if len(shape) != 1 or any(value.shape != shape for value in arrays.values()):
            raise DirectionalRowError("layer contribution arrays must be aligned vectors")
        if np.any(arrays["radius"] < 0.0) or np.any(arrays["lower"] > arrays["upper"]):
            raise DirectionalContainmentError("layer contribution interval is invalid")
        if np.any(arrays["centre"] < arrays["lower"]) or np.any(
            arrays["centre"] > arrays["upper"]
        ):
            raise DirectionalContainmentError("layer contribution centre is outside interval")
        required_radius = np.maximum(
            arrays["centre"] - arrays["lower"],
            arrays["upper"] - arrays["centre"],
        )
        if np.any(arrays["radius"] < required_radius):
            raise DirectionalContainmentError(
                "declared layer radius is smaller than its interval"
            )
        if np.any(arrays["exact_contribution"] < arrays["lower"]) or np.any(
            arrays["exact_contribution"] > arrays["upper"]
        ):
            raise DirectionalContainmentError("layer contribution lost its exact value")
        if self.stage == EXACT_STAGE and not (
            np.array_equal(arrays["lower"], arrays["upper"])
            and np.array_equal(arrays["lower"], arrays["centre"])
            and np.array_equal(arrays["centre"], arrays["exact_contribution"])
            and np.array_equal(arrays["radius"], np.zeros_like(arrays["radius"]))
        ):
            raise DirectionalReconstructionError(
                "exact layer contribution must be a zero-radius singleton"
            )
        experts = _integer(self.selected_experts, label="selected experts", minimum=1)
        width = _integer(self.width, label="directional width", minimum=1)
        expected_bytes = experts * directional_payload_bytes_per_row(self.stage, width)
        expected_macs = experts * width
        if self.logical_bytes_per_competitor != expected_bytes:
            raise DirectionalAccountingError("layer contribution byte accounting mismatch")
        if self.macs_per_competitor != expected_macs:
            raise DirectionalAccountingError("layer contribution MAC accounting mismatch")
        if self.route_weight_applications != 1:
            raise DirectionalRowError("route weight must be applied exactly once")
        if self.mac_contract != "directional_dot_macs_only":
            raise DirectionalAccountingError("unknown directional MAC contract")
        for name, value in arrays.items():
            object.__setattr__(self, name, _readonly(value))


@dataclass(frozen=True)
class LayerDirectionalGeometry:
    layer: int
    d4: LayerStageContribution
    d6: LayerStageContribution
    exact: LayerStageContribution

    def __post_init__(self) -> None:
        if self.layer not in {38, 39}:
            raise DirectionalRowError("directional geometry layer must be 38 or 39")
        values = (self.d4, self.d6, self.exact)
        if any(item.layer != self.layer for item in values):
            raise DirectionalRowError("directional geometry mixes layers")
        if tuple(item.stage for item in values) != DIRECTIONAL_STAGES:
            raise DirectionalRowError("directional geometry stage order differs")
        shape = self.d4.centre.shape
        if any(item.centre.shape != shape for item in values):
            raise DirectionalRowError("directional contribution counts differ")
        if len({item.selected_experts for item in values}) != 1 or len(
            {item.width for item in values}
        ) != 1:
            raise DirectionalAccountingError(
                "directional stages disagree on expert count or row width"
            )
        if np.any(self.d4.lower > self.d6.lower) or np.any(
            self.d6.upper > self.d4.upper
        ):
            raise DirectionalContainmentError("layer D6 interval is not nested in D4")
        if np.any(self.d6.lower > self.exact.lower) or np.any(
            self.exact.upper > self.d6.upper
        ):
            raise DirectionalContainmentError("layer exact interval is not nested in D6")
        if not np.array_equal(self.d4.exact_contribution, self.d6.exact_contribution) or not np.array_equal(
            self.d6.exact_contribution, self.exact.exact_contribution
        ):
            raise DirectionalReconstructionError("layer exact contributions differ by stage")

    @property
    def competitor_count(self) -> int:
        return int(self.d4.centre.size)

    def contribution(self, stage: str) -> LayerStageContribution:
        if stage == "D4":
            return self.d4
        if stage == "D6":
            return self.d6
        if stage == EXACT_STAGE:
            return self.exact
        raise DirectionalRowError(f"unknown layer contribution stage {stage!r}")


def evaluate_layer_directional_rows(
    layer: int,
    rows: ProgressiveDirectionalRows,
    captured_x_down: object,
    route_weights: object,
) -> LayerDirectionalGeometry:
    """Evaluate all stages against captured x_down, applying route weight once."""

    if layer not in {38, 39}:
        raise DirectionalRowError("only layers 38 and 39 are in scope")
    exact_rows = rows.exact_rows
    if exact_rows.ndim != 3:
        raise DirectionalRowError(
            "layer directional rows must be [competitor, selected_expert, width]"
        )
    competitors, experts, width = exact_rows.shape
    source_x_down = np.asarray(captured_x_down)
    if source_x_down.dtype != np.float32:
        raise DirectionalRowError(
            "captured materialized x_down must retain exact dtype float32"
        )
    x_down = _finite(captured_x_down, label="captured materialized x_down")
    weights = _finite(route_weights, label="route weights")
    if x_down.shape != (experts, width):
        raise DirectionalRowError("captured x_down shape differs from directional rows")
    route_mass = float(np.sum(weights, dtype=np.float64))
    if (
        weights.shape != (experts,)
        or np.any(weights < 0.0)
        or not math.isfinite(route_mass)
        or route_mass <= 0.0
    ):
        raise DirectionalRowError("route weights must be a positive-mass nonnegative vector")
    x_terms = np.broadcast_to(x_down[None, :, :], exact_rows.shape)
    weight_terms = np.broadcast_to(weights[None, :], (competitors, experts))
    exact_expert_scalars = _sequential_dot_last(exact_rows, x_terms)
    exact_weighted = exact_expert_scalars * weight_terms
    exact_contribution = _sum_expert_centres(exact_weighted)
    if not np.all(np.isfinite(exact_contribution)):
        raise DirectionalRowError("exact layer contribution became nonfinite")

    contributions: dict[str, LayerStageContribution] = {}
    parent_interval: tuple[np.ndarray, np.ndarray] | None = None
    for stage_name in DIRECTIONAL_STAGES:
        stage = rows.stage(stage_name)
        low_expert, high_expert = _interval_dot_last(stage.lower, stage.upper, x_terms)
        weighted_low, weighted_high = _scale_nonnegative_interval(
            low_expert, high_expert, weight_terms
        )
        lower, upper = _sum_experts_interval(weighted_low, weighted_high)
        if parent_interval is not None:
            lower = np.maximum(lower, parent_interval[0])
            upper = np.minimum(upper, parent_interval[1])
        if stage_name == EXACT_STAGE:
            # The exact-directional fallback's declared value is the frozen
            # sequential float64 dot/reduction above.  It is a nominal scalar,
            # not a backend-rounding enclosure, so its final interval is a
            # singleton (and it must already be contained by D6).
            if np.any(lower > exact_contribution) or np.any(
                upper < exact_contribution
            ):
                raise DirectionalContainmentError(
                    f"layer {layer} exact scalar escaped the D6 enclosure"
                )
            lower = np.array(exact_contribution, copy=True)
            upper = np.array(exact_contribution, copy=True)
        if np.any(lower > upper) or np.any(lower > exact_contribution) or np.any(
            upper < exact_contribution
        ):
            raise DirectionalContainmentError(
                f"layer {layer} {stage_name} scalar containment failed"
            )
        centre = _midpoint(lower, upper, label=f"layer {layer} {stage_name}")
        radius = _upper_nonnegative(
            np.maximum(centre - lower, upper - centre),
            label=f"layer {layer} {stage_name} radius",
        )
        contributions[stage_name] = LayerStageContribution(
            layer=layer,
            stage=stage_name,
            centre=centre,
            radius=radius,
            lower=lower,
            upper=upper,
            exact_contribution=exact_contribution,
            logical_bytes_per_competitor=experts
            * stage.incremental_payload_bytes_per_row,
            macs_per_competitor=experts * stage.macs_per_row,
            selected_experts=experts,
            width=width,
            route_weight_applications=1,
        )
        parent_interval = (lower, upper)
    return LayerDirectionalGeometry(
        layer=layer,
        d4=contributions["D4"],
        d6=contributions["D6"],
        exact=contributions[EXACT_STAGE],
    )


__all__ = [
    "DIRECTIONAL_STAGES",
    "EXACT_STAGE",
    "DirectionalAccountingError",
    "DirectionalContainmentError",
    "DirectionalReconstructionError",
    "DirectionalRowError",
    "DirectionalRowStage",
    "LayerDirectionalGeometry",
    "LayerStageContribution",
    "ProgressiveDirectionalRows",
    "build_progressive_directional_rows",
    "directional_payload_bytes_per_row",
    "evaluate_layer_directional_rows",
]
