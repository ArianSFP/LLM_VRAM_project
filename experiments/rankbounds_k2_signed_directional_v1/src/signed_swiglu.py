"""Signed-center SwiGLU propagation with certified unresolved remainders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .affine_uncertainty import AffineUncertainty
from .interval_arithmetic import (
    Interval,
    as_float64,
    interval_add,
    interval_dot,
    interval_intersection,
    interval_mul,
    require_finite,
    symmetric_interval,
    upper_add,
    upper_product,
)
from .swiglu_remainder import (
    SwiGLURemainder,
    silu_interval,
    silu_prime_interval,
    silu_value,
    swiglu_remainder_bound,
)


@dataclass(frozen=True)
class SignedSwiGLUCenter:
    gate: np.ndarray
    up: np.ndarray
    value: np.ndarray
    gate_addition_rounding_radius: np.ndarray
    up_addition_rounding_radius: np.ndarray
    value_interval: Interval


@dataclass(frozen=True)
class SignedSwiGLUEnclosure:
    center: SignedSwiGLUCenter
    gate_radius: np.ndarray
    up_radius: np.ndarray
    gate_linear_coefficient: Interval
    up_linear_coefficient: Interval
    nominal_interval: Interval
    linear_interval: Interval
    remainder: SwiGLURemainder
    taylor_interval: Interval
    direct_coordinate_interval: Interval
    intersection: Interval


@dataclass(frozen=True)
class AffineSwiGLUEnclosure:
    form: AffineUncertainty
    coordinate_reference: SignedSwiGLUEnclosure
    nominal_rounding_radius: np.ndarray
    generator_rounding_radius: np.ndarray
    independent_tail_linear_radius: np.ndarray
    nonlinear_remainder_radius: np.ndarray


def _signed_sum(base: np.ndarray, correction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    enclosed = interval_add(Interval.point(base), Interval.point(correction))
    center, radius = enclosed.center_radius()
    exact_identity = correction == 0.0
    center = np.where(exact_identity, base, center)
    radius = np.where(exact_identity, 0.0, radius)
    return center, radius


def signed_swiglu_center(
    gate_base: object,
    up_base: object,
    gate_signed_correction: object,
    up_signed_correction: object,
) -> SignedSwiGLUCenter:
    """Evaluate ``SiLU(gc) * uc`` after applying signed center corrections."""

    g0, u0, dg, du = np.broadcast_arrays(
        as_float64(gate_base),
        as_float64(up_base),
        as_float64(gate_signed_correction),
        as_float64(up_signed_correction),
    )
    require_finite(g0, u0, dg, du, what="signed SwiGLU center")
    gate, gate_rounding = _signed_sum(g0, dg)
    up, up_rounding = _signed_sum(u0, du)
    silu_at_gate = silu_interval(Interval.point(gate))
    value_interval = interval_mul(silu_at_gate, Interval.point(up))
    return SignedSwiGLUCenter(
        gate=gate,
        up=up,
        value=silu_value(gate) * up,
        gate_addition_rounding_radius=gate_rounding,
        up_addition_rounding_radius=up_rounding,
        value_interval=value_interval,
    )


def signed_swiglu_enclosure(
    gate_base: object,
    up_base: object,
    gate_signed_correction: object,
    up_signed_correction: object,
    gate_unresolved_radius: object,
    up_unresolved_radius: object,
    *,
    derivative_subdivisions: int = 32,
) -> SignedSwiGLUEnclosure:
    """Propagate unresolved gate/up boxes around a signed SwiGLU center."""

    center = signed_swiglu_center(
        gate_base, up_base, gate_signed_correction, up_signed_correction
    )
    gate_radius, up_radius = np.broadcast_arrays(
        as_float64(gate_unresolved_radius), as_float64(up_unresolved_radius)
    )
    gate_radius = np.broadcast_to(gate_radius, center.gate.shape)
    up_radius = np.broadcast_to(up_radius, center.up.shape)
    require_finite(gate_radius, up_radius, what="signed SwiGLU unresolved radius")
    if np.any(gate_radius < 0.0) or np.any(up_radius < 0.0):
        raise ValueError("unresolved SwiGLU radii must be nonnegative")
    effective_gate_radius = upper_add(
        gate_radius, center.gate_addition_rounding_radius
    )
    effective_up_radius = upper_add(up_radius, center.up_addition_rounding_radius)

    gate_delta = symmetric_interval(effective_gate_radius)
    up_delta = symmetric_interval(effective_up_radius)
    silu_at_center = silu_interval(Interval.point(center.gate))
    first_at_center = silu_prime_interval(Interval.point(center.gate), subdivisions=1)
    gate_coefficient = interval_mul(Interval.point(center.up), first_at_center)
    up_coefficient = silu_at_center
    gate_linear = interval_mul(gate_coefficient, gate_delta)
    up_linear = interval_mul(up_coefficient, up_delta)
    linear = interval_add(gate_linear, up_linear)

    remainder = swiglu_remainder_bound(
        center.gate,
        center.up,
        effective_gate_radius,
        effective_up_radius,
        derivative_subdivisions=derivative_subdivisions,
    )
    taylor = interval_add(
        interval_add(center.value_interval, linear),
        symmetric_interval(remainder.total_radius),
    )
    direct = interval_mul(
        silu_interval(Interval.from_center_radius(center.gate, effective_gate_radius)),
        Interval.from_center_radius(center.up, effective_up_radius),
    )
    intersection = interval_intersection(taylor, direct)
    return SignedSwiGLUEnclosure(
        center=center,
        gate_radius=effective_gate_radius,
        up_radius=effective_up_radius,
        gate_linear_coefficient=gate_coefficient,
        up_linear_coefficient=up_coefficient,
        nominal_interval=center.value_interval,
        linear_interval=linear,
        remainder=remainder,
        taylor_interval=taylor,
        direct_coordinate_interval=direct,
        intersection=intersection,
    )


def directional_signed_swiglu(
    direction: object, enclosure: SignedSwiGLUEnclosure
) -> Interval:
    q = as_float64(direction)
    if q.shape != enclosure.intersection.shape or q.ndim != 1:
        raise ValueError("direction must match the one-dimensional SwiGLU width")
    return interval_dot(Interval.point(q), enclosure.intersection)


def affine_swiglu_enclosure(
    gate: AffineUncertainty,
    up: AffineUncertainty,
    *,
    derivative_subdivisions: int = 32,
) -> AffineSwiGLUEnclosure:
    """Keep shared gate/up generator identities through first order.

    Generator coefficients retain their signs.  Center/coefficient rounding,
    independent tails, the mixed gate/up product, and SiLU curvature are moved
    to an explicit nonnegative independent tail.
    """

    if gate.dimension != up.dimension:
        raise ValueError("gate and up affine widths differ")
    identities = gate.generator_ids + tuple(
        identity for identity in up.generator_ids if identity not in gate.generator_ids
    )
    gate_generators = gate.aligned_generators(identities)
    up_generators = up.aligned_generators(identities)
    gate_radius = gate.coordinate_radius()
    up_radius = up.coordinate_radius()
    box = signed_swiglu_enclosure(
        gate.center,
        up.center,
        np.zeros_like(gate.center),
        np.zeros_like(up.center),
        gate_radius,
        up_radius,
        derivative_subdivisions=derivative_subdivisions,
    )

    nominal_center, nominal_rounding = box.nominal_interval.center_radius()
    output_generators = np.empty((len(identities), gate.dimension), dtype=np.float64)
    generator_rounding = np.zeros(gate.dimension, dtype=np.float64)
    for index in range(len(identities)):
        gate_term = interval_mul(
            box.gate_linear_coefficient, Interval.point(gate_generators[index])
        )
        up_term = interval_mul(
            box.up_linear_coefficient, Interval.point(up_generators[index])
        )
        contribution = interval_add(gate_term, up_term)
        output_generators[index], rounding = contribution.center_radius()
        generator_rounding = upper_add(generator_rounding, rounding)

    gate_tail_linear = upper_product(
        box.gate_linear_coefficient.max_abs(), gate.independent_tail_radius
    )
    up_tail_linear = upper_product(
        box.up_linear_coefficient.max_abs(), up.independent_tail_radius
    )
    independent_linear = upper_add(gate_tail_linear, up_tail_linear)
    output_tail = upper_add(
        nominal_rounding,
        generator_rounding,
        independent_linear,
        box.remainder.total_radius,
    )
    form = AffineUncertainty(
        center=nominal_center,
        generator_ids=identities,
        generators=output_generators,
        independent_tail_radius=output_tail,
    )
    return AffineSwiGLUEnclosure(
        form=form,
        coordinate_reference=box,
        nominal_rounding_radius=nominal_rounding,
        generator_rounding_radius=generator_rounding,
        independent_tail_linear_radius=independent_linear,
        nonlinear_remainder_radius=box.remainder.total_radius,
    )


__all__ = [
    "AffineSwiGLUEnclosure",
    "SignedSwiGLUCenter",
    "SignedSwiGLUEnclosure",
    "affine_swiglu_enclosure",
    "directional_signed_swiglu",
    "signed_swiglu_center",
    "signed_swiglu_enclosure",
]
