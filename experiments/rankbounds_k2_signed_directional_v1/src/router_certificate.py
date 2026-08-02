"""Fail-closed strict top-k router-set certification.

The core result proves only a selected expert *set* for one interval-valued
router vector.  It never silently retains an ambiguous shadow route.  A
separate context check binds the fixed-route suffix prerequisite and the
experiment provenance; even then the result is only the router-boundary
component of Grade B2, not a complete token certificate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Final, Sequence

import numpy as np


EXPECTED_SOURCE_PARENT_COMMIT: Final[str] = (
    "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
)
EXPECTED_SOURCE_EXPERIMENT_HEAD: Final[str] = (
    "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
)
EXPECTED_MODEL_SHA256: Final[str] = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
CONTROLLED_EVIDENCE: Final[str] = "controlled_router_interval_test_only"
ROUTER_COMPONENT_GRADE: Final[str] = "GRADE_B2_router_boundary_component"
FIXED_ROUTE_GRADE: Final[str] = "GRADE_B2_FR_rigorous_fixed_route_suffix_certificate"
GENUINE_TOTAL_EXPERTS: Final[int] = 256
GENUINE_SELECTED_EXPERTS: Final[int] = 8
_ROUTER_CAPABILITY = object()
_ROUTER_RESULT_CAPABILITY = object()


class RouterCertificateError(RuntimeError):
    """A router proof or its provenance failed closed."""


@dataclass(frozen=True)
class RouterCertificate:
    selected_ids: tuple[int, ...]
    nominal_selected_ids: tuple[int, ...]
    boundary_selected_id: int
    boundary_unselected_id: int
    minimum_selected_lower: float
    maximum_unselected_upper: float
    strict_boundary_margin: float
    certified: bool
    status: str
    tie_policy: str = "strict_boundary_equality_is_ambiguous"
    order_status: str = "selected_set_only_internal_order_not_interval_certified"
    evidence: str = CONTROLLED_EVIDENCE
    _capability: object = field(repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self.evidence != CONTROLLED_EVIDENCE:
            raise ValueError("router evidence label is immutable")
        if self._capability is not _ROUTER_RESULT_CAPABILITY:
            raise RouterCertificateError(
                "router result must come from strict interval evaluation"
            )
        expected = (
            "certified_fixed_top_k_set"
            if self.certified
            else "ambiguous_do_not_retain_shadow_route"
        )
        if self.status != expected:
            raise ValueError("router status is inconsistent with certification")


@dataclass(frozen=True)
class RouterStageContext:
    source_parent_commit: str
    source_experiment_head: str
    new_experiment_head: str
    model_sha256: str
    fixed_route_evidence_grade: str
    fixed_route_gate_passed: bool
    containment_failures: int
    false_certificates: int
    route_layer: int
    total_experts: int
    selected_experts: int
    heldout_opened: bool


class AuthorizedRouterComponent:
    __slots__ = (
        "grade", "certified", "status", "complete_token_certificate",
        "route_layer", "boundary_margin", "_capability",
    )

    def __init__(
        self,
        capability: object,
        *,
        route_layer: int,
        boundary_margin: float,
    ) -> None:
        if capability is not _ROUTER_CAPABILITY:
            raise RouterCertificateError(
                "router component capability must come from authenticated authorization"
            )
        self.grade = ROUTER_COMPONENT_GRADE
        self.certified = True
        self.status = "router_boundary_certified_component_only"
        self.complete_token_certificate = False
        self.route_layer = route_layer
        self.boundary_margin = boundary_margin
        self._capability = capability


def _finite_vector(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must be a nonempty numeric vector")
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def top_k_lowest_id_tie(logits: object, k: int) -> tuple[int, ...]:
    """Return descending-logit IDs, resolving exact ties by lowest ID."""

    values = _finite_vector(logits, name="router logits")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    count = int(k)
    if count <= 0 or count >= values.size:
        raise ValueError("k must be positive and smaller than the expert count")
    ids = np.arange(values.size, dtype=np.int64)
    order = np.lexsort((ids, -values))
    return tuple(int(value) for value in order[:count])


def certify_top_k_intervals(
    lower: object,
    upper: object,
    nominal_logits: object,
    shadow_selected_ids: Sequence[int],
) -> RouterCertificate:
    """Apply ``min selected lower > max unselected upper`` strictly.

    The shadow set must be the deterministic nominal top-k set.  Internal
    selected order is authenticated nominally but is not claimed stable from
    this set-boundary inequality.
    """

    lo = _finite_vector(lower, name="router lower bounds")
    hi = _finite_vector(upper, name="router upper bounds")
    nominal = _finite_vector(nominal_logits, name="nominal router logits")
    if lo.shape != hi.shape or lo.shape != nominal.shape:
        raise ValueError("router vectors must have identical shapes")
    if np.any(lo > hi):
        raise ValueError("router lower bounds exceed upper bounds")
    selected = tuple(int(value) for value in shadow_selected_ids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("shadow selected IDs must be nonempty and unique")
    if any(value < 0 or value >= lo.size for value in selected):
        raise ValueError("shadow selected expert ID is out of range")
    nominal_selected = top_k_lowest_id_tie(nominal, len(selected))
    if set(selected) != set(nominal_selected):
        raise RouterCertificateError(
            "shadow selected set differs from deterministic nominal top-k"
        )
    selected_mask = np.zeros(lo.size, dtype=bool)
    selected_mask[list(selected)] = True
    unselected_ids = np.flatnonzero(~selected_mask)
    selected_ids = np.asarray(selected, dtype=np.int64)
    # Lowest ID resolves diagnostic ties only; equality never certifies.
    selected_values = lo[selected_ids]
    min_value = float(np.min(selected_values))
    boundary_selected = int(np.min(selected_ids[selected_values == min_value]))
    unselected_values = hi[unselected_ids]
    max_value = float(np.max(unselected_values))
    boundary_unselected = int(np.min(unselected_ids[unselected_values == max_value]))
    margin = float(min_value - max_value)
    certified = bool(min_value > max_value)
    return RouterCertificate(
        selected_ids=selected,
        nominal_selected_ids=nominal_selected,
        boundary_selected_id=boundary_selected,
        boundary_unselected_id=boundary_unselected,
        minimum_selected_lower=min_value,
        maximum_unselected_upper=max_value,
        strict_boundary_margin=margin,
        certified=certified,
        status=(
            "certified_fixed_top_k_set"
            if certified
            else "ambiguous_do_not_retain_shadow_route"
        ),
        _capability=_ROUTER_RESULT_CAPABILITY,
    )


def authorize_router_component(
    result: RouterCertificate,
    context: RouterStageContext,
    fixed_route_result: object | None = None,
) -> AuthorizedRouterComponent:
    """Bind a router result to a genuine, clean fixed-route prerequisite."""

    # Import lazily to keep the pure interval kernel independently usable.
    from . import k2_fixed_route as fixed_route_module

    if result._capability is not _ROUTER_RESULT_CAPABILITY:
        raise RouterCertificateError("router interval result is not authenticated")

    if (
        not isinstance(
            fixed_route_result, fixed_route_module.AuthenticatedFixedRouteResult
        )
        or getattr(fixed_route_result, "_capability", None)
        is not fixed_route_module._RESULT_CAPABILITY
        or not fixed_route_result.gate_passed
    ):
        raise RouterCertificateError(
            "an authenticated, passing genuine fixed-route result is required"
        )

    if context.source_parent_commit != EXPECTED_SOURCE_PARENT_COMMIT:
        raise RouterCertificateError("source parent commit mismatch")
    if context.source_experiment_head != EXPECTED_SOURCE_EXPERIMENT_HEAD:
        raise RouterCertificateError("source experiment head mismatch")
    if context.model_sha256 != EXPECTED_MODEL_SHA256:
        raise RouterCertificateError("model SHA-256 mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", context.new_experiment_head):
        raise RouterCertificateError("new experiment head is not a pinned Git commit")
    if context.fixed_route_evidence_grade != FIXED_ROUTE_GRADE:
        raise RouterCertificateError("fixed-route evidence grade mismatch")
    if not context.fixed_route_gate_passed:
        raise RouterCertificateError("fixed-route Gate F has not passed")
    if context.containment_failures != 0 or context.false_certificates != 0:
        raise RouterCertificateError("fixed-route soundness audit is not clean")
    if context.route_layer != 39:
        raise RouterCertificateError("only the layer-39 router boundary is in scope")
    if (
        context.total_experts != GENUINE_TOTAL_EXPERTS
        or context.selected_experts != GENUINE_SELECTED_EXPERTS
        or len(result.selected_ids) != GENUINE_SELECTED_EXPERTS
    ):
        raise RouterCertificateError("authenticated router geometry mismatch")
    if context.heldout_opened:
        raise RouterCertificateError("this stage does not authorize held-out access")
    if not result.certified:
        raise RouterCertificateError("router set is ambiguous; shadow route may not be retained")
    return AuthorizedRouterComponent(
        _ROUTER_CAPABILITY,
        route_layer=context.route_layer,
        boundary_margin=result.strict_boundary_margin,
    )


__all__ = [
    "AuthorizedRouterComponent",
    "CONTROLLED_EVIDENCE",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_SOURCE_EXPERIMENT_HEAD",
    "EXPECTED_SOURCE_PARENT_COMMIT",
    "FIXED_ROUTE_GRADE",
    "GENUINE_SELECTED_EXPERTS",
    "GENUINE_TOTAL_EXPERTS",
    "ROUTER_COMPONENT_GRADE",
    "RouterCertificate",
    "RouterCertificateError",
    "RouterStageContext",
    "authorize_router_component",
    "certify_top_k_intervals",
    "top_k_lowest_id_tie",
]
