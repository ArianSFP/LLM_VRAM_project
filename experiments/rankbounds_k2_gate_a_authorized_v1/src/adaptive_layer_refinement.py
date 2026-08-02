"""Fail-closed layer-adaptive refinement for two signed directional layers.

This module operates only on :class:`LayerDirectionalGeometry` objects whose
D4, D6, and exact directional intervals have already passed reconstruction and
containment checks.  It deliberately separates two concepts:

* an *action path* updates nominal signed centres and interval radii; and
* a calibration-only policy may choose which work to perform next.

The policy never returns a proof decision.  Base-only clearance is also kept
explicitly unavailable because this experiment has no sound base interval.
Bytes are charged for each complete directional row fetched for each still
active competitor; MAC counts include directional dot products only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Mapping, Sequence

import numpy as np

from .progressive_directional_rows import (
    EXACT_STAGE,
    DirectionalAccountingError,
    DirectionalContainmentError,
    DirectionalRowError,
    LayerDirectionalGeometry,
    LayerStageContribution,
)


BASE_ONLY_CLEARANCE_STATUS: Final[str] = (
    "unavailable_no_sound_base_interval"
)
WORK_SELECTION_EVIDENCE: Final[str] = "calibration_only_work_selection"

ATOMIC_ACTIONS: Final[tuple[str, ...]] = (
    "L38_D4",
    "L39_D4",
    "L38_D6",
    "L39_D6",
    "L38_EXACT",
    "L39_EXACT",
)

REQUESTED_ACTION_SEQUENCES: Final[Mapping[str, tuple[str, ...]]] = {
    "L38_D4": ("L38_D4",),
    "L39_D4": ("L39_D4",),
    "L38_D4_to_L39_D4": ("L38_D4", "L39_D4"),
    "L39_D4_to_L38_D4": ("L39_D4", "L38_D4"),
    "both_D4_to_L38_D6": ("L38_D4", "L39_D4", "L38_D6"),
    "both_D4_to_L39_D6": ("L38_D4", "L39_D4", "L39_D6"),
    "L38_D4_to_L38_D6_to_L39_D4": (
        "L38_D4",
        "L38_D6",
        "L39_D4",
    ),
    "L39_D4_to_L39_D6_to_L38_D4": (
        "L39_D4",
        "L39_D6",
        "L38_D4",
    ),
    "both_D4_to_both_D6": (
        "L38_D4",
        "L39_D4",
        "L38_D6",
        "L39_D6",
    ),
    "exact_L38_directional": ("L38_EXACT",),
    "exact_L39_directional": ("L39_EXACT",),
    "exact_both_directional": ("L38_EXACT", "L39_EXACT"),
}


class AdaptiveRefinementError(ValueError):
    """A refinement action or policy input violates the frozen contract."""


class RefinementAccountingError(AdaptiveRefinementError):
    """Action traffic or MAC accounting is inconsistent."""


class RefinementStageError(AdaptiveRefinementError):
    """An action attempts an invalid stage transition."""


def _finite_scalar(value: object, *, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise AdaptiveRefinementError(f"{label} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise AdaptiveRefinementError(
            f"{label} must be a finite real scalar"
        ) from error
    if not math.isfinite(result):
        raise AdaptiveRefinementError(f"{label} must be finite")
    return result


def _nonnegative(value: object, *, label: str) -> float:
    result = _finite_scalar(value, label=label)
    if result < 0.0:
        raise AdaptiveRefinementError(f"{label} must be nonnegative")
    return result


def _positive_integer(value: object, *, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise AdaptiveRefinementError(f"{label} must be an integer")
    result = int(value)
    if result <= 0:
        raise AdaptiveRefinementError(f"{label} must be positive")
    return result


def _finite_vector(value: object, *, label: str) -> np.ndarray:
    original = np.asarray(value)
    if not (
        np.issubdtype(original.dtype, np.number)
        and not np.issubdtype(original.dtype, np.complexfloating)
        and not np.issubdtype(original.dtype, np.bool_)
    ):
        raise AdaptiveRefinementError(f"{label} must be real numeric data")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(original, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise AdaptiveRefinementError(f"{label} must be a finite nonempty vector")
    return array


def _down_add(left: float, right: float, *, label: str) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.float64(left) + np.float64(right)
    if not np.isfinite(raw):
        raise AdaptiveRefinementError(f"{label} became nonfinite")
    if raw == 0.0:
        return 0.0
    result = float(np.nextafter(raw, -np.inf))
    if not math.isfinite(result):
        raise AdaptiveRefinementError(f"{label} outward rounding overflowed")
    return result


def _up_add(left: float, right: float, *, label: str) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.float64(left) + np.float64(right)
    if not np.isfinite(raw):
        raise AdaptiveRefinementError(f"{label} became nonfinite")
    if raw == 0.0:
        return 0.0
    result = float(np.nextafter(raw, np.inf))
    if not math.isfinite(result):
        raise AdaptiveRefinementError(f"{label} outward rounding overflowed")
    return result


def _plain_add(values: Sequence[float], *, label: str) -> float:
    result = 0.0
    for value in values:
        with np.errstate(over="ignore", invalid="ignore"):
            result = float(np.float64(result) + np.float64(value))
        if not math.isfinite(result):
            raise AdaptiveRefinementError(f"{label} became nonfinite")
    return result


def _optional_finite_tuple(
    values: Sequence[float | None], *, label: str
) -> tuple[float | None, ...]:
    result: list[float | None] = []
    for index, value in enumerate(values):
        if value is None:
            result.append(None)
        else:
            result.append(_finite_scalar(value, label=f"{label}[{index}]"))
    return tuple(result)


def _parse_action(action: str) -> tuple[int, str]:
    if action not in ATOMIC_ACTIONS:
        raise RefinementStageError(f"unknown refinement action {action!r}")
    layer_text, stage_text = action.split("_", 1)
    layer = int(layer_text[1:])
    stage = EXACT_STAGE if stage_text == "EXACT" else stage_text
    return layer, stage


def _transition_allowed(current: str | None, requested: str) -> bool:
    if requested == "D4":
        return current is None
    if requested == "D6":
        return current == "D4"
    if requested == EXACT_STAGE:
        return current in {None, "D4", "D6"}
    return False


@dataclass(frozen=True)
class BaseOnlyClearance:
    """An explicit unavailable result; missing bounds are never encoded as zero."""

    base_margins: tuple[float, ...]
    status: str = BASE_ONLY_CLEARANCE_STATUS
    lower_bounds: None = None
    upper_bounds: None = None
    nominal_clearance: None = None

    def __post_init__(self) -> None:
        margins = tuple(
            _finite_scalar(value, label=f"base margin[{index}]")
            for index, value in enumerate(self.base_margins)
        )
        if not margins:
            raise AdaptiveRefinementError("base margins may not be empty")
        if self.status != BASE_ONLY_CLEARANCE_STATUS:
            raise AdaptiveRefinementError("base-only status may not be promoted")
        if any(
            value is not None
            for value in (
                self.lower_bounds,
                self.upper_bounds,
                self.nominal_clearance,
            )
        ):
            raise AdaptiveRefinementError(
                "base-only clearance must remain explicitly unavailable"
            )
        object.__setattr__(self, "base_margins", margins)


def unavailable_base_only_clearance(base_margins: object) -> BaseOnlyClearance:
    margins = _finite_vector(base_margins, label="base margins")
    return BaseOnlyClearance(tuple(float(value) for value in margins))


@dataclass(frozen=True)
class ActionSnapshot:
    """State and accounting immediately after one refinement action."""

    action: str
    layer: int
    stage: str
    active_before: tuple[int, ...]
    active_after: tuple[int, ...]
    layer38_stages: tuple[str | None, ...]
    layer39_stages: tuple[str | None, ...]
    layer38_signed_contribution: tuple[float | None, ...]
    layer39_signed_contribution: tuple[float | None, ...]
    signed_centre: tuple[float, ...]
    nominal_margin_lower: tuple[float | None, ...]
    nominal_margin_upper: tuple[float | None, ...]
    remaining_uncertainty: tuple[float | None, ...]
    competitor_clearance: tuple[bool | None, ...]
    newly_cleared: tuple[int, ...]
    incremental_bytes: int
    cumulative_bytes: int
    incremental_macs: int
    cumulative_macs: int
    base_only_status: str = BASE_ONLY_CLEARANCE_STATUS
    accounting_contract: str = "complete_stage_rows_for_active_competitors"

    def __post_init__(self) -> None:
        if self.action not in ATOMIC_ACTIONS:
            raise RefinementStageError("snapshot has an unknown action")
        expected_layer, expected_stage = _parse_action(self.action)
        if (self.layer, self.stage) != (expected_layer, expected_stage):
            raise RefinementStageError("snapshot action/layer/stage mismatch")
        if self.base_only_status != BASE_ONLY_CLEARANCE_STATUS:
            raise AdaptiveRefinementError("base-only status was improperly promoted")
        if self.accounting_contract != "complete_stage_rows_for_active_competitors":
            raise RefinementAccountingError("unknown refinement accounting contract")
        lengths = {
            len(self.layer38_stages),
            len(self.layer39_stages),
            len(self.layer38_signed_contribution),
            len(self.layer39_signed_contribution),
            len(self.signed_centre),
            len(self.nominal_margin_lower),
            len(self.nominal_margin_upper),
            len(self.remaining_uncertainty),
            len(self.competitor_clearance),
        }
        if len(lengths) != 1 or next(iter(lengths)) <= 0:
            raise AdaptiveRefinementError("snapshot competitor vectors do not align")
        count = next(iter(lengths))
        valid_indices = set(range(count))
        active_before = tuple(int(value) for value in self.active_before)
        active_after = tuple(int(value) for value in self.active_after)
        newly = tuple(int(value) for value in self.newly_cleared)
        if (
            len(set(active_before)) != len(active_before)
            or len(set(active_after)) != len(active_after)
            or len(set(newly)) != len(newly)
            or not set(active_before).issubset(valid_indices)
            or not set(active_after).issubset(set(active_before))
            or not set(newly).issubset(set(active_before))
            or set(active_after).intersection(newly)
            or set(active_before) != set(active_after).union(newly)
        ):
            raise AdaptiveRefinementError("snapshot active/cleared sets are inconsistent")
        if any(value not in {None, "D4", "D6", EXACT_STAGE} for value in self.layer38_stages):
            raise RefinementStageError("snapshot has invalid layer-38 stages")
        if any(value not in {None, "D4", "D6", EXACT_STAGE} for value in self.layer39_stages):
            raise RefinementStageError("snapshot has invalid layer-39 stages")
        _optional_finite_tuple(
            self.layer38_signed_contribution, label="layer-38 contribution"
        )
        _optional_finite_tuple(
            self.layer39_signed_contribution, label="layer-39 contribution"
        )
        centres = tuple(
            _finite_scalar(value, label=f"signed centre[{index}]")
            for index, value in enumerate(self.signed_centre)
        )
        lowers = _optional_finite_tuple(
            self.nominal_margin_lower, label="nominal lower bound"
        )
        uppers = _optional_finite_tuple(
            self.nominal_margin_upper, label="nominal upper bound"
        )
        radii = _optional_finite_tuple(
            self.remaining_uncertainty, label="remaining uncertainty"
        )
        for index, (lower, upper, radius, clearance) in enumerate(
            zip(lowers, uppers, radii, self.competitor_clearance, strict=True)
        ):
            available = lower is not None
            if not (
                available == (upper is not None)
                == (radius is not None)
                == (clearance is not None)
            ):
                raise AdaptiveRefinementError(
                    "partial-layer bound availability is inconsistent"
                )
            if available:
                assert upper is not None and radius is not None
                if lower > upper or radius < 0.0:
                    raise DirectionalContainmentError(
                        f"snapshot interval {index} is invalid"
                    )
                if centres[index] < lower or centres[index] > upper:
                    raise DirectionalContainmentError(
                        f"snapshot centre {index} lies outside its interval"
                    )
                if bool(clearance) != (lower > 0.0):
                    raise AdaptiveRefinementError(
                        "nominal clearance must use the strict lower-bound rule"
                    )
        for name in (
            "incremental_bytes",
            "cumulative_bytes",
            "incremental_macs",
            "cumulative_macs",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise RefinementAccountingError(f"{name} must be an integer")
            if int(value) < 0:
                raise RefinementAccountingError(f"{name} must be nonnegative")


@dataclass(frozen=True)
class ActionPathEvaluation:
    """Complete diagnostic evaluation of one predeclared action sequence."""

    name: str
    requested_actions: tuple[str, ...]
    executed_actions: tuple[str, ...]
    snapshots: tuple[ActionSnapshot, ...]
    total_bytes: int
    total_macs: int
    exact_nominal_margins: tuple[float, ...]
    final_clearance: tuple[bool | None, ...]
    nominally_cleared_count: int
    all_nominally_clear: bool
    base_only_status: str = BASE_ONLY_CLEARANCE_STATUS
    proof_decision_authorized: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise AdaptiveRefinementError("action path requires a name")
        if any(action not in ATOMIC_ACTIONS for action in self.requested_actions):
            raise RefinementStageError("action path contains an unknown action")
        if self.executed_actions != tuple(item.action for item in self.snapshots):
            raise RefinementAccountingError("executed actions differ from snapshots")
        if self.executed_actions != self.requested_actions[: len(self.executed_actions)]:
            raise RefinementStageError("executed actions are not a requested prefix")
        if self.snapshots:
            if self.total_bytes != self.snapshots[-1].cumulative_bytes:
                raise RefinementAccountingError("path byte total differs from snapshots")
            if self.total_macs != self.snapshots[-1].cumulative_macs:
                raise RefinementAccountingError("path MAC total differs from snapshots")
        elif self.total_bytes != 0 or self.total_macs != 0:
            raise RefinementAccountingError("empty path has nonzero accounting")
        margins = tuple(
            _finite_scalar(value, label=f"exact nominal margin[{index}]")
            for index, value in enumerate(self.exact_nominal_margins)
        )
        if not margins or len(margins) != len(self.final_clearance):
            raise AdaptiveRefinementError("path result vectors do not align")
        cleared_count = sum(value is True for value in self.final_clearance)
        if self.nominally_cleared_count != cleared_count:
            raise AdaptiveRefinementError("path cleared-count mismatch")
        if self.all_nominally_clear != (cleared_count == len(margins)):
            raise AdaptiveRefinementError("path all-clear flag mismatch")
        if self.base_only_status != BASE_ONLY_CLEARANCE_STATUS:
            raise AdaptiveRefinementError("base-only status was improperly promoted")
        if self.proof_decision_authorized:
            raise AdaptiveRefinementError(
                "adaptive geometry paths may not authorize proof decisions"
            )
        object.__setattr__(self, "exact_nominal_margins", margins)


def _validate_geometries(
    layer38: LayerDirectionalGeometry,
    layer39: LayerDirectionalGeometry,
    base_margins: object,
) -> np.ndarray:
    if layer38.layer != 38 or layer39.layer != 39:
        raise AdaptiveRefinementError("geometry must be supplied as layers 38 then 39")
    margins = _finite_vector(base_margins, label="base margins")
    if layer38.competitor_count != margins.size or layer39.competitor_count != margins.size:
        raise AdaptiveRefinementError("base-margin and geometry competitor counts differ")
    return margins


def _exact_nominal_margins(
    base: np.ndarray,
    layer38: LayerDirectionalGeometry,
    layer39: LayerDirectionalGeometry,
) -> tuple[float, ...]:
    result: list[float] = []
    exact38 = layer38.exact.exact_contribution
    exact39 = layer39.exact.exact_contribution
    for index in range(base.size):
        result.append(
            _plain_add(
                (float(base[index]), float(exact38[index]), float(exact39[index])),
                label=f"exact nominal margin[{index}]",
            )
        )
    return tuple(result)


def evaluate_action_sequence(
    name: str,
    actions: Sequence[str],
    *,
    base_margins: object,
    layer38: LayerDirectionalGeometry,
    layer39: LayerDirectionalGeometry,
) -> ActionPathEvaluation:
    """Evaluate one sequence, pruning only after both layer intervals exist."""

    base = _validate_geometries(layer38, layer39, base_margins)
    requested = tuple(actions)
    if not requested or any(action not in ATOMIC_ACTIONS for action in requested):
        raise RefinementStageError("an action sequence must contain known actions")
    geometries = {38: layer38, 39: layer39}
    count = int(base.size)
    stages: dict[int, list[str | None]] = {
        38: [None] * count,
        39: [None] * count,
    }
    contributions: dict[int, list[LayerStageContribution | None]] = {
        38: [None] * count,
        39: [None] * count,
    }
    active: set[int] = set(range(count))
    snapshots: list[ActionSnapshot] = []
    cumulative_bytes = 0
    cumulative_macs = 0
    last_clearance: list[bool | None] = [None] * count
    exact_margins = _exact_nominal_margins(base, layer38, layer39)

    for action in requested:
        if not active:
            break
        layer, stage = _parse_action(action)
        selected = geometries[layer].contribution(stage)
        active_before = tuple(sorted(active))
        for competitor in active_before:
            current = stages[layer][competitor]
            if not _transition_allowed(current, stage):
                raise RefinementStageError(
                    f"{action} cannot follow {current!r} for competitor {competitor}"
                )

        expected_bytes = len(active_before) * selected.logical_bytes_per_competitor
        expected_macs = len(active_before) * selected.macs_per_competitor
        if expected_bytes < 0 or expected_macs < 0:
            raise RefinementAccountingError("negative action accounting")
        for competitor in active_before:
            stages[layer][competitor] = stage
            contributions[layer][competitor] = selected

        signed_centres: list[float] = []
        layer_centres: dict[int, list[float | None]] = {38: [], 39: []}
        lowers: list[float | None] = []
        uppers: list[float | None] = []
        remaining: list[float | None] = []
        current_clearance: list[bool | None] = []
        newly_cleared: set[int] = set()
        for competitor in range(count):
            centre_terms = [float(base[competitor])]
            for candidate_layer in (38, 39):
                contribution = contributions[candidate_layer][competitor]
                if contribution is None:
                    layer_centres[candidate_layer].append(None)
                else:
                    value = float(contribution.centre[competitor])
                    layer_centres[candidate_layer].append(value)
                    centre_terms.append(value)
            centre = _plain_add(
                centre_terms, label=f"signed centre[{competitor}]"
            )
            signed_centres.append(centre)
            complete = all(
                contributions[candidate_layer][competitor] is not None
                for candidate_layer in (38, 39)
            )
            if not complete:
                lowers.append(None)
                uppers.append(None)
                remaining.append(None)
                current_clearance.append(None)
                continue
            contribution38 = contributions[38][competitor]
            contribution39 = contributions[39][competitor]
            assert contribution38 is not None and contribution39 is not None
            lower = _down_add(
                float(base[competitor]),
                float(contribution38.lower[competitor]),
                label=f"joint lower[{competitor}] step 1",
            )
            lower = _down_add(
                lower,
                float(contribution39.lower[competitor]),
                label=f"joint lower[{competitor}] step 2",
            )
            upper = _up_add(
                float(base[competitor]),
                float(contribution38.upper[competitor]),
                label=f"joint upper[{competitor}] step 1",
            )
            upper = _up_add(
                upper,
                float(contribution39.upper[competitor]),
                label=f"joint upper[{competitor}] step 2",
            )
            exact_margin = exact_margins[competitor]
            if (
                contribution38.stage == EXACT_STAGE
                and contribution39.stage == EXACT_STAGE
            ):
                # Exact-directional fallback is the frozen sequential float64
                # nominal sum, so the final local-oracle interval is a
                # singleton.  This is not a backend-rounding certificate.
                centre = exact_margin
                signed_centres[-1] = exact_margin
                lower = exact_margin
                upper = exact_margin
            if lower > exact_margin or upper < exact_margin or lower > centre or upper < centre:
                raise DirectionalContainmentError(
                    f"joint interval lost centre/exact margin for competitor {competitor}"
                )
            radius = max(centre - lower, upper - centre)
            if not math.isfinite(radius) or radius < 0.0:
                raise DirectionalContainmentError("joint remaining radius is invalid")
            if radius != 0.0:
                radius = float(np.nextafter(np.float64(radius), np.inf))
            clearance = lower > 0.0
            if clearance and exact_margin <= 0.0:
                raise DirectionalContainmentError(
                    "a nominally cleared interval has a nonpositive exact margin"
                )
            lowers.append(lower)
            uppers.append(upper)
            remaining.append(radius)
            current_clearance.append(clearance)
            if competitor in active and clearance:
                newly_cleared.add(competitor)

        active.difference_update(newly_cleared)
        cumulative_bytes += expected_bytes
        cumulative_macs += expected_macs
        if cumulative_bytes < expected_bytes or cumulative_macs < expected_macs:
            raise RefinementAccountingError("cumulative accounting overflowed")
        last_clearance = current_clearance
        snapshot = ActionSnapshot(
            action=action,
            layer=layer,
            stage=stage,
            active_before=active_before,
            active_after=tuple(sorted(active)),
            layer38_stages=tuple(stages[38]),
            layer39_stages=tuple(stages[39]),
            layer38_signed_contribution=tuple(layer_centres[38]),
            layer39_signed_contribution=tuple(layer_centres[39]),
            signed_centre=tuple(signed_centres),
            nominal_margin_lower=tuple(lowers),
            nominal_margin_upper=tuple(uppers),
            remaining_uncertainty=tuple(remaining),
            competitor_clearance=tuple(current_clearance),
            newly_cleared=tuple(sorted(newly_cleared)),
            incremental_bytes=expected_bytes,
            cumulative_bytes=cumulative_bytes,
            incremental_macs=expected_macs,
            cumulative_macs=cumulative_macs,
        )
        # A second independent accounting check catches future action-cost drift.
        if snapshot.incremental_bytes != (
            len(snapshot.active_before) * selected.logical_bytes_per_competitor
        ) or snapshot.incremental_macs != (
            len(snapshot.active_before) * selected.macs_per_competitor
        ):
            raise RefinementAccountingError("action accounting mismatch")
        snapshots.append(snapshot)

    executed = tuple(item.action for item in snapshots)
    total_bytes = sum(item.incremental_bytes for item in snapshots)
    total_macs = sum(item.incremental_macs for item in snapshots)
    if total_bytes != cumulative_bytes or total_macs != cumulative_macs:
        raise RefinementAccountingError("path accounting sum mismatch")
    cleared_count = sum(value is True for value in last_clearance)
    return ActionPathEvaluation(
        name=name,
        requested_actions=requested,
        executed_actions=executed,
        snapshots=tuple(snapshots),
        total_bytes=total_bytes,
        total_macs=total_macs,
        exact_nominal_margins=exact_margins,
        final_clearance=tuple(last_clearance),
        nominally_cleared_count=cleared_count,
        all_nominally_clear=cleared_count == count,
    )


def evaluate_requested_action_sequences(
    *,
    base_margins: object,
    layer38: LayerDirectionalGeometry,
    layer39: LayerDirectionalGeometry,
) -> Mapping[str, ActionPathEvaluation]:
    """Evaluate every asymmetric sequence required by the experiment contract."""

    return {
        name: evaluate_action_sequence(
            name,
            actions,
            base_margins=base_margins,
            layer38=layer38,
            layer39=layer39,
        )
        for name, actions in REQUESTED_ACTION_SEQUENCES.items()
    }


@dataclass(frozen=True)
class MinimumByteDiagnosticPath:
    path_name: str
    total_bytes: int
    total_macs: int
    nominally_cleared_count: int
    competitor_count: int
    all_nominally_clear: bool
    selection_status: str
    proof_decision: None = None
    proof_decision_authorized: bool = False

    def __post_init__(self) -> None:
        if not self.path_name or self.total_bytes < 0 or self.total_macs < 0:
            raise AdaptiveRefinementError("invalid minimum-byte diagnostic result")
        if not (0 <= self.nominally_cleared_count <= self.competitor_count):
            raise AdaptiveRefinementError("invalid diagnostic cleared count")
        expected_status = (
            "minimum_bytes_all_nominally_clear"
            if self.all_nominally_clear
            else "no_all_clear_path_max_clearance_then_minimum_bytes"
        )
        if self.selection_status != expected_status:
            raise AdaptiveRefinementError("minimum-byte diagnostic status mismatch")
        if self.proof_decision is not None or self.proof_decision_authorized:
            raise AdaptiveRefinementError("diagnostic path may not decide proof")


def minimum_byte_diagnostic_path(
    evaluations: Mapping[str, ActionPathEvaluation],
) -> MinimumByteDiagnosticPath:
    """Choose a deterministic oracle diagnostic path, never a proof path."""

    if not evaluations:
        raise AdaptiveRefinementError("at least one action-path evaluation is required")
    values = list(evaluations.values())
    competitor_counts = {len(item.final_clearance) for item in values}
    if len(competitor_counts) != 1:
        raise AdaptiveRefinementError("action paths use different competitor counts")
    all_clear = [item for item in values if item.all_nominally_clear]
    if all_clear:
        chosen = min(
            all_clear,
            key=lambda item: (
                item.total_bytes,
                item.total_macs,
                len(item.executed_actions),
                item.name,
            ),
        )
        status = "minimum_bytes_all_nominally_clear"
    else:
        chosen = min(
            values,
            key=lambda item: (
                -item.nominally_cleared_count,
                item.total_bytes,
                item.total_macs,
                len(item.executed_actions),
                item.name,
            ),
        )
        status = "no_all_clear_path_max_clearance_then_minimum_bytes"
    return MinimumByteDiagnosticPath(
        path_name=chosen.name,
        total_bytes=chosen.total_bytes,
        total_macs=chosen.total_macs,
        nominally_cleared_count=chosen.nominally_cleared_count,
        competitor_count=next(iter(competitor_counts)),
        all_nominally_clear=chosen.all_nominally_clear,
        selection_status=status,
    )


@dataclass(frozen=True)
class LayerInteractionRecord:
    competitor_index: int
    layer38_contribution: float
    layer39_contribution: float
    signed_sum: float
    absolute_sum: float
    cancellation_ratio: float | None
    interaction: str
    perfect_cancellation: bool

    def __post_init__(self) -> None:
        if self.competitor_index < 0:
            raise AdaptiveRefinementError("competitor index must be nonnegative")
        values = (
            self.layer38_contribution,
            self.layer39_contribution,
            self.signed_sum,
            self.absolute_sum,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise AdaptiveRefinementError("layer interaction contains nonfinite values")
        if self.absolute_sum < 0.0:
            raise AdaptiveRefinementError("absolute contribution sum is negative")
        if self.cancellation_ratio is not None and (
            not math.isfinite(self.cancellation_ratio)
            or self.cancellation_ratio < 1.0
        ):
            raise AdaptiveRefinementError("cancellation ratio is invalid")
        if self.interaction not in {"cancellation", "reinforcement", "neutral"}:
            raise AdaptiveRefinementError("unknown layer interaction class")
        if self.perfect_cancellation != (
            self.signed_sum == 0.0 and self.absolute_sum > 0.0
        ):
            raise AdaptiveRefinementError("perfect-cancellation flag mismatch")
        if self.perfect_cancellation and self.cancellation_ratio is not None:
            raise AdaptiveRefinementError(
                "perfect cancellation must not be encoded as an infinite ratio"
            )


def classify_layer_interactions(
    layer38_contributions: object,
    layer39_contributions: object,
) -> tuple[LayerInteractionRecord, ...]:
    """Classify exact signed layer effects without manufacturing infinities."""

    values38 = _finite_vector(
        layer38_contributions, label="layer-38 exact contributions"
    )
    values39 = _finite_vector(
        layer39_contributions, label="layer-39 exact contributions"
    )
    if values38.shape != values39.shape:
        raise AdaptiveRefinementError("layer interaction vectors differ in shape")
    records: list[LayerInteractionRecord] = []
    for index, (raw38, raw39) in enumerate(zip(values38, values39, strict=True)):
        value38 = float(raw38)
        value39 = float(raw39)
        signed_sum = _plain_add(
            (value38, value39), label=f"signed layer sum[{index}]"
        )
        absolute_sum = _plain_add(
            (abs(value38), abs(value39)), label=f"absolute layer sum[{index}]"
        )
        perfect = signed_sum == 0.0 and absolute_sum > 0.0
        if perfect:
            ratio = None
        elif absolute_sum == 0.0:
            ratio = 1.0
        else:
            ratio = absolute_sum / abs(signed_sum)
            if not math.isfinite(ratio):
                raise AdaptiveRefinementError("cancellation ratio became nonfinite")
            # Floating-point division can land one ulp below the mathematical 1.
            ratio = max(1.0, ratio)
        if value38 != 0.0 and value39 != 0.0 and math.copysign(1.0, value38) == math.copysign(1.0, value39):
            interaction = "reinforcement"
        elif value38 != 0.0 and value39 != 0.0 and math.copysign(1.0, value38) != math.copysign(1.0, value39):
            interaction = "cancellation"
        else:
            interaction = "neutral"
        records.append(
            LayerInteractionRecord(
                competitor_index=index,
                layer38_contribution=value38,
                layer39_contribution=value39,
                signed_sum=signed_sum,
                absolute_sum=absolute_sum,
                cancellation_ratio=ratio,
                interaction=interaction,
                perfect_cancellation=perfect,
            )
        )
    return tuple(records)


_FEATURE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "current_margin",
        "current_radius",
        "layer38_activation_norm",
        "layer39_activation_norm",
        "layer38_route_weights",
        "layer39_route_weights",
        "layer38_d4_residual_radius",
        "layer38_d6_residual_radius",
        "layer39_d4_residual_radius",
        "layer39_d6_residual_radius",
        "estimated_action_bytes",
        "layer38_stage",
        "layer39_stage",
    }
)


@dataclass(frozen=True)
class RuntimeObservableFeatures:
    """Only quantities permitted to drive the calibration work selector."""

    current_margin: float
    current_radius: float
    layer38_activation_norm: float
    layer39_activation_norm: float
    layer38_route_weights: tuple[float, ...]
    layer39_route_weights: tuple[float, ...]
    layer38_d4_residual_radius: float
    layer38_d6_residual_radius: float
    layer39_d4_residual_radius: float
    layer39_d6_residual_radius: float
    estimated_action_bytes: tuple[tuple[str, int], ...]
    layer38_stage: str | None = None
    layer39_stage: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "current_margin",
            "current_radius",
            "layer38_activation_norm",
            "layer39_activation_norm",
            "layer38_d4_residual_radius",
            "layer38_d6_residual_radius",
            "layer39_d4_residual_radius",
            "layer39_d6_residual_radius",
        ):
            value = _finite_scalar(getattr(self, name), label=name)
            if name != "current_margin" and value < 0.0:
                raise AdaptiveRefinementError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        if self.layer38_d6_residual_radius > self.layer38_d4_residual_radius:
            raise AdaptiveRefinementError("layer-38 D6 radius exceeds D4 radius")
        if self.layer39_d6_residual_radius > self.layer39_d4_residual_radius:
            raise AdaptiveRefinementError("layer-39 D6 radius exceeds D4 radius")
        for layer_name in ("layer38_route_weights", "layer39_route_weights"):
            weights = tuple(
                _nonnegative(value, label=f"{layer_name}[{index}]")
                for index, value in enumerate(getattr(self, layer_name))
            )
            if not weights or sum(weights) <= 0.0 or not math.isfinite(sum(weights)):
                raise AdaptiveRefinementError(f"{layer_name} must have positive mass")
            object.__setattr__(self, layer_name, weights)
        for name in ("layer38_stage", "layer39_stage"):
            if getattr(self, name) not in {None, "D4", "D6", EXACT_STAGE}:
                raise RefinementStageError(f"{name} is invalid")
        costs: list[tuple[str, int]] = []
        seen: set[str] = set()
        for action, raw_bytes in self.estimated_action_bytes:
            if action not in ATOMIC_ACTIONS or action in seen:
                raise RefinementAccountingError("action-byte inventory is invalid")
            costs.append((action, _positive_integer(raw_bytes, label=f"{action} bytes")))
            seen.add(action)
        if not costs:
            raise RefinementAccountingError("action-byte inventory may not be empty")
        object.__setattr__(self, "estimated_action_bytes", tuple(sorted(costs)))

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "RuntimeObservableFeatures":
        """Reject undeclared features, including target labels and proof outcomes."""

        keys = frozenset(values.keys())
        missing = _FEATURE_KEYS - keys
        unexpected = keys - _FEATURE_KEYS
        if missing or unexpected:
            raise AdaptiveRefinementError(
                f"runtime feature schema mismatch; missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        raw_costs = values["estimated_action_bytes"]
        if not isinstance(raw_costs, Mapping):
            raise RefinementAccountingError("estimated_action_bytes must be a mapping")
        return cls(
            current_margin=values["current_margin"],
            current_radius=values["current_radius"],
            layer38_activation_norm=values["layer38_activation_norm"],
            layer39_activation_norm=values["layer39_activation_norm"],
            layer38_route_weights=tuple(values["layer38_route_weights"]),
            layer39_route_weights=tuple(values["layer39_route_weights"]),
            layer38_d4_residual_radius=values["layer38_d4_residual_radius"],
            layer38_d6_residual_radius=values["layer38_d6_residual_radius"],
            layer39_d4_residual_radius=values["layer39_d4_residual_radius"],
            layer39_d6_residual_radius=values["layer39_d6_residual_radius"],
            estimated_action_bytes=tuple(raw_costs.items()),
            layer38_stage=values["layer38_stage"],
            layer39_stage=values["layer39_stage"],
        )

    def action_bytes(self) -> Mapping[str, int]:
        return dict(self.estimated_action_bytes)


@dataclass(frozen=True)
class CalibrationPolicyObservation:
    sequence_id: str
    features: RuntimeObservableFeatures

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise AdaptiveRefinementError("calibration sequence ID is required")
        if not isinstance(self.features, RuntimeObservableFeatures):
            raise AdaptiveRefinementError("calibration observation has invalid features")


@dataclass(frozen=True)
class WorkSelection:
    selected_action: str
    action_scores: tuple[tuple[str, float], ...]
    estimated_bytes: int
    evidence: str = WORK_SELECTION_EVIDENCE
    proof_decision: None = None
    proof_decision_authorized: bool = False

    def __post_init__(self) -> None:
        if self.selected_action not in ATOMIC_ACTIONS:
            raise RefinementStageError("work selector returned an unknown action")
        if self.estimated_bytes <= 0:
            raise RefinementAccountingError("selected action has invalid bytes")
        if not self.action_scores or any(
            action not in ATOMIC_ACTIONS
            or not math.isfinite(float(score))
            or float(score) < 0.0
            for action, score in self.action_scores
        ):
            raise AdaptiveRefinementError("work-selector scores are invalid")
        if self.evidence != WORK_SELECTION_EVIDENCE:
            raise AdaptiveRefinementError("work selector has an invalid evidence label")
        if self.proof_decision is not None or self.proof_decision_authorized:
            raise AdaptiveRefinementError("work selector may not decide proof")


@dataclass(frozen=True)
class CalibrationWorkSelectionPolicy:
    """Calibration-derived, runtime-observable work selector only."""

    sequence_count: int
    layer38_observable_scale: float
    layer39_observable_scale: float
    evidence: str = WORK_SELECTION_EVIDENCE
    proof_decision_authorized: bool = False

    def __post_init__(self) -> None:
        if self.sequence_count < 4:
            raise AdaptiveRefinementError(
                "calibration policy requires at least four distinct sequences"
            )
        for name in ("layer38_observable_scale", "layer39_observable_scale"):
            value = _finite_scalar(getattr(self, name), label=name)
            if value <= 0.0:
                raise AdaptiveRefinementError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.evidence != WORK_SELECTION_EVIDENCE or self.proof_decision_authorized:
            raise AdaptiveRefinementError("calibration policy may only select work")

    def select_work(
        self,
        features: RuntimeObservableFeatures,
        available_actions: Sequence[str],
    ) -> WorkSelection:
        """Rank compatible actions by observable uncertainty reduction per byte."""

        if not isinstance(features, RuntimeObservableFeatures):
            raise AdaptiveRefinementError("runtime features are required")
        offered = tuple(available_actions)
        if not offered or len(set(offered)) != len(offered):
            raise RefinementStageError("available actions must be a nonempty unique list")
        if any(action not in ATOMIC_ACTIONS for action in offered):
            raise RefinementStageError("available actions contain an unknown action")
        costs = features.action_bytes()
        urgency_denominator = max(features.current_radius, np.finfo(np.float64).tiny)
        urgency = 1.0 + max(
            0.0,
            (features.current_radius - features.current_margin) / urgency_denominator,
        )
        candidates: list[tuple[str, float, int]] = []
        for action in offered:
            layer, stage = _parse_action(action)
            current = features.layer38_stage if layer == 38 else features.layer39_stage
            if not _transition_allowed(current, stage):
                continue
            if action not in costs:
                raise RefinementAccountingError(
                    f"no byte estimate exists for offered action {action}"
                )
            if layer == 38:
                activation = features.layer38_activation_norm
                route_mass = sum(features.layer38_route_weights)
                d4_radius = features.layer38_d4_residual_radius
                d6_radius = features.layer38_d6_residual_radius
                calibration_scale = self.layer38_observable_scale
            else:
                activation = features.layer39_activation_norm
                route_mass = sum(features.layer39_route_weights)
                d4_radius = features.layer39_d4_residual_radius
                d6_radius = features.layer39_d6_residual_radius
                calibration_scale = self.layer39_observable_scale
            if stage == "D4":
                reduction_proxy = d4_radius
            elif stage == "D6":
                reduction_proxy = max(0.0, d4_radius - d6_radius)
            else:
                reduction_proxy = d6_radius if current == "D6" else d4_radius
            score = (
                urgency
                * activation
                * route_mass
                * reduction_proxy
                / (calibration_scale * costs[action])
            )
            if not math.isfinite(score) or score < 0.0:
                raise AdaptiveRefinementError("work-selection score became invalid")
            candidates.append((action, score, costs[action]))
        if not candidates:
            raise RefinementStageError("no offered action is compatible with current stages")
        ordered = sorted(candidates, key=lambda item: (-item[1], item[2], item[0]))
        selected_action, _, selected_bytes = ordered[0]
        return WorkSelection(
            selected_action=selected_action,
            action_scores=tuple((action, score) for action, score, _ in ordered),
            estimated_bytes=selected_bytes,
        )


def train_runtime_observable_policy(
    observations: Sequence[CalibrationPolicyObservation],
) -> CalibrationWorkSelectionPolicy:
    """Calibrate observable scaling from four or more distinct sequences.

    No target labels, exact future effects, clearance outcomes, or proof labels
    exist in the observation schema, so they cannot enter this fit.
    """

    if len(observations) < 4:
        raise AdaptiveRefinementError(
            "calibration policy requires at least four observations"
        )
    if any(
        not isinstance(item, CalibrationPolicyObservation)
        for item in observations
    ):
        raise AdaptiveRefinementError("invalid calibration observation")
    sequence_ids = {item.sequence_id for item in observations}
    if len(sequence_ids) < 4:
        raise AdaptiveRefinementError(
            "calibration policy requires at least four distinct sequences"
        )
    layer38_scales: list[float] = []
    layer39_scales: list[float] = []
    for observation in observations:
        features = observation.features
        scale38 = features.layer38_activation_norm * sum(
            features.layer38_route_weights
        )
        scale39 = features.layer39_activation_norm * sum(
            features.layer39_route_weights
        )
        layer38_scales.append(max(scale38, np.finfo(np.float64).tiny))
        layer39_scales.append(max(scale39, np.finfo(np.float64).tiny))
    median38 = float(np.median(np.asarray(layer38_scales, dtype=np.float64)))
    median39 = float(np.median(np.asarray(layer39_scales, dtype=np.float64)))
    if not math.isfinite(median38) or not math.isfinite(median39):
        raise AdaptiveRefinementError("calibration scale became nonfinite")
    return CalibrationWorkSelectionPolicy(
        sequence_count=len(sequence_ids),
        layer38_observable_scale=median38,
        layer39_observable_scale=median39,
    )


__all__ = [
    "ATOMIC_ACTIONS",
    "BASE_ONLY_CLEARANCE_STATUS",
    "REQUESTED_ACTION_SEQUENCES",
    "WORK_SELECTION_EVIDENCE",
    "ActionPathEvaluation",
    "ActionSnapshot",
    "AdaptiveRefinementError",
    "BaseOnlyClearance",
    "CalibrationPolicyObservation",
    "CalibrationWorkSelectionPolicy",
    "LayerInteractionRecord",
    "MinimumByteDiagnosticPath",
    "RefinementAccountingError",
    "RefinementStageError",
    "RuntimeObservableFeatures",
    "WorkSelection",
    "classify_layer_interactions",
    "evaluate_action_sequence",
    "evaluate_requested_action_sequences",
    "minimum_byte_diagnostic_path",
    "train_runtime_observable_policy",
    "unavailable_base_only_clearance",
]
