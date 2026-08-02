"""Streaming, complete-vocabulary coarse screening with strict margins.

For candidate ``d`` and competitor ``j`` the coarse lower margin is

``(z_d + delta_d_lower) - (z_j + delta_j_upper)``.

Only a strictly positive lower margin eliminates a row.  Equality remains a
survivor regardless of token ID, which is conservative under the declared
lowest-token-ID tie rule.  Blocks must cover every row exactly once; gaps,
overlaps, missing candidate data, or excessive survivor materialization fail
closed rather than becoming numeric zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Final, Iterable

import numpy as np

from .interval_arithmetic import Interval, interval_add, interval_sub


EXPECTED_SOURCE_PARENT_COMMIT: Final[str] = (
    "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
)
EXPECTED_SOURCE_EXPERIMENT_HEAD: Final[str] = (
    "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
)
EXPECTED_MODEL_SHA256: Final[str] = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
VOCABULARY_ROWS: Final[int] = 248_320
CONTROLLED_EVIDENCE: Final[str] = "controlled_complete_vocabulary_screen_test_only"
COMPONENT_GRADE: Final[str] = "GRADE_B2_complete_vocabulary_component"
_SCREEN_CAPABILITY = object()
_REFINEMENT_CAPABILITY = object()
_VOCABULARY_COMPONENT_CAPABILITY = object()


class VocabularyCoverageError(RuntimeError):
    """Complete-vocabulary coverage or provenance failed closed."""


@dataclass(frozen=True)
class VocabularyBlock:
    start_row: int
    nominal_logits: np.ndarray
    correction_lower: np.ndarray
    correction_upper: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.start_row, bool) or not isinstance(
            self.start_row, (int, np.integer)
        ):
            raise TypeError("block start row must be an integer")
        nominal_raw = np.asarray(self.nominal_logits)
        lower_raw = np.asarray(self.correction_lower)
        upper_raw = np.asarray(self.correction_upper)
        for name, value in (
            ("nominal logits", nominal_raw),
            ("correction lower", lower_raw),
            ("correction upper", upper_raw),
        ):
            if value.dtype.kind != "f" or value.ndim != 1 or value.size == 0:
                raise ValueError(f"{name} must be a nonempty floating vector")
        if nominal_raw.shape != lower_raw.shape or nominal_raw.shape != upper_raw.shape:
            raise ValueError("vocabulary block arrays must have identical shapes")
        nominal = np.asarray(nominal_raw, dtype=np.float64)
        lower = np.asarray(lower_raw, dtype=np.float64)
        upper = np.asarray(upper_raw, dtype=np.float64)
        if not (
            np.all(np.isfinite(nominal))
            and np.all(np.isfinite(lower))
            and np.all(np.isfinite(upper))
        ):
            raise ValueError("vocabulary block values must be finite")
        if np.any(lower > upper):
            raise ValueError("correction lower exceeds correction upper")
        object.__setattr__(self, "start_row", int(self.start_row))
        object.__setattr__(self, "nominal_logits", np.array(nominal, copy=True))
        object.__setattr__(self, "correction_lower", np.array(lower, copy=True))
        object.__setattr__(self, "correction_upper", np.array(upper, copy=True))

    @property
    def stop_row(self) -> int:
        return self.start_row + int(self.nominal_logits.size)


@dataclass(frozen=True)
class SurvivorAccount:
    candidate_id: int
    vocabulary_rows: int
    compared_rows: int
    eliminated_rows: int
    survivor_count: int
    survivor_ids: tuple[int, ...]
    survivor_ids_sha256: str
    minimum_eliminated_lower_margin: float | None
    maximum_survivor_lower_margin: float | None
    complete_vocabulary_covered: bool
    strict_positive_margin: bool
    tie_rule: str
    materialization_status: str
    evidence: str = CONTROLLED_EVIDENCE
    _capability: object = field(repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self.evidence != CONTROLLED_EVIDENCE:
            raise ValueError("survivor evidence label is immutable")
        if self._capability is not _SCREEN_CAPABILITY:
            raise VocabularyCoverageError(
                "survivor account must come from complete streaming evaluation"
            )
        if self.compared_rows != self.vocabulary_rows - 1:
            raise ValueError("candidate-excluded comparison count is incomplete")
        if self.eliminated_rows + self.survivor_count != self.compared_rows:
            raise ValueError("survivor accounting does not conserve vocabulary rows")
        if not self.complete_vocabulary_covered or not self.strict_positive_margin:
            raise ValueError("survivor account must represent a complete strict screen")


@dataclass(frozen=True)
class SurvivorRefinement:
    survivor_ids: tuple[int, ...]
    lower_margins: np.ndarray
    all_strictly_positive: bool
    status: str
    evidence: str = CONTROLLED_EVIDENCE
    _capability: object = field(repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self.evidence != CONTROLLED_EVIDENCE:
            raise ValueError("survivor refinement evidence label is immutable")
        if self._capability is not _REFINEMENT_CAPABILITY:
            raise VocabularyCoverageError(
                "survivor refinement must come from exact identity-bound evaluation"
            )


@dataclass(frozen=True)
class VocabularyStageContext:
    source_parent_commit: str
    source_experiment_head: str
    new_experiment_head: str
    model_sha256: str
    route_status: str
    fixed_route_status: str
    containment_failures: int
    false_certificates: int
    heldout_opened: bool


class AuthorizedVocabularyComponent:
    __slots__ = (
        "grade", "complete_vocabulary_covered", "all_survivors_cleared",
        "complete_token_certificate", "status", "_capability",
    )

    def __init__(self, capability: object) -> None:
        if capability is not _VOCABULARY_COMPONENT_CAPABILITY:
            raise VocabularyCoverageError(
                "vocabulary component must come from authenticated authorization"
            )
        self.grade = COMPONENT_GRADE
        self.complete_vocabulary_covered = True
        self.all_survivors_cleared = True
        self.complete_token_certificate = False
        self.status = "complete_vocabulary_component_only_all_survivors_cleared"
        self._capability = capability


def _scalar(value: object, *, name: str) -> float:
    raw = np.asarray(value)
    if raw.dtype.kind != "f" or raw.ndim != 0:
        raise ValueError(f"{name} must be a floating scalar")
    result = float(np.asarray(raw, dtype=np.float64))
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def screen_complete_vocabulary(
    *,
    candidate_id: int,
    candidate_nominal_logit: object,
    candidate_correction_lower: object,
    candidate_correction_upper: object,
    blocks: Iterable[VocabularyBlock],
    expected_rows: int = VOCABULARY_ROWS,
    max_materialized_survivors: int = 65_536,
) -> SurvivorAccount:
    """Screen a contiguous block stream without materializing pair records."""

    if isinstance(candidate_id, bool) or not isinstance(candidate_id, (int, np.integer)):
        raise TypeError("candidate ID must be an integer")
    candidate = int(candidate_id)
    if (
        isinstance(expected_rows, bool)
        or not isinstance(expected_rows, (int, np.integer))
        or int(expected_rows) < 2
    ):
        raise ValueError("expected vocabulary rows must be at least two")
    rows = int(expected_rows)
    if candidate < 0 or candidate >= rows:
        raise ValueError("candidate ID is out of range")
    if (
        isinstance(max_materialized_survivors, bool)
        or int(max_materialized_survivors) < 0
    ):
        raise ValueError("survivor materialization limit must be nonnegative")
    limit = int(max_materialized_survivors)
    candidate_nominal = _scalar(candidate_nominal_logit, name="candidate nominal logit")
    candidate_lower = _scalar(
        candidate_correction_lower, name="candidate correction lower"
    )
    candidate_upper = _scalar(
        candidate_correction_upper, name="candidate correction upper"
    )
    if candidate_lower > candidate_upper:
        raise ValueError("candidate correction lower exceeds upper")

    cursor = 0
    candidate_seen = False
    compared = 0
    eliminated = 0
    survivor_count = 0
    survivor_ids: list[int] = []
    survivor_hash = hashlib.sha256()
    min_eliminated = np.inf
    max_survivor = -np.inf
    for block in blocks:
        if not isinstance(block, VocabularyBlock):
            raise TypeError("blocks must contain VocabularyBlock objects")
        if block.start_row != cursor:
            raise VocabularyCoverageError(
                f"vocabulary coverage gap or overlap at row {cursor}"
            )
        if block.stop_row > rows:
            raise VocabularyCoverageError("vocabulary block exceeds expected row count")
        ids = np.arange(block.start_row, block.stop_row, dtype=np.int64)
        if block.start_row <= candidate < block.stop_row:
            offset = candidate - block.start_row
            if (
                np.float64(block.nominal_logits[offset]).tobytes()
                != np.float64(candidate_nominal).tobytes()
                or np.float64(block.correction_lower[offset]).tobytes()
                != np.float64(candidate_lower).tobytes()
                or np.float64(block.correction_upper[offset]).tobytes()
                != np.float64(candidate_upper).tobytes()
            ):
                raise VocabularyCoverageError(
                    "candidate scalar declaration differs from its vocabulary row"
                )
            candidate_seen = True
        candidate_interval = interval_add(
            Interval.point(np.float64(candidate_nominal)),
            Interval(
                np.asarray(candidate_lower, dtype=np.float64),
                np.asarray(candidate_upper, dtype=np.float64),
            ),
        )
        competitor_interval = interval_add(
            Interval.point(block.nominal_logits),
            Interval(block.correction_lower, block.correction_upper),
        )
        lower_margins = interval_sub(candidate_interval, competitor_interval).lower
        if not np.all(np.isfinite(lower_margins)):
            raise FloatingPointError("coarse lower margin is not finite")
        mask = ids != candidate
        competitor_ids = ids[mask]
        margins = lower_margins[mask]
        eliminated_mask = margins > 0.0
        survivors = competitor_ids[~eliminated_mask]
        survivor_margins = margins[~eliminated_mask]
        eliminated_margins = margins[eliminated_mask]
        compared += int(margins.size)
        eliminated += int(eliminated_margins.size)
        survivor_count += int(survivors.size)
        if eliminated_margins.size:
            min_eliminated = min(min_eliminated, float(np.min(eliminated_margins)))
        if survivor_margins.size:
            max_survivor = max(max_survivor, float(np.max(survivor_margins)))
        for survivor in survivors:
            encoded = int(survivor).to_bytes(4, byteorder="little", signed=False)
            survivor_hash.update(encoded)
            if len(survivor_ids) < limit:
                survivor_ids.append(int(survivor))
        cursor = block.stop_row
    if cursor != rows:
        raise VocabularyCoverageError(
            f"vocabulary stream ended at {cursor}, expected {rows}"
        )
    if not candidate_seen:
        raise VocabularyCoverageError("candidate row was not present in the stream")
    materialized = survivor_count <= limit
    if not materialized:
        survivor_ids = []
    return SurvivorAccount(
        candidate_id=candidate,
        vocabulary_rows=rows,
        compared_rows=compared,
        eliminated_rows=eliminated,
        survivor_count=survivor_count,
        survivor_ids=tuple(survivor_ids),
        survivor_ids_sha256=survivor_hash.hexdigest(),
        minimum_eliminated_lower_margin=(
            None if not np.isfinite(min_eliminated) else float(min_eliminated)
        ),
        maximum_survivor_lower_margin=(
            None if not np.isfinite(max_survivor) else float(max_survivor)
        ),
        complete_vocabulary_covered=True,
        strict_positive_margin=True,
        tie_rule="lowest_token_id_declared_but_equality_conservatively_survives",
        materialization_status=(
            "all_survivor_ids_materialized"
            if materialized
            else "not_materialized_survivor_limit_exceeded"
        ),
        _capability=_SCREEN_CAPABILITY,
    )


def refine_materialized_survivors(
    account: SurvivorAccount,
    survivor_ids: object,
    rigorous_lower_margins: object,
) -> SurvivorRefinement:
    """Audit tight bounds for exactly the survivors emitted by the screen."""

    if account.materialization_status != "all_survivor_ids_materialized":
        raise VocabularyCoverageError("complete survivor IDs were not materialized")
    raw_ids = np.asarray(survivor_ids)
    raw_margins = np.asarray(rigorous_lower_margins)
    if raw_ids.dtype.kind not in "iu" or raw_ids.ndim != 1:
        raise ValueError("survivor IDs must be a one-dimensional integer array")
    if raw_margins.dtype.kind != "f" or raw_margins.ndim != 1:
        raise ValueError("rigorous lower margins must be a floating vector")
    ids = tuple(int(value) for value in raw_ids)
    margins = np.asarray(raw_margins, dtype=np.float64)
    if ids != account.survivor_ids:
        raise VocabularyCoverageError("refinement IDs differ from coarse survivors")
    if margins.size != len(ids) or not np.all(np.isfinite(margins)):
        raise ValueError("one finite rigorous lower margin is required per survivor")
    cleared = bool(np.all(margins > 0.0))
    return SurvivorRefinement(
        survivor_ids=ids,
        lower_margins=np.array(margins, copy=True),
        all_strictly_positive=cleared,
        status=(
            "all_survivors_strictly_cleared"
            if cleared
            else "ambiguous_survivors_remain"
        ),
        _capability=_REFINEMENT_CAPABILITY,
    )


def authorize_complete_vocabulary_component(
    account: SurvivorAccount,
    refinement: SurvivorRefinement,
    context: VocabularyStageContext,
    router_component: object | None = None,
) -> AuthorizedVocabularyComponent:
    """Bind a complete screen to clean fixed-route and router components."""

    from . import router_certificate as router_module

    if (
        not isinstance(router_component, router_module.AuthorizedRouterComponent)
        or getattr(router_component, "_capability", None)
        is not router_module._ROUTER_CAPABILITY
        or not router_component.certified
    ):
        raise VocabularyCoverageError(
            "an authenticated router-boundary component is required"
        )
    if account._capability is not _SCREEN_CAPABILITY:
        raise VocabularyCoverageError("survivor account is not authenticated")
    if refinement._capability is not _REFINEMENT_CAPABILITY:
        raise VocabularyCoverageError("survivor refinement is not authenticated")

    if context.source_parent_commit != EXPECTED_SOURCE_PARENT_COMMIT:
        raise VocabularyCoverageError("source parent commit mismatch")
    if context.source_experiment_head != EXPECTED_SOURCE_EXPERIMENT_HEAD:
        raise VocabularyCoverageError("source experiment head mismatch")
    if context.model_sha256 != EXPECTED_MODEL_SHA256:
        raise VocabularyCoverageError("model SHA-256 mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", context.new_experiment_head):
        raise VocabularyCoverageError("new experiment head is not pinned")
    if account.vocabulary_rows != VOCABULARY_ROWS:
        raise VocabularyCoverageError("genuine vocabulary row count mismatch")
    if context.fixed_route_status != "gate_f_passed_grade_b2_fr":
        raise VocabularyCoverageError("fixed-route Gate F prerequisite missing")
    if context.route_status != "router_boundary_certified_component_only":
        raise VocabularyCoverageError("router boundary is not certified")
    if context.containment_failures != 0 or context.false_certificates != 0:
        raise VocabularyCoverageError("soundness audit is not clean")
    if context.heldout_opened:
        raise VocabularyCoverageError("this component does not authorize held-out access")
    if refinement.survivor_ids != account.survivor_ids:
        raise VocabularyCoverageError("survivor refinement binding mismatch")
    if not refinement.all_strictly_positive:
        raise VocabularyCoverageError("one or more vocabulary survivors remain ambiguous")
    return AuthorizedVocabularyComponent(_VOCABULARY_COMPONENT_CAPABILITY)


__all__ = [
    "AuthorizedVocabularyComponent",
    "COMPONENT_GRADE",
    "CONTROLLED_EVIDENCE",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_SOURCE_EXPERIMENT_HEAD",
    "EXPECTED_SOURCE_PARENT_COMMIT",
    "SurvivorAccount",
    "SurvivorRefinement",
    "VOCABULARY_ROWS",
    "VocabularyBlock",
    "VocabularyCoverageError",
    "VocabularyStageContext",
    "authorize_complete_vocabulary_component",
    "refine_materialized_survivors",
    "screen_complete_vocabulary",
]
