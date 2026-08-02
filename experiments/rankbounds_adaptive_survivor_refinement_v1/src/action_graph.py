"""Action-graph evaluation for survivor norm refinement and direct-D work.

Oracle selection is explicitly Grade B: it compares future outcomes.  The
deployable policies below inspect only current analytical survivor state and
static byte costs; they never issue a certificate themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Any, Callable, Iterable, Mapping, Sequence


REFINEMENT_WIDTHS = (256, 128, 64, 32, 16, 8)
D4_PAIR_BYTES = 2_112


@dataclass(frozen=True)
class ActionResult:
    norm_path: tuple[int, ...]
    final_norm_survivors: tuple[int, ...]
    norm_logical_bytes: int
    replay: Any

    @property
    def total_incremental_bytes(self) -> int:
        return self.norm_logical_bytes + int(self.replay.logical_bytes)

    @property
    def certified(self) -> bool:
        return bool(self.replay.certified)


def all_monotone_norm_paths(
    widths: Sequence[int] = REFINEMENT_WIDTHS,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate every subsequence, preserving coarse-to-fine order."""

    values = tuple(map(int, widths))
    if any(left <= right for left, right in zip(values, values[1:])):
        raise ValueError("refinement widths must be strictly descending")
    paths: list[tuple[int, ...]] = []
    for mask in range(1 << len(values)):
        selected = tuple(values[index] for index in range(len(values)) if mask & (1 << index))
        paths.append((512, *selected))
    return tuple(paths)


def refinement_record_bytes(survivors: int, width: int, bytes_per_norm: int = 4) -> int:
    return int(survivors) * 8 * (512 // int(width)) * int(bytes_per_norm)


def evaluate_norm_path(
    *,
    initial: Iterable[int],
    survivors_by_width: Mapping[int, Iterable[int]],
    path: Sequence[int],
    observations: Mapping[tuple[int, str], Any],
    replay: Callable[[Iterable[int], Mapping[tuple[int, str], Any]], Any],
) -> ActionResult:
    if not path or int(path[0]) != 512:
        raise ValueError("action path must begin at width 512")
    active = set(map(int, initial))
    logical = 0
    for width in map(int, path[1:]):
        if not active:
            break
        action_bytes = refinement_record_bytes(len(active), width)
        # Predeclared stop rule: do not load a norm record that is already more
        # expensive than loading D4 for the identical active pairs.
        if action_bytes > len(active) * D4_PAIR_BYTES:
            raise ValueError(f"width {width} violates the D4 byte stop rule")
        logical += action_bytes
        active.intersection_update(map(int, survivors_by_width[width]))
    direct = replay(tuple(sorted(active)), observations)
    return ActionResult(tuple(map(int, path)), tuple(sorted(active)), logical, direct)


def oracle_minimum(
    *,
    initial: Iterable[int],
    survivors_by_width: Mapping[int, Iterable[int]],
    observations: Mapping[tuple[int, str], Any],
    replay: Callable[[Iterable[int], Mapping[tuple[int, str], Any]], Any],
) -> tuple[ActionResult, tuple[ActionResult, ...]]:
    """Return the future-aware minimum-byte action path (Grade B)."""

    results = tuple(
        evaluate_norm_path(
            initial=initial,
            survivors_by_width=survivors_by_width,
            path=path,
            observations=observations,
            replay=replay,
        )
        for path in all_monotone_norm_paths()
    )
    certified = [result for result in results if result.certified]
    if not certified:
        # Fail closed: choose the least work but retain the unresolved status.
        return min(results, key=lambda result: result.total_incremental_bytes), results
    return min(
        certified,
        key=lambda result: (
            result.total_incremental_bytes,
            len(result.norm_path),
            result.norm_path,
        ),
    ), results


def predicted_byte_greedy_path(
    initial: Iterable[int], survivors_by_width: Mapping[int, Iterable[int]]
) -> tuple[int, ...]:
    """Runtime-only policy: refine while one record is cheaper than D4."""

    active = set(map(int, initial))
    path = [512]
    for width in REFINEMENT_WIDTHS:
        if not active:
            break
        if refinement_record_bytes(len(active), width) >= len(active) * D4_PAIR_BYTES:
            break
        path.append(width)
        active.intersection_update(map(int, survivors_by_width[width]))
    return tuple(path)


def survivor_threshold_path(
    initial: Iterable[int],
    survivors_by_width: Mapping[int, Iterable[int]],
    *,
    threshold: int,
) -> tuple[int, ...]:
    """Predeclared runtime survivor-count policy (not validation fitted)."""

    if threshold < 0:
        raise ValueError("threshold must be nonnegative")
    active = set(map(int, initial))
    path = [512]
    for width in REFINEMENT_WIDTHS:
        if len(active) <= threshold:
            break
        if refinement_record_bytes(len(active), width) > len(active) * D4_PAIR_BYTES:
            break
        path.append(width)
        active.intersection_update(map(int, survivors_by_width[width]))
    return tuple(path)


def policy_paths(
    initial: Iterable[int], survivors_by_width: Mapping[int, Iterable[int]]
) -> dict[str, tuple[int, ...]]:
    """All predeclared deployable comparison policies."""

    return {
        "always_D4_immediately": (512,),
        "refine_once_256_then_D4": (512, 256),
        "predeclared_survivor_le8": survivor_threshold_path(
            initial, survivors_by_width, threshold=8
        ),
        "predeclared_survivor_le32": survivor_threshold_path(
            initial, survivors_by_width, threshold=32
        ),
        "predicted_byte_greedy": predicted_byte_greedy_path(initial, survivors_by_width),
    }


def assert_policy_features(features: Mapping[str, object]) -> None:
    forbidden = {
        "target",
        "target_token",
        "target_logits",
        "exact_margin",
        "future_survivors",
        "future_action_bytes",
        "oracle_path",
        "candidate_correct",
    }
    overlap = forbidden.intersection(features)
    if overlap:
        raise PermissionError(f"deployable policy received future/target fields: {sorted(overlap)}")

