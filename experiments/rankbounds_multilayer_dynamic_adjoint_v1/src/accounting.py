"""Deterministic accounting and clustered-bootstrap helpers.

This module deliberately contains no model or trace loader.  Reporting must be
able to run without discovering scientific payloads or consuming a held-out
authorization.  All routines operate on already-produced CSV rows and on
authenticated scalar constants.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random
from typing import Callable, Iterable, Mapping, Sequence


BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_730
FINAL_DOWN_SIX_BIT_BYTES = 6_291_520
FINAL_DOWN_Q8_BYTES = 8_912_896
FINAL_MOE_SIX_BIT_BYTES = 18_874_560
FINAL_MOE_Q8_BYTES = 26_738_688


class AccountingError(RuntimeError):
    """Raised when an accounting input cannot support the requested claim."""


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_bytes)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def percentile(values: Sequence[float], probability: float) -> float:
    """NumPy-compatible linear percentile without importing NumPy."""

    if not values:
        raise AccountingError("a percentile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise AccountingError("probability must lie in [0, 1]")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    index = probability * (len(ordered) - 1)
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "pass", "passed"}:
        return True
    if text in {"0", "false", "no", "fail", "failed", ""}:
        return False
    raise AccountingError(f"not a Boolean value: {value!r}")


def finite_float(value: object) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AccountingError(f"expected finite scalar, observed {value!r}")
    return parsed


def cluster_bootstrap(
    rows: Sequence[Mapping[str, object]],
    statistic: Callable[[Sequence[Mapping[str, object]]], float],
    *,
    cluster_key: str = "sequence",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return estimate and a whole-cluster percentile interval.

    Clusters are sampled with replacement.  When a sequence is sampled twice,
    all of its token rows are included twice; competitors, experts and pages
    are never treated as independent language samples.
    """

    if replicates <= 0:
        raise AccountingError("replicates must be positive")
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        cluster = str(row.get(cluster_key, "")).strip()
        if not cluster or cluster.lower() in {"aggregate", "not_available"}:
            raise AccountingError(f"missing independent cluster key {cluster_key!r}")
        grouped[cluster].append(row)
    names = sorted(grouped)
    if not names:
        raise AccountingError("cluster bootstrap requires at least one sequence")

    estimate = float(statistic(rows))
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(replicates):
        resample: list[Mapping[str, object]] = []
        for _slot in names:
            name = names[rng.randrange(len(names))]
            resample.extend(grouped[name])
        value = float(statistic(resample))
        if math.isfinite(value):
            samples.append(value)
    if not samples:
        raise AccountingError("all bootstrap replicates were undefined")
    return estimate, percentile(samples, 0.025), percentile(samples, 0.975)


def candidate_agreement(rows: Sequence[Mapping[str, object]]) -> float:
    return sum(parse_bool(row["candidate_correct"]) for row in rows) / len(rows)


def conditional_certification(rows: Sequence[Mapping[str, object]]) -> float:
    correct = [row for row in rows if parse_bool(row["candidate_correct"])]
    if not correct:
        raise AccountingError("conditional certification has a zero denominator")
    return sum(parse_bool(row["certified"]) for row in correct) / len(correct)


def unconditional_certification(rows: Sequence[Mapping[str, object]]) -> float:
    return sum(
        parse_bool(row["candidate_correct"]) and parse_bool(row["certified"])
        for row in rows
    ) / len(rows)


def median_proof_bytes(rows: Sequence[Mapping[str, object]]) -> float:
    return percentile([finite_float(row["total_logical_bytes"]) for row in rows], 0.50)


def p95_proof_bytes(rows: Sequence[Mapping[str, object]]) -> float:
    return percentile([finite_float(row["total_logical_bytes"]) for row in rows], 0.95)


def exact_d_fallback_rate(rows: Sequence[Mapping[str, object]]) -> float:
    return sum(int(finite_float(row["survivors_after_D6"])) > 0 for row in rows) / len(rows)


def first_clear_fraction(stage: str) -> Callable[[Sequence[Mapping[str, object]]], float]:
    def statistic(rows: Sequence[Mapping[str, object]]) -> float:
        correct = [row for row in rows if parse_bool(row["candidate_correct"])]
        if not correct:
            raise AccountingError("first-clear fraction has a zero denominator")
        return sum(str(row["first_successful_stage"]) == stage for row in correct) / len(correct)

    return statistic


def proof_to_baseline_ratio(
    baseline_bytes: int,
    statistic: Callable[[Sequence[Mapping[str, object]]], float] = median_proof_bytes,
) -> Callable[[Sequence[Mapping[str, object]]], float]:
    if baseline_bytes <= 0:
        raise AccountingError("baseline bytes must be positive")

    def ratio(rows: Sequence[Mapping[str, object]]) -> float:
        return statistic(rows) / baseline_bytes

    return ratio


def page_round(logical_bytes: int, page_bytes: int = 4096) -> int:
    if logical_bytes < 0 or page_bytes <= 0:
        raise AccountingError("invalid byte count or page size")
    return ((logical_bytes + page_bytes - 1) // page_bytes) * page_bytes


def expert_projection_storage_bytes(rank: int, scalar_bytes: int = 2) -> int:
    """Raw R^T B bytes for 40x256 experts and gate/up/down projections."""

    if rank <= 0 or scalar_bytes <= 0:
        raise AccountingError("rank and scalar width must be positive")
    coefficients = 40 * 256 * (2048 + 2048 + 512) * rank
    return coefficients * scalar_bytes


def rows_for_clustered_confidence_intervals(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Compute the predeclared Stage-A sequence-clustered intervals."""

    metrics: list[tuple[str, Callable[[Sequence[Mapping[str, object]]], float], str]] = [
        ("candidate_agreement", candidate_agreement, "fraction"),
        ("conditional_certification", conditional_certification, "fraction"),
        ("unconditional_certification", unconditional_certification, "fraction"),
        ("median_proof_bytes", median_proof_bytes, "bytes"),
        ("p95_proof_bytes", p95_proof_bytes, "bytes"),
        ("proof_to_final_down_six_bit_ratio", proof_to_baseline_ratio(FINAL_DOWN_SIX_BIT_BYTES), "ratio"),
        ("D4_first_clear_fraction", first_clear_fraction("D4"), "fraction"),
        ("D6_first_clear_fraction", first_clear_fraction("D6"), "fraction"),
        ("exact_D_fallback", exact_d_fallback_rate, "fraction"),
    ]
    result: list[dict[str, object]] = []
    for name, statistic, unit in metrics:
        estimate, lower, upper = cluster_bootstrap(rows, statistic)
        result.append(
            {
                "metric": name,
                "estimate": estimate,
                "lower_95": lower,
                "upper_95": upper,
                "unit": unit,
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "cluster_unit": "whole_sequence",
                "status": "COMPLETE",
            }
        )
    for name in ("first_clear_rank", "state_radius_growth", "storage_budget_benefit"):
        result.append(
            {
                "metric": name,
                "estimate": "NOT_AVAILABLE",
                "lower_95": "NOT_AVAILABLE",
                "upper_95": "NOT_AVAILABLE",
                "unit": "NOT_AVAILABLE",
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "cluster_unit": "whole_sequence",
                "status": "BLOCKED_BY_MISSING_GENUINE_STAGE_DATA",
            }
        )
    return result

