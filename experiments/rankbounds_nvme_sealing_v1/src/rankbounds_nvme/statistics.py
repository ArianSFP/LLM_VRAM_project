"""Strict, sequence-aware statistics for the NVMe sealing study.

The helpers in this module operate only on explicitly supplied observations.
They never manufacture rows for unavailable evidence.  All public aggregation
functions reject empty inputs, and operating-point columns are checked before
statistics from different scientific configurations can be combined.

The bootstrap resamples *whole sequences*.  A sequence selected twice brings
all of its rows into the replicate twice; individual tokens or rows are never
sampled independently.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import ceil
from typing import Any, TypeAlias

import numpy as np
import pandas as pd


FrameLike: TypeAlias = (
    pd.DataFrame
    | Mapping[str, Sequence[Any]]
    | Iterable[Mapping[str, Any]]
)

CONFIGURATION_KEYS: tuple[str, ...] = (
    "split",
    "evidence_grade",
    "codec",
    "basis_method",
    "coefficient_precision",
    "target_dtype",
)
"""Fields that may not be mixed unless explicitly used as labels."""

DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_BOOTSTRAP_SEED = 20_260_729

DEFAULT_ROW_ID_COLUMNS: tuple[str, ...] = (
    "sequence_id",
    "token_position",
    "layer",
    "expert",
    "projection",
    "row_index",
)


class StatisticsInputError(ValueError):
    """Raised when observations cannot support the requested statistic."""


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """A deterministic cluster-bootstrap confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float
    replicates: int
    clusters: int
    seed: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _as_nonempty_frame(data: FrameLike, *, name: str = "data") -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, Mapping):
        frame = pd.DataFrame(data)
    else:
        frame = pd.DataFrame.from_records(list(data))
    if frame.empty:
        raise StatisticsInputError(f"{name} must contain at least one observation")
    return frame


def _require_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    *,
    name: str = "data",
) -> None:
    required = tuple(dict.fromkeys(columns))
    missing = tuple(column for column in required if column not in frame.columns)
    if missing:
        raise StatisticsInputError(f"{name} is missing columns: {missing!r}")


def _finite_numeric(
    frame: pd.DataFrame,
    column: str,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as error:
        raise StatisticsInputError(f"{column!r} must be numeric") from error
    if not np.all(np.isfinite(values)):
        raise StatisticsInputError(f"{column!r} contains nonfinite values")
    if nonnegative and np.any(values < 0):
        raise StatisticsInputError(f"{column!r} contains negative values")
    return values


def _ordered_unique(series: pd.Series) -> tuple[Any, ...]:
    return tuple(pd.unique(series))


def validate_configuration_groups(
    data: FrameLike,
    *,
    labeled_by: Iterable[str] = (),
    configuration_keys: Sequence[str] = CONFIGURATION_KEYS,
) -> dict[str, tuple[Any, ...]]:
    """Validate operating-point identity and return values for every key.

    A configuration field may have multiple values only when its name is in
    ``labeled_by``.  This is the explicit escape hatch used for, for example,
    a codec-comparison plot whose lines are visibly labelled by codec.
    """

    frame = _as_nonempty_frame(data)
    keys = tuple(configuration_keys)
    _require_columns(frame, keys)
    labels = set(labeled_by)
    unknown_labels = labels - set(frame.columns)
    if unknown_labels:
        raise StatisticsInputError(
            f"label columns are absent from data: {sorted(unknown_labels)!r}"
        )

    values_by_key: dict[str, tuple[Any, ...]] = {}
    for key in keys:
        series = frame[key]
        if series.isna().any():
            raise StatisticsInputError(f"configuration key {key!r} contains nulls")
        if series.map(lambda value: isinstance(value, str) and not value.strip()).any():
            raise StatisticsInputError(
                f"configuration key {key!r} contains blank values"
            )
        values = _ordered_unique(series)
        if len(values) > 1 and key not in labels:
            raise StatisticsInputError(
                f"mixed {key!r} values require an explicit label: {values!r}"
            )
        values_by_key[key] = values
    return values_by_key


def configuration_metadata(
    data: FrameLike,
    *,
    labeled_by: Iterable[str] = (),
) -> dict[str, str]:
    """Return stable display strings after strict configuration validation."""

    values = validate_configuration_groups(data, labeled_by=labeled_by)
    return {
        key: (
            str(items[0])
            if len(items) == 1
            else "{" + ",".join(str(item) for item in items) + "}"
        )
        for key, items in values.items()
    }


def _validate_bootstrap_controls(
    *, replicates: int, seed: int, confidence: float
) -> None:
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise TypeError("replicates must be an integer")
    if replicates <= 0:
        raise StatisticsInputError("replicates must be positive")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if not 0.0 < confidence < 1.0:
        raise StatisticsInputError("confidence must lie strictly between 0 and 1")


def _make_bootstrap_result(
    point: float,
    values: np.ndarray,
    *,
    confidence: float,
    replicates: int,
    clusters: int,
    seed: int,
) -> BootstrapCI:
    if not np.isfinite(point) or not np.all(np.isfinite(values)):
        raise StatisticsInputError("bootstrap statistic produced nonfinite values")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, (alpha, 1.0 - alpha))
    return BootstrapCI(
        estimate=float(point),
        low=float(low),
        high=float(high),
        confidence=float(confidence),
        replicates=replicates,
        clusters=clusters,
        seed=int(seed),
    )


def sequence_cluster_bootstrap(
    data: FrameLike,
    *,
    sequence_col: str = "sequence_id",
    numerator_col: str | None = None,
    denominator_col: str | None = None,
    value_col: str | None = None,
    weight_col: str | None = None,
    statistic: Callable[[pd.DataFrame], float] | None = None,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> BootstrapCI:
    """Estimate a confidence interval by resampling whole sequences.

    Select exactly one mode:

    * ``numerator_col`` plus ``denominator_col`` for a ratio of sums;
    * ``value_col`` for an occurrence-weighted mean (optionally weighted by
      ``weight_col``); or
    * a scalar ``statistic`` callable for a custom statistic.

    The optimized ratio/mean modes aggregate each sequence once before
    resampling and are suitable for the default 2,000 replicates.
    """

    _validate_bootstrap_controls(
        replicates=replicates, seed=seed, confidence=confidence
    )
    frame = _as_nonempty_frame(data)
    _require_columns(frame, (sequence_col,))
    if frame[sequence_col].isna().any():
        raise StatisticsInputError("sequence IDs must not be null")

    ratio_mode = numerator_col is not None or denominator_col is not None
    value_mode = value_col is not None or weight_col is not None
    modes = int(ratio_mode) + int(value_mode) + int(statistic is not None)
    if modes != 1:
        raise StatisticsInputError(
            "select exactly one of ratio, value-mean, or callable modes"
        )
    if ratio_mode and (numerator_col is None or denominator_col is None):
        raise StatisticsInputError(
            "ratio mode requires numerator_col and denominator_col"
        )
    if value_mode and value_col is None:
        raise StatisticsInputError("weight_col requires value_col")

    cluster_ids = _ordered_unique(frame[sequence_col])
    cluster_count = len(cluster_ids)
    rng = np.random.default_rng(int(seed))

    if ratio_mode:
        assert numerator_col is not None and denominator_col is not None
        _require_columns(frame, (numerator_col, denominator_col))
        numerator = _finite_numeric(frame, numerator_col)
        denominator = _finite_numeric(frame, denominator_col, nonnegative=True)
        if np.any(numerator < 0):
            raise StatisticsInputError("ratio numerators must be nonnegative")
        working = pd.DataFrame(
            {
                sequence_col: frame[sequence_col].to_numpy(),
                "_numerator": numerator,
                "_denominator": denominator,
            }
        )
        grouped = working.groupby(sequence_col, sort=False, dropna=False).sum()
        numerators = grouped["_numerator"].to_numpy(dtype=np.float64)
        denominators = grouped["_denominator"].to_numpy(dtype=np.float64)
        denominator_total = float(denominators.sum())
        if denominator_total <= 0:
            raise StatisticsInputError("ratio denominator sum must be positive")
        point = float(numerators.sum() / denominator_total)
        if cluster_count == 1:
            samples = np.full(replicates, point, dtype=np.float64)
        else:
            draws = rng.integers(
                0, cluster_count, size=(replicates, cluster_count)
            )
            sampled_denominators = denominators[draws].sum(axis=1)
            if np.any(sampled_denominators <= 0):
                raise StatisticsInputError(
                    "a bootstrap replicate has a zero ratio denominator"
                )
            samples = numerators[draws].sum(axis=1) / sampled_denominators
    elif value_mode:
        assert value_col is not None
        required = [value_col]
        if weight_col is not None:
            required.append(weight_col)
        _require_columns(frame, required)
        values = _finite_numeric(frame, value_col)
        weights = (
            np.ones(len(frame), dtype=np.float64)
            if weight_col is None
            else _finite_numeric(frame, weight_col, nonnegative=True)
        )
        working = pd.DataFrame(
            {
                sequence_col: frame[sequence_col].to_numpy(),
                "_numerator": values * weights,
                "_denominator": weights,
            }
        )
        grouped = working.groupby(sequence_col, sort=False, dropna=False).sum()
        numerators = grouped["_numerator"].to_numpy(dtype=np.float64)
        denominators = grouped["_denominator"].to_numpy(dtype=np.float64)
        denominator_total = float(denominators.sum())
        if denominator_total <= 0:
            raise StatisticsInputError("mean weight sum must be positive")
        point = float(numerators.sum() / denominator_total)
        if cluster_count == 1:
            samples = np.full(replicates, point, dtype=np.float64)
        else:
            draws = rng.integers(
                0, cluster_count, size=(replicates, cluster_count)
            )
            sampled_denominators = denominators[draws].sum(axis=1)
            if np.any(sampled_denominators <= 0):
                raise StatisticsInputError(
                    "a bootstrap replicate has a zero weight sum"
                )
            samples = numerators[draws].sum(axis=1) / sampled_denominators
    else:
        assert statistic is not None
        clusters = [
            frame.loc[frame[sequence_col] == cluster].copy()
            for cluster in cluster_ids
        ]
        try:
            point = float(statistic(frame.copy()))
        except Exception as error:
            raise StatisticsInputError("custom statistic failed") from error
        samples = np.empty(replicates, dtype=np.float64)
        if cluster_count == 1:
            samples.fill(point)
        else:
            for replicate in range(replicates):
                selected = rng.integers(0, cluster_count, size=cluster_count)
                resampled = pd.concat(
                    [clusters[index] for index in selected],
                    ignore_index=True,
                )
                try:
                    samples[replicate] = float(statistic(resampled))
                except Exception as error:
                    raise StatisticsInputError(
                        f"custom statistic failed in replicate {replicate}"
                    ) from error

    return _make_bootstrap_result(
        point,
        samples,
        confidence=confidence,
        replicates=replicates,
        clusters=cluster_count,
        seed=int(seed),
    )


clustered_bootstrap_ci = sequence_cluster_bootstrap
"""Compatibility alias with an explicit cluster-bootstrap name."""

cluster_bootstrap = sequence_cluster_bootstrap
clustered_sequence_bootstrap = sequence_cluster_bootstrap


def percentile_summary(
    values: Iterable[float] | np.ndarray | pd.Series,
    *,
    include_mean: bool = True,
    include_max: bool = True,
) -> dict[str, float | int]:
    """Return the study's standard p50/p90/p95/p99 summary."""

    array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values)
    try:
        numeric = np.asarray(array, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise StatisticsInputError("percentile values must be numeric") from error
    if numeric.size == 0:
        raise StatisticsInputError("percentile values cannot be empty")
    if not np.all(np.isfinite(numeric)):
        raise StatisticsInputError("percentile values contain nonfinite entries")
    p50, p90, p95, p99 = np.percentile(numeric, (50, 90, 95, 99))
    result: dict[str, float | int] = {
        "count": int(numeric.size),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
    }
    if include_mean:
        result["mean"] = float(np.mean(numeric))
    if include_max:
        result["maximum"] = float(np.max(numeric))
    return result


def occurrence_and_expert_balanced_metrics(
    data: FrameLike,
    *,
    unresolved_col: str = "rows_unresolved",
    rows_col: str = "rows_evaluated",
    bytes_col: str = "total_repair_bytes",
    occurrences_col: str | None = None,
    expert_cols: Sequence[str] = ("layer", "expert"),
) -> dict[str, float | int]:
    """Compute occurrence-weighted and equally expert-weighted metrics.

    Expert identity defaults to ``(layer, expert)`` because the same router ID
    in different layers denotes a different projection matrix.
    """

    frame = _as_nonempty_frame(data)
    validate_configuration_groups(frame)
    required = [unresolved_col, rows_col, bytes_col, *expert_cols]
    if occurrences_col is not None:
        required.append(occurrences_col)
    _require_columns(frame, required)
    if frame[list(expert_cols)].isna().any(axis=None):
        raise StatisticsInputError("expert identity columns must not contain nulls")

    unresolved = _finite_numeric(frame, unresolved_col, nonnegative=True)
    rows = _finite_numeric(frame, rows_col, nonnegative=True)
    byte_values = _finite_numeric(frame, bytes_col, nonnegative=True)
    occurrences = (
        np.ones(len(frame), dtype=np.float64)
        if occurrences_col is None
        else _finite_numeric(frame, occurrences_col, nonnegative=True)
    )
    if np.any(unresolved > rows):
        raise StatisticsInputError("unresolved rows exceed evaluated rows")
    if rows.sum() <= 0 or occurrences.sum() <= 0:
        raise StatisticsInputError("rows and occurrences must have positive totals")

    working = frame.loc[:, list(expert_cols)].copy()
    working["_unresolved"] = unresolved
    working["_rows"] = rows
    working["_bytes"] = byte_values
    working["_occurrences"] = occurrences
    grouped = working.groupby(
        list(expert_cols), sort=True, dropna=False, as_index=False
    ).sum(numeric_only=True)
    if np.any(grouped["_rows"].to_numpy() <= 0):
        raise StatisticsInputError("every observed expert must evaluate rows")
    if np.any(grouped["_occurrences"].to_numpy() <= 0):
        raise StatisticsInputError("every observed expert must have occurrences")

    expert_unresolved = grouped["_unresolved"] / grouped["_rows"]
    expert_bytes = grouped["_bytes"] / grouped["_occurrences"]
    return {
        "experts_observed": int(len(grouped)),
        "occurrence_weighted_unresolved_fraction": float(
            unresolved.sum() / rows.sum()
        ),
        "expert_balanced_unresolved_fraction": float(expert_unresolved.mean()),
        "occurrence_weighted_bytes_per_occurrence": float(
            byte_values.sum() / occurrences.sum()
        ),
        "expert_balanced_bytes_per_occurrence": float(expert_bytes.mean()),
    }


def _strict_boolean(series: pd.Series, *, column: str) -> np.ndarray:
    if series.isna().any():
        raise StatisticsInputError(f"{column!r} contains nulls")
    values = series.to_numpy()
    valid = np.fromiter(
        (
            isinstance(value, (bool, np.bool_))
            or (
                isinstance(value, (int, np.integer))
                and not isinstance(value, (bool, np.bool_))
                and int(value) in (0, 1)
            )
            for value in values
        ),
        dtype=bool,
        count=len(values),
    )
    if not np.all(valid):
        raise StatisticsInputError(f"{column!r} must contain booleans or 0/1")
    return values.astype(bool)


def _resolve_entity_columns(
    frame: pd.DataFrame, entity_cols: Sequence[str] | None
) -> tuple[str, ...]:
    if entity_cols is None:
        resolved = tuple(
            column for column in DEFAULT_ROW_ID_COLUMNS if column in frame.columns
        )
    else:
        resolved = tuple(entity_cols)
    if not resolved:
        raise StatisticsInputError("at least one row-identity column is required")
    _require_columns(frame, resolved)
    return resolved


def first_seal_ranks(
    data: FrameLike,
    *,
    rank_col: str = "rank",
    sealed_col: str = "sealed",
    entity_cols: Sequence[str] | None = None,
    require_monotone: bool = False,
) -> pd.DataFrame:
    """Return each row coordinate's first sealing rank.

    Unsealed coordinates receive nullable ``NA``.  Duplicate
    ``(entity, rank)`` observations are rejected.  ``require_monotone`` is an
    optional diagnostic: it rejects a row that becomes unsealed at a later
    cumulative rank.
    """

    frame = _as_nonempty_frame(data)
    config = configuration_metadata(frame)
    entities = _resolve_entity_columns(frame, entity_cols)
    _require_columns(frame, (*entities, rank_col, sealed_col))
    ranks = _finite_numeric(frame, rank_col, nonnegative=True)
    sealed = _strict_boolean(frame[sealed_col], column=sealed_col)
    working = frame.loc[:, list(entities)].copy()
    working["_rank"] = ranks
    working["_sealed"] = sealed
    if working.duplicated([*entities, "_rank"]).any():
        raise StatisticsInputError("duplicate row-identity/rank observations")

    records: list[dict[str, Any]] = []
    grouper: str | list[str] = (
        entities[0] if len(entities) == 1 else list(entities)
    )
    for key, group in working.groupby(grouper, sort=False, dropna=False):
        ordered = group.sort_values("_rank", kind="stable")
        flags = ordered["_sealed"].to_numpy(dtype=bool)
        if require_monotone and np.any(flags[:-1] & ~flags[1:]):
            raise StatisticsInputError(
                f"sealing is not cumulative for row identity {key!r}"
            )
        sealed_ranks = ordered.loc[flags, "_rank"]
        first: Any = (
            float(sealed_ranks.iloc[0]) if not sealed_ranks.empty else pd.NA
        )
        key_tuple = key if isinstance(key, tuple) else (key,)
        record = dict(zip(entities, key_tuple, strict=True))
        record["first_seal_rank"] = first
        records.append(record)

    result = pd.DataFrame.from_records(records)
    for name, value in reversed(tuple(config.items())):
        result.insert(0, name, value)
    result["first_seal_rank"] = result["first_seal_rank"].astype("Float64")
    return result


def first_seal_waterfall(
    data: FrameLike,
    *,
    rank_col: str = "rank",
    sealed_col: str = "sealed",
    entity_cols: Sequence[str] | None = None,
    require_monotone: bool = False,
    unsealed_label: str = "exact_residual_row",
) -> pd.DataFrame:
    """Build a disjoint first-seal waterfall over the observed rank grid."""

    frame = _as_nonempty_frame(data)
    ranks = np.unique(_finite_numeric(frame, rank_col, nonnegative=True))
    first = first_seal_ranks(
        frame,
        rank_col=rank_col,
        sealed_col=sealed_col,
        entity_cols=entity_cols,
        require_monotone=require_monotone,
    )
    total = len(first)
    if total == 0:  # Defensive; first_seal_ranks already rejects empty input.
        raise StatisticsInputError("no row coordinates were observed")
    first_values = first["first_seal_rank"]
    config = configuration_metadata(frame)
    records: list[dict[str, Any]] = []
    cumulative = 0
    for rank in ranks:
        count = int((first_values == rank).sum())
        cumulative += count
        records.append(
            {
                **config,
                "first_seal_rank": int(rank) if float(rank).is_integer() else float(rank),
                "rows": count,
                "fraction_of_rows": count / total,
                "cumulative_fraction": cumulative / total,
            }
        )
    unresolved = int(first_values.isna().sum())
    records.append(
        {
            **config,
            "first_seal_rank": unsealed_label,
            "rows": unresolved,
            "fraction_of_rows": unresolved / total,
            "cumulative_fraction": 1.0,
        }
    )
    return pd.DataFrame.from_records(records)


first_seal_waterfall_rows = first_seal_waterfall


def _threshold_column(threshold: float) -> str:
    percentage = threshold * 100.0
    if np.isclose(percentage, round(percentage)):
        label = str(int(round(percentage)))
    else:
        label = f"{percentage:g}".replace(".", "_")
    return f"rank_for_{label}_percent"


def ranks_for_sealing_targets(
    data: FrameLike,
    *,
    thresholds: Sequence[float] = (0.90, 0.99, 0.999),
    group_cols: Sequence[str] = (),
    rank_col: str = "rank",
    sealed_fraction_col: str = "sealed_fraction",
    rows_sealed_col: str | None = None,
    rows_total_col: str | None = None,
    require_monotone: bool = True,
) -> pd.DataFrame:
    """Find the first cumulative rank reaching each sealing target."""

    frame = _as_nonempty_frame(data)
    labels = tuple(group_cols)
    validate_configuration_groups(
        frame, labeled_by=set(labels) & set(CONFIGURATION_KEYS)
    )
    if not thresholds:
        raise StatisticsInputError("at least one sealing threshold is required")
    normalized_thresholds = tuple(float(value) for value in thresholds)
    if any(not 0.0 <= value <= 1.0 for value in normalized_thresholds):
        raise StatisticsInputError("sealing thresholds must lie in [0, 1]")
    _require_columns(frame, (*labels, rank_col))
    _finite_numeric(frame, rank_col, nonnegative=True)

    use_counts = rows_sealed_col is not None or rows_total_col is not None
    if use_counts:
        if rows_sealed_col is None or rows_total_col is None:
            raise StatisticsInputError(
                "rows_sealed_col and rows_total_col must be supplied together"
            )
        _require_columns(frame, (rows_sealed_col, rows_total_col))
        sealed_values = _finite_numeric(
            frame, rows_sealed_col, nonnegative=True
        )
        total_values = _finite_numeric(frame, rows_total_col, nonnegative=True)
        if np.any(sealed_values > total_values):
            raise StatisticsInputError("sealed row counts exceed total row counts")
    else:
        _require_columns(frame, (sealed_fraction_col,))
        fractions = _finite_numeric(frame, sealed_fraction_col)
        if np.any((fractions < 0) | (fractions > 1)):
            raise StatisticsInputError("sealed fractions must lie in [0, 1]")

    config = configuration_metadata(
        frame, labeled_by=set(labels) & set(CONFIGURATION_KEYS)
    )
    records: list[dict[str, Any]] = []
    grouped: Iterable[tuple[Any, pd.DataFrame]]
    if labels:
        grouper: str | list[str] = labels[0] if len(labels) == 1 else list(labels)
        grouped = frame.groupby(grouper, sort=True, dropna=False)
    else:
        grouped = [((), frame)]

    for key, group in grouped:
        key_tuple = (
            key if isinstance(key, tuple) else (key,)
        ) if labels else ()
        if use_counts:
            assert rows_sealed_col is not None and rows_total_col is not None
            collapsed = (
                group.groupby(rank_col, sort=True, dropna=False)[
                    [rows_sealed_col, rows_total_col]
                ]
                .sum()
                .reset_index()
            )
            denominator = collapsed[rows_total_col].to_numpy(dtype=np.float64)
            if np.any(denominator <= 0):
                raise StatisticsInputError(
                    "each rank must have a positive evaluated-row count"
                )
            rates = (
                collapsed[rows_sealed_col].to_numpy(dtype=np.float64)
                / denominator
            )
        else:
            if group.duplicated(rank_col).any():
                raise StatisticsInputError(
                    "sealed_fraction input has duplicate ranks within a group"
                )
            collapsed = group.sort_values(rank_col, kind="stable")
            rates = collapsed[sealed_fraction_col].to_numpy(dtype=np.float64)
        rank_values = collapsed[rank_col].to_numpy(dtype=np.float64)
        if require_monotone and np.any(np.diff(rates) < -1e-15):
            raise StatisticsInputError("sealed fraction decreases with cumulative rank")

        record: dict[str, Any] = {
            name: value for name, value in zip(labels, key_tuple, strict=True)
        }
        for name, value in config.items():
            if name not in record:
                record[name] = value
        for threshold in normalized_thresholds:
            hits = np.flatnonzero(rates >= threshold)
            value: int | float | None
            if hits.size:
                raw = float(rank_values[hits[0]])
                value = int(raw) if raw.is_integer() else raw
            else:
                value = None
            record[_threshold_column(threshold)] = value
        records.append(record)
    return pd.DataFrame.from_records(records)


rank_requirements = ranks_for_sealing_targets


def fallback_concentration(
    data: FrameLike,
    *,
    entity_cols: Sequence[str],
    strata_cols: Sequence[str] = (),
    fallback_bytes_col: str = "fallback_bytes",
    occurrences_col: str | None = "occurrences",
) -> pd.DataFrame:
    """Rank entities by fallback bytes within each explicit stratum."""

    frame = _as_nonempty_frame(data)
    labels = tuple(strata_cols)
    validate_configuration_groups(
        frame, labeled_by=set(labels) & set(CONFIGURATION_KEYS)
    )
    entities = tuple(entity_cols)
    if not entities:
        raise StatisticsInputError("entity_cols cannot be empty")
    required = [*labels, *entities, fallback_bytes_col]
    if occurrences_col is not None:
        required.append(occurrences_col)
    _require_columns(frame, required)
    fallback = _finite_numeric(frame, fallback_bytes_col, nonnegative=True)
    occurrences = (
        np.ones(len(frame), dtype=np.float64)
        if occurrences_col is None
        else _finite_numeric(frame, occurrences_col, nonnegative=True)
    )

    working = frame.loc[:, [*labels, *entities]].copy()
    working["fallback_bytes"] = fallback
    working["occurrences"] = occurrences
    grouped = (
        working.groupby(
            [*labels, *entities],
            sort=True,
            dropna=False,
            as_index=False,
        )[["fallback_bytes", "occurrences"]]
        .sum()
    )
    sort_columns = [*labels, "fallback_bytes", *entities]
    ascending = [True] * len(labels) + [False] + [True] * len(entities)
    grouped = grouped.sort_values(
        sort_columns, ascending=ascending, kind="stable"
    ).reset_index(drop=True)

    if labels:
        stratum_grouper: str | list[str] = (
            labels[0] if len(labels) == 1 else list(labels)
        )
        groups = grouped.groupby(stratum_grouper, sort=False, dropna=False)
        grouped["difficulty_rank"] = groups.cumcount() + 1
        totals = groups["fallback_bytes"].transform("sum")
        cumulative = groups["fallback_bytes"].cumsum()
    else:
        grouped["difficulty_rank"] = np.arange(1, len(grouped) + 1)
        totals = pd.Series(
            np.full(len(grouped), grouped["fallback_bytes"].sum()),
            index=grouped.index,
        )
        cumulative = grouped["fallback_bytes"].cumsum()
    positive = totals > 0
    grouped["fallback_fraction"] = np.where(
        positive, grouped["fallback_bytes"] / totals, 0.0
    )
    grouped["cumulative_fallback_fraction"] = np.where(
        positive, cumulative / totals, 0.0
    )

    config = configuration_metadata(
        frame, labeled_by=set(labels) & set(CONFIGURATION_KEYS)
    )
    for name, value in reversed(tuple(config.items())):
        if name not in grouped.columns:
            grouped.insert(0, name, value)
    ordered = [
        *CONFIGURATION_KEYS,
        *labels,
        *entities,
        "occurrences",
        "fallback_bytes",
        "fallback_fraction",
        "cumulative_fallback_fraction",
        "difficulty_rank",
    ]
    return grouped.loc[:, list(dict.fromkeys(ordered))]


def hard_layer_concentration(
    data: FrameLike,
    *,
    projection_col: str = "projection",
    layer_col: str = "layer",
    fallback_bytes_col: str = "fallback_bytes",
    occurrences_col: str | None = "occurrences",
) -> pd.DataFrame:
    """Return the hard-layer ranking, separately for each projection."""

    frame = _as_nonempty_frame(data)
    strata = (projection_col,) if projection_col in frame.columns else ()
    return fallback_concentration(
        frame,
        entity_cols=(layer_col,),
        strata_cols=strata,
        fallback_bytes_col=fallback_bytes_col,
        occurrences_col=occurrences_col,
    )


def hard_expert_concentration(
    data: FrameLike,
    *,
    projection_col: str = "projection",
    layer_col: str = "layer",
    expert_col: str = "expert",
    fallback_bytes_col: str = "fallback_bytes",
    occurrences_col: str | None = "occurrences",
) -> pd.DataFrame:
    """Return the hard-expert ranking, separately for each projection."""

    frame = _as_nonempty_frame(data)
    strata = (projection_col,) if projection_col in frame.columns else ()
    return fallback_concentration(
        frame,
        entity_cols=(layer_col, expert_col),
        strata_cols=strata,
        fallback_bytes_col=fallback_bytes_col,
        occurrences_col=occurrences_col,
    )


def fallback_concentration_summary(
    concentration: FrameLike,
    *,
    top_counts: Sequence[int] = (1, 5, 10),
    top_fractions: Sequence[float] = (),
    fallback_bytes_col: str = "fallback_bytes",
) -> dict[str, float | int]:
    """Summarize fallback-byte shares caused by the hardest entities."""

    frame = _as_nonempty_frame(concentration, name="concentration")
    _require_columns(frame, (fallback_bytes_col,))
    values = np.sort(
        _finite_numeric(frame, fallback_bytes_col, nonnegative=True)
    )[::-1]
    total = float(values.sum())
    result: dict[str, float | int] = {"entities": int(values.size)}
    for count in top_counts:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise StatisticsInputError("top_counts must contain positive integers")
        selected = min(count, values.size)
        result[f"hardest_{count}_share"] = (
            float(values[:selected].sum() / total) if total > 0 else 0.0
        )
    for fraction in top_fractions:
        if not 0.0 < fraction <= 1.0:
            raise StatisticsInputError("top_fractions must lie in (0, 1]")
        count = max(1, ceil(values.size * fraction))
        label = f"{fraction * 100:g}".replace(".", "_")
        result[f"hardest_{label}_percent_share"] = (
            float(values[:count].sum() / total) if total > 0 else 0.0
        )
    return result


def mark_pareto_frontier(
    data: FrameLike,
    *,
    minimize: Sequence[str] = ("total_repair_bytes",),
    maximize: Sequence[str] = ("sealed_fraction",),
    group_cols: Sequence[str] = (),
    labeled_by: Sequence[str] = (),
    output_col: str = "pareto_optimal",
) -> pd.DataFrame:
    """Mark nondominated rows under explicit minimization/maximization axes."""

    frame = _as_nonempty_frame(data)
    if not minimize and not maximize:
        raise StatisticsInputError("at least one Pareto objective is required")
    objectives = tuple(minimize) + tuple(maximize)
    groups = tuple(group_cols)
    _require_columns(frame, (*objectives, *groups))
    validate_configuration_groups(
        frame,
        labeled_by=set(labeled_by) | (set(groups) & set(CONFIGURATION_KEYS)),
    )
    for column in objectives:
        _finite_numeric(frame, column)
    if output_col in frame.columns:
        frame = frame.drop(columns=[output_col])
    frame[output_col] = False

    grouped: Iterable[tuple[Any, pd.DataFrame]]
    if groups:
        grouper: str | list[str] = groups[0] if len(groups) == 1 else list(groups)
        grouped = frame.groupby(grouper, sort=False, dropna=False)
    else:
        grouped = [((), frame)]
    for _, group in grouped:
        minimum = group.loc[:, list(minimize)].to_numpy(dtype=np.float64)
        maximum = group.loc[:, list(maximize)].to_numpy(dtype=np.float64)
        optimal = np.ones(len(group), dtype=bool)
        for index in range(len(group)):
            no_worse = np.ones(len(group), dtype=bool)
            strictly_better = np.zeros(len(group), dtype=bool)
            if minimum.shape[1]:
                no_worse &= np.all(minimum <= minimum[index], axis=1)
                strictly_better |= np.any(minimum < minimum[index], axis=1)
            if maximum.shape[1]:
                no_worse &= np.all(maximum >= maximum[index], axis=1)
                strictly_better |= np.any(maximum > maximum[index], axis=1)
            if np.any(no_worse & strictly_better):
                optimal[index] = False
        frame.loc[group.index, output_col] = optimal
    frame[output_col] = frame[output_col].astype(bool)
    return frame


def pareto_frontier(
    data: FrameLike,
    *,
    minimize: Sequence[str] = ("total_repair_bytes",),
    maximize: Sequence[str] = ("sealed_fraction",),
    group_cols: Sequence[str] = (),
    labeled_by: Sequence[str] = (),
) -> pd.DataFrame:
    """Return only Pareto-optimal rows, sorted by the declared objectives."""

    marked = mark_pareto_frontier(
        data,
        minimize=minimize,
        maximize=maximize,
        group_cols=group_cols,
        labeled_by=labeled_by,
    )
    result = marked.loc[marked["pareto_optimal"]].copy()
    sort_columns = [*group_cols, *minimize, *maximize]
    ascending = [True] * (len(group_cols) + len(minimize)) + [False] * len(
        maximize
    )
    return result.sort_values(
        sort_columns, ascending=ascending, kind="stable"
    ).reset_index(drop=True)


traffic_pareto_frontier = pareto_frontier
standard_percentiles = percentile_summary


__all__ = [
    "BootstrapCI",
    "CONFIGURATION_KEYS",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_ROW_ID_COLUMNS",
    "StatisticsInputError",
    "cluster_bootstrap",
    "clustered_bootstrap_ci",
    "clustered_sequence_bootstrap",
    "configuration_metadata",
    "fallback_concentration",
    "fallback_concentration_summary",
    "first_seal_ranks",
    "first_seal_waterfall",
    "first_seal_waterfall_rows",
    "hard_expert_concentration",
    "hard_layer_concentration",
    "mark_pareto_frontier",
    "occurrence_and_expert_balanced_metrics",
    "pareto_frontier",
    "percentile_summary",
    "rank_requirements",
    "ranks_for_sealing_targets",
    "sequence_cluster_bootstrap",
    "standard_percentiles",
    "traffic_pareto_frontier",
    "validate_configuration_groups",
]
