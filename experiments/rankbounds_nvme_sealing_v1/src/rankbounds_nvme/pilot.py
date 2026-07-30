"""Strict, resumable orchestration for the low-memory sealing pilot.

This module is deliberately the policy layer above the small scientific
building blocks in :mod:`rankbounds_nvme`.  It enforces the parts of the
experiment which are easy to violate accidentally:

* the compact and calibration traces must authenticate the same model;
* genuine runs use the declared Qwen geometry and authoritative model hash;
* activation bases see training sequences only;
* operating points are selected from validation results before test
  activations are evaluated;
* one projection matrix is opened once while every requested cumulative rank
  and coefficient precision is evaluated;
* any interval, sealed-value, fallback, reconstruction, or monotonic-tail
  failure blocks held-out efficacy claims.

Synthetic fixtures are supported solely to test the workflow.  Their source
kind and evidence label are fixed by this module and can never be presented as
genuine Qwen evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Callable, ContextManager, Iterable, Mapping, Sequence

import numpy as np

from .accounting import (
    MetadataSpec,
    account_exact_residual_rows,
    account_rank_metadata,
)
from .bounds import assert_orthonormal
from .codecs import apply_scales, get_codec
from .corpus import (
    SequenceRecord,
    assert_training_only,
    load_screening_corpus,
    validate_split_config,
)
from .evaluation import ProjectionOccurrence
from .out_of_core import (
    AtomicCheckpointManifest,
    EvaluationRun,
    GroupKey,
    LoadedOccurrence,
    MemoryGuard,
    ProjectionGroup,
    ResourceBudgetExceeded,
    ResourceSampler,
    TraceOccurrenceIndex,
    open_q8_projection_group,
    q8_group_loader,
    run_out_of_core_evaluation,
)
from .q8_store import Q8Store
from .prepared_bounds import (
    PreparedProjectionGrid,
    prepare_projection_grid,
)
from .rounding import (
    local_ulps,
    rounding_cells,
    same_target_bits,
    seal_intervals,
    target_dtype,
)
from .streaming_basis import (
    BasisCheckpoint,
    StreamingGram,
    deterministic_random_orthonormal,
    joint_greedy_from_grams,
    write_basis_checkpoint,
)
from .study_tables import (
    COMMON_KEYS,
    STUDY_TABLE_SCHEMAS,
    create_study_tables,
    write_study_rows,
)
from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceDataset,
    TraceValidation,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "runs"
BOUND_EVALUATOR_ID = (
    "prepared_bounds_norm_identity_exact_zero_ideal_control_v4"
)
SEAL_DEFICIT_DIAGNOSTIC_ID = (
    "target_cell_endpoint_deficit_loghist_v1"
)

GENUINE_SOURCE = "genuine_qwen_activation"
SYNTHETIC_SOURCE = "synthetic_test_fixture"
GENUINE_EVIDENCE_GRADE = "genuine_activation_nvme_screening"
SYNTHETIC_EVIDENCE_GRADE = "synthetic_test_fixture_non_evidence"

ALLOWED_BASIS_METHODS = (
    "activation_pca",
    "residual_svd",
    "joint_greedy",
    "random_control",
)
ALLOWED_PRECISIONS = (4, 8, 16, 32, 64)
PROJECTIONS = ("gate", "up", "down")


class PilotPreflightError(ValueError):
    """A scientific-integrity condition failed before evaluation."""


class PilotSoundnessError(RuntimeError):
    """A soundness violation prevented test-set finalization."""


@dataclass(frozen=True, slots=True)
class ResidualGramArtifact:
    """A bounded-memory residual Gram with explicit provenance.

    A provider may form this Gram through exact streaming, deterministic row
    sampling, or another documented approximation.  It must not concatenate
    the routed residual pool in memory.
    """

    gram: StreamingGram
    approximation: str
    source_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.approximation.strip():
            raise ValueError("residual Gram approximation must be documented")
        if not self.source_hashes:
            raise ValueError("residual Gram must declare source hashes")


ResidualGramProvider = Callable[
    [int, str, str, int], ResidualGramArtifact
]
GroupLoaderFactory = Callable[
    [str], Callable[[GroupKey], ContextManager[Any]]
]
AuditHook = Callable[[str, Mapping[str, object]], None]


@dataclass(frozen=True, slots=True)
class PilotConfig:
    """Resolved scientific choices for one immutable run directory."""

    run_dir: Path
    model_path: Path
    compact_manifest: Path
    calibration_manifest: Path
    corpus_path: Path
    split_config: Mapping[str, Sequence[str]]
    ranks: tuple[int, ...] = (0, 4, 8, 16, 32, 64)
    coefficient_precisions: tuple[int, ...] = (64, 16)
    basis_methods: tuple[str, ...] = ALLOWED_BASIS_METHODS
    codecs: tuple[str, ...] = ("high2_centered",)
    target_dtype: str = "float32"
    seed: int = 20260729
    source_kind: str = GENUINE_SOURCE
    synthetic_model_sha256: str | None = None
    synthetic_geometry: Mapping[str, int] | None = None
    working_set_budget_bytes: int = 22 * 1024**3
    minimum_system_available_bytes: int = 6 * 1024**3
    maximum_page_faults_per_group: int | None = None
    metadata_alignment: int = 64
    residual_row_alignment: int = 64
    residual_basis_sample_rows: int = 64
    run_id: str | None = None
    resume_command: str | None = None


@dataclass(frozen=True, slots=True)
class PilotPreflight:
    model_sha256: str
    geometry: Mapping[str, int]
    compact: TraceValidation
    calibration: TraceValidation
    compact_manifest_sha256: str
    calibration_manifest_sha256: str
    corpus_sha256: str
    corpus_records: tuple[SequenceRecord, ...]
    split_by_sequence: Mapping[str, str]
    domain_by_sequence: Mapping[str, str]
    compact_sequences: tuple[str, ...]
    calibration_sequences: tuple[str, ...]
    evidence_grade: str


@dataclass(frozen=True, slots=True)
class PilotRunResult:
    run_dir: Path
    status: str
    complete: bool
    summary: Mapping[str, object]
    resume_command: str | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, value: object) -> None:
    _atomic_write_bytes(
        path,
        (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    )


def _atomic_write_text(path: Path, value: str) -> None:
    _atomic_write_bytes(path, value.encode("utf-8"))


def _safe_resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _trace_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def _safe_float(value: object) -> float | None:
    converted = float(value)
    return converted if np.isfinite(converted) else None


def _finite_stats(values: np.ndarray) -> dict[str, float | int | None]:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = flattened[np.isfinite(flattened)]
    if not finite.size:
        return {
            "count": int(flattened.size),
            "finite_count": 0,
            "mean": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "maximum": None,
            "minimum": None,
        }
    return {
        "count": int(flattened.size),
        "finite_count": int(finite.size),
        "mean": float(np.mean(finite)),
        "p10": float(np.percentile(finite, 10)),
        "p50": float(np.percentile(finite, 50)),
        "p90": float(np.percentile(finite, 90)),
        "p95": float(np.percentile(finite, 95)),
        "p99": float(np.percentile(finite, 99)),
        "maximum": float(np.max(finite)),
        "minimum": float(np.min(finite)),
    }


_DEFICIT_THRESHOLDS_ULPS = (
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    256.0,
    1024.0,
    1_000_000.0,
)
_DEFICIT_HISTOGRAM_START = -32.0
_DEFICIT_HISTOGRAM_WIDTH = 0.5
_DEFICIT_HISTOGRAM_COUNT = 192


def _masked_stats(
    values: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int | None]:
    selected = np.asarray(values, dtype=np.float64)[
        np.asarray(mask, dtype=bool)
    ]
    return _finite_stats(selected)


def _log2_histogram(values: np.ndarray) -> dict[str, object]:
    """A compact, exactly mergeable histogram for positive ULP deficits."""

    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = flattened[np.isfinite(flattened) & (flattened >= 0.0)]
    zero_count = int(np.count_nonzero(finite == 0.0))
    positive = finite[finite > 0.0]
    counts = np.zeros(_DEFICIT_HISTOGRAM_COUNT, dtype=np.int64)
    underflow_count = 0
    overflow_count = 0
    if positive.size:
        positions = np.floor(
            (
                np.log2(positive)
                - _DEFICIT_HISTOGRAM_START
            )
            / _DEFICIT_HISTOGRAM_WIDTH
        ).astype(np.int64)
        underflow_count = int(np.count_nonzero(positions < 0))
        overflow_count = int(
            np.count_nonzero(positions >= _DEFICIT_HISTOGRAM_COUNT)
        )
        interior = positions[
            (positions >= 0)
            & (positions < _DEFICIT_HISTOGRAM_COUNT)
        ]
        if interior.size:
            counts += np.bincount(
                interior,
                minlength=_DEFICIT_HISTOGRAM_COUNT,
            ).astype(np.int64, copy=False)
    return {
        "scale": "log2_local_ulp",
        "bin_start": _DEFICIT_HISTOGRAM_START,
        "bin_width": _DEFICIT_HISTOGRAM_WIDTH,
        "bin_count": _DEFICIT_HISTOGRAM_COUNT,
        "zero_count": zero_count,
        "underflow_count": underflow_count,
        "overflow_count": overflow_count,
        "finite_nonnegative_count": int(finite.size),
        "nonfinite_count": int(flattened.size - finite.size),
        "counts": counts.tolist(),
    }


def _open_endpoint_inward_distance(
    boundary: np.ndarray,
    *,
    toward_positive: bool,
) -> np.ndarray:
    direction = np.inf if toward_positive else -np.inf
    neighbor = np.nextafter(
        np.asarray(boundary, dtype=np.float64),
        direction,
    )
    if toward_positive:
        return neighbor - boundary
    return boundary - neighbor


def _unresolved_row_geometry(
    *,
    centre: np.ndarray,
    radius: np.ndarray,
    seal: Any,
    reference_rounded: np.ndarray,
    target: str,
    previous_deficit_ulps: np.ndarray | None,
    previous_rank: int | None,
) -> tuple[dict[str, object], np.ndarray]:
    """Quantify how far each unresolved interval lies outside its target cell.

    The endpoint deficit is the maximum outward protrusion of either interval
    endpoint beyond the *authoritative reference's* rounding cell.  A centre
    in a different target cell is called out separately because shrinking the
    radius around that fixed centre cannot seal the authoritative value.
    """

    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radius, dtype=np.float64)
    lo = np.asarray(seal.lower, dtype=np.float64)
    hi = np.asarray(seal.upper, dtype=np.float64)
    reference = np.asarray(
        reference_rounded, dtype=target_dtype(target)
    )
    cells = rounding_cells(reference, target)
    ulps = local_ulps(reference, target)
    unresolved = ~np.asarray(seal.sealed, dtype=bool)
    centre_correct = same_target_bits(
        np.asarray(c, dtype=target_dtype(target)),
        reference,
        target,
    )
    centre_correct = np.asarray(centre_correct, dtype=bool)
    centre_wrong = unresolved & ~centre_correct
    centre_correct_unresolved = unresolved & centre_correct

    lower_overrun = np.maximum(cells.lower - lo, 0.0)
    upper_overrun = np.maximum(hi - cells.upper, 0.0)
    lower_open_tie = (
        unresolved
        & (lo == cells.lower)
        & ~cells.lower_closed
    )
    upper_open_tie = (
        unresolved
        & (hi == cells.upper)
        & ~cells.upper_closed
    )
    lower_overrun = np.where(
        lower_open_tie,
        _open_endpoint_inward_distance(
            cells.lower, toward_positive=True
        ),
        lower_overrun,
    )
    upper_overrun = np.where(
        upper_open_tie,
        _open_endpoint_inward_distance(
            cells.upper, toward_positive=False
        ),
        upper_overrun,
    )
    deficit = np.maximum(lower_overrun, upper_overrun)
    finite_ulp = np.isfinite(ulps) & (ulps > 0.0)
    deficit_ulps = np.full(deficit.shape, np.inf, dtype=np.float64)
    lower_ulps = np.full(deficit.shape, np.inf, dtype=np.float64)
    upper_ulps = np.full(deficit.shape, np.inf, dtype=np.float64)
    deficit_ulps[finite_ulp] = deficit[finite_ulp] / ulps[finite_ulp]
    lower_ulps[finite_ulp] = (
        lower_overrun[finite_ulp] / ulps[finite_ulp]
    )
    upper_ulps[finite_ulp] = (
        upper_overrun[finite_ulp] / ulps[finite_ulp]
    )
    cell_width = cells.upper - cells.lower
    finite_width = np.isfinite(cell_width) & (cell_width > 0.0)
    deficit_widths = np.full(deficit.shape, np.inf, dtype=np.float64)
    deficit_widths[finite_width] = (
        deficit[finite_width] / cell_width[finite_width]
    )

    centre_distance = np.maximum(
        np.maximum(cells.lower - c, c - cells.upper),
        0.0,
    )
    centre_at_open_lower = (
        centre_wrong
        & (c == cells.lower)
        & ~cells.lower_closed
    )
    centre_at_open_upper = (
        centre_wrong
        & (c == cells.upper)
        & ~cells.upper_closed
    )
    centre_distance = np.where(
        centre_at_open_lower,
        _open_endpoint_inward_distance(
            cells.lower, toward_positive=True
        ),
        centre_distance,
    )
    centre_distance = np.where(
        centre_at_open_upper,
        _open_endpoint_inward_distance(
            cells.upper, toward_positive=False
        ),
        centre_distance,
    )
    centre_distance_ulps = np.full(
        centre_distance.shape, np.inf, dtype=np.float64
    )
    centre_distance_ulps[finite_ulp] = (
        centre_distance[finite_ulp] / ulps[finite_ulp]
    )

    reduction_fraction = np.full(r.shape, np.nan, dtype=np.float64)
    positive_radius = centre_correct_unresolved & (r > 0.0)
    reduction_fraction[positive_radius] = (
        deficit[positive_radius] / r[positive_radius]
    )
    threshold_counts: dict[str, int] = {}
    threshold_fractions: dict[str, float | None] = {}
    unresolved_count = int(np.count_nonzero(unresolved))
    for threshold in _DEFICIT_THRESHOLDS_ULPS:
        label = format(threshold, "g")
        count = int(
            np.count_nonzero(
                centre_correct_unresolved
                & np.isfinite(deficit_ulps)
                & (deficit_ulps <= threshold)
            )
        )
        threshold_counts[label] = count
        threshold_fractions[label] = (
            count / unresolved_count if unresolved_count else None
        )

    progress: dict[str, object] | None = None
    if previous_deficit_ulps is not None:
        previous = np.asarray(previous_deficit_ulps, dtype=np.float64)
        delta = previous - deficit_ulps
        comparable = (
            unresolved
            & np.isfinite(previous)
            & np.isfinite(deficit_ulps)
        )
        comparable_count = int(np.count_nonzero(comparable))
        improved = comparable & (delta > 0.0)
        unchanged = comparable & (delta == 0.0)
        worsened = comparable & (delta < 0.0)
        progress = {
            "previous_rank": previous_rank,
            "comparable_unresolved_rows": comparable_count,
            "deficit_reduction_local_ulps": _masked_stats(
                delta, comparable
            ),
            "improved_count": int(np.count_nonzero(improved)),
            "unchanged_count": int(np.count_nonzero(unchanged)),
            "worsened_count": int(np.count_nonzero(worsened)),
            "improved_fraction": (
                int(np.count_nonzero(improved)) / comparable_count
                if comparable_count
                else None
            ),
            "worsened_fraction": (
                int(np.count_nonzero(worsened)) / comparable_count
                if comparable_count
                else None
            ),
        }

    payload: dict[str, object] = {
        "schema": "rankbounds-unresolved-row-geometry-v1",
        "diagnostic_id": SEAL_DEFICIT_DIAGNOSTIC_ID,
        "definition": (
            "maximum outward interval-endpoint protrusion beyond the exact "
            "authoritative target rounding cell"
        ),
        "normalization": (
            "smaller adjacent spacing of the authoritative target value; "
            "cell-width normalization is also reported"
        ),
        "rows": int(unresolved.size),
        "unresolved_rows": unresolved_count,
        "centre_correct_cell_count": int(
            np.count_nonzero(centre_correct_unresolved)
        ),
        "centre_wrong_cell_count": int(
            np.count_nonzero(centre_wrong)
        ),
        "not_rescuable_by_same_centre_radius_shrink_count": int(
            np.count_nonzero(centre_wrong)
        ),
        "endpoint_deficit_absolute": _masked_stats(
            deficit, unresolved
        ),
        "endpoint_deficit_local_ulps": _masked_stats(
            deficit_ulps, unresolved
        ),
        "endpoint_deficit_cell_widths": _masked_stats(
            deficit_widths, unresolved
        ),
        "lower_endpoint_overrun_local_ulps": _masked_stats(
            lower_ulps, unresolved
        ),
        "upper_endpoint_overrun_local_ulps": _masked_stats(
            upper_ulps, unresolved
        ),
        "same_centre_required_radius_reduction_local_ulps": _masked_stats(
            deficit_ulps, centre_correct_unresolved
        ),
        "centre_distance_to_target_cell_local_ulps": _masked_stats(
            centre_distance_ulps, centre_wrong
        ),
        "required_radius_reduction_fraction": _masked_stats(
            reduction_fraction, centre_correct_unresolved
        ),
        "within_local_ulp_threshold_counts": threshold_counts,
        "within_local_ulp_threshold_fractions": threshold_fractions,
        "endpoint_deficit_local_ulps_histogram": _log2_histogram(
            deficit_ulps[unresolved]
        ),
        "progress_from_previous_rank": progress,
    }
    return payload, deficit_ulps


def _compact_row_accounting(account: Any) -> dict[str, object]:
    """Losslessly encode exact row indices as compact half-open ranges."""

    payload = dict(account.as_dict())
    raw_indices = np.asarray(payload.pop("row_indices"), dtype=np.int64)
    if raw_indices.ndim != 1:
        raise ValueError("fallback row indices must be one-dimensional")
    if raw_indices.size and (
        np.any(raw_indices[1:] <= raw_indices[:-1])
        or np.any(raw_indices < 0)
    ):
        raise ValueError("fallback row indices must be sorted and unique")
    ranges: list[list[int]] = []
    if raw_indices.size:
        start = int(raw_indices[0])
        previous = start
        for value in raw_indices[1:]:
            current = int(value)
            if current != previous + 1:
                ranges.append([start, previous + 1])
                start = current
            previous = current
        ranges.append([start, previous + 1])
    digest = hashlib.sha256(
        np.ascontiguousarray(raw_indices.astype("<i8", copy=False)).tobytes()
    ).hexdigest()
    payload.update(
        {
            "row_index_encoding": "half_open_ranges",
            "row_ranges": ranges,
            "row_indices_sha256": digest,
        }
    )
    return payload


def _normalized_geometry(config: PilotConfig) -> dict[str, int]:
    if config.source_kind == GENUINE_SOURCE:
        if config.synthetic_geometry is not None:
            raise PilotPreflightError(
                "genuine runs cannot override the authoritative Qwen geometry"
            )
        return dict(QWEN_GEOMETRY)
    if config.source_kind != SYNTHETIC_SOURCE:
        raise PilotPreflightError(
            f"unsupported source_kind {config.source_kind!r}"
        )
    if config.synthetic_geometry is None:
        raise PilotPreflightError(
            "synthetic fixtures must explicitly declare synthetic_geometry"
        )
    geometry = {
        key: int(value) for key, value in config.synthetic_geometry.items()
    }
    if set(geometry) != set(QWEN_GEOMETRY):
        raise PilotPreflightError(
            "synthetic geometry must declare exactly "
            + ", ".join(sorted(QWEN_GEOMETRY))
        )
    if any(value <= 0 for value in geometry.values()):
        raise PilotPreflightError("synthetic geometry values must be positive")
    return geometry


def _expected_model_sha(config: PilotConfig) -> str:
    if config.source_kind == GENUINE_SOURCE:
        if (
            config.synthetic_model_sha256 is not None
            and config.synthetic_model_sha256.lower()
            != AUTHORITATIVE_MODEL_SHA256
        ):
            raise PilotPreflightError(
                "genuine runs cannot override the authoritative model SHA-256"
            )
        return AUTHORITATIVE_MODEL_SHA256
    if config.synthetic_model_sha256 is None:
        raise PilotPreflightError(
            "synthetic fixtures must declare synthetic_model_sha256"
        )
    digest = config.synthetic_model_sha256.lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise PilotPreflightError("synthetic model SHA-256 is malformed")
    if digest == AUTHORITATIVE_MODEL_SHA256:
        raise PilotPreflightError(
            "a synthetic fixture may not claim the authoritative model hash"
        )
    return digest


def _coefficient_mode(bits: int) -> str:
    return {
        64: "exact_float64",
        32: "float32",
        16: "quantized16",
        8: "quantized8",
        4: "quantized4",
    }[bits]


def _validate_config(config: PilotConfig) -> tuple[dict[str, int], str]:
    geometry = _normalized_geometry(config)
    model_sha = _expected_model_sha(config)
    run_dir = _safe_resolve(config.run_dir)
    if not _is_within(run_dir, RUNS_ROOT):
        raise PilotPreflightError(
            f"run_dir must be inside the isolated runs directory {RUNS_ROOT}"
        )
    if run_dir == RUNS_ROOT.resolve():
        raise PilotPreflightError("run_dir must name one run, not runs/")
    if not config.ranks:
        raise PilotPreflightError("rank grid must not be empty")
    if tuple(sorted(set(config.ranks))) != tuple(config.ranks):
        raise PilotPreflightError("ranks must be strictly increasing and unique")
    if config.ranks[0] < 0:
        raise PilotPreflightError("ranks must be nonnegative")
    if not config.coefficient_precisions:
        raise PilotPreflightError("coefficient precision grid is empty")
    if len(set(config.coefficient_precisions)) != len(
        config.coefficient_precisions
    ):
        raise PilotPreflightError("coefficient precisions must be unique")
    if any(item not in ALLOWED_PRECISIONS for item in config.coefficient_precisions):
        raise PilotPreflightError(
            f"coefficient precisions must come from {ALLOWED_PRECISIONS}"
        )
    if not config.basis_methods:
        raise PilotPreflightError("basis method grid is empty")
    if len(set(config.basis_methods)) != len(config.basis_methods):
        raise PilotPreflightError("basis methods must be unique")
    unknown_methods = set(config.basis_methods) - set(ALLOWED_BASIS_METHODS)
    if unknown_methods:
        raise PilotPreflightError(
            f"unsupported basis methods: {sorted(unknown_methods)}"
        )
    if not config.codecs or len(set(config.codecs)) != len(config.codecs):
        raise PilotPreflightError("codec grid must be nonempty and unique")
    # Importing/looking up each codec proves that the name is an implemented,
    # source-preserving split rather than an arbitrary caller label.
    for codec in config.codecs:
        get_codec(codec)
    target_dtype(config.target_dtype)
    if config.seed < 0:
        raise PilotPreflightError("seed must be nonnegative")
    if config.working_set_budget_bytes <= 0:
        raise PilotPreflightError("working-set budget must be positive")
    if config.minimum_system_available_bytes < 0:
        raise PilotPreflightError("available-RAM floor must be nonnegative")
    if config.metadata_alignment <= 0 or config.residual_row_alignment <= 0:
        raise PilotPreflightError("metadata/residual alignment must be positive")
    if config.residual_basis_sample_rows <= 0:
        raise PilotPreflightError(
            "residual basis sample-row count must be positive"
        )
    for projection, width in (
        ("gate", geometry["hidden_size"]),
        ("up", geometry["hidden_size"]),
        ("down", geometry["expert_size"]),
    ):
        if max(config.ranks) > width:
            raise PilotPreflightError(
                f"rank {max(config.ranks)} exceeds {projection} width {width}"
            )
        if width % 32:
            raise PilotPreflightError(
                f"{projection} input width {width} is not Q8 block aligned"
            )
    return geometry, model_sha


def _resolved_config(
    config: PilotConfig,
    *,
    geometry: Mapping[str, int],
    expected_model_sha256: str,
) -> dict[str, object]:
    split_config = {
        split: sorted(map(str, config.split_config.get(split, ())))
        for split in ("train", "validation", "test")
    }
    run_dir = _safe_resolve(config.run_dir)
    return {
        "schema": "rankbounds-nvme-sealing-pilot-config-v1",
        "run_id": config.run_id or run_dir.name,
        "run_dir": str(run_dir),
        "model_path": str(_safe_resolve(config.model_path)),
        "compact_manifest": str(_safe_resolve(config.compact_manifest)),
        "calibration_manifest": str(
            _safe_resolve(config.calibration_manifest)
        ),
        "corpus_path": str(_safe_resolve(config.corpus_path)),
        "split_config": split_config,
        "ranks": list(map(int, config.ranks)),
        "coefficient_precisions": list(
            map(int, config.coefficient_precisions)
        ),
        "basis_methods": list(map(str, config.basis_methods)),
        "bound_evaluator": BOUND_EVALUATOR_ID,
        "codecs": list(map(str, config.codecs)),
        "target_dtype": np.dtype(config.target_dtype).name,
        "seed": int(config.seed),
        "source_kind": config.source_kind,
        "evidence_grade": (
            GENUINE_EVIDENCE_GRADE
            if config.source_kind == GENUINE_SOURCE
            else SYNTHETIC_EVIDENCE_GRADE
        ),
        "expected_model_sha256": expected_model_sha256,
        "geometry": dict(geometry),
        "working_set_budget_bytes": int(config.working_set_budget_bytes),
        "minimum_system_available_bytes": int(
            config.minimum_system_available_bytes
        ),
        "maximum_page_faults_per_group": (
            None
            if config.maximum_page_faults_per_group is None
            else int(config.maximum_page_faults_per_group)
        ),
        "metadata_alignment": int(config.metadata_alignment),
        "residual_row_alignment": int(config.residual_row_alignment),
        "residual_basis_sample_rows": int(
            config.residual_basis_sample_rows
        ),
        "selection_policy": (
            "minimum validation total declared metadata plus exact-row "
            "fallback bytes; ties prefer more sealing, lower rank, stable key"
        ),
        "test_access_policy": (
            "test occurrence evaluation begins only after validation "
            "checkpoints are complete and operating_point.json is committed"
        ),
        "timing_label": "low_memory_nvme_experiment_timing",
    }


def _prepare_run_directory(
    config: PilotConfig,
    resolved: Mapping[str, object],
) -> Path:
    run_dir = _safe_resolve(config.run_dir)
    for name in (
        "tables",
        "plots",
        "checkpoints",
        "logs",
        "hard_cases",
    ):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    create_study_tables(run_dir / "tables")
    config_path = run_dir / "resolved_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != dict(resolved):
            raise PilotPreflightError(
                "run directory contains a different resolved configuration"
            )
    else:
        _atomic_write_json(config_path, dict(resolved))
    return run_dir


def _comparison_flag(
    comparison: Mapping[str, object],
    names: Sequence[str],
) -> bool:
    for name in names:
        if name in comparison:
            return comparison[name] is True
    return False


def _require_callback_equivalence(
    dataset: TraceDataset, label: str
) -> None:
    comparison = dataset.manifest.backend.get(
        "callback_enabled_disabled_comparison"
    )
    if not isinstance(comparison, Mapping):
        raise PilotPreflightError(
            f"{label} trace lacks callback equivalence metadata"
        )
    if comparison.get("status") != "pass":
        raise PilotPreflightError(
            f"{label} callback equivalence status is not pass"
        )
    if int(comparison.get("dropped_records", -1)) != 0:
        raise PilotPreflightError(
            f"{label} callback comparison did not record zero drops"
        )
    if not _comparison_flag(
        comparison,
        ("committed_tokens_exact", "committed_token_ids_match"),
    ):
        raise PilotPreflightError(
            f"{label} callback comparison did not prove token-ID equality"
        )
    if not _comparison_flag(
        comparison,
        ("final_checksum_exact", "final_output_checksum_match"),
    ):
        raise PilotPreflightError(
            f"{label} callback comparison did not prove final checksum equality"
        )


def _path_equal(left: str | Path, right: str | Path) -> bool:
    return os.path.normcase(str(_safe_resolve(left))) == os.path.normcase(
        str(_safe_resolve(right))
    )


def _sequence_metadata(
    dataset: TraceDataset,
) -> tuple[dict[str, str], int]:
    domains: dict[str, str] = {}
    active_width: int | None = None
    for arrays in dataset.iter_shards():
        selected = np.asarray(arrays["selected_experts"])
        if active_width is None:
            active_width = int(selected.shape[1])
        elif active_width != int(selected.shape[1]):
            raise PilotPreflightError(
                "trace selected-expert width differs between shards"
            )
        for raw_sequence, raw_domain in zip(
            arrays["sequence_id"],
            arrays["prompt_domain"],
            strict=True,
        ):
            sequence = _trace_text(raw_sequence)
            domain = _trace_text(raw_domain)
            previous = domains.setdefault(sequence, domain)
            if previous != domain:
                raise PilotPreflightError(
                    f"trace sequence {sequence!r} has multiple prompt domains"
                )
    return domains, 0 if active_width is None else active_width


def preflight_sealing_pilot(config: PilotConfig) -> PilotPreflight:
    """Authenticate model, traces, backend equivalence, and corpus splits."""

    geometry, expected_model_sha = _validate_config(config)
    model_path = _safe_resolve(config.model_path)
    if not model_path.is_file():
        raise PilotPreflightError(f"model file does not exist: {model_path}")
    if config.source_kind == GENUINE_SOURCE and model_path.suffix.lower() != ".gguf":
        raise PilotPreflightError("the genuine authoritative model must be a GGUF")
    actual_model_sha = sha256_file(model_path)
    if actual_model_sha != expected_model_sha:
        raise PilotPreflightError(
            "model SHA-256 mismatch: "
            f"expected {expected_model_sha}, observed {actual_model_sha}"
        )

    compact = TraceDataset.open(
        config.compact_manifest,
        expected_model_sha256=expected_model_sha,
        expected_geometry=geometry,
        allow_legacy_v1=False,
    )
    calibration = TraceDataset.open(
        config.calibration_manifest,
        expected_model_sha256=expected_model_sha,
        expected_geometry=geometry,
        allow_legacy_v1=False,
    )
    if compact.manifest.capture_mode != "compact":
        raise PilotPreflightError("primary manifest must be compact trace v2")
    if calibration.manifest.capture_mode != "calibration_full":
        raise PilotPreflightError(
            "calibration manifest must use calibration_full trace v2"
        )
    compact_validation = compact.validate(
        require_complete_layers=True,
        require_callback_equivalence=True,
    )
    calibration_validation = calibration.validate(
        require_complete_layers=True,
        require_callback_equivalence=True,
    )
    _require_callback_equivalence(compact, "compact")
    _require_callback_equivalence(calibration, "calibration")

    expected_layers = tuple(range(int(geometry["layers"])))
    if compact_validation.layers != expected_layers:
        raise PilotPreflightError("compact trace does not contain every layer")
    if calibration_validation.layers != expected_layers:
        raise PilotPreflightError(
            "calibration trace does not contain every layer"
        )
    for label, dataset in (
        ("compact", compact),
        ("calibration", calibration),
    ):
        if not _path_equal(dataset.manifest.model_path, model_path):
            raise PilotPreflightError(
                f"{label} trace records a different model path"
            )
    comparable_backend_fields = (
        "llama_cpp_commit",
        "build_flags",
        "cpu_backend",
        "gpu_backend",
    )
    for field in comparable_backend_fields:
        if compact.manifest.backend.get(field) != calibration.manifest.backend.get(
            field
        ):
            raise PilotPreflightError(
                f"compact/calibration backend metadata differs for {field}"
            )
    if (
        compact.manifest.semantics.get("target_output_dtype")
        != calibration.manifest.semantics.get("target_output_dtype")
    ):
        raise PilotPreflightError(
            "compact/calibration target output dtypes differ"
        )
    if np.dtype(config.target_dtype) != np.dtype(
        compact.manifest.semantics["target_output_dtype"]
    ):
        raise PilotPreflightError(
            "requested target dtype differs from captured backend target"
        )

    corpus_records = load_screening_corpus(config.corpus_path)
    validate_split_config(corpus_records, config.split_config)
    split_by_sequence = {
        record.sequence_id: record.split for record in corpus_records
    }
    corpus_domains = {
        record.sequence_id: record.prompt_domain for record in corpus_records
    }
    compact_domains, compact_active = _sequence_metadata(compact)
    calibration_domains, calibration_active = _sequence_metadata(calibration)
    for label, observed in (
        ("compact", compact_domains),
        ("calibration", calibration_domains),
    ):
        unknown = sorted(set(observed) - set(split_by_sequence))
        if unknown:
            raise PilotPreflightError(
                f"{label} trace contains sequences absent from corpus: {unknown}"
            )
        mismatches = {
            sequence: (corpus_domains[sequence], domain)
            for sequence, domain in observed.items()
            if corpus_domains[sequence] != domain
        }
        if mismatches:
            raise PilotPreflightError(
                f"{label} trace/corpus prompt-domain mismatch: {mismatches}"
            )
    present_splits = {
        split_by_sequence[sequence] for sequence in compact_domains
    }
    if present_splits != {"train", "validation", "test"}:
        raise PilotPreflightError(
            "compact pilot trace must include train, validation, and test "
            f"sequences; observed {sorted(present_splits)}"
        )
    expected_active = int(geometry["experts_per_token"])
    if compact_active != expected_active or calibration_active != expected_active:
        raise PilotPreflightError(
            "trace did not capture the declared selected-expert count "
            f"{expected_active}"
        )

    return PilotPreflight(
        model_sha256=actual_model_sha,
        geometry=geometry,
        compact=compact_validation,
        calibration=calibration_validation,
        compact_manifest_sha256=sha256_file(
            _safe_resolve(config.compact_manifest)
        ),
        calibration_manifest_sha256=sha256_file(
            _safe_resolve(config.calibration_manifest)
        ),
        corpus_sha256=sha256_file(_safe_resolve(config.corpus_path)),
        corpus_records=corpus_records,
        split_by_sequence=split_by_sequence,
        domain_by_sequence=corpus_domains,
        compact_sequences=tuple(sorted(compact_domains)),
        calibration_sequences=tuple(sorted(calibration_domains)),
        evidence_grade=(
            GENUINE_EVIDENCE_GRADE
            if config.source_kind == GENUINE_SOURCE
            else SYNTHETIC_EVIDENCE_GRADE
        ),
    )


def _write_provenance(
    run_dir: Path,
    config: PilotConfig,
    preflight: PilotPreflight,
) -> None:
    path = run_dir / "provenance.json"
    payload = {
        "schema": "rankbounds-nvme-pilot-run-provenance-v1",
        "created_utc": _utc_now(),
        "source_kind": config.source_kind,
        "evidence_grade": preflight.evidence_grade,
        "synthetic_fixture": config.source_kind == SYNTHETIC_SOURCE,
        "model": {
            "path": str(_safe_resolve(config.model_path)),
            "sha256": preflight.model_sha256,
            "opened_read_only_by_default_store": (
                config.source_kind == GENUINE_SOURCE
            ),
        },
        "traces": {
            "compact_manifest": str(
                _safe_resolve(config.compact_manifest)
            ),
            "compact_manifest_sha256": preflight.compact_manifest_sha256,
            "calibration_manifest": str(
                _safe_resolve(config.calibration_manifest)
            ),
            "calibration_manifest_sha256": (
                preflight.calibration_manifest_sha256
            ),
            "compact_validation": asdict(preflight.compact),
            "calibration_validation": asdict(preflight.calibration),
        },
        "corpus": {
            "path": str(_safe_resolve(config.corpus_path)),
            "sha256": preflight.corpus_sha256,
            "whole_sequence_splits": True,
        },
        "backend": {
            "llama_cpp_commit": TraceDataset.open(
                config.compact_manifest
            ).manifest.backend["llama_cpp_commit"],
            "callback_equivalence_required": True,
            "dropped_records_required": 0,
        },
        "bound_evaluator": BOUND_EVALUATOR_ID,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "numpy": np.__version__,
        },
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        stable_existing = dict(existing)
        stable_payload = dict(payload)
        stable_existing.pop("created_utc", None)
        stable_payload.pop("created_utc", None)
        if _sha256_json(stable_existing) != _sha256_json(stable_payload):
            raise PilotPreflightError("run provenance differs on resume")
    else:
        _atomic_write_json(path, payload)


def _build_or_load_index(
    dataset: TraceDataset,
    path: Path,
    *,
    expected_manifest_sha256: str,
) -> TraceOccurrenceIndex:
    if path.exists():
        index = TraceOccurrenceIndex.load(path)
        if index.trace_manifest_sha256 != expected_manifest_sha256:
            raise PilotPreflightError(
                "saved occurrence index authenticates a different trace manifest"
            )
        return index
    index = TraceOccurrenceIndex.build(dataset)
    if index.trace_manifest_sha256 != expected_manifest_sha256:
        raise PilotPreflightError(
            "new occurrence index manifest hash differs from preflight"
        )
    index.save(path)
    return index


def _filter_index(
    index: TraceOccurrenceIndex,
    sequence_ids: Iterable[str],
) -> TraceOccurrenceIndex:
    allowed = set(map(str, sequence_ids))
    groups = {
        key: tuple(
            reference
            for reference in index.references(key)
            if reference.sequence_id in allowed
        )
        for key in index.group_keys
    }
    return TraceOccurrenceIndex(
        {key: values for key, values in groups.items() if values},
        trace_manifest_sha256=index.trace_manifest_sha256,
    )


def _activation_grams_for_layer(
    dataset: TraceDataset,
    *,
    layer: int,
    corpus_records: Sequence[SequenceRecord],
    audit_hook: AuditHook | None,
) -> tuple[StreamingGram, StreamingGram, tuple[str, ...]]:
    geometry = dataset.manifest.geometry
    gu = StreamingGram.create(int(geometry["hidden_size"]))
    down = StreamingGram.create(int(geometry["expert_size"]))
    training_ids: set[str] = set()
    split_by_id = {
        record.sequence_id: record.split for record in corpus_records
    }
    for arrays in dataset.iter_shards():
        layers = np.asarray(arrays["layer"])
        for row in np.flatnonzero(layers == layer):
            sequence_id = _trace_text(arrays["sequence_id"][row])
            if split_by_id[sequence_id] != "train":
                continue
            training_ids.add(sequence_id)
            gu.update(np.asarray(arrays["x_gu"][row], dtype=np.float64))
            down.update(
                np.asarray(arrays["x_down"][row], dtype=np.float64)
            )
    assert_training_only(training_ids, corpus_records)
    if gu.rows == 0 or down.rows == 0:
        raise PilotPreflightError(
            f"layer {layer} has no training activation rows"
        )
    ordered = tuple(sorted(training_ids))
    if audit_hook is not None:
        audit_hook(
            "basis_training_layer",
            {
                "layer": layer,
                "sequence_ids": list(ordered),
                "gate_up_rows": gu.rows,
                "down_rows": down.rows,
            },
        )
    return gu, down, ordered


def _basis_seed(
    seed: int,
    *,
    codec: str,
    layer: int,
    projection: str,
    method: str,
) -> int:
    digest = hashlib.sha256(
        f"{seed}:{codec}:{layer}:{projection}:{method}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little")


def _basis_stem(
    *,
    layer: int,
    projection: str,
    method: str,
    rank: int,
) -> str:
    return f"layer-{layer:02d}_{projection}_{method}_r{rank:04d}"


def _load_basis_checkpoint(
    root: Path,
    *,
    layer: int,
    projection: str,
    method: str,
    rank: int,
    width: int,
    training_sequences: Sequence[str],
    source_anchor_hashes: Sequence[str],
) -> BasisCheckpoint | None:
    stem = _basis_stem(
        layer=layer,
        projection=projection,
        method=method,
        rank=rank,
    )
    basis_path = root / f"{stem}.npy"
    metadata_path = root / f"{stem}.json"
    if not basis_path.exists() and not metadata_path.exists():
        return None
    if not basis_path.is_file() or not metadata_path.is_file():
        raise PilotPreflightError(f"incomplete basis checkpoint {stem}")
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_fields = {
        "schema": "rankbounds-basis-checkpoint-v1",
        "method": method,
        "layer": layer,
        "projection": projection,
        "width": width,
        "rank": rank,
    }
    mismatches = {
        key: (expected, raw.get(key))
        for key, expected in expected_fields.items()
        if raw.get(key) != expected
    }
    if mismatches:
        raise PilotPreflightError(
            f"basis checkpoint metadata mismatch for {stem}: {mismatches}"
        )
    if sorted(raw.get("training_sequences", [])) != sorted(
        set(training_sequences)
    ):
        raise PilotPreflightError(
            f"basis checkpoint {stem} has different training sequences"
        )
    declared_sources = set(map(str, raw.get("source_hashes", [])))
    if not set(source_anchor_hashes).issubset(declared_sources):
        raise PilotPreflightError(
            f"basis checkpoint {stem} does not authenticate current sources"
        )
    digest = sha256_file(basis_path)
    if digest != raw.get("basis_sha256"):
        raise PilotPreflightError(f"basis checkpoint hash mismatch for {stem}")
    with basis_path.open("rb") as stream:
        basis = np.load(stream, allow_pickle=False)
    if basis.dtype != np.float64 or basis.shape != (width, rank):
        raise PilotPreflightError(
            f"basis checkpoint {stem} has dtype/shape {basis.dtype}/{basis.shape}"
        )
    assert_orthonormal(basis, tolerance=1e-9)
    return BasisCheckpoint(
        basis_path=basis_path,
        metadata_path=metadata_path,
        sha256=digest,
        width=width,
        rank=rank,
        method=method,
        layer=layer,
        projection=projection,
    )


def _default_residual_provider(
    store: Q8Store,
    *,
    expert_count: int,
    model_sha256: str,
    seed: int,
    sample_rows: int,
) -> ResidualGramProvider:
    if sample_rows <= 0:
        raise ValueError("sample_rows must be positive")

    def provide(
        layer: int,
        projection: str,
        codec: str,
        width: int,
    ) -> ResidualGramArtifact:
        selected_codec = get_codec(codec)
        routed = store.routed_tensor(layer, projection)
        if routed.input_size != width:
            raise PilotPreflightError(
                "residual projection width differs from trace geometry"
            )
        available = expert_count * routed.output_size
        requested = min(sample_rows, available)
        sample_seed = int.from_bytes(
            hashlib.sha256(
                (
                    f"{seed}:residual-row-sample:{layer}:{projection}"
                ).encode("utf-8")
            ).digest()[:8],
            "little",
        )
        generator = np.random.default_rng(sample_seed)
        pairs: list[tuple[int, int]] = []
        remaining = requested
        while remaining:
            take = min(remaining, expert_count)
            experts = generator.permutation(expert_count)[:take]
            rows = generator.integers(
                0, routed.output_size, size=take, endpoint=False
            )
            pairs.extend(
                (int(expert), int(row))
                for expert, row in zip(experts, rows, strict=True)
            )
            remaining -= take

        sampled = np.empty((requested, width), dtype=np.float64)
        for index, (expert, row) in enumerate(pairs):
            with store.expert(routed, expert) as view:
                codes = np.asarray(view.codes[row])
                scales = np.asarray(
                    view.scales(dtype=np.float64)[row]
                )
                split = selected_codec.split_codes(codes)
                scaled = apply_scales(split, scales, codes)
                sampled[index] = scaled.residual.reshape(width)
        gram = StreamingGram.create(
            width, retained_row_limit=max(512, requested)
        )
        gram.update(sampled)
        sample_plan = {
            "schema": "rankbounds-deterministic-residual-row-sample-v1",
            "seed": sample_seed,
            "layer": layer,
            "projection": projection,
            "sample_rows": requested,
            "population_rows": available,
            "expert_count": expert_count,
            "rows_per_projection": routed.output_size,
            "pairs": pairs,
        }
        plan_sha = hashlib.sha256(
            _canonical_json_bytes(sample_plan)
        ).hexdigest()
        return ResidualGramArtifact(
            gram=gram,
            approximation=(
                "deterministic expert-spread sampled residual-row Gram; "
                f"{requested} of {available} rows; seed {sample_seed}; "
                f"sample-plan SHA-256 {plan_sha}; exact original Q8 codes "
                "and binary16 scales for every sampled row"
            ),
            source_hashes=(
                model_sha256,
                plan_sha,
                gram.state_sha256(),
            ),
        )

    return provide


def _ensure_bases(
    *,
    run_dir: Path,
    config: PilotConfig,
    preflight: PilotPreflight,
    compact_dataset: TraceDataset,
    residual_provider: ResidualGramProvider | None,
    audit_hook: AuditHook | None,
) -> dict[tuple[str, int, str, str], BasisCheckpoint]:
    result: dict[tuple[str, int, str, str], BasisCheckpoint] = {}
    maximum_rank = max(config.ranks)
    trace_anchor = preflight.compact_manifest_sha256
    model_anchor = preflight.model_sha256
    layers = range(int(preflight.geometry["layers"]))
    methods_need_activations = bool(
        {"activation_pca", "joint_greedy"} & set(config.basis_methods)
    )
    methods_need_residuals = bool(
        {"residual_svd", "joint_greedy"} & set(config.basis_methods)
    )

    for layer in layers:
        expected_train = tuple(
            sorted(
                sequence
                for sequence in preflight.compact_sequences
                if preflight.split_by_sequence[sequence] == "train"
            )
        )
        all_loaded = True
        for codec in config.codecs:
            root = run_dir / "checkpoints" / "bases" / codec
            for projection in PROJECTIONS:
                width = int(
                    preflight.geometry[
                        "hidden_size"
                        if projection in ("gate", "up")
                        else "expert_size"
                    ]
                )
                for method in config.basis_methods:
                    checkpoint = _load_basis_checkpoint(
                        root,
                        layer=layer,
                        projection=projection,
                        method=method,
                        rank=maximum_rank,
                        width=width,
                        training_sequences=expected_train,
                        source_anchor_hashes=(trace_anchor, model_anchor),
                    )
                    if checkpoint is None:
                        all_loaded = False
                    else:
                        result[(codec, layer, projection, method)] = checkpoint
        if all_loaded:
            continue

        activation_gu: StreamingGram | None = None
        activation_down: StreamingGram | None = None
        observed_train = expected_train
        if methods_need_activations and maximum_rank:
            activation_gu, activation_down, observed_train = (
                _activation_grams_for_layer(
                    compact_dataset,
                    layer=layer,
                    corpus_records=preflight.corpus_records,
                    audit_hook=audit_hook,
                )
            )
            if observed_train != expected_train:
                raise PilotPreflightError(
                    "not every traced training sequence contributed to layer "
                    f"{layer}: expected {expected_train}, got {observed_train}"
                )

        for codec in config.codecs:
            root = run_dir / "checkpoints" / "bases" / codec
            for projection in PROJECTIONS:
                width = int(
                    preflight.geometry[
                        "hidden_size"
                        if projection in ("gate", "up")
                        else "expert_size"
                    ]
                )
                activation = (
                    activation_gu
                    if projection in ("gate", "up")
                    else activation_down
                )
                residual_artifact: ResidualGramArtifact | None = None
                missing_methods = [
                    method
                    for method in config.basis_methods
                    if (codec, layer, projection, method) not in result
                ]
                if (
                    maximum_rank
                    and methods_need_residuals
                    and any(
                        method in {"residual_svd", "joint_greedy"}
                        for method in missing_methods
                    )
                ):
                    if residual_provider is None:
                        raise PilotPreflightError(
                            "residual_svd/joint_greedy require a streaming "
                            "ResidualGramProvider"
                        )
                    residual_artifact = residual_provider(
                        layer, projection, codec, width
                    )
                    if residual_artifact.gram.width != width:
                        raise PilotPreflightError(
                            "residual Gram provider returned the wrong width"
                        )
                    if residual_artifact.gram.rows <= 0:
                        raise PilotPreflightError(
                            "residual Gram provider returned an empty Gram"
                        )

                for method in missing_methods:
                    if maximum_rank == 0:
                        basis = np.empty((width, 0), dtype=np.float64)
                        approximation = "rank-zero empty cumulative basis"
                        source_hashes = (trace_anchor, model_anchor)
                    elif method == "activation_pca":
                        if activation is None:
                            raise AssertionError("activation Gram was not built")
                        basis = activation.principal_basis(maximum_rank)
                        approximation = (
                            "exact streaming activation Gram over training "
                            "sequences only"
                        )
                        source_hashes = (
                            trace_anchor,
                            model_anchor,
                            activation.state_sha256(),
                        )
                    elif method == "residual_svd":
                        if residual_artifact is None:
                            raise AssertionError("residual Gram was not supplied")
                        basis = residual_artifact.gram.principal_basis(
                            maximum_rank
                        )
                        approximation = residual_artifact.approximation
                        source_hashes = (
                            trace_anchor,
                            model_anchor,
                            *residual_artifact.source_hashes,
                        )
                    elif method == "joint_greedy":
                        if activation is None or residual_artifact is None:
                            raise AssertionError("joint basis inputs are missing")
                        basis = joint_greedy_from_grams(
                            activation,
                            residual_artifact.gram,
                            maximum_rank,
                        )
                        approximation = (
                            "joint greedy from training-only activation Gram "
                            f"and residual Gram: {residual_artifact.approximation}"
                        )
                        source_hashes = (
                            trace_anchor,
                            model_anchor,
                            activation.state_sha256(),
                            *residual_artifact.source_hashes,
                        )
                    elif method == "random_control":
                        basis = deterministic_random_orthonormal(
                            width,
                            maximum_rank,
                            seed=_basis_seed(
                                config.seed,
                                codec=codec,
                                layer=layer,
                                projection=projection,
                                method=method,
                            ),
                        )
                        approximation = (
                            "deterministic random orthonormal negative control"
                        )
                        source_hashes = (trace_anchor, model_anchor)
                    else:  # pragma: no cover - validated above
                        raise AssertionError(method)
                    checkpoint = write_basis_checkpoint(
                        root,
                        basis,
                        method=method,
                        layer=layer,
                        projection=projection,
                        training_sequences=observed_train,
                        seed=_basis_seed(
                            config.seed,
                            codec=codec,
                            layer=layer,
                            projection=projection,
                            method=method,
                        ),
                        approximation=approximation,
                        source_hashes=source_hashes,
                    )
                    result[(codec, layer, projection, method)] = checkpoint
    return result


def _failure_record(
    *,
    occurrence: LoadedOccurrence,
    group: ProjectionGroup,
    method: str,
    rank: int,
    precision: int,
    target: str,
    row: int,
    check_name: str,
    evaluated: Any,
) -> dict[str, object]:
    result = evaluated.result
    reference = evaluated.reference_float64
    rounded = evaluated.reference_rounded
    return {
        "check_name": check_name,
        "sequence_id": occurrence.reference.sequence_id,
        "token_position": occurrence.reference.token_position,
        "context_length": occurrence.reference.context_length,
        "layer": group.key.layer,
        "expert": group.key.expert,
        "projection": group.key.projection,
        "codec": group.codec,
        "basis_method": method,
        "selector": "flat_cumulative",
        "rank": rank,
        "coefficient_precision": precision,
        "target_dtype": np.dtype(target).name,
        "row_index": int(row),
        "w0_hash": result.w0_sha256,
        "residual_hash": result.residual_sha256,
        "activation_hash": result.activation_sha256,
        "centre": _safe_float(result.centre[row]),
        "radius": _safe_float(result.radius[row]),
        "lower_endpoint": _safe_float(result.seal.lower[row]),
        "upper_endpoint": _safe_float(result.seal.upper[row]),
        "exact_reference": _safe_float(reference[row]),
        "rounded_reference": _safe_float(rounded[row]),
        "sealed_prediction": _safe_float(result.seal.rounded[row]),
        "coefficient_error": _safe_float(result.coefficient_error[row]),
        "residual_tail_error": _safe_float(result.tail_error[row]),
        "arithmetic_error": _safe_float(result.arithmetic_error[row]),
        "backend_error": _safe_float(result.backend_error[row]),
    }


class _FlatOccurrenceEvaluator:
    """Evaluate every rank/precision while the caller holds one matrix open."""

    def __init__(
        self,
        *,
        phase: str,
        codec: str,
        methods: Sequence[str],
        precisions: Sequence[int],
        checkpoints: Mapping[
            tuple[str, int, str, str], BasisCheckpoint
        ],
        target: str,
        metadata_alignment: int,
        residual_row_alignment: int,
        audit_hook: AuditHook | None,
    ) -> None:
        self.phase = phase
        self.codec = codec
        self.methods = tuple(methods)
        self.precisions = tuple(map(int, precisions))
        self.checkpoints = checkpoints
        self.target = np.dtype(target).name
        self.metadata_alignment = metadata_alignment
        self.residual_row_alignment = residual_row_alignment
        self.audit_hook = audit_hook
        self._basis_key: tuple[int, str] | None = None
        self._basis_cache: dict[str, np.ndarray] = {}
        self._prepared_key: GroupKey | None = None
        self._prepared: PreparedProjectionGrid | None = None

    def _bases(self, key: GroupKey) -> Mapping[str, np.ndarray]:
        layer_projection = (key.layer, key.projection)
        if layer_projection == self._basis_key:
            return self._basis_cache
        self._basis_cache.clear()
        for method in self.methods:
            checkpoint = self.checkpoints[
                (self.codec, key.layer, key.projection, method)
            ]
            with checkpoint.basis_path.open("rb") as stream:
                basis = np.load(stream, allow_pickle=False)
            basis = np.asarray(basis, dtype=np.float64)
            assert_orthonormal(basis, tolerance=1e-9)
            basis.flags.writeable = False
            self._basis_cache[method] = basis
        self._basis_key = layer_projection
        return self._basis_cache

    def __call__(
        self,
        group: ProjectionGroup,
        occurrence: LoadedOccurrence,
        ranks: tuple[int, ...],
    ) -> Mapping[str, object]:
        if group.codec != self.codec:
            raise ValueError("group codec differs from evaluator codec")
        if self.audit_hook is not None:
            self.audit_hook(
                "occurrence_evaluation",
                {
                    "phase": self.phase,
                    "sequence_id": occurrence.reference.sequence_id,
                    "layer": group.key.layer,
                    "projection": group.key.projection,
                    "expert": group.key.expert,
                },
            )
        bases = self._bases(group.key)
        activation = np.asarray(occurrence.activation, dtype=np.float64)
        if self._prepared_key != group.key:
            self._prepared = prepare_projection_grid(
                group.base,
                group.residual,
                bases,
                ranks=ranks,
                coefficient_precisions=self.precisions,
            )
            self._prepared_key = group.key
        if self._prepared is None:  # pragma: no cover - defensive
            raise AssertionError("prepared projection grid was not built")
        prepared_activation = self._prepared.prepare_activation(
            activation,
            target=self.target,
        )
        reference = np.asarray(
            group.authoritative @ activation, dtype=np.float64
        )
        reference_rounded = np.asarray(
            reference, dtype=target_dtype(self.target)
        )
        reconstruction_failures = int(
            np.count_nonzero(
                (group.base + group.residual) != group.authoritative
            )
        )
        configurations: list[dict[str, object]] = []
        for method in self.methods:
            maximum_basis = bases[method]
            for precision in self.precisions:
                previous_tail: np.ndarray | None = None
                previous_deficit_ulps: np.ndarray | None = None
                previous_deficit_rank: int | None = None
                previous_ideal_deficit_ulps: np.ndarray | None = None
                previous_ideal_deficit_rank: int | None = None
                for rank in ranks:
                    if rank > maximum_basis.shape[1]:
                        raise ValueError(
                            f"rank {rank} exceeds basis checkpoint rank"
                        )
                    result = prepared_activation.evaluate(
                        method,
                        rank,
                        precision,
                    )
                    repaired = (
                        prepared_activation.exact_residual_row_fallback(
                            result,
                            target=self.target,
                        )
                    )
                    interval_mask = (reference < result.seal.lower) | (
                        reference > result.seal.upper
                    )
                    sealed_mask = result.seal.sealed
                    sealed_wrong = np.zeros(sealed_mask.shape, dtype=bool)
                    if np.any(sealed_mask):
                        sealed_wrong[sealed_mask] = ~same_target_bits(
                            result.seal.rounded[sealed_mask],
                            reference_rounded[sealed_mask],
                            self.target,
                        )
                    fallback_wrong = ~same_target_bits(
                        repaired,
                        reference_rounded,
                        self.target,
                    )
                    tail_increase = np.zeros(result.tail_error.shape, dtype=bool)
                    if previous_tail is not None:
                        allowed = np.nextafter(previous_tail, np.inf)
                        tail_increase = result.tail_error > allowed
                    previous_tail = result.tail_error.copy()
                    evaluated = ProjectionOccurrence(
                        sequence_id=occurrence.reference.sequence_id,
                        layer=group.key.layer,
                        expert=group.key.expert,
                        projection_metric=group.key.projection,
                        result=result,
                        reference_float64=reference,
                        reference_rounded=reference_rounded,
                        interval_failures=int(
                            np.count_nonzero(interval_mask)
                        ),
                        sealed_failures=int(
                            np.count_nonzero(sealed_wrong)
                        ),
                        fallback_failures=int(
                            np.count_nonzero(fallback_wrong)
                        ),
                    )

                    unresolved_indices = np.flatnonzero(result.unresolved)
                    fallback = account_exact_residual_rows(
                        group.input_size,
                        unresolved_indices,
                        scales_resident=True,
                        alignment=self.residual_row_alignment,
                    )
                    complete = account_exact_residual_rows(
                        group.input_size,
                        range(group.output_size),
                        scales_resident=True,
                        alignment=self.residual_row_alignment,
                    )
                    fallback_payload = _compact_row_accounting(fallback)
                    complete_payload = _compact_row_accounting(complete)
                    unresolved_row_geometry: dict[str, object] | None = None
                    current_deficit_ulps: np.ndarray | None = None
                    if self.phase == "test":
                        (
                            unresolved_row_geometry,
                            current_deficit_ulps,
                        ) = _unresolved_row_geometry(
                            centre=result.centre,
                            radius=result.radius,
                            seal=result.seal,
                            reference_rounded=reference_rounded,
                            target=self.target,
                            previous_deficit_ulps=previous_deficit_ulps,
                            previous_rank=previous_deficit_rank,
                        )
                    metadata = account_rank_metadata(
                        MetadataSpec(
                            basis_shape=(group.input_size, rank),
                            coefficient_shape=(group.output_size, rank),
                            coefficient_mode=_coefficient_mode(precision),
                            coefficient_row_scale_count=(
                                0 if rank == 0 else None
                            ),
                            coefficient_scale_dtype="float32",
                            radius_count=group.output_size,
                            basis_dtype="float64",
                            radius_dtype="float64",
                            row_mask_bits=group.output_size,
                            row_index_count=int(unresolved_indices.size),
                            row_index_dtype=(
                                "uint16"
                                if group.output_size <= 65536
                                else "uint32"
                            ),
                            alignment=self.metadata_alignment,
                        )
                    )
                    failures: list[dict[str, object]] = []
                    checks = (
                        ("cauchy_schwarz_interval", interval_mask),
                        ("sealed_value_matches_reference", sealed_wrong),
                        ("exact_row_fallback_matches_reference", fallback_wrong),
                        ("tail_radius_monotonic", tail_increase),
                    )
                    for check_name, mask in checks:
                        for row in np.flatnonzero(mask):
                            failures.append(
                                _failure_record(
                                    occurrence=occurrence,
                                    group=group,
                                    method=method,
                                    rank=rank,
                                    precision=precision,
                                    target=self.target,
                                    row=int(row),
                                    check_name=check_name,
                                    evaluated=evaluated,
                                )
                            )
                    ideal_geometry: dict[str, object] | None = None
                    if precision == 64:
                        ideal_seal = seal_intervals(
                            result.centre,
                            result.tail_error,
                            self.target,
                        )
                        ideal_interval_miss = (
                            (reference < ideal_seal.lower)
                            | (reference > ideal_seal.upper)
                        )
                        ideal_sealed_wrong = np.zeros(
                            ideal_seal.sealed.shape, dtype=bool
                        )
                        if np.any(ideal_seal.sealed):
                            ideal_sealed_wrong[ideal_seal.sealed] = (
                                ~same_target_bits(
                                    ideal_seal.rounded[ideal_seal.sealed],
                                    reference_rounded[ideal_seal.sealed],
                                    self.target,
                                )
                            )
                        ideal_unresolved = np.flatnonzero(
                            ~ideal_seal.sealed
                        )
                        ideal_fallback = account_exact_residual_rows(
                            group.input_size,
                            ideal_unresolved,
                            scales_resident=True,
                            alignment=self.residual_row_alignment,
                        )
                        ideal_unresolved_row_geometry: (
                            dict[str, object] | None
                        ) = None
                        current_ideal_deficit_ulps: np.ndarray | None = None
                        if self.phase == "test":
                            (
                                ideal_unresolved_row_geometry,
                                current_ideal_deficit_ulps,
                            ) = _unresolved_row_geometry(
                                centre=result.centre,
                                radius=result.tail_error,
                                seal=ideal_seal,
                                reference_rounded=reference_rounded,
                                target=self.target,
                                previous_deficit_ulps=(
                                    previous_ideal_deficit_ulps
                                ),
                                previous_rank=previous_ideal_deficit_rank,
                            )
                        ideal_geometry = {
                            "bound_grade": "ideal_geometry",
                            "definition": (
                                "exact float64 coefficient storage; "
                                "tail-only radius; arithmetic and backend "
                                "terms excluded"
                            ),
                            "rows": int(ideal_seal.sealed.size),
                            "rows_sealed": int(
                                np.count_nonzero(ideal_seal.sealed)
                            ),
                            "rows_unresolved": int(ideal_unresolved.size),
                            "complete_vector_sealed": bool(
                                np.all(ideal_seal.sealed)
                            ),
                            "interval_misses_against_float64_reference": int(
                                np.count_nonzero(ideal_interval_miss)
                            ),
                            "sealed_value_mismatches": int(
                                np.count_nonzero(ideal_sealed_wrong)
                            ),
                            "fallback": _compact_row_accounting(
                                ideal_fallback
                            ),
                            "total_repair_bytes": int(
                                metadata.total_encoded_bytes
                                + ideal_fallback.requested_aligned_bytes
                            ),
                            "radius_ulps": _finite_stats(
                                ideal_seal.radius_ulps
                            ),
                            "rounding_clearance": _finite_stats(
                                ideal_seal.clearance
                            ),
                            "unresolved_row_geometry": (
                                ideal_unresolved_row_geometry
                            ),
                        }
                    configurations.append(
                        {
                            "bound_grade": "mathematical_sound",
                            "metadata_grade": (
                                "exact_float64_research_control"
                                if precision == 64
                                else "deployable_metadata"
                            ),
                            "basis_method": method,
                            "selector": "flat_cumulative",
                            "rank": rank,
                            "coefficient_precision": precision,
                            "target_dtype": self.target,
                            "rows": evaluated.rows,
                            "rows_sealed": (
                                evaluated.rows - evaluated.unresolved_rows
                            ),
                            "rows_unresolved": evaluated.unresolved_rows,
                            "complete_vector_sealed": evaluated.complete_seal,
                            "interval_failures": int(
                                np.count_nonzero(interval_mask)
                            ),
                            "sealed_failures": int(
                                np.count_nonzero(sealed_wrong)
                            ),
                            "fallback_failures": int(
                                np.count_nonzero(fallback_wrong)
                            ),
                            "tail_monotonicity_failures": int(
                                np.count_nonzero(tail_increase)
                            ),
                            "reconstruction_failures": reconstruction_failures,
                            "soundness_failures": (
                                int(np.count_nonzero(interval_mask))
                                + int(np.count_nonzero(sealed_wrong))
                                + int(np.count_nonzero(fallback_wrong))
                                + int(np.count_nonzero(tail_increase))
                                + reconstruction_failures
                            ),
                            "metadata": metadata.as_dict(),
                            "fallback": fallback_payload,
                            "complete_residual": complete_payload,
                            "total_repair_bytes": (
                                metadata.total_encoded_bytes
                                + fallback.requested_aligned_bytes
                            ),
                            "radius_ulps": _finite_stats(
                                result.seal.radius_ulps
                            ),
                            "rounding_clearance": _finite_stats(
                                result.seal.clearance
                            ),
                            "rho": _finite_stats(result.rho),
                            "x_perp_norm": result.x_perp_norm,
                            "coefficient_error_mean": float(
                                np.mean(result.coefficient_error)
                            ),
                            "residual_tail_mean": float(
                                np.mean(result.tail_error)
                            ),
                            "arithmetic_error_mean": float(
                                np.mean(result.arithmetic_error)
                            ),
                            "backend_error_mean": float(
                                np.mean(result.backend_error)
                            ),
                            "unresolved_row_geometry": (
                                unresolved_row_geometry
                            ),
                            "ideal_geometry": ideal_geometry,
                            "failures": failures,
                        }
                    )
                    if current_deficit_ulps is not None:
                        previous_deficit_ulps = current_deficit_ulps
                        previous_deficit_rank = rank
                    if (
                        precision == 64
                        and self.phase == "test"
                        and current_ideal_deficit_ulps is not None
                    ):
                        previous_ideal_deficit_ulps = (
                            current_ideal_deficit_ulps
                        )
                        previous_ideal_deficit_rank = rank
        return {"configurations": configurations}


def _checkpoint_results(
    index: TraceOccurrenceIndex,
    checkpoint: AtomicCheckpointManifest,
) -> tuple[dict[str, Any], ...]:
    return tuple(
        checkpoint.load_group(key)
        for key in index.group_keys
        if checkpoint.is_complete(key)
    )


def _scientific_result_map(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    mapped: dict[str, object] = {}
    for item in results:
        key = GroupKey(
            int(item["group"]["layer"]),
            str(item["group"]["projection"]),
            int(item["group"]["expert"]),
        )
        mapped[key.checkpoint_key] = {
            name: value
            for name, value in item.items()
            if name != "resource_usage"
        }
    return mapped


def _aggregate_candidates(
    by_codec: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, object]]:
    accumulators: dict[
        tuple[str, str, int, int, str], dict[str, Any]
    ] = {}
    for codec, groups in by_codec.items():
        for group in groups:
            projection = str(group["group"]["projection"])
            for occurrence in group["occurrences"]:
                for item in occurrence["rank_results"]["configurations"]:
                    key = (
                        codec,
                        str(item["basis_method"]),
                        int(item["rank"]),
                        int(item["coefficient_precision"]),
                        str(item["target_dtype"]),
                    )
                    aggregate = accumulators.setdefault(
                        key,
                        {
                            "codec": codec,
                            "basis_method": key[1],
                            "rank": key[2],
                            "coefficient_precision": key[3],
                            "target_dtype": key[4],
                            "occurrences": 0,
                            "rows": 0,
                            "rows_unresolved": 0,
                            "complete_vectors": 0,
                            "soundness_failures": 0,
                            "total_repair_bytes": 0,
                            "complete_residual_bytes": 0,
                            "basis_bytes": 0,
                            "coefficient_payload_bytes": 0,
                            "coefficient_scale_bytes": 0,
                            "radius_bytes": 0,
                            "selector_bytes": 0,
                            "mask_bytes": 0,
                            "index_bytes": 0,
                            "header_bytes": 0,
                            "alignment_bytes": 0,
                            "padding_bytes": 0,
                            "fallback_logical_bytes": 0,
                            "fallback_packed_bytes": 0,
                            "fallback_contiguous_span_bytes": 0,
                            "fallback_page_rounded_bytes": 0,
                            "projection_occurrences": {
                                projection: 0 for projection in PROJECTIONS
                            },
                        },
                    )
                    aggregate["occurrences"] += 1
                    aggregate["projection_occurrences"][projection] += 1
                    aggregate["rows"] += int(item["rows"])
                    aggregate["rows_unresolved"] += int(
                        item["rows_unresolved"]
                    )
                    aggregate["complete_vectors"] += int(
                        bool(item["complete_vector_sealed"])
                    )
                    aggregate["soundness_failures"] += int(
                        item["soundness_failures"]
                    )
                    aggregate["total_repair_bytes"] += int(
                        item["total_repair_bytes"]
                    )
                    complete = item["complete_residual"]
                    aggregate["complete_residual_bytes"] += int(
                        complete["requested_aligned_bytes"]
                    )
                    fallback = item["fallback"]
                    aggregate["fallback_logical_bytes"] += int(
                        fallback["logical_packed_bytes"]
                    )
                    aggregate["fallback_packed_bytes"] += int(
                        fallback["actual_packed_payload_bytes"]
                    )
                    aggregate["fallback_contiguous_span_bytes"] += int(
                        fallback["contiguous_span_bytes"]
                    )
                    aggregate["fallback_page_rounded_bytes"] += int(
                        fallback["page_rounded_bytes"]
                    )
                    metadata = item["metadata"]
                    components = {
                        component["name"]: component
                        for component in metadata["components"]
                    }
                    aggregate["basis_bytes"] += int(
                        components["basis"]["payload_bytes"]
                    )
                    aggregate["coefficient_payload_bytes"] += int(
                        components["coefficients"]["payload_bytes"]
                    )
                    aggregate["coefficient_scale_bytes"] += int(
                        components["coefficient_row_scales"]["payload_bytes"]
                    )
                    aggregate["radius_bytes"] += int(
                        components["row_radii"]["payload_bytes"]
                    )
                    aggregate["selector_bytes"] += int(
                        components["selector"]["payload_bytes"]
                    )
                    aggregate["mask_bytes"] += int(
                        components["row_mask"]["payload_bytes"]
                    )
                    aggregate["index_bytes"] += int(
                        components["row_indices"]["payload_bytes"]
                    )
                    aggregate["header_bytes"] += int(
                        components["header"]["payload_bytes"]
                    )
                    aggregate["alignment_bytes"] += int(
                        metadata["inter_component_padding_bytes"]
                    ) + int(fallback["alignment_padding_bytes"])
                    aggregate["padding_bytes"] += int(
                        metadata["final_padding_bytes"]
                    )

    candidates: list[dict[str, object]] = []
    for key in sorted(accumulators):
        item = accumulators[key]
        rows = int(item["rows"])
        occurrences = int(item["occurrences"])
        complete_bytes = int(item["complete_residual_bytes"])
        total_bytes = int(item["total_repair_bytes"])
        item["sealed_fraction"] = (
            1.0 - int(item["rows_unresolved"]) / rows if rows else 0.0
        )
        item["complete_vector_seal_fraction"] = (
            int(item["complete_vectors"]) / occurrences
            if occurrences
            else 0.0
        )
        item["bytes_per_occurrence"] = (
            total_bytes / occurrences if occurrences else 0.0
        )
        item["byte_reduction_fraction"] = (
            1.0 - total_bytes / complete_bytes if complete_bytes else 0.0
        )
        candidates.append(item)
    for candidate in candidates:
        candidate["pareto_optimal"] = not any(
            other is not candidate
            and float(other["sealed_fraction"])
            >= float(candidate["sealed_fraction"])
            and int(other["total_repair_bytes"])
            <= int(candidate["total_repair_bytes"])
            and (
                float(other["sealed_fraction"])
                > float(candidate["sealed_fraction"])
                or int(other["total_repair_bytes"])
                < int(candidate["total_repair_bytes"])
            )
            for other in candidates
        )
    return candidates


def _candidate_key(item: Mapping[str, object]) -> tuple[object, ...]:
    return (
        int(item["soundness_failures"]) != 0,
        float(item["bytes_per_occurrence"]),
        -float(item["sealed_fraction"]),
        int(item["rank"]),
        str(item["codec"]),
        str(item["basis_method"]),
        int(item["coefficient_precision"]),
    )


def _select_operating_point(
    run_dir: Path,
    candidates: Sequence[Mapping[str, object]],
    *,
    audit_hook: AuditHook | None,
) -> dict[str, object]:
    if not candidates:
        raise PilotPreflightError("validation produced no operating points")
    total_failures = sum(
        int(candidate["soundness_failures"]) for candidate in candidates
    )
    if total_failures:
        raise PilotSoundnessError(
            f"validation recorded {total_failures} soundness failures"
        )
    selected = min(candidates, key=_candidate_key)
    chosen = {
        key: selected[key]
        for key in (
            "codec",
            "basis_method",
            "rank",
            "coefficient_precision",
            "target_dtype",
            "sealed_fraction",
            "complete_vector_seal_fraction",
            "bytes_per_occurrence",
            "byte_reduction_fraction",
        )
    }
    payload = {
        "schema": "rankbounds-validation-operating-point-v1",
        "selection_source_split": "validation",
        "test_observations_accessed_before_selection": 0,
        "selection_policy": (
            "minimum total declared metadata plus exact-row fallback bytes "
            "per occurrence"
        ),
        "candidate_count": len(candidates),
        "candidates_sha256": _sha256_json(list(candidates)),
        "chosen": chosen,
    }
    path = run_dir / "checkpoints" / "operating_point.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise PilotPreflightError(
                "saved operating point differs from validation recomputation"
            )
    else:
        _atomic_write_json(path, payload)
    if audit_hook is not None:
        audit_hook("operating_point_selected", dict(chosen))
    return payload


def _result_failures(
    groups: Sequence[Mapping[str, Any]],
) -> int:
    total = 0
    for group in groups:
        for occurrence in group["occurrences"]:
            for item in occurrence["rank_results"]["configurations"]:
                total += int(item["soundness_failures"])
    return total


def _resource_summary(
    groups: Iterable[Mapping[str, Any]],
) -> dict[str, object]:
    peak_working_set: int | None = None
    peak_commit: int | None = None
    minimum_available: int | None = None
    read_bytes = 0
    write_bytes = 0
    page_faults = 0
    elapsed = 0.0
    measured_groups = 0
    for group in groups:
        usage = group.get("resource_usage")
        if not isinstance(usage, Mapping):
            continue
        measured_groups += 1
        after = usage["after"]
        delta = usage["delta"]
        for name, current in (
            ("peak_working_set", after.get("peak_working_set_bytes")),
            ("peak_commit", after.get("peak_committed_virtual_bytes")),
        ):
            if current is None:
                continue
            if name == "peak_working_set":
                peak_working_set = max(
                    peak_working_set or 0, int(current)
                )
            else:
                peak_commit = max(peak_commit or 0, int(current))
        available = after.get("system_available_bytes")
        if available is not None:
            minimum_available = (
                int(available)
                if minimum_available is None
                else min(minimum_available, int(available))
            )
        if delta.get("process_io_read_bytes") is not None:
            read_bytes += max(0, int(delta["process_io_read_bytes"]))
        if delta.get("process_io_write_bytes") is not None:
            write_bytes += max(0, int(delta["process_io_write_bytes"]))
        if delta.get("page_faults") is not None:
            page_faults += max(0, int(delta["page_faults"]))
        elapsed += float(delta["elapsed_seconds"])
    return {
        "groups_measured": measured_groups,
        "peak_working_set_bytes": peak_working_set,
        "peak_committed_virtual_bytes": peak_commit,
        "minimum_system_available_bytes": minimum_available,
        "observed_process_io_read_bytes": read_bytes,
        "observed_process_io_write_bytes": write_bytes,
        "page_faults": page_faults,
        "elapsed_seconds": elapsed,
        "timing_label": "low_memory_nvme_experiment_timing",
        "io_note": (
            "OS process transfer counters; not asserted to be physical NVMe "
            "bytes and not a PCIe estimate"
        ),
    }


def _common_table_keys(
    *,
    resolved: Mapping[str, object],
    preflight: PilotPreflight,
    split: str,
    codec: str,
    basis_method: str,
    rank: int,
    precision: int,
    target: str,
) -> dict[str, object]:
    return {
        "run_id": resolved["run_id"],
        "model_sha256": preflight.model_sha256,
        "trace_manifest_sha256": preflight.compact_manifest_sha256,
        "split": split,
        "evidence_grade": preflight.evidence_grade,
        "codec": codec,
        "basis_method": basis_method,
        "rank": rank,
        "coefficient_precision": precision,
        "target_dtype": target,
    }


def _trace_coverage_rows(
    dataset: TraceDataset,
    *,
    preflight: PilotPreflight,
    resolved: Mapping[str, object],
) -> list[dict[str, object]]:
    accumulators: dict[tuple[str, str], dict[str, Any]] = {}
    active = int(preflight.geometry["experts_per_token"])
    expert_count = int(preflight.geometry["experts"])
    for arrays in dataset.iter_shards():
        records = len(arrays["layer"])
        for row in range(records):
            sequence = _trace_text(arrays["sequence_id"][row])
            split = preflight.split_by_sequence[sequence]
            domain = _trace_text(arrays["prompt_domain"][row])
            item = accumulators.setdefault(
                (split, domain),
                {
                    "sequences": set(),
                    "tokens": set(),
                    "records": 0,
                    "experts": set(),
                    "expert_occurrences": 0,
                    "contexts": [],
                    "layers_by_token": {},
                },
            )
            token = int(arrays["token_position"][row])
            token_key = (sequence, token)
            item["sequences"].add(sequence)
            item["tokens"].add(token_key)
            item["records"] += 1
            item["contexts"].append(int(arrays["context_length"][row]))
            selected = tuple(map(int, arrays["selected_experts"][row]))
            item["experts"].update(selected)
            item["expert_occurrences"] += len(selected)
            item["layers_by_token"].setdefault(token_key, set()).add(
                int(arrays["layer"][row])
            )
    rows: list[dict[str, object]] = []
    expected_layers = set(range(int(preflight.geometry["layers"])))
    for (split, domain), item in sorted(accumulators.items()):
        contexts = np.asarray(item["contexts"], dtype=np.int64)
        row = _common_table_keys(
            resolved=resolved,
            preflight=preflight,
            split=split,
            codec="not_applicable",
            basis_method="not_applicable",
            rank=0,
            precision=64,
            target=str(resolved["target_dtype"]),
        )
        row.update(
            {
                "prompt_domain": domain,
                "sequences": len(item["sequences"]),
                "committed_tokens": len(item["tokens"]),
                "token_layer_records": item["records"],
                "expert_occurrences": item["expert_occurrences"],
                "distinct_experts": len(item["experts"]),
                "expert_coverage_fraction": (
                    len(item["experts"]) / expert_count
                ),
                "context_min": int(np.min(contexts)),
                "context_p50": float(np.percentile(contexts, 50)),
                "context_max": int(np.max(contexts)),
                "finite_fraction": preflight.compact.finite_fraction,
                "all_40_layers": all(
                    layers == expected_layers
                    for layers in item["layers_by_token"].values()
                ),
                "all_8_selected_experts": all(
                    active == 8
                    and item["expert_occurrences"]
                    // max(item["records"], 1)
                    == 8
                    for _ in (0,)
                ),
            }
        )
        rows.append(row)
    return rows


def _traffic_rows(
    candidates: Sequence[Mapping[str, object]],
    *,
    split: str,
    preflight: PilotPreflight,
    resolved: Mapping[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in candidates:
        row = _common_table_keys(
            resolved=resolved,
            preflight=preflight,
            split=split,
            codec=str(item["codec"]),
            basis_method=str(item["basis_method"]),
            rank=int(item["rank"]),
            precision=int(item["coefficient_precision"]),
            target=str(item["target_dtype"]),
        )
        row.update(
            {
                "prompt_domain": "all",
                "projection": "all_routed_projections",
                "residency_scenario": "all_metadata_streamed_cold",
                "occurrences": item["occurrences"],
                "sealed_fraction": item["sealed_fraction"],
                "basis_bytes": item["basis_bytes"],
                "coefficient_payload_bytes": (
                    item["coefficient_payload_bytes"]
                ),
                "coefficient_scale_bytes": (
                    item["coefficient_scale_bytes"]
                ),
                "radius_bytes": item["radius_bytes"],
                "selector_bytes": item["selector_bytes"],
                "mask_bytes": item["mask_bytes"],
                "index_bytes": item["index_bytes"],
                "header_bytes": item["header_bytes"],
                "alignment_bytes": item["alignment_bytes"],
                "padding_bytes": item["padding_bytes"],
                "exact_residual_logical_bytes": (
                    item["fallback_logical_bytes"]
                ),
                "exact_residual_packed_bytes": (
                    item["fallback_packed_bytes"]
                ),
                "exact_residual_contiguous_span_bytes": (
                    item["fallback_contiguous_span_bytes"]
                ),
                "exact_residual_page_rounded_bytes": (
                    item["fallback_page_rounded_bytes"]
                ),
                "total_repair_bytes": item["total_repair_bytes"],
                "complete_residual_bytes": item["complete_residual_bytes"],
                "byte_reduction_fraction": item["byte_reduction_fraction"],
                "pareto_optimal": item["pareto_optimal"],
            }
        )
        rows.append(row)
    return rows


def _soundness_and_failure_rows(
    by_split_codec: Mapping[
        tuple[str, str], Sequence[Mapping[str, Any]]
    ],
    *,
    preflight: PilotPreflight,
    resolved: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    audits: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for (split, codec), groups in sorted(by_split_codec.items()):
        for group in groups:
            layer = int(group["group"]["layer"])
            expert = int(group["group"]["expert"])
            projection = str(group["group"]["projection"])
            aggregate: dict[tuple[str, int, int, str], dict[str, int]] = {}
            for occurrence in group["occurrences"]:
                for item in occurrence["rank_results"]["configurations"]:
                    configuration = (
                        str(item["basis_method"]),
                        int(item["rank"]),
                        int(item["coefficient_precision"]),
                        str(item["target_dtype"]),
                    )
                    checks = aggregate.setdefault(
                        configuration,
                        {
                            "cauchy_schwarz_interval": 0,
                            "sealed_value_matches_reference": 0,
                            "exact_row_fallback_matches_reference": 0,
                            "tail_radius_monotonic": 0,
                            "q8_w0_residual_reconstruction": 0,
                            "rows": 0,
                        },
                    )
                    checks["rows"] += int(item["rows"])
                    checks["cauchy_schwarz_interval"] += int(
                        item["interval_failures"]
                    )
                    checks["sealed_value_matches_reference"] += int(
                        item["sealed_failures"]
                    )
                    checks["exact_row_fallback_matches_reference"] += int(
                        item["fallback_failures"]
                    )
                    checks["tail_radius_monotonic"] += int(
                        item["tail_monotonicity_failures"]
                    )
                    checks["q8_w0_residual_reconstruction"] += int(
                        item["reconstruction_failures"]
                    )
                    for failure in item["failures"]:
                        common = _common_table_keys(
                            resolved=resolved,
                            preflight=preflight,
                            split=split,
                            codec=codec,
                            basis_method=str(item["basis_method"]),
                            rank=int(item["rank"]),
                            precision=int(item["coefficient_precision"]),
                            target=str(item["target_dtype"]),
                        )
                        common.update(
                            {
                                name: failure[name]
                                for name in (
                                    "sequence_id",
                                    "token_position",
                                    "context_length",
                                    "layer",
                                    "expert",
                                    "projection",
                                    "selector",
                                    "row_index",
                                    "w0_hash",
                                    "residual_hash",
                                    "activation_hash",
                                    "centre",
                                    "radius",
                                    "lower_endpoint",
                                    "upper_endpoint",
                                    "exact_reference",
                                    "rounded_reference",
                                    "sealed_prediction",
                                    "coefficient_error",
                                    "residual_tail_error",
                                    "arithmetic_error",
                                    "backend_error",
                                )
                            }
                        )
                        common["reproduction_path"] = (
                            "checkpoint group JSON; check="
                            + str(failure["check_name"])
                        )
                        failures.append(common)
            for configuration, checks in sorted(aggregate.items()):
                method, rank, precision, target = configuration
                for check_name in (
                    "cauchy_schwarz_interval",
                    "sealed_value_matches_reference",
                    "exact_row_fallback_matches_reference",
                    "tail_radius_monotonic",
                    "q8_w0_residual_reconstruction",
                ):
                    common = _common_table_keys(
                        resolved=resolved,
                        preflight=preflight,
                        split=split,
                        codec=codec,
                        basis_method=method,
                        rank=rank,
                        precision=precision,
                        target=target,
                    )
                    count = int(checks[check_name])
                    common.update(
                        {
                            "sequence_id": "ALL_IN_GROUP",
                            "token_position": -1,
                            "context_length": -1,
                            "layer": layer,
                            "expert": expert,
                            "projection": projection,
                            "check_name": check_name,
                            "checks": checks["rows"],
                            "failures": count,
                            "status": "pass" if count == 0 else "fail",
                        }
                    )
                    audits.append(common)
    return audits, failures


def _resume_rows(
    checkpoints: Mapping[tuple[str, str], AtomicCheckpointManifest],
    *,
    preflight: PilotPreflight,
    resolved: Mapping[str, object],
    selected: Mapping[str, object] | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (split, codec), checkpoint in sorted(checkpoints.items()):
        raw = json.loads(checkpoint.path.read_text(encoding="utf-8"))
        for checkpoint_key, entry in sorted(raw["completed"].items()):
            key = GroupKey(
                int(entry["layer"]),
                str(entry["projection"]),
                int(entry["expert"]),
            )
            common = _common_table_keys(
                resolved=resolved,
                preflight=preflight,
                split=split,
                codec=codec,
                basis_method=(
                    str(selected["basis_method"])
                    if selected is not None and split == "test"
                    else "multiple_validation_candidates"
                ),
                rank=(
                    int(selected["rank"])
                    if selected is not None and split == "test"
                    else -1
                ),
                precision=(
                    int(selected["coefficient_precision"])
                    if selected is not None and split == "test"
                    else -1
                ),
                target=str(resolved["target_dtype"]),
            )
            result = checkpoint.load_group(key)
            peak = result.get("resource_usage", {}).get("after", {}).get(
                "peak_working_set_bytes"
            )
            common.update(
                {
                    "layer": key.layer,
                    "projection": key.projection,
                    "expert": key.expert,
                    "checkpoint_key": checkpoint_key,
                    "status": "complete",
                    "started_utc": "",
                    "completed_utc": "",
                    "result_sha256": entry["sha256"],
                    "peak_memory_bytes": "" if peak is None else peak,
                    "attempts": 1,
                }
            )
            rows.append(common)
    return rows


def _write_study_outputs(
    *,
    run_dir: Path,
    compact_dataset: TraceDataset,
    preflight: PilotPreflight,
    resolved: Mapping[str, object],
    validation_candidates: Sequence[Mapping[str, object]],
    test_candidates: Sequence[Mapping[str, object]],
    by_split_codec: Mapping[
        tuple[str, str], Sequence[Mapping[str, Any]]
    ],
    checkpoints: Mapping[tuple[str, str], AtomicCheckpointManifest],
    selected: Mapping[str, object] | None,
) -> None:
    tables = run_dir / "tables"
    write_study_rows(
        tables / "trace_coverage.csv",
        _trace_coverage_rows(
            compact_dataset,
            preflight=preflight,
            resolved=resolved,
        ),
    )
    write_study_rows(
        tables / "traffic_pareto.csv",
        [
            *_traffic_rows(
                validation_candidates,
                split="validation",
                preflight=preflight,
                resolved=resolved,
            ),
            *_traffic_rows(
                test_candidates,
                split="test",
                preflight=preflight,
                resolved=resolved,
            ),
        ],
    )
    audits, failures = _soundness_and_failure_rows(
        by_split_codec,
        preflight=preflight,
        resolved=resolved,
    )
    write_study_rows(tables / "soundness_audit.csv", audits)
    write_study_rows(tables / "failure_reproductions.csv", failures)
    write_study_rows(
        tables / "resume_manifest.csv",
        _resume_rows(
            checkpoints,
            preflight=preflight,
            resolved=resolved,
            selected=selected,
        ),
    )


def _summary_report(
    *,
    resolved: Mapping[str, object],
    preflight: PilotPreflight,
    status: str,
    validation_complete: bool,
    test_complete: bool,
    selection: Mapping[str, object] | None,
    validation_candidates: Sequence[Mapping[str, object]],
    test_candidates: Sequence[Mapping[str, object]],
    soundness_failures: int,
    resources: Mapping[str, object],
    scientific_sha256: str | None,
    resume_command: str | None,
) -> dict[str, object]:
    genuine = resolved["source_kind"] == GENUINE_SOURCE
    eligible = bool(
        genuine
        and validation_complete
        and test_complete
        and soundness_failures == 0
    )
    return {
        "schema": "rankbounds-nvme-sealing-pilot-summary-v1",
        "run_id": resolved["run_id"],
        "status": status,
        "complete": validation_complete and test_complete,
        "source_kind": resolved["source_kind"],
        "evidence_grade": preflight.evidence_grade,
        "synthetic_fixture": not genuine,
        "genuine_qwen_efficacy_result": eligible,
        "efficacy_claim_allowed": eligible,
        "model_sha256": preflight.model_sha256,
        "model_sha256_verified": True,
        "compact_trace": asdict(preflight.compact),
        "calibration_trace": asdict(preflight.calibration),
        "all_declared_layers_captured": (
            len(preflight.compact.layers)
            == int(preflight.geometry["layers"])
        ),
        "all_selected_experts_per_record_captured": True,
        "basis_training_sequences": sorted(
            sequence
            for sequence in preflight.compact_sequences
            if preflight.split_by_sequence[sequence] == "train"
        ),
        "validation_sequences": sorted(
            sequence
            for sequence in preflight.compact_sequences
            if preflight.split_by_sequence[sequence] == "validation"
        ),
        "test_sequences": sorted(
            sequence
            for sequence in preflight.compact_sequences
            if preflight.split_by_sequence[sequence] == "test"
        ),
        "validation_complete": validation_complete,
        "test_finalized_after_validation_selection": test_complete,
        "selection": selection,
        "validation_candidate_count": len(validation_candidates),
        "test_candidate_count": len(test_candidates),
        "soundness_failures": soundness_failures,
        "resource_usage": dict(resources),
        "scientific_result_sha256": scientific_sha256,
        "resume_command": resume_command,
        "primary_verdict": (
            "SCIENTIFICALLY BLOCKED"
            if soundness_failures
            else (
                "NOT_APPLICABLE_SYNTHETIC_FIXTURE"
                if not genuine and test_complete
                else "PENDING_FULL_REPORT"
            )
        ),
        "integrity_note": (
            "Synthetic fixture outputs are workflow tests only and are not "
            "Qwen sealing evidence."
            if not genuine
            else (
                "This pilot is genuine_activation_nvme_screening, not "
                "production_backend_validated."
            )
        ),
    }


def _write_human_status(
    run_dir: Path,
    summary: Mapping[str, object],
) -> None:
    status_lines = [
        "# Sealing pilot status",
        "",
        f"- Status: `{summary['status']}`",
        f"- Source kind: `{summary['source_kind']}`",
        f"- Evidence grade: `{summary['evidence_grade']}`",
        f"- Model SHA verified: `{summary['model_sha256_verified']}`",
        f"- Validation complete: `{summary['validation_complete']}`",
        (
            "- Test finalized after validation selection: "
            f"`{summary['test_finalized_after_validation_selection']}`"
        ),
        f"- Soundness failures: `{summary['soundness_failures']}`",
        (
            "- Genuine efficacy claim allowed: "
            f"`{summary['efficacy_claim_allowed']}`"
        ),
    ]
    if summary.get("resume_command"):
        status_lines.extend(
            ("", "Resume with:", "", f"```powershell\n{summary['resume_command']}\n```")
        )
    _atomic_write_text(
        run_dir / "STATUS.md", "\n".join(status_lines) + "\n"
    )

    selection = summary.get("selection")
    selected_text = (
        "No operating point has been selected."
        if not isinstance(selection, Mapping)
        else (
            "Validation selected: "
            f"`{selection['chosen']['codec']}` / "
            f"`{selection['chosen']['basis_method']}` / "
            f"rank `{selection['chosen']['rank']}` / "
            f"`{selection['chosen']['coefficient_precision']}`-bit "
            "coefficients."
        )
    )
    report = [
        "# Resumable flat-basis sealing pilot",
        "",
        selected_text,
        "",
        (
            f"Soundness failures recorded: "
            f"`{summary['soundness_failures']}`."
        ),
        "",
        (
            "The workflow trained activation bases only from whole training "
            "sequences, completed validation before committing an operating "
            "point, and only then admitted test occurrences."
        ),
        "",
        str(summary["integrity_note"]),
    ]
    _atomic_write_text(
        run_dir / "REPORT.md", "\n".join(report) + "\n"
    )


def _default_resume_command(config: PilotConfig) -> str:
    if config.resume_command:
        return config.resume_command
    return (
        "python -m rankbounds_nvme.cli run-sealing-pilot "
        f'--model "{_safe_resolve(config.model_path)}" '
        f'--manifest "{_safe_resolve(config.compact_manifest)}" '
        "--calibration-manifest "
        f'"{_safe_resolve(config.calibration_manifest)}" '
        f'--output "{_safe_resolve(config.run_dir)}"'
    )


def run_sealing_pilot(
    config: PilotConfig,
    *,
    residual_gram_provider: ResidualGramProvider | None = None,
    group_loader_factory: GroupLoaderFactory | None = None,
    resource_sampler: ResourceSampler | None = None,
    audit_hook: AuditHook | None = None,
    max_new_groups: int | None = None,
) -> PilotRunResult:
    """Run or resume the validation-selected, held-out sealing pilot.

    ``max_new_groups`` is an operational test/resume control and is not part of
    the scientific fingerprint.  A finite value stops only at an atomic group
    boundary.  Custom weight loaders are accepted only for explicitly
    synthetic workflow fixtures.
    """

    geometry, expected_model_sha = _validate_config(config)
    resolved = _resolved_config(
        config,
        geometry=geometry,
        expected_model_sha256=expected_model_sha,
    )
    run_dir = _prepare_run_directory(config, resolved)
    resume_command = _default_resume_command(config)
    if max_new_groups is not None and max_new_groups < 0:
        raise ValueError("max_new_groups must be nonnegative")
    if config.source_kind == GENUINE_SOURCE and group_loader_factory is not None:
        raise PilotPreflightError(
            "genuine runs must use the authoritative read-only Q8Store loader"
        )

    try:
        preflight = preflight_sealing_pilot(config)
    except Exception as exc:
        blocked = {
            "schema": "rankbounds-nvme-sealing-pilot-summary-v1",
            "run_id": resolved["run_id"],
            "status": "preflight_blocked",
            "complete": False,
            "source_kind": resolved["source_kind"],
            "evidence_grade": resolved["evidence_grade"],
            "model_sha256_verified": False,
            "validation_complete": False,
            "test_finalized_after_validation_selection": False,
            "soundness_failures": 0,
            "efficacy_claim_allowed": False,
            "integrity_note": (
                "Preflight failed before any scientific evaluation."
            ),
            "error": f"{type(exc).__name__}: {exc}",
            "resume_command": None,
            "primary_verdict": "SCIENTIFICALLY BLOCKED",
        }
        _atomic_write_json(run_dir / "summary.json", blocked)
        _write_human_status(run_dir, blocked)
        raise

    _write_provenance(run_dir, config, preflight)
    compact_dataset = TraceDataset.open(
        config.compact_manifest,
        expected_model_sha256=preflight.model_sha256,
        expected_geometry=preflight.geometry,
        allow_legacy_v1=False,
    )
    full_index = _build_or_load_index(
        compact_dataset,
        run_dir / "checkpoints" / "trace_occurrence_index.json",
        expected_manifest_sha256=preflight.compact_manifest_sha256,
    )
    validation_ids = {
        sequence
        for sequence in preflight.compact_sequences
        if preflight.split_by_sequence[sequence] == "validation"
    }
    test_ids = {
        sequence
        for sequence in preflight.compact_sequences
        if preflight.split_by_sequence[sequence] == "test"
    }
    validation_index = _filter_index(full_index, validation_ids)
    test_index = _filter_index(full_index, test_ids)
    if not validation_index.group_count or not test_index.group_count:
        raise PilotPreflightError(
            "validation and test occurrence indexes must both be nonempty"
        )

    store: Q8Store | None = None
    if config.source_kind == GENUINE_SOURCE:
        store = Q8Store(config.model_path)
        if residual_gram_provider is None and (
            {"residual_svd", "joint_greedy"} & set(config.basis_methods)
        ):
            residual_gram_provider = _default_residual_provider(
                store,
                expert_count=int(preflight.geometry["experts"]),
                model_sha256=preflight.model_sha256,
                seed=config.seed,
                sample_rows=config.residual_basis_sample_rows,
            )
    elif group_loader_factory is None:
        raise PilotPreflightError(
            "synthetic fixtures require an explicit synthetic group loader"
        )

    basis_checkpoints = _ensure_bases(
        run_dir=run_dir,
        config=config,
        preflight=preflight,
        compact_dataset=compact_dataset,
        residual_provider=residual_gram_provider,
        audit_hook=audit_hook,
    )
    basis_hashes = sorted(
        checkpoint.sha256 for checkpoint in basis_checkpoints.values()
    )
    memory_guard = MemoryGuard(
        working_set_budget_bytes=config.working_set_budget_bytes,
        minimum_system_available_bytes=config.minimum_system_available_bytes,
        maximum_page_faults_per_group=(
            config.maximum_page_faults_per_group
        ),
    )
    remaining = max_new_groups
    checkpoints: dict[
        tuple[str, str], AtomicCheckpointManifest
    ] = {}
    result_groups: dict[
        tuple[str, str], tuple[dict[str, Any], ...]
    ] = {}
    validation_complete = True
    resource_stop: ResourceBudgetExceeded | None = None

    for codec in config.codecs:
        fingerprint = _sha256_json(
            {
                "phase": "validation",
                "model_sha256": preflight.model_sha256,
                "trace_manifest_sha256": preflight.compact_manifest_sha256,
                "codec": codec,
                "basis_hashes": basis_hashes,
                "methods": list(config.basis_methods),
                "ranks": list(config.ranks),
                "precisions": list(config.coefficient_precisions),
                "target": np.dtype(config.target_dtype).name,
                "evaluator": BOUND_EVALUATOR_ID,
            }
        )
        checkpoint = AtomicCheckpointManifest(
            run_dir / "checkpoints" / f"validation_{codec}.json",
            run_fingerprint=fingerprint,
        )
        checkpoints[("validation", codec)] = checkpoint
        loader = (
            q8_group_loader(store, codec=codec)
            if store is not None
            else group_loader_factory(codec)  # type: ignore[misc]
        )
        evaluator = _FlatOccurrenceEvaluator(
            phase="validation",
            codec=codec,
            methods=config.basis_methods,
            precisions=config.coefficient_precisions,
            checkpoints=basis_checkpoints,
            target=config.target_dtype,
            metadata_alignment=config.metadata_alignment,
            residual_row_alignment=config.residual_row_alignment,
            audit_hook=audit_hook,
        )
        try:
            evaluation: EvaluationRun = run_out_of_core_evaluation(
                index=validation_index,
                ranks=config.ranks,
                checkpoint=checkpoint,
                group_loader=loader,
                evaluator=evaluator,
                memory_guard=memory_guard,
                resource_sampler=resource_sampler,
                resume_command=resume_command,
                max_new_groups=remaining,
            )
        except ResourceBudgetExceeded as exc:
            resource_stop = exc
            validation_complete = False
            result_groups[("validation", codec)] = _checkpoint_results(
                validation_index, checkpoint
            )
            break
        result_groups[("validation", codec)] = _checkpoint_results(
            validation_index, checkpoint
        )
        if remaining is not None:
            remaining -= evaluation.newly_completed_groups
        if not evaluation.complete:
            validation_complete = False
            break

    validation_by_codec = {
        codec: result_groups.get(("validation", codec), ())
        for codec in config.codecs
    }
    validation_candidates = _aggregate_candidates(validation_by_codec)
    selection_payload: dict[str, object] | None = None
    test_candidates: list[dict[str, object]] = []
    test_complete = False
    status = "validation_incomplete"
    selected: Mapping[str, object] | None = None

    if validation_complete:
        validation_failures = sum(
            _result_failures(groups)
            for groups in validation_by_codec.values()
        )
        if validation_failures:
            status = "scientifically_blocked"
        else:
            selection_payload = _select_operating_point(
                run_dir,
                validation_candidates,
                audit_hook=audit_hook,
            )
            selected = selection_payload["chosen"]  # type: ignore[assignment]
            selected_codec = str(selected["codec"])
            selected_precision = int(selected["coefficient_precision"])
            test_diagnostic_precisions = tuple(
                dict.fromkeys((selected_precision, 64))
            )
            fingerprint = _sha256_json(
                {
                    "phase": "test",
                    "model_sha256": preflight.model_sha256,
                    "trace_manifest_sha256": preflight.compact_manifest_sha256,
                    "selection_sha256": _sha256_json(selection_payload),
                    "basis_hashes": basis_hashes,
                    "evaluator": BOUND_EVALUATOR_ID,
                    "seal_deficit_diagnostic": (
                        SEAL_DEFICIT_DIAGNOSTIC_ID
                    ),
                    "diagnostic_ranks": list(config.ranks),
                    "diagnostic_precisions": list(
                        test_diagnostic_precisions
                    ),
                    "used_for_selection": False,
                }
            )
            test_checkpoint = AtomicCheckpointManifest(
                run_dir
                / "checkpoints"
                / f"test_selected_{selected_codec}.json",
                run_fingerprint=fingerprint,
            )
            checkpoints[("test", selected_codec)] = test_checkpoint
            loader = (
                q8_group_loader(store, codec=selected_codec)
                if store is not None
                else group_loader_factory(selected_codec)  # type: ignore[misc]
            )
            evaluator = _FlatOccurrenceEvaluator(
                phase="test",
                codec=selected_codec,
                methods=(str(selected["basis_method"]),),
                precisions=test_diagnostic_precisions,
                checkpoints=basis_checkpoints,
                target=str(selected["target_dtype"]),
                metadata_alignment=config.metadata_alignment,
                residual_row_alignment=config.residual_row_alignment,
                audit_hook=audit_hook,
            )
            try:
                evaluation = run_out_of_core_evaluation(
                    index=test_index,
                    ranks=config.ranks,
                    checkpoint=test_checkpoint,
                    group_loader=loader,
                    evaluator=evaluator,
                    memory_guard=memory_guard,
                    resource_sampler=resource_sampler,
                    resume_command=resume_command,
                    max_new_groups=remaining,
                )
            except ResourceBudgetExceeded as exc:
                resource_stop = exc
                evaluation = None
            result_groups[("test", selected_codec)] = _checkpoint_results(
                test_index, test_checkpoint
            )
            test_complete = bool(evaluation and evaluation.complete)
            test_candidates = _aggregate_candidates(
                {
                    selected_codec: result_groups[
                        ("test", selected_codec)
                    ]
                }
            )
            if test_complete:
                test_failures = _result_failures(
                    result_groups[("test", selected_codec)]
                )
                status = (
                    "scientifically_blocked"
                    if test_failures
                    else (
                        "synthetic_fixture_complete"
                        if config.source_kind == SYNTHETIC_SOURCE
                        else "held_out_test_complete"
                    )
                )
            else:
                status = "test_incomplete"

    all_groups = [
        group
        for groups in result_groups.values()
        for group in groups
    ]
    soundness_failures = sum(
        _result_failures(groups) for groups in result_groups.values()
    )
    if soundness_failures:
        status = "scientifically_blocked"
    resources = _resource_summary(all_groups)
    scientific_payload = {
        "selection": selection_payload,
        "validation": {
            codec: _scientific_result_map(groups)
            for codec, groups in validation_by_codec.items()
        },
        "test": {
            codec: _scientific_result_map(groups)
            for (split, codec), groups in result_groups.items()
            if split == "test"
        },
    }
    scientific_sha = (
        _sha256_json(scientific_payload)
        if validation_complete and test_complete and not soundness_failures
        else None
    )
    effective_resume = (
        None
        if soundness_failures or (validation_complete and test_complete)
        else (
            resource_stop.resume_command
            if resource_stop is not None and resource_stop.resume_command
            else resume_command
        )
    )
    summary = _summary_report(
        resolved=resolved,
        preflight=preflight,
        status=status,
        validation_complete=validation_complete,
        test_complete=test_complete,
        selection=selection_payload,
        validation_candidates=validation_candidates,
        test_candidates=test_candidates,
        soundness_failures=soundness_failures,
        resources=resources,
        scientific_sha256=scientific_sha,
        resume_command=effective_resume,
    )
    summary["held_out_rank_diagnostic"] = {
        "schema": "rankbounds-held-out-rank-diagnostic-v1",
        "used_for_operating_point_selection": False,
        "selection_fixed_before_test": selection_payload is not None,
        "basis_method": (
            None if selected is None else selected["basis_method"]
        ),
        "codec": None if selected is None else selected["codec"],
        "ranks": list(config.ranks),
        "coefficient_precisions": (
            []
            if selected is None
            else list(
                dict.fromkeys(
                    (
                        int(selected["coefficient_precision"]),
                        64,
                    )
                )
            )
        ),
        "seal_deficit_diagnostic": SEAL_DEFICIT_DIAGNOSTIC_ID,
    }
    _write_study_outputs(
        run_dir=run_dir,
        compact_dataset=compact_dataset,
        preflight=preflight,
        resolved=resolved,
        validation_candidates=validation_candidates,
        test_candidates=test_candidates,
        by_split_codec=result_groups,
        checkpoints=checkpoints,
        selected=selected,
    )
    _atomic_write_json(run_dir / "summary.json", summary)
    _write_human_status(run_dir, summary)
    return PilotRunResult(
        run_dir=run_dir,
        status=status,
        complete=bool(validation_complete and test_complete),
        summary=summary,
        resume_command=effective_resume,
    )


__all__ = [
    "ALLOWED_BASIS_METHODS",
    "GENUINE_EVIDENCE_GRADE",
    "GENUINE_SOURCE",
    "PilotConfig",
    "PilotPreflight",
    "PilotPreflightError",
    "PilotRunResult",
    "PilotSoundnessError",
    "ResidualGramArtifact",
    "SYNTHETIC_EVIDENCE_GRADE",
    "SYNTHETIC_SOURCE",
    "preflight_sealing_pilot",
    "run_sealing_pilot",
]
