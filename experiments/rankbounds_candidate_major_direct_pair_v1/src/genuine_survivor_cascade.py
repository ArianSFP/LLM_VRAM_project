"""Authenticated genuine survivor-only direct-D certificate cascade.

The deployable executor in this module accepts a deliberately sanitized token
record.  It cannot receive ``AuditToken``, a completed hidden correction, or
target logits.  Exact targets and continuous reference margins are attached
only by :func:`audit_token_output`, after every proof-stage decision has been
made.

The coarse complete-vocabulary scan is treated as an authenticated proposal
for the survivor set.  For each proposed survivor this runner constructs
static direct-D intervals from folded G rows and final-down expert residual
weights, then applies D4, signed sparse corrections, D6, and an
interval-complete direct-D endpoint fallback.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

# Import WORK_DIR modules before genuine_inputs adds immutable source trees to
# sys.path.  Several source experiments contain modules with generic names.
from candidate_major_builder import (
    D,
    V,
    W,
    build_direct_pair_chunk,
    candidate_seed,
)
from genuine_inputs import (
    AuditToken,
    DeploymentToken,
    audit_margin_interval,
    load_genuine_inputs,
)
from interval_dual_cache import EXPECTED_SHA256 as G_SHA
from interval_dual_cache import open_folded_g
from progressive_direct_d import (
    DirectDContainmentError,
    ProgressiveDirectDRow,
    ensure_deployable_inputs,
    build_nested_direct_d_row,
    outward_add_intervals,
    outward_interval_dot,
)
from sparse_direct_d import (
    SparseDirectDRecord,
    build_sparse_record,
    progressive_sparse_direct_d,
)
from vocabulary_scan import base_margin_interval


SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
PAGE_BYTES = 4096
DEFAULT_SPARSE_COUNTS = (4, 8, 16, 32)
DEFAULT_DIAGNOSTIC_SPARSE_COUNTS = (64, 128, 256, 512)
REQUIRED_COARSE_TABLES = (
    "full_vocabulary_scan.csv",
    "full_vocabulary_survivors.csv",
)
FORBIDDEN_TOKEN_FIELDS = frozenset(
    {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact_correction_hidden",
        "exact_final_residual_correction",
        "exact_scores",
        "exact_score_error",
        "exact_margin_from_candidate",
        "exact_target",
        "target",
        "target_logits",
    }
)


class CoarseAuthenticationError(RuntimeError):
    """The selected coarse run did not authenticate completely."""


class SurvivorCascadeError(RuntimeError):
    """A fail-closed survivor-cascade invariant was violated."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value: object) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _canonical_sha(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CoarseAuthenticationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise CoarseAuthenticationError(f"JSON root is not an object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as stream:
            return [dict(row) for row in csv.DictReader(stream)]
    except OSError as error:
        raise CoarseAuthenticationError(f"cannot read CSV: {path}") from error


def _bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise CoarseAuthenticationError(f"{name} is not Boolean: {value!r}")


def _sha(value: object, *, name: str) -> str:
    normalized = str(value).strip().lower()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise CoarseAuthenticationError(f"{name} is not a SHA-256 digest")
    return normalized


def _safe_run_id(value: str) -> str:
    result = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", result):
        raise ValueError("run ID contains unsafe path characters")
    return result


def _safe_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not result:
        raise ValueError("empty path component")
    return result


@dataclass(frozen=True)
class SanitizedDeploymentToken:
    split: str
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    activations: np.ndarray
    base_scores: np.ndarray
    base_error: np.ndarray

    def __post_init__(self) -> None:
        selected = np.array(self.selected_experts, dtype=np.int64, copy=True)
        weights = np.array(self.routing_weights, dtype=np.float64, copy=True)
        activations = np.array(self.activations, dtype=np.float64, copy=True)
        scores = np.array(self.base_scores, dtype=np.float64, copy=True)
        error = np.array(self.base_error, dtype=np.float64, copy=True)
        if self.split not in {"validation", "test"}:
            raise ValueError("survivor cascade token split must be validation or test")
        if selected.shape != (8,) or np.any(selected < 0) or np.any(selected >= 256):
            raise ValueError("selected expert geometry is invalid")
        if len(set(map(int, selected))) != 8:
            raise ValueError("selected experts must be distinct")
        if weights.shape != (8,) or activations.shape != (8, W):
            raise ValueError("route runtime geometry is invalid")
        if scores.shape != (V,) or error.shape != (V,) or np.any(error < 0.0):
            raise ValueError("base-score interval geometry is invalid")
        if not all(
            np.all(np.isfinite(value)) for value in (weights, activations, scores, error)
        ):
            raise ValueError("deployment token contains nonfinite values")
        if not 0 <= int(self.candidate) < V:
            raise ValueError("candidate is outside the vocabulary")
        _sha(self.trace_sha, name="trace_sha")
        for value in (selected, weights, activations, scores, error):
            value.flags.writeable = False
        object.__setattr__(self, "selected_experts", selected)
        object.__setattr__(self, "routing_weights", weights)
        object.__setattr__(self, "activations", activations)
        object.__setattr__(self, "base_scores", scores)
        object.__setattr__(self, "base_error", error)
        object.__setattr__(self, "position", int(self.position))
        object.__setattr__(self, "candidate", int(self.candidate))

    @property
    def key(self) -> tuple[str, int]:
        return self.sequence, self.position


def sanitize_deployment_token(token: DeploymentToken) -> SanitizedDeploymentToken:
    """Copy only the predeclared deployment fields into an immutable record."""

    try:
        source_fields = {field.name for field in fields(token)}
    except TypeError as error:
        raise TypeError("deployment token must be a dataclass instance") from error
    source_fields.update(getattr(token, "__dict__", {}).keys())
    ensure_deployable_inputs({name: None for name in source_fields})
    forbidden = sorted(source_fields.intersection(FORBIDDEN_TOKEN_FIELDS))
    if forbidden:
        raise SurvivorCascadeError(
            f"deployment token exposes forbidden fields: {', '.join(forbidden)}"
        )
    return SanitizedDeploymentToken(
        split=str(token.split),
        sequence=str(token.sequence),
        position=int(token.position),
        trace_sha=str(token.trace_sha),
        candidate=int(token.candidate),
        selected_experts=np.asarray(token.selected_experts),
        routing_weights=np.asarray(token.routing_weights),
        activations=np.asarray(token.activations),
        base_scores=np.asarray(token.base_scores),
        base_error=np.asarray(token.base_error),
    )


@dataclass(frozen=True)
class CoarseTokenSurvivors:
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    survivor_ids: tuple[int, ...]
    coarse_logical_bytes: int
    coarse_pages_4k: int
    survivor_checksum: str

    @property
    def key(self) -> tuple[str, int]:
        return self.sequence, self.position


@dataclass(frozen=True)
class AuthenticatedCoarseRun:
    run_id: str
    run_dir: Path
    source_commit: str
    model_sha: str
    folded_g_sha: str
    stage: str
    best_block_width: int
    selection: tuple[tuple[str, int], ...]
    tokens: tuple[CoarseTokenSurvivors, ...]
    summary_sha: str
    table_hashes: Mapping[str, str]
    source_tensor_hashes: Mapping[int, str]


def authenticate_coarse_run(work_dir: Path, run_id: str) -> AuthenticatedCoarseRun:
    """Authenticate a completed coarse scan and its exact survivor proposal."""

    selected_run = _safe_run_id(run_id)
    run_dir = Path(work_dir).resolve() / "runs" / selected_run
    summary_path = run_dir / "summary.json"
    checkpoint_path = run_dir / "checkpoints" / "run_complete.json"
    provenance_path = run_dir / "provenance.json"
    resolved_path = run_dir / "resolved_config.json"
    for path in (summary_path, checkpoint_path, provenance_path, resolved_path):
        if not path.is_file():
            raise CoarseAuthenticationError(f"required coarse artifact is missing: {path}")
    summary_sha = sha256_file(summary_path)
    summary = _load_json(summary_path)
    checkpoint = _load_json(checkpoint_path)
    provenance = _load_json(provenance_path)
    resolved = _load_json(resolved_path)
    if checkpoint.get("status") != "complete" or checkpoint.get("summary_sha256") != summary_sha:
        raise CoarseAuthenticationError("coarse completion checkpoint does not bind summary")
    if _bool(checkpoint.get("test_opened"), name="checkpoint.test_opened"):
        raise CoarseAuthenticationError("coarse checkpoint reports test opened")
    if summary.get("schema") != "rankbounds-candidate-major-genuine-stage-v1":
        raise CoarseAuthenticationError("coarse summary schema differs")
    if summary.get("status") != "complete":
        raise CoarseAuthenticationError("coarse run is not complete")
    if str(summary.get("source_commit")) != SOURCE_COMMIT:
        raise CoarseAuthenticationError("coarse source commit differs")
    if str(summary.get("model_sha256")) != MODEL_SHA:
        raise CoarseAuthenticationError("coarse model SHA differs")
    if str(summary.get("folded_g_sha256")) != G_SHA:
        raise CoarseAuthenticationError("coarse folded-G SHA differs")
    if _bool(summary.get("test_opened"), name="summary.test_opened"):
        raise CoarseAuthenticationError("coarse run opened test data")
    if int(summary.get("containment_failures", -1)) != 0:
        raise CoarseAuthenticationError("coarse run has containment failures")
    if int(summary.get("false_certificates", -1)) != 0:
        raise CoarseAuthenticationError("coarse run has false certificates")
    if not _bool(summary.get("continuation_gate_passed"), name="continuation_gate_passed"):
        raise CoarseAuthenticationError("coarse continuation gate did not pass")
    if _bool(summary.get("pilot_stop_rule_triggered"), name="pilot_stop_rule_triggered"):
        raise CoarseAuthenticationError("coarse stop rule was triggered")
    for key, expected in (
        ("source_commit", SOURCE_COMMIT),
        ("model_sha256", MODEL_SHA),
        ("folded_g_sha256", G_SHA),
    ):
        if str(provenance.get(key)) != expected:
            raise CoarseAuthenticationError(f"coarse provenance {key} differs")
    if _bool(provenance.get("test_opened"), name="provenance.test_opened"):
        raise CoarseAuthenticationError("coarse provenance reports test opened")
    table_hashes_raw = summary.get("table_hashes")
    if not isinstance(table_hashes_raw, Mapping):
        raise CoarseAuthenticationError("coarse summary lacks table hashes")
    table_hashes: dict[str, str] = {}
    for name in REQUIRED_COARSE_TABLES:
        expected = _sha(table_hashes_raw.get(name), name=f"table hash {name}")
        path = run_dir / "tables" / name
        if not path.is_file():
            raise CoarseAuthenticationError(f"required coarse table is missing: {name}")
        if sha256_file(path) != expected:
            raise CoarseAuthenticationError(f"coarse table hash mismatch: {name}")
        table_hashes[name] = expected
    stage = str(summary.get("stage"))
    if stage != "validation" or int(summary.get("positions", -1)) != 32:
        raise CoarseAuthenticationError(
            "survivor cascade requires the complete 32-position validation run"
        )
    if resolved.get("schema") != "rankbounds-candidate-major-genuine-run-config-v1":
        raise CoarseAuthenticationError("coarse resolved-config schema differs")
    if provenance.get("schema") != "rankbounds-candidate-major-run-provenance-v1":
        raise CoarseAuthenticationError("coarse provenance schema differs")
    if str(resolved.get("stage")) != stage:
        raise CoarseAuthenticationError("coarse resolved stage differs")
    if _bool(resolved.get("test_opened"), name="resolved.test_opened"):
        raise CoarseAuthenticationError("coarse resolved config reports test opened")
    selection_raw = resolved.get("selection")
    if not isinstance(selection_raw, list):
        raise CoarseAuthenticationError("coarse selection is absent")
    selection = tuple((str(item[0]), int(item[1])) for item in selection_raw)
    if len(selection) != 32 or len(set(selection)) != len(selection):
        raise CoarseAuthenticationError("coarse selection is empty or duplicated")
    sequence_positions: dict[str, set[int]] = {}
    for sequence, position in selection:
        sequence_positions.setdefault(sequence, set()).add(position)
    if (
        len(sequence_positions) != 4
        or any(positions != set(range(8)) for positions in sequence_positions.values())
    ):
        raise CoarseAuthenticationError("coarse selection is not four whole validation sequences")
    best_width = int(summary.get("best_block_width"))
    scan_rows = _read_csv(run_dir / "tables" / "full_vocabulary_scan.csv")
    selected_scans = [row for row in scan_rows if int(row["block_width"]) == best_width]
    if len(selected_scans) != len(selection):
        raise CoarseAuthenticationError("selected coarse scan row count differs")
    scan_by_key: dict[tuple[str, int], dict[str, str]] = {}
    for row in selected_scans:
        key = (str(row["sequence"]), int(row["token_position"]))
        if key in scan_by_key or key not in set(selection):
            raise CoarseAuthenticationError("coarse scan token key differs or duplicates")
        if row.get("complete_vocabulary_status") != "complete_0_through_248319_exactly_once":
            raise CoarseAuthenticationError("coarse scan lacks complete vocabulary coverage")
        if row.get("evidence_grade") != GRADE_B2:
            raise CoarseAuthenticationError("coarse scan is not deployable Grade B2")
        if (
            row.get("split") != "validation"
            or row.get("source_commit") != SOURCE_COMMIT
            or row.get("model_sha") != MODEL_SHA
        ):
            raise CoarseAuthenticationError("coarse scan identity fields differ")
        if row.get("containment_status") != "contained" or int(row.get("containment_failures", -1)) != 0:
            raise CoarseAuthenticationError("coarse scan row is not contained")
        if _bool(row.get("test_opened"), name="scan.test_opened"):
            raise CoarseAuthenticationError("coarse scan row opened test")
        scan_by_key[key] = row
    survivor_rows = _read_csv(run_dir / "tables" / "full_vocabulary_survivors.csv")
    grouped: dict[tuple[str, int], list[int]] = {key: [] for key in selection}
    for row in survivor_rows:
        if row.get("status") == "no_survivors":
            continue
        if not _bool(row.get("survivor"), name="survivor"):
            continue
        key = (str(row["sequence"]), int(row["token_position"]))
        if key not in grouped:
            raise CoarseAuthenticationError("survivor row is outside coarse selection")
        if int(row["block_width"]) != best_width:
            raise CoarseAuthenticationError("survivor row uses a nonselected bound")
        scan = scan_by_key[key]
        if int(row["candidate"]) != int(scan["candidate"]):
            raise CoarseAuthenticationError("survivor candidate differs from scan")
        if row.get("trace_sha") != scan["trace_sha"]:
            raise CoarseAuthenticationError("survivor trace differs from scan")
        if row.get("complete_vocabulary_status") != "complete_0_through_248319_exactly_once":
            raise CoarseAuthenticationError("survivor row lacks full-vocabulary provenance")
        if row.get("containment_status") != "contained":
            raise CoarseAuthenticationError("survivor row is not contained")
        if row.get("evidence_grade") != GRADE_B2:
            raise CoarseAuthenticationError("survivor row is not deployable Grade B2")
        if (
            row.get("split") != "validation"
            or row.get("source_commit") != SOURCE_COMMIT
            or row.get("model_sha") != MODEL_SHA
        ):
            raise CoarseAuthenticationError("survivor identity fields differ")
        if _bool(row.get("test_opened"), name="survivor.test_opened"):
            raise CoarseAuthenticationError("survivor row opened test")
        grouped[key].append(int(row["competitor"]))
    tokens: list[CoarseTokenSurvivors] = []
    for key in selection:
        scan = scan_by_key[key]
        candidate = int(scan["candidate"])
        survivors = tuple(sorted(grouped[key]))
        if len(set(survivors)) != len(survivors):
            raise CoarseAuthenticationError("coarse survivor IDs duplicate")
        if any(value < 0 or value >= V or value == candidate for value in survivors):
            raise CoarseAuthenticationError("coarse survivor ID is invalid")
        if len(survivors) != int(scan["survivors"]):
            raise CoarseAuthenticationError("coarse survivor count does not match scan")
        tokens.append(
            CoarseTokenSurvivors(
                sequence=key[0],
                position=key[1],
                trace_sha=_sha(scan["trace_sha"], name="trace_sha"),
                candidate=candidate,
                survivor_ids=survivors,
                coarse_logical_bytes=int(scan["logical_bytes"]),
                coarse_pages_4k=int(scan["pages_4k"]),
                survivor_checksum=_sha(scan["survivor_checksum"], name="survivor_checksum"),
            )
        )
    raw_hashes = provenance.get("source_tensor_hashes")
    if not isinstance(raw_hashes, Mapping):
        raise CoarseAuthenticationError("coarse provenance lacks expert hashes")
    expert_hashes = {
        int(expert): _sha(value, name=f"expert {expert} SHA")
        for expert, value in raw_hashes.items()
    }
    return AuthenticatedCoarseRun(
        run_id=selected_run,
        run_dir=run_dir,
        source_commit=SOURCE_COMMIT,
        model_sha=MODEL_SHA,
        folded_g_sha=G_SHA,
        stage=stage,
        best_block_width=best_width,
        selection=selection,
        tokens=tuple(tokens),
        summary_sha=summary_sha,
        table_hashes=table_hashes,
        source_tensor_hashes=expert_hashes,
    )


@dataclass(frozen=True)
class RouteProofRow:
    slot: int
    expert: int
    progressive: ProgressiveDirectDRow
    sparse: SparseDirectDRecord
    record_checksum: str
    reference_checksum: str
    static_bytes: int


@dataclass(frozen=True)
class CompetitorProofRows:
    competitor: int
    routes: tuple[RouteProofRow, ...]

    def __post_init__(self) -> None:
        if len(self.routes) != 8 or tuple(route.slot for route in self.routes) != tuple(range(8)):
            raise ValueError("competitor proof must contain all eight route slots")


def _source_backend(dual_source: Path) -> SimpleNamespace:
    source = str((Path(dual_source) / "src").resolve())
    if source not in sys.path:
        # Append, rather than prepend, so WORK_DIR modules retain precedence.
        sys.path.append(source)
    from dual_database import (  # type: ignore
        DualRowIdentity,
        DualRowProvenance,
        read_dual_row,
        write_dual_row,
    )
    from dual_reference import IntervalVector  # type: ignore
    return SimpleNamespace(
        DualRowIdentity=DualRowIdentity,
        DualRowProvenance=DualRowProvenance,
        IntervalVector=IntervalVector,
        read_dual_row=read_dual_row,
        write_dual_row=write_dual_row,
    )


def construct_competitor_rows(
    *,
    token: SanitizedDeploymentToken,
    competitors: Sequence[int],
    g: np.ndarray,
    residuals: Mapping[int, np.ndarray],
    expert_hashes: Mapping[int, str],
    database_root: Path,
    backend: SimpleNamespace,
) -> dict[int, CompetitorProofRows]:
    """Construct and authenticate survivor rows without any activation contraction."""

    if not isinstance(token, SanitizedDeploymentToken):
        raise TypeError("construct_competitor_rows requires SanitizedDeploymentToken")
    ensure_deployable_inputs({name: None for name in SanitizedDeploymentToken.__dataclass_fields__})
    candidate = token.candidate
    candidate_row = np.asarray(g[candidate], dtype=np.float64)
    if candidate_row.shape != (D,) or not np.all(np.isfinite(candidate_row)):
        raise SurvivorCascadeError("candidate folded row is invalid")
    seeds: dict[int, Any] = {}
    for expert_raw in token.selected_experts:
        expert = int(expert_raw)
        residual = np.asarray(residuals[expert], dtype=np.float64)
        seeds[expert] = candidate_seed(candidate_row, residual, candidate=candidate, expert=expert)
    competitor_ids = tuple(sorted(map(int, competitors)))
    if len(set(competitor_ids)) != len(competitor_ids):
        raise ValueError("survivor competitors duplicate")
    if any(value == candidate or not 0 <= value < V for value in competitor_ids):
        raise ValueError("invalid survivor competitor")
    if not competitor_ids:
        return {}
    # Gathered vocabulary rows need not be contiguous.  One matrix product per
    # selected expert covers the complete survivor batch; row identity is bound
    # separately below rather than inferred from a contiguous start/stop range.
    competitor_matrix = np.ascontiguousarray(g[np.asarray(competitor_ids, dtype=np.int64)])
    if competitor_matrix.shape != (len(competitor_ids), D):
        raise SurvivorCascadeError("survivor folded-row batch geometry is invalid")
    routes_by_competitor: dict[int, list[RouteProofRow]] = {
        competitor: [] for competitor in competitor_ids
    }
    token_directory = (
        Path(database_root)
        / f"{_safe_component(token.sequence)}_position_{token.position:02d}"
    )
    competitor_manifest_sha = _canonical_sha({"competitor_ids": competitor_ids})
    for slot, expert_raw in enumerate(token.selected_experts):
        expert = int(expert_raw)
        residual = np.asarray(residuals[expert], dtype=np.float64)
        pair = build_direct_pair_chunk(
            competitor_matrix, residual, seeds[expert], start=0
        )
        if pair.centre.shape != (len(competitor_ids), W):
            raise SurvivorCascadeError("batched direct-D construction geometry differs")
        for ordinal, competitor in enumerate(competitor_ids):
            competitor_row = competitor_matrix[ordinal]
            row_checksum = _canonical_sha(
                {
                    "candidate": candidate,
                    "competitor": competitor,
                    "expert": expert,
                    "batch_checksum": pair.record_checksum,
                    "centre_sha256": _array_sha(pair.centre[ordinal]),
                    "radius_sha256": _array_sha(pair.radius[ordinal]),
                }
            )
            interval = backend.IntervalVector(
                np.ascontiguousarray(pair.centre[ordinal]),
                np.ascontiguousarray(pair.radius[ordinal]),
                pair.arithmetic_method,
            )
            provenance = backend.DualRowProvenance(
                model_sha256=MODEL_SHA,
                trace_sha256=token.trace_sha,
                source_tensor_sha256=expert_hashes[expert],
                construction_method="separate_outward_T_rows_then_candidate_minus_competitor",
                arithmetic_bound=(
                    "binary64 BLAS centre plus gamma bounds, nonnegative absolute-product "
                    "upper sums, subtraction rounding, and underflow allowance"
                ),
            )
            path = (
                token_directory
                / f"expert_{expert:03d}"
                / "D"
                / f"candidate_{candidate:06d}_competitor_{competitor:06d}.dual"
            )
            stored, _created = backend.write_dual_row(
                path,
                backend.DualRowIdentity("D", expert, None, candidate, competitor),
                provenance,
                interval,
                extra={
                    "codec": "high2_centered",
                    "folded_g_sha256": G_SHA,
                    "candidate_folded_row_sha256": _array_sha(candidate_row.astype("<f8", copy=False)),
                    "competitor_folded_row_sha256": _array_sha(competitor_row.astype("<f8", copy=False)),
                    "candidate_major_batch_checksum": pair.record_checksum,
                    "candidate_major_batch_competitors_sha256": competitor_manifest_sha,
                    "candidate_major_batch_row_ordinal": ordinal,
                    "candidate_major_record_checksum": row_checksum,
                    "direct_generation_preferred_for_exact_fallback": True,
                },
            )
            reread = backend.read_dual_row(path)
            identity = reread.identity
            if (
                identity.kind != "D"
                or identity.expert_id != expert
                or identity.candidate_id != candidate
                or identity.competitor_id != competitor
                or reread.provenance.model_sha256 != MODEL_SHA
                or reread.provenance.source_tensor_sha256 != expert_hashes[expert]
                or reread.header["extra"].get("folded_g_sha256") != G_SHA
            ):
                raise SurvivorCascadeError("stored direct-D identity/provenance mismatch")
            reference_checksum = str(reread.header["record_checksum_sha256"])
            if reference_checksum != str(stored.header["record_checksum_sha256"]):
                raise SurvivorCascadeError("direct-D resume checksum changed")
            progressive = build_nested_direct_d_row(
                reread.interval.lower,
                reread.interval.upper,
                deployment_inputs={
                    "candidate": candidate,
                    "competitor": competitor,
                    "expert": expert,
                },
            )
            sparse = build_sparse_record(progressive)
            routes_by_competitor[competitor].append(
                RouteProofRow(
                    slot=slot,
                    expert=expert,
                    progressive=progressive,
                    sparse=sparse,
                    record_checksum=row_checksum,
                    reference_checksum=reference_checksum,
                    static_bytes=path.stat().st_size,
                )
            )
    return {
        competitor: CompetitorProofRows(
            competitor, tuple(routes_by_competitor[competitor])
        )
        for competitor in competitor_ids
    }


def _product_endpoint(value: float, scalar: float, *, upward: bool) -> float:
    if not math.isfinite(value) or not math.isfinite(scalar):
        raise ValueError("interval scaling requires finite values")
    if value == 0.0 or scalar == 0.0:
        return 0.0
    product = float(np.float64(value) * np.float64(scalar))
    if not math.isfinite(product):
        raise OverflowError("interval scaling overflowed")
    return float(np.nextafter(np.float64(product), np.inf if upward else -np.inf))


def outward_scale_interval(interval: tuple[float, float], scalar: float) -> tuple[float, float]:
    lower, upper = map(float, interval)
    weight = float(scalar)
    if lower > upper:
        raise DirectDContainmentError("cannot scale a negative-width interval")
    if weight >= 0.0:
        return (
            _product_endpoint(lower, weight, upward=False),
            _product_endpoint(upper, weight, upward=True),
        )
    return (
        _product_endpoint(upper, weight, upward=False),
        _product_endpoint(lower, weight, upward=True),
    )


def _base_pair_interval(token: SanitizedDeploymentToken, competitor: int) -> tuple[float, float]:
    centre, radius = base_margin_interval(token.base_scores, token.base_error, token.candidate)
    value = float(centre[competitor])
    error = float(radius[competitor])
    return (
        float(np.nextafter(np.float64(value - error), -np.inf)),
        float(np.nextafter(np.float64(value + error), np.inf)),
    )


def _base_pair_intervals(
    token: SanitizedDeploymentToken, competitors: Sequence[int]
) -> dict[int, tuple[float, float]]:
    """Compute the full base-margin operator once, then retain survivor scalars.

    ``base_margin_interval`` is a complete-vocabulary operation.  Calling it
    independently for every survivor and every direct-D stage would silently
    turn the survivor-only refinement back into many full-vocabulary scans.
    This helper preserves the identical arithmetic while doing that work once
    per token.
    """

    ids = tuple(map(int, competitors))
    if len(set(ids)) != len(ids):
        raise ValueError("base-interval competitor IDs duplicate")
    if any(value < 0 or value >= V or value == token.candidate for value in ids):
        raise ValueError("base-interval competitor ID is invalid")
    if not ids:
        return {}
    centre, radius = base_margin_interval(
        token.base_scores, token.base_error, token.candidate
    )
    output: dict[int, tuple[float, float]] = {}
    for competitor in ids:
        value = float(centre[competitor])
        error = float(radius[competitor])
        output[competitor] = (
            float(np.nextafter(np.float64(value - error), -np.inf)),
            float(np.nextafter(np.float64(value + error), np.inf)),
        )
    return output


def _record_pages(payload_bytes: int) -> int:
    """Page-round one independently addressed proof record."""

    payload = int(payload_bytes)
    if payload < 0:
        raise ValueError("record payload cannot be negative")
    return 0 if payload == 0 else max(1, math.ceil(payload / PAGE_BYTES))


def _progressive_pair_interval(
    token: SanitizedDeploymentToken,
    rows: CompetitorProofRows,
    stage_name: str,
    *,
    base_interval: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], int, int, int, str]:
    aggregate = (
        _base_pair_interval(token, rows.competitor)
        if base_interval is None
        else tuple(map(float, base_interval))
    )
    if len(aggregate) != 2 or aggregate[0] > aggregate[1] or not all(
        map(math.isfinite, aggregate)
    ):
        raise DirectDContainmentError("base pair interval is invalid")
    payload = 0
    pages = 0
    checksums: list[str] = []
    for route in rows.routes:
        stage = route.progressive.stage(stage_name)
        dot = outward_interval_dot(
            stage.lower, stage.upper, token.activations[route.slot]
        )
        weighted = outward_scale_interval(dot, float(token.routing_weights[route.slot]))
        aggregate = outward_add_intervals(aggregate, weighted)
        payload += stage.incremental_payload_bytes
        pages += _record_pages(stage.incremental_payload_bytes)
        checksums.append(route.reference_checksum)
    checksum = _canonical_sha(
        {"stage": stage_name, "competitor": rows.competitor, "records": checksums}
    )
    return aggregate, payload, pages, len(rows.routes) * W, checksum


def _sparse_pair_steps(
    token: SanitizedDeploymentToken,
    rows: CompetitorProofRows,
    counts: Sequence[int],
    *,
    base_interval: tuple[float, float] | None = None,
) -> dict[int, tuple[tuple[float, float], int, int, int, float, str, str]]:
    per_route = [
        progressive_sparse_direct_d(
            route.sparse,
            token.activations[route.slot],
            counts,
            base_margin_interval=(0.0, 0.0),
            tail_family="best",
            bytes_per_correction=20,
            deployment_inputs={
                "candidate": token.candidate,
                "competitor": rows.competitor,
                "expert": route.expert,
            },
        )
        for route in rows.routes
    ]
    output: dict[
        int, tuple[tuple[float, float], int, int, int, float, str, str]
    ] = {}
    previous = 0
    for ordinal, count in enumerate(counts):
        aggregate = (
            _base_pair_interval(token, rows.competitor)
            if base_interval is None
            else tuple(map(float, base_interval))
        )
        if len(aggregate) != 2 or aggregate[0] > aggregate[1] or not all(
            map(math.isfinite, aggregate)
        ):
            raise DirectDContainmentError("base pair interval is invalid")
        payload = 0
        pages = 0
        tail = 0.0
        families: list[str] = []
        for route, steps in zip(rows.routes, per_route, strict=True):
            step = steps[ordinal]
            weighted = outward_scale_interval(
                (step.lower, step.upper), float(token.routing_weights[route.slot])
            )
            aggregate = outward_add_intervals(aggregate, weighted)
            payload += step.incremental_payload_bytes
            pages += _record_pages(step.incremental_payload_bytes)
            weighted_tail = _product_endpoint(
                float(step.tail_radius),
                abs(float(token.routing_weights[route.slot])),
                upward=True,
            )
            tail = float(
                np.nextafter(
                    np.float64(tail) + np.float64(weighted_tail),
                    np.inf,
                )
            )
            families.append(step.tail_family)
        checksum = _canonical_sha(
            {
                "stage": f"DS{count}",
                "competitor": rows.competitor,
                "records": [route.reference_checksum for route in rows.routes],
                "order": [route.sparse.order.tolist() for route in rows.routes],
            }
        )
        output[int(count)] = (
            aggregate,
            payload,
            pages,
            len(rows.routes) * (int(count) - previous),
            tail,
            "+".join(sorted(set(families))),
            checksum,
        )
        previous = int(count)
    return output


@dataclass(frozen=True)
class TokenCascadeOutput:
    sequence: str
    position: int
    candidate: int
    initial_survivors: tuple[int, ...]
    final_survivors: tuple[int, ...]
    cascade_rows: tuple[dict[str, Any], ...]
    precision_rows: tuple[dict[str, Any], ...]
    sparse_rows: tuple[dict[str, Any], ...]
    diagnostic_sparse_rows: tuple[dict[str, Any], ...]
    exact_rows: tuple[dict[str, Any], ...]
    cumulative_logical_bytes: int
    cumulative_pages_4k: int
    cumulative_macs: int

    @property
    def certified(self) -> bool:
        return not self.final_survivors


ExactPairEvaluator = Callable[
    [int], tuple[tuple[float, float], int, int, int, str, str]
]


def execute_token_cascade(
    *,
    token: SanitizedDeploymentToken,
    coarse: CoarseTokenSurvivors,
    proof_rows: Mapping[int, CompetitorProofRows],
    sparse_counts: Sequence[int] = DEFAULT_SPARSE_COUNTS,
    diagnostic_sparse_counts: Sequence[int] = DEFAULT_DIAGNOSTIC_SPARSE_COUNTS,
    exact_pair_evaluator: ExactPairEvaluator | None = None,
) -> TokenCascadeOutput:
    """Execute a survivor cascade without accepting any audit quantity."""

    if not isinstance(token, SanitizedDeploymentToken):
        raise TypeError("executor requires SanitizedDeploymentToken")
    if token.key != coarse.key or token.candidate != coarse.candidate or token.trace_sha != coarse.trace_sha:
        raise SurvivorCascadeError("runtime token does not match authenticated coarse survivor set")
    counts = tuple(map(int, sparse_counts))
    diagnostic_counts = tuple(map(int, diagnostic_sparse_counts))
    if (
        tuple(sorted(set(counts))) != counts
        or not counts
        or counts[0] <= 0
        or counts[-1] > 32
    ):
        raise ValueError("sparse correction schedule is invalid")
    if (
        tuple(sorted(set(diagnostic_counts))) != diagnostic_counts
        or any(value <= counts[-1] or value > W for value in diagnostic_counts)
    ):
        raise ValueError("diagnostic sparse schedule is invalid")
    initial = tuple(sorted(coarse.survivor_ids))
    if set(proof_rows) != set(initial):
        raise SurvivorCascadeError("proof-row keys differ from authenticated survivors")
    base_intervals = _base_pair_intervals(token, initial)
    active = set(initial)
    intervals = {competitor: (-math.inf, math.inf) for competitor in initial}
    cascade_rows: list[dict[str, Any]] = []
    precision_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    diagnostic_sparse_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    cumulative_bytes = int(coarse.coarse_logical_bytes)
    cumulative_pages = int(coarse.coarse_pages_4k)
    cumulative_macs = 0

    def survivor_sha(values: Iterable[int]) -> str:
        ids = np.asarray(tuple(sorted(values)), dtype="<i8")
        return hashlib.sha256(memoryview(ids).cast("B")).hexdigest()

    cascade_rows.append(
        {
            "stage": "D0",
            "correction_count": 0,
            "survivors_entering": len(initial),
            "eliminated": 0,
            "survivors_remaining": len(initial),
            "survivor_checksum": coarse.survivor_checksum,
            "incremental_logical_bytes": coarse.coarse_logical_bytes,
            "cumulative_logical_bytes": cumulative_bytes,
            "incremental_pages_4k": coarse.coarse_pages_4k,
            "cumulative_pages_4k": cumulative_pages,
            "packed_logical_pages_4k": math.ceil(cumulative_bytes / PAGE_BYTES),
            "incremental_macs": 0,
            "cumulative_macs": 0,
            "direct_D_records_fetched": 0,
            "cumulative_direct_D_records_fetched": 0,
            "minimum_lower_margin": "not_available_from_coarse_manifest",
            "largest_upper_margin": "not_available_from_coarse_manifest",
            "outcome": "certified" if not active else "continue",
        }
    )

    sparse_cache: dict[
        int,
        dict[int, tuple[tuple[float, float], int, int, int, float, str, str]],
    ] = {}

    def apply_stage(
        label: str,
        count: int,
        evaluator: Callable[
            [int],
            tuple[tuple[float, float], int, int, int, str, Mapping[str, Any]],
        ],
        destination: list[dict[str, Any]],
    ) -> None:
        nonlocal cumulative_bytes, cumulative_pages, cumulative_macs, active
        entering = tuple(sorted(active))
        eliminated: list[int] = []
        stage_bytes = 0
        stage_pages = 0
        stage_macs = 0
        stage_records = 0
        previous_records = sum(
            int(row.get("direct_D_records_fetched", 0)) for row in cascade_rows
        )
        for competitor in entering:
            raw, payload, pages, macs, checksum, details = evaluator(competitor)
            previous = intervals[competitor]
            intersection = (max(previous[0], raw[0]), min(previous[1], raw[1]))
            if intersection[0] > intersection[1]:
                raise DirectDContainmentError(
                    f"negative-width {label} intersection for competitor {competitor}"
                )
            intervals[competitor] = intersection
            cleared = intersection[0] > 0.0
            if cleared:
                eliminated.append(competitor)
            stage_bytes += int(payload)
            stage_pages += int(pages)
            stage_macs += int(macs)
            records = int(details.get("row_count_fetched", 8))
            if records < 0:
                raise SurvivorCascadeError("direct-D record count cannot be negative")
            stage_records += records
            destination.append(
                {
                    "competitor": competitor,
                    "stage": label,
                    "correction_count": count,
                    "raw_lower": raw[0],
                    "raw_upper": raw[1],
                    "lower": intersection[0],
                    "upper": intersection[1],
                    "strict_pair_clear": cleared,
                    "interval_nested": True,
                    "incremental_payload_bytes": int(payload),
                    "incremental_pages_4k": int(pages),
                    "packed_payload_pages_4k": math.ceil(int(payload) / PAGE_BYTES),
                    "incremental_macs": int(macs),
                    "direct_D_records_fetched": records,
                    "database_checksum": checksum,
                    **dict(details),
                }
            )
        active.difference_update(eliminated)
        cumulative_bytes += stage_bytes
        cumulative_pages += stage_pages
        cumulative_macs += stage_macs
        remaining_intervals = [intervals[value] for value in sorted(active)]
        cascade_rows.append(
            {
                "stage": label,
                "correction_count": count,
                "survivors_entering": len(entering),
                "eliminated": len(eliminated),
                "survivors_remaining": len(active),
                "survivor_checksum": survivor_sha(active),
                "incremental_logical_bytes": stage_bytes,
                "cumulative_logical_bytes": cumulative_bytes,
                "incremental_pages_4k": stage_pages,
                "cumulative_pages_4k": cumulative_pages,
                "packed_logical_pages_4k": math.ceil(cumulative_bytes / PAGE_BYTES),
                "incremental_macs": stage_macs,
                "cumulative_macs": cumulative_macs,
                "direct_D_records_fetched": stage_records,
                "cumulative_direct_D_records_fetched": previous_records
                + stage_records,
                "minimum_lower_margin": (
                    min(value[0] for value in remaining_intervals)
                    if remaining_intervals
                    else "not_applicable"
                ),
                "largest_upper_margin": (
                    max(value[1] for value in remaining_intervals)
                    if remaining_intervals
                    else "not_applicable"
                ),
                "outcome": "certified" if not active else "continue",
            }
    )

    if active:
        def d4_evaluator(competitor: int) -> tuple[tuple[float, float], int, int, int, str, Mapping[str, Any]]:
            raw, payload, pages, macs, checksum = _progressive_pair_interval(
                token,
                proof_rows[competitor],
                "D4",
                base_interval=base_intervals[competitor],
            )
            return raw, payload, pages, macs, checksum, {
                "row_count_fetched": 8,
                "page_accounting": "sum_of_page_rounded_expert_records",
            }

        apply_stage(
            "D4",
            0,
            d4_evaluator,
            precision_rows,
        )
    if active:
        all_sparse_counts = (*counts, *diagnostic_counts)
        for competitor in tuple(sorted(active)):
            sparse_cache[competitor] = _sparse_pair_steps(
                token,
                proof_rows[competitor],
                all_sparse_counts,
                base_interval=base_intervals[competitor],
            )
        for count in counts:
            if not active:
                break

            def sparse_evaluator(competitor: int, selected: int = count) -> tuple[tuple[float, float], int, int, int, str, Mapping[str, Any]]:
                raw, payload, pages, macs, tail, family, checksum = sparse_cache[competitor][selected]
                return raw, payload, pages, macs, checksum, {
                    "tail_radius": tail,
                    "tail_family": family,
                    "remaining_coordinates": W - selected,
                    "order_id": "largest_absolute_residual_coefficient",
                    "deployment_role": "selected_cascade_pruning",
                    "row_count_fetched": 8,
                    "page_accounting": "sum_of_page_rounded_expert_records",
                }

            apply_stage(f"DS{count}", count, sparse_evaluator, sparse_rows)
        # Larger sparse counts are branch diagnostics only.  They neither
        # modify the selected cascade interval nor eliminate a competitor, and
        # their hypothetical traffic is excluded from cumulative accounting.
        for competitor in tuple(sorted(active)):
            branch_interval = intervals[competitor]
            for count in diagnostic_counts:
                raw, payload, pages, macs, tail, family, checksum = sparse_cache[
                    competitor
                ][count]
                intersection = (
                    max(branch_interval[0], raw[0]),
                    min(branch_interval[1], raw[1]),
                )
                if intersection[0] > intersection[1]:
                    raise DirectDContainmentError(
                        f"negative-width diagnostic DS{count} intersection for "
                        f"competitor {competitor}"
                    )
                branch_interval = intersection
                diagnostic_sparse_rows.append(
                    {
                        "competitor": competitor,
                        "stage": f"DS{count}_DIAGNOSTIC",
                        "correction_count": count,
                        "raw_lower": raw[0],
                        "raw_upper": raw[1],
                        "lower": intersection[0],
                        "upper": intersection[1],
                        "strict_pair_clear": intersection[0] > 0.0,
                        "interval_nested": True,
                        "incremental_payload_bytes": int(payload),
                        "incremental_pages_4k": int(pages),
                        "packed_payload_pages_4k": math.ceil(
                            int(payload) / PAGE_BYTES
                        ),
                        "incremental_macs": int(macs),
                        "direct_D_records_fetched": 8,
                        "database_checksum": checksum,
                        "tail_radius": tail,
                        "tail_family": family,
                        "remaining_coordinates": W - count,
                        "order_id": "largest_absolute_residual_coefficient",
                        "deployment_role": "diagnostic_branch_not_pruning",
                        "charged_to_selected_cascade": False,
                        "page_accounting": "sum_of_page_rounded_expert_records",
                    }
                )
    if active:
        def d6_evaluator(competitor: int) -> tuple[tuple[float, float], int, int, int, str, Mapping[str, Any]]:
            raw, payload, pages, macs, checksum = _progressive_pair_interval(
                token,
                proof_rows[competitor],
                "D6",
                base_interval=base_intervals[competitor],
            )
            return raw, payload, pages, macs, checksum, {
                "row_count_fetched": 8,
                "page_accounting": "sum_of_page_rounded_expert_records",
            }

        apply_stage("D6", 0, d6_evaluator, precision_rows)
    if active:
        def exact_evaluator(competitor: int) -> tuple[tuple[float, float], int, int, int, str, Mapping[str, Any]]:
            if exact_pair_evaluator is None:
                raw, payload, pages, macs, checksum = _progressive_pair_interval(
                    token,
                    proof_rows[competitor],
                    "DEXACT",
                    base_interval=base_intervals[competitor],
                )
                method = "interval_complete_binary64_direct_D"
            else:
                raw, payload, pages, macs, checksum, method = exact_pair_evaluator(competitor)
            return raw, payload, pages, macs, checksum, {
                "row_count_fetched": 8,
                "construction_method": method,
                "unresolved": raw[0] <= 0.0,
                "page_accounting": "sum_of_page_rounded_expert_records",
            }

        apply_stage("DEXACT", 0, exact_evaluator, exact_rows)
    return TokenCascadeOutput(
        sequence=token.sequence,
        position=token.position,
        candidate=token.candidate,
        initial_survivors=initial,
        final_survivors=tuple(sorted(active)),
        cascade_rows=tuple(cascade_rows),
        precision_rows=tuple(precision_rows),
        sparse_rows=tuple(sparse_rows),
        diagnostic_sparse_rows=tuple(diagnostic_sparse_rows),
        exact_rows=tuple(exact_rows),
        cumulative_logical_bytes=cumulative_bytes,
        cumulative_pages_4k=cumulative_pages,
        cumulative_macs=cumulative_macs,
    )


@dataclass(frozen=True)
class AuditedTokenOutput:
    output: TokenCascadeOutput
    candidate_correct: bool
    containment_failures: int
    false_certificate: bool
    pair_false_certificates: int
    precision_rows: tuple[dict[str, Any], ...]
    sparse_rows: tuple[dict[str, Any], ...]
    diagnostic_sparse_rows: tuple[dict[str, Any], ...]
    exact_rows: tuple[dict[str, Any], ...]
    soundness_rows: tuple[dict[str, Any], ...]


def audit_token_output(
    token: SanitizedDeploymentToken,
    output: TokenCascadeOutput,
    audit: AuditToken,
) -> AuditedTokenOutput:
    """Attach target/reference evidence only after the deployable run ends."""

    if (audit.sequence, int(audit.position)) != token.key:
        raise SurvivorCascadeError("audit token key differs")
    audit_lower, audit_upper = audit_margin_interval(audit, token.candidate)
    exact_nominal = np.asarray(audit.exact_margin_from_candidate, dtype=np.float64)
    failures = 0
    soundness: list[dict[str, Any]] = []

    def attach(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
        nonlocal failures
        result: list[dict[str, Any]] = []
        for source in rows:
            row = dict(source)
            competitor = int(row["competitor"])
            nominal_contained = (
                float(row["lower"])
                <= float(exact_nominal[competitor])
                <= float(row["upper"])
            )
            audit_interval_contained = (
                float(row["lower"]) <= float(audit_lower[competitor])
                and float(row["upper"]) >= float(audit_upper[competitor])
            )
            # The audit interval is an independently outward enclosure of the
            # continuous reference.  Requiring full enclosure is conservative
            # but establishes the genuine containment claim without treating
            # its rounded centre as an exact margin.
            failures += int(not audit_interval_contained)
            row.update(
                exact_margin=float(exact_nominal[competitor]),
                exact_margin_lower=float(audit_lower[competitor]),
                exact_margin_upper=float(audit_upper[competitor]),
                exact_margin_contained=nominal_contained,
                audit_interval_fully_contained=audit_interval_contained,
                containment_status=(
                    "contained" if audit_interval_contained else "failure"
                ),
                false_certificate=bool(row["strict_pair_clear"] and exact_nominal[competitor] <= 0.0),
            )
            result.append(row)
            soundness.append(
                {
                    "competitor": competitor,
                    "stage": row["stage"],
                    "correction_count": row.get("correction_count", 0),
                    "lower": row["lower"],
                    "upper": row["upper"],
                    "exact_margin": row["exact_margin"],
                    "exact_margin_lower": row["exact_margin_lower"],
                    "exact_margin_upper": row["exact_margin_upper"],
                    "audit_interval_fully_contained": row[
                        "audit_interval_fully_contained"
                    ],
                    "containment_status": row["containment_status"],
                    "database_checksum": row["database_checksum"],
                }
            )
        return tuple(result)

    precision = attach(output.precision_rows)
    sparse = attach(output.sparse_rows)
    diagnostic_sparse = attach(output.diagnostic_sparse_rows)
    exact = attach(output.exact_rows)
    candidate_correct = token.candidate == int(audit.exact_target)
    false_certificate = bool(output.certified and not candidate_correct)
    pair_false = sum(
        bool(row["false_certificate"])
        for row in (*precision, *sparse, *diagnostic_sparse, *exact)
    )
    false_certificate = bool(false_certificate or pair_false)
    return AuditedTokenOutput(
        output=output,
        candidate_correct=candidate_correct,
        containment_failures=failures,
        false_certificate=false_certificate,
        pair_false_certificates=pair_false,
        precision_rows=precision,
        sparse_rows=sparse,
        diagnostic_sparse_rows=diagnostic_sparse,
        exact_rows=exact,
        soundness_rows=tuple(soundness),
    )


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = [dict(row) for row in rows]
    if not values:
        raise ValueError(f"table rows must include an explicit schema row: {path.name}")
    fieldnames: list[str] = []
    for row in values:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def _common(
    token: SanitizedDeploymentToken,
    *,
    run_id: str,
    competitor: object = "all_survivors",
    expert: object = "all_selected",
    stage: str = "D0",
    correction_count: int = 0,
    bound_family: str = "survivor_progressive_direct_D",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": token.trace_sha,
        "split": token.split,
        "sequence": token.sequence,
        "token_position": token.position,
        "candidate": token.candidate,
        "competitor": competitor,
        "expert": expert,
        "evidence_grade": GRADE_B2,
        "factorisation": "candidate_major_direct_pair_D",
        "rank": "not_applicable",
        "bound_family": bound_family,
        "block_width": "not_applicable",
        "metric_id": "not_applicable",
        "column_count": "not_applicable",
        "norm_encoding": "not_applicable",
        "direct_D_stage": stage,
        "correction_count": correction_count,
        "complete_vocabulary_status": "coarse_complete_then_all_survivors_refined",
        "containment_status": "contained",
        "test_opened": False,
    }


def _empty_table_row(*, run_id: str, table: str) -> dict[str, Any]:
    """Return a schema-complete sentinel for a stage with no evaluated rows."""

    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable",
        "split": "validation",
        "sequence": "not_applicable",
        "token_position": "not_applicable",
        "candidate": "not_applicable",
        "competitor": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": GRADE_B2,
        "factorisation": "candidate_major_direct_pair_D",
        "rank": "not_applicable",
        "bound_family": "not_evaluated",
        "block_width": "not_applicable",
        "metric_id": "not_applicable",
        "column_count": "not_applicable",
        "norm_encoding": "not_applicable",
        "direct_D_stage": "not_evaluated",
        "correction_count": 0,
        "complete_vocabulary_status": "coarse_complete_then_no_rows_at_this_stage",
        "containment_status": "not_applicable",
        "test_opened": False,
        "status": "no_rows",
        "table": table,
    }


def _prepare_run(work_dir: Path, run_id: str) -> tuple[Path, Path]:
    run_dir = Path(work_dir) / "runs" / _safe_run_id(run_id)
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    database = Path(work_dir) / "databases" / _safe_run_id(run_id) / "direct_D"
    database.mkdir(parents=True, exist_ok=True)
    return run_dir, database


def run(
    *,
    work_dir: Path,
    coarse_run_id: str,
    output_run_id: str | None = None,
    sparse_counts: Sequence[int] = DEFAULT_SPARSE_COUNTS,
    diagnostic_sparse_counts: Sequence[int] = DEFAULT_DIAGNOSTIC_SPARSE_COUNTS,
) -> dict[str, Any]:
    """Run the genuine cascade. Caller must wait for coarse validation completion."""

    started = time.perf_counter()
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    coarse = authenticate_coarse_run(work, coarse_run_id)
    model_path = repo / "Qwen3.6-35B-A3B-Q8_0.gguf"
    if sha256_file(model_path) != MODEL_SHA:
        raise SurvivorCascadeError("authoritative GGUF content SHA-256 differs")
    output_id = _safe_run_id(output_run_id or f"{coarse.run_id}_survivor_direct_d")
    if output_id == coarse.run_id:
        raise ValueError("survivor output run must differ from coarse run")
    run_dir, database = _prepare_run(work, output_id)
    resolved = {
        "schema": "rankbounds-candidate-major-survivor-cascade-config-v1",
        "run_id": output_id,
        "coarse_run_id": coarse.run_id,
        "coarse_summary_sha256": coarse.summary_sha,
        "selection": [list(value) for value in coarse.selection],
        "sparse_counts": list(map(int, sparse_counts)),
        "diagnostic_sparse_counts": list(map(int, diagnostic_sparse_counts)),
        "sparse_order": "largest_absolute_residual_coefficient",
        "stages": ["D4", *(f"DS{value}" for value in sparse_counts), "D6", "DEXACT"],
        "D6_payload_semantics": "independent_complete_six_bit_fetch_conservative_bytes",
        "DEXACT_payload_semantics": "binary64_endpoint_pair_per_direct_D_coefficient",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_content_hash_verified": True,
        "folded_g_sha256": G_SHA,
        "test_opened": False,
    }
    _write_json(run_dir / "resolved_config.json", resolved)
    dual_source = repo / "experiments" / "rankbounds_signed_dual_atlas_v1"
    trace_source = repo / "experiments" / "rankbounds_token_certification_v1"
    backend = _source_backend(dual_source)
    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    # Unlike the coarse pilot, perform an actual content hash here.
    g, g_auth = open_folded_g(g_path, verify_hash=True)
    genuine = load_genuine_inputs(
        g=g,
        model_path=model_path,
        trace_source=trace_source,
        dual_source=dual_source,
        selection=coarse.selection,
    )
    tokens = tuple(sanitize_deployment_token(value) for value in genuine.deployment)
    token_by_key = {token.key: token for token in tokens}
    if set(token_by_key) != set(coarse.selection):
        raise SurvivorCascadeError("reloaded deployment keys differ from coarse selection")
    observed_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in genuine.expert_rows
    }
    required_experts = {
        int(expert)
        for token in tokens
        for expert in token.selected_experts
    }
    if (
        set(observed_hashes) != required_experts
        or not required_experts.issubset(coarse.source_tensor_hashes)
        or not required_experts.issubset(genuine.residuals)
    ):
        raise SurvivorCascadeError(
            "selected-expert source/hash/residual inventory is incomplete"
        )
    for expert in sorted(required_experts):
        digest = observed_hashes[expert]
        if coarse.source_tensor_hashes[expert] != digest:
            raise SurvivorCascadeError(f"expert {expert} source hash differs from coarse run")

    deployment_outputs: list[tuple[SanitizedDeploymentToken, TokenCascadeOutput]] = []
    record_checksums: list[str] = []
    static_bytes = 0
    for token_ordinal, coarse_token in enumerate(coarse.tokens, start=1):
        token = token_by_key[coarse_token.key]
        if token.candidate != coarse_token.candidate or token.trace_sha != coarse_token.trace_sha:
            raise SurvivorCascadeError("sanitized token identity differs from coarse run")
        rows = construct_competitor_rows(
            token=token,
            competitors=coarse_token.survivor_ids,
            g=g,
            residuals=genuine.residuals,
            expert_hashes=observed_hashes,
            database_root=database,
            backend=backend,
        )
        for competitor_rows in rows.values():
            for route in competitor_rows.routes:
                record_checksums.append(route.reference_checksum)
                static_bytes += route.static_bytes
        output = execute_token_cascade(
            token=token,
            coarse=coarse_token,
            proof_rows=rows,
            sparse_counts=sparse_counts,
            diagnostic_sparse_counts=diagnostic_sparse_counts,
            exact_pair_evaluator=None,
        )
        deployment_outputs.append((token, output))
        _write_json(
            run_dir / "checkpoints" / "progress.json",
            {
                "schema": "rankbounds-candidate-major-survivor-progress-v1",
                "status": "in_progress",
                "coarse_run_id": coarse.run_id,
                "coarse_summary_sha256": coarse.summary_sha,
                "output_run_id": output_id,
                "completed_positions": token_ordinal,
                "total_positions": len(coarse.tokens),
                "last_completed_token": [token.sequence, token.position],
                "direct_D_record_count": len(record_checksums),
                "direct_D_record_manifest_sha256": _canonical_sha(
                    {"checksums": sorted(record_checksums)}
                ),
                "static_direct_D_bytes_observed": static_bytes,
                "resume_semantics": (
                    "recompute token execution; authenticate and reuse every "
                    "identical immutable .dual record"
                ),
                "test_opened": False,
            },
        )

    # No AuditToken field is dereferenced until every deployable proof decision
    # for every position is complete.
    audit_by_key = {
        (audit.sequence, int(audit.position)): audit for audit in genuine.audit
    }
    if set(audit_by_key) != set(coarse.selection):
        raise SurvivorCascadeError("reloaded audit keys differ from coarse selection")
    audited_outputs = [
        audit_token_output(token, output, audit_by_key[token.key])
        for token, output in deployment_outputs
    ]

    precision_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    cascade_rows: list[dict[str, Any]] = []
    survivor_results: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []
    traffic_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for audited in audited_outputs:
        token = token_by_key[(audited.output.sequence, audited.output.position)]
        output = audited.output
        for source, destination in (
            (audited.precision_rows, precision_rows),
            (audited.sparse_rows, sparse_rows),
            (audited.diagnostic_sparse_rows, sparse_rows),
            (audited.exact_rows, exact_rows),
        ):
            for row in source:
                destination.append(
                    {
                        **_common(
                            token,
                            run_id=output_id,
                            competitor=row["competitor"],
                            stage=row["stage"],
                            correction_count=int(row["correction_count"]),
                            bound_family=(
                                "sparse_signed_direct_D"
                                if str(row["stage"]).startswith("DS")
                                else "progressive_direct_D"
                            ),
                        ),
                        **row,
                    }
                )
        for row in output.cascade_rows:
            cascade_rows.append(
                {
                    **_common(
                        token,
                        run_id=output_id,
                        stage=str(row["stage"]),
                        correction_count=int(row["correction_count"]),
                        bound_family="complete_survivor_cascade",
                    ),
                    **row,
                    "candidate_correct": audited.candidate_correct,
                    "containment_failures": audited.containment_failures,
                    "containment_status": (
                        "failure" if audited.containment_failures else "contained"
                    ),
                    "false_certificate": audited.false_certificate,
                }
            )
        for row in audited.soundness_rows:
            soundness_rows.append(
                {
                    **_common(
                        token,
                        run_id=output_id,
                        competitor=row["competitor"],
                        stage=str(row["stage"]),
                        correction_count=int(row.get("correction_count", 0)),
                        bound_family="posthoc_continuous_margin_audit",
                    ),
                    **row,
                }
            )
            if row["containment_status"] != "contained":
                failures.append(
                    {
                        **_common(
                            token,
                            run_id=output_id,
                            competitor=row["competitor"],
                            stage=str(row["stage"]),
                            correction_count=int(row.get("correction_count", 0)),
                            bound_family="failure_reproduction",
                        ),
                        **row,
                        "reproduction_command": (
                            f"run_survivor_direct_d.ps1 -CoarseRunId {coarse.run_id} "
                            f"-OutputRunId {output_id}"
                        ),
                    }
                )
        stages = {str(row["stage"]): row for row in output.cascade_rows}
        after_d4 = int(stages.get("D4", {"survivors_remaining": len(output.initial_survivors)})["survivors_remaining"])
        sparse_stage_rows = [row for row in output.cascade_rows if str(row["stage"]).startswith("DS")]
        after_sparse = int(sparse_stage_rows[-1]["survivors_remaining"]) if sparse_stage_rows else after_d4
        after_d6 = int(stages.get("D6", {"survivors_remaining": after_sparse})["survivors_remaining"])
        exact_called = "DEXACT" in stages
        first_successful_stage = next(
            (
                str(row["stage"])
                for row in output.cascade_rows
                if int(row["survivors_remaining"]) == 0
            ),
            "uncertified_after_exact_D" if output.final_survivors else "D0",
        )
        survivor_results.append(
            {
                **_common(token, run_id=output_id, bound_family="token_survivor_result"),
                "survivors_entering_D4": len(output.initial_survivors),
                "survivors_after_D4": after_d4,
                "survivors_after_sparse": after_sparse,
                "survivors_after_D6": after_d6,
                "survivors_after_exact": len(output.final_survivors),
                "cleared_at_D4": len(output.initial_survivors) - after_d4,
                "cleared_by_sparse": after_d4 - after_sparse,
                "cleared_at_D6": after_sparse - after_d6,
                "cleared_at_exact_D": after_d6 - len(output.final_survivors),
                "token_certified_at_D0": first_successful_stage == "D0",
                "token_certified_at_D4": first_successful_stage == "D4",
                "token_certified_by_sparse": first_successful_stage.startswith("DS"),
                "token_certified_at_D6": first_successful_stage == "D6",
                "token_certified_at_exact_D": first_successful_stage == "DEXACT",
                "exact_D_fallback": exact_called,
                "uncertified_after_exact_D": bool(output.final_survivors),
                "first_successful_stage": first_successful_stage,
                "final_survivor_ids": ";".join(map(str, output.final_survivors)),
                "certified": output.certified,
                "candidate_correct": audited.candidate_correct,
                "total_logical_bytes": output.cumulative_logical_bytes,
                "total_pages_4k": output.cumulative_pages_4k,
                "packed_logical_pages_4k": math.ceil(
                    output.cumulative_logical_bytes / PAGE_BYTES
                ),
                "total_macs": output.cumulative_macs,
                "total_direct_D_records_fetched": int(
                    output.cascade_rows[-1][
                        "cumulative_direct_D_records_fetched"
                    ]
                ),
                "containment_failures": audited.containment_failures,
                "containment_status": (
                    "failure" if audited.containment_failures else "contained"
                ),
                "false_certificate": audited.false_certificate,
            }
        )
        traffic_rows.extend(
            {
                **_common(
                    token,
                    run_id=output_id,
                    stage=str(row["stage"]),
                    correction_count=int(row["correction_count"]),
                    bound_family="runtime_traffic",
                ),
                "logical_bytes": row["incremental_logical_bytes"],
                "cumulative_logical_bytes": row["cumulative_logical_bytes"],
                "pages_4k": row["incremental_pages_4k"],
                "projected_packed_pages_4k": math.ceil(
                    int(row["incremental_logical_bytes"]) / PAGE_BYTES
                ),
                "cumulative_pages_4k": row["cumulative_pages_4k"],
                "macs": row["incremental_macs"],
                "cumulative_macs": row["cumulative_macs"],
                "direct_D_records_fetched": row[
                    "direct_D_records_fetched"
                ],
                "cumulative_direct_D_records_fetched": row[
                    "cumulative_direct_D_records_fetched"
                ],
                "containment_status": (
                    "failure" if audited.containment_failures else "contained"
                ),
            }
            for row in output.cascade_rows
        )

    containment_failures = sum(value.containment_failures for value in audited_outputs)
    false_certificates = sum(value.false_certificate for value in audited_outputs)
    pair_false_certificates = sum(
        value.pair_false_certificates for value in audited_outputs
    )
    correct = sum(value.candidate_correct for value in audited_outputs)
    certified_correct = sum(value.output.certified and value.candidate_correct for value in audited_outputs)
    exact_calls = sum(any(row["stage"] == "DEXACT" for row in value.output.cascade_rows) for value in audited_outputs)
    unresolved_correct = sum(
        bool(value.output.final_survivors) and value.candidate_correct
        for value in audited_outputs
    )
    successful_stage = {
        (value.output.sequence, value.output.position): next(
            (
                str(row["stage"])
                for row in value.output.cascade_rows
                if int(row["survivors_remaining"]) == 0
            ),
            "uncertified_after_exact_D",
        )
        for value in audited_outputs
    }
    token_stage_counts = {
        "D0": sum(stage == "D0" for stage in successful_stage.values()),
        "D4": sum(stage == "D4" for stage in successful_stage.values()),
        "sparse": sum(stage.startswith("DS") for stage in successful_stage.values()),
        "D6": sum(stage == "D6" for stage in successful_stage.values()),
        "DEXACT": sum(stage == "DEXACT" for stage in successful_stage.values()),
        "uncertified_after_exact_D": sum(
            stage == "uncertified_after_exact_D" for stage in successful_stage.values()
        ),
    }
    if not failures:
        failures = [
            {
                **_empty_table_row(
                    run_id=output_id, table="failure_reproductions.csv"
                ),
                "status": "no_failures",
                "containment_status": "contained",
            }
        ]
    tables = {
        "direct_d_survivor_results.csv": survivor_results,
        "direct_d_precision_progression.csv": [*precision_rows, *exact_rows],
        "sparse_d_corrections.csv": sparse_rows,
        "exact_d_fallback.csv": exact_rows,
        "proof_cascade.csv": cascade_rows,
        "runtime_traffic.csv": traffic_rows,
        "soundness_audit.csv": soundness_rows,
        "failure_reproductions.csv": failures,
    }
    tables = {
        name: rows or [_empty_table_row(run_id=output_id, table=name)]
        for name, rows in tables.items()
    }
    table_hashes = {
        name: _write_csv(run_dir / "tables" / name, rows)
        for name, rows in tables.items()
    }
    elapsed = time.perf_counter() - started
    summary = {
        "schema": "rankbounds-candidate-major-survivor-cascade-v1",
        "status": "complete" if containment_failures == 0 and false_certificates == 0 else "blocked",
        "run_id": output_id,
        "coarse_run_id": coarse.run_id,
        "coarse_summary_sha256": coarse.summary_sha,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_content_hash_verified": True,
        "folded_g_sha256": g_auth.sha256,
        "positions": len(tokens),
        "correct_candidates": correct,
        "certified_correct_candidates": certified_correct,
        "conditional_certificate_rate": certified_correct / correct if correct else None,
        "unconditional_certificate_rate": certified_correct / len(tokens),
        "exact_D_fallback_positions": exact_calls,
        "exact_D_fallback_rate": exact_calls / len(tokens),
        "token_first_successful_stage_counts": token_stage_counts,
        "tokens_certified_at_D0": token_stage_counts["D0"],
        "tokens_certified_at_D4": token_stage_counts["D4"],
        "tokens_certified_by_sparse": token_stage_counts["sparse"],
        "tokens_certified_at_D6": token_stage_counts["D6"],
        "tokens_certified_at_exact_D": token_stage_counts["DEXACT"],
        "unresolved_after_exact_D_correct_candidates": unresolved_correct,
        "unresolved_after_exact_D_correct_candidate_rate": unresolved_correct / correct if correct else None,
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "pair_false_certificates": pair_false_certificates,
        "static_direct_D_bytes_observed": static_bytes,
        "direct_D_record_count": len(record_checksums),
        "runtime_direct_D_records_fetched": sum(
            int(value.output.cascade_rows[-1]["cumulative_direct_D_records_fetched"])
            for value in audited_outputs
        ),
        "direct_D_record_manifest_sha256": _canonical_sha(
            {"checksums": sorted(record_checksums)}
        ),
        "median_runtime_logical_bytes": float(np.median([value.output.cumulative_logical_bytes for value in audited_outputs])),
        "p95_runtime_logical_bytes": float(np.quantile([value.output.cumulative_logical_bytes for value in audited_outputs], 0.95)),
        "median_runtime_pages_4k": float(
            np.median([value.output.cumulative_pages_4k for value in audited_outputs])
        ),
        "p95_runtime_pages_4k": float(
            np.quantile(
                [value.output.cumulative_pages_4k for value in audited_outputs],
                0.95,
            )
        ),
        "elapsed_seconds": elapsed,
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    summary_sha = _write_json(run_dir / "summary.json", summary)
    _write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-candidate-major-survivor-cascade-provenance-v1",
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "model_content_hash_verified": True,
            "folded_g_sha256": g_auth.sha256,
            "coarse_summary_sha256": coarse.summary_sha,
            "coarse_table_hashes": dict(coarse.table_hashes),
            "source_tensor_hashes": observed_hashes,
            "direct_D_record_manifest_sha256": summary["direct_D_record_manifest_sha256"],
            "test_opened": False,
        },
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine survivor direct-D cascade\n\n"
        f"Coarse run: `{coarse.run_id}`; positions: {len(tokens)}.\n\n"
        f"Conditional certification: {summary['conditional_certificate_rate']}; "
        f"exact-D fallback rate: {summary['exact_D_fallback_rate']}.\n\n"
        f"Containment failures: {containment_failures}; false certificates: {false_certificates}.\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        f"# Status\n\n{summary['status']}; test unopened.\n", encoding="utf-8"
    )
    _write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {"status": summary["status"], "summary_sha256": summary_sha, "test_opened": False},
    )
    progress_path = run_dir / "checkpoints" / "progress.json"
    if progress_path.is_file():
        progress = _load_json(progress_path)
        progress.update(status=summary["status"], summary_sha256=summary_sha)
        _write_json(progress_path, progress)
    if containment_failures or false_certificates:
        raise SurvivorCascadeError(
            f"genuine cascade blocked: containment_failures={containment_failures}, "
            f"false_certificates={false_certificates}"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--coarse-run-id", required=True)
    parser.add_argument("--output-run-id")
    parser.add_argument(
        "--sparse-counts",
        default=",".join(map(str, DEFAULT_SPARSE_COUNTS)),
        help="comma-separated ascending selected-cascade counts (maximum 32)",
    )
    parser.add_argument(
        "--diagnostic-sparse-counts",
        default=",".join(map(str, DEFAULT_DIAGNOSTIC_SPARSE_COUNTS)),
        help="comma-separated branch-only counts above the selected sparse cap",
    )
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.sparse_counts.split(",") if value)
    diagnostic_counts = tuple(
        int(value) for value in args.diagnostic_sparse_counts.split(",") if value
    )
    summary = run(
        work_dir=args.work_dir,
        coarse_run_id=args.coarse_run_id,
        output_run_id=args.output_run_id,
        sparse_counts=counts,
        diagnostic_sparse_counts=diagnostic_counts,
    )
    print(
        json.dumps(
            {
                "run_id": summary["run_id"],
                "status": summary["status"],
                "conditional_certificate_rate": summary["conditional_certificate_rate"],
                "exact_D_fallback_rate": summary["exact_D_fallback_rate"],
                "containment_failures": summary["containment_failures"],
                "false_certificates": summary["false_certificates"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
