"""Authenticated genuine top-two candidate proof experiment.

Rank one is reused from a completed top-one validation plus survivor cascade.
Rank two is derived only from runtime base scores (descending score, then
ascending token ID), receives one complete width-512 candidate-major scan, and
then uses the same signed D4/sparse/D6/exact-D survivor cascade.  AuditToken is
accepted only by the post-hoc audit function after every deployment decision.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from blockwise_bounds import activation_block_l2_norms_upper, blockwise_l2_bound_from_norms
from candidate_major_builder import (
    MIN_SUBNORMAL,
    V,
    W,
    block_norms_upper,
    build_expert_t_chunk,
    candidate_seed,
    direct_pair_from_t_chunk,
    encoded_chunk_checksum,
    nonnegative_product_upper,
    up,
)
from compact_norms import decode_float32_upper, encode_float32_upper
from genuine_inputs import AuditToken, audit_margin_interval, load_genuine_inputs
from genuine_survivor_cascade import (
    DEFAULT_DIAGNOSTIC_SPARSE_COUNTS,
    DEFAULT_SPARSE_COUNTS,
    AuthenticatedCoarseRun,
    AuditedTokenOutput,
    CoarseTokenSurvivors,
    SanitizedDeploymentToken,
    TokenCascadeOutput,
    _source_backend,
    audit_token_output,
    authenticate_coarse_run,
    construct_competitor_rows,
    execute_token_cascade,
    sanitize_deployment_token,
)
from interval_dual_cache import EXPECTED_SHA256 as G_SHA
from interval_dual_cache import open_folded_g
from multi_candidate import shadow_top_candidates
from vocabulary_scan import scan_chunk, validate_complete_coverage


SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
WIDTH = 512
CHUNK_ROWS = 8192
PAGE_BYTES = 4096
COMPLETE_STATUS = "complete_0_through_248319_exactly_once"
CASCADE_STATUS = "complete_via_prior_scan_plus_refined_survivors"
DEFAULT_COARSE_RUN = "validation"
DEFAULT_CASCADE_RUN = "validation_survivor_direct_d"
DEFAULT_OUTPUT_RUN = "multi_candidate"
REQUIRED_TOP_ONE_CASCADE_TABLES = (
    "direct_d_survivor_results.csv",
    "direct_d_precision_progression.csv",
    "sparse_d_corrections.csv",
    "exact_d_fallback.csv",
    "proof_cascade.csv",
    "runtime_traffic.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)
IMPLEMENTATION_FILES = (
    "src/genuine_multi_candidate.py",
    "src/genuine_survivor_cascade.py",
    "src/genuine_inputs.py",
    "src/candidate_major_builder.py",
    "src/blockwise_bounds.py",
    "src/compact_norms.py",
    "src/vocabulary_scan.py",
    "src/multi_candidate.py",
    "src/progressive_direct_d.py",
    "src/sparse_direct_d.py",
    "src/interval_dual_cache.py",
    "scripts/run_multi_candidate.ps1",
)
SOURCE_BACKEND_FILES = (
    "experiments/rankbounds_signed_dual_atlas_v1/src/dual_database.py",
    "experiments/rankbounds_signed_dual_atlas_v1/src/dual_reference.py",
)


class TopOneAuthenticationError(RuntimeError):
    """The reused top-one chain is incomplete or unauthenticated."""


class MultiCandidateError(RuntimeError):
    """A top-two deployment or audit invariant failed."""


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


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "ascii"
        )
    ).hexdigest()


def _implementation_hashes(work_dir: Path, repo: Path) -> dict[str, str]:
    paths = {
        relative: Path(work_dir) / Path(relative)
        for relative in IMPLEMENTATION_FILES
    }
    paths.update(
        {relative: Path(repo) / Path(relative) for relative in SOURCE_BACKEND_FILES}
    )
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise MultiCandidateError(
            "top-two implementation dependency is missing: " + ", ".join(missing)
        )
    return {name: sha256_file(path) for name, path in sorted(paths.items())}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TopOneAuthenticationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise TopOneAuthenticationError(f"JSON root is not an object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise TopOneAuthenticationError(f"CSV has no header: {path}")
            return [dict(row) for row in reader]
    except OSError as error:
        raise TopOneAuthenticationError(f"cannot read CSV: {path}") from error


def _bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise TopOneAuthenticationError(f"{name} is not Boolean: {value!r}")


def _sha(value: object, *, name: str) -> str:
    normalized = str(value).strip().casefold()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise TopOneAuthenticationError(f"{name} is not a SHA-256 digest")
    return normalized


def _safe_run_id(value: str) -> str:
    result = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", result):
        raise ValueError("run ID contains unsafe path characters")
    return result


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
    values = [dict(row) for row in rows] or [{"status": "no_rows"}]
    fields: list[str] = []
    for row in values:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


@dataclass(frozen=True)
class TopOneTokenResult:
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    certified: bool
    final_survivors: tuple[int, ...]
    logical_bytes: int
    pages_4k: int

    @property
    def key(self) -> tuple[str, int]:
        return self.sequence, self.position


@dataclass(frozen=True)
class AuthenticatedTopOneChain:
    coarse: AuthenticatedCoarseRun
    coarse_artifact_hashes: Mapping[str, str]
    cascade_run_id: str
    cascade_run_dir: Path
    cascade_artifact_hashes: Mapping[str, str]
    cascade_summary_sha: str
    cascade_provenance_sha: str
    cascade_table_hashes: Mapping[str, str]
    width512_scan_sha: str
    tokens: tuple[TopOneTokenResult, ...]


def _parse_ids(value: object) -> tuple[int, ...]:
    text = str(value or "").strip()
    if not text:
        return ()
    try:
        result = tuple(int(item) for item in text.split(";") if item != "")
    except ValueError as error:
        raise TopOneAuthenticationError("invalid final survivor ID list") from error
    if tuple(sorted(set(result))) != result or any(
        item < 0 or item >= V for item in result
    ):
        raise TopOneAuthenticationError("invalid final survivor IDs")
    return result


def authenticate_top_one_chain(
    work_dir: Path,
    *,
    coarse_run_id: str = DEFAULT_COARSE_RUN,
    cascade_run_id: str = DEFAULT_CASCADE_RUN,
) -> AuthenticatedTopOneChain:
    """Authenticate the complete top-one all-width scan and signed cascade."""

    work = Path(work_dir).resolve()
    coarse = authenticate_coarse_run(work, coarse_run_id)
    expected_selection = tuple(
        (sequence, position)
        for sequence in (
            "instruction_val_01",
            "math_val_01",
            "prose_val_01",
            "structured_val_01",
        )
        for position in range(8)
    )
    coarse_summary = _load_json(coarse.run_dir / "summary.json")
    if (
        coarse_summary.get("schema") != "rankbounds-candidate-major-genuine-stage-v1"
        or coarse.stage != "validation"
        or coarse.selection != expected_selection
    ):
        raise TopOneAuthenticationError("top-one coarse source is not complete 32-position validation")
    coarse_artifact_paths = {
        name: coarse.run_dir / name
        for name in (
            "summary.json",
            "provenance.json",
            "resolved_config.json",
            "checkpoints/run_complete.json",
        )
    }
    if any(not path.is_file() for path in coarse_artifact_paths.values()):
        raise TopOneAuthenticationError("top-one coarse hash-chain artifact is missing")
    coarse_artifact_hashes = {
        name: sha256_file(path) for name, path in coarse_artifact_paths.items()
    }

    # The rank-two experiment measures only width 512, but must first prove
    # that the reused top-one run really contains its predeclared all-width comparison.
    scan_path = coarse.run_dir / "tables" / "full_vocabulary_scan.csv"
    if sha256_file(scan_path) != coarse.table_hashes["full_vocabulary_scan.csv"]:
        raise TopOneAuthenticationError("top-one full-vocabulary scan hash changed")
    width_rows = [row for row in _read_csv(scan_path) if int(row["block_width"]) == WIDTH]
    coarse_by_key = {token.key: token for token in coarse.tokens}
    if len(width_rows) != 32:
        raise TopOneAuthenticationError("top-one run lacks 32 width-512 scan rows")
    seen: set[tuple[str, int]] = set()
    for row in width_rows:
        key = (str(row["sequence"]), int(row["token_position"]))
        if key in seen or key not in coarse_by_key:
            raise TopOneAuthenticationError("top-one width-512 token identity differs")
        seen.add(key)
        expected = coarse_by_key[key]
        if (
            int(row["candidate"]) != expected.candidate
            or row.get("trace_sha") != expected.trace_sha
            or (
                row.get("rows_covered") not in {None, ""}
                and int(row["rows_covered"]) != V
            )
            or (
                row.get("competitor_rows_covered") not in {None, ""}
                and int(row["competitor_rows_covered"]) != V - 1
            )
            or row.get("complete_vocabulary_status") != COMPLETE_STATUS
            or row.get("evidence_grade") != GRADE_B2
            or row.get("containment_status") != "contained"
            or int(row.get("containment_failures", -1)) != 0
            or _bool(row.get("test_opened"), name="top-one width512 test_opened")
        ):
            raise TopOneAuthenticationError("top-one width-512 row is not deployable")
    if seen != set(coarse.selection):
        raise TopOneAuthenticationError("top-one width-512 scan does not cover the selection")

    selected_cascade = _safe_run_id(cascade_run_id)
    cascade_dir = work / "runs" / selected_cascade
    summary_path = cascade_dir / "summary.json"
    provenance_path = cascade_dir / "provenance.json"
    resolved_path = cascade_dir / "resolved_config.json"
    checkpoint_path = cascade_dir / "checkpoints" / "run_complete.json"
    for path in (summary_path, provenance_path, resolved_path, checkpoint_path):
        if not path.is_file():
            raise TopOneAuthenticationError(f"required top-one cascade artifact is missing: {path}")
    summary_sha = sha256_file(summary_path)
    summary = _load_json(summary_path)
    provenance = _load_json(provenance_path)
    resolved = _load_json(resolved_path)
    checkpoint = _load_json(checkpoint_path)
    cascade_artifact_hashes = {
        "summary.json": summary_sha,
        "provenance.json": sha256_file(provenance_path),
        "resolved_config.json": sha256_file(resolved_path),
        "checkpoints/run_complete.json": sha256_file(checkpoint_path),
    }
    if (
        summary.get("schema") != "rankbounds-candidate-major-survivor-cascade-v1"
        or summary.get("status") != "complete"
        or summary.get("run_id") != selected_cascade
        or summary.get("coarse_run_id") != coarse.run_id
        or summary.get("coarse_summary_sha256") != coarse.summary_sha
        or summary.get("source_commit") != SOURCE_COMMIT
        or summary.get("model_sha256") != MODEL_SHA
        or summary.get("folded_g_sha256") != G_SHA
        or int(summary.get("positions", -1)) != 32
        or int(summary.get("containment_failures", -1)) != 0
        or int(summary.get("false_certificates", -1)) != 0
        or int(summary.get("pair_false_certificates", -1)) != 0
        or summary.get("model_content_hash_verified") is not True
        or _bool(summary.get("test_opened"), name="cascade summary test_opened")
    ):
        raise TopOneAuthenticationError("top-one cascade summary identity or soundness differs")
    if (
        checkpoint.get("status") != "complete"
        or checkpoint.get("summary_sha256") != summary_sha
        or _bool(checkpoint.get("test_opened", False), name="cascade checkpoint test_opened")
    ):
        raise TopOneAuthenticationError("top-one cascade checkpoint does not bind summary")
    if (
        resolved.get("schema")
        != "rankbounds-candidate-major-survivor-cascade-config-v1"
        or resolved.get("run_id") != selected_cascade
        or resolved.get("coarse_run_id") != coarse.run_id
        or resolved.get("coarse_summary_sha256") != coarse.summary_sha
        or tuple((str(item[0]), int(item[1])) for item in resolved.get("selection", []))
        != coarse.selection
        or resolved.get("source_commit") != SOURCE_COMMIT
        or resolved.get("model_sha256") != MODEL_SHA
        or resolved.get("model_content_hash_verified") is not True
        or resolved.get("folded_g_sha256") != G_SHA
        or _bool(resolved.get("test_opened"), name="cascade resolved test_opened")
    ):
        raise TopOneAuthenticationError("top-one cascade resolved config differs")
    if (
        provenance.get("schema")
        != "rankbounds-candidate-major-survivor-cascade-provenance-v1"
        or provenance.get("source_commit") != SOURCE_COMMIT
        or provenance.get("model_sha256") != MODEL_SHA
        or provenance.get("model_content_hash_verified") is not True
        or provenance.get("folded_g_sha256") != G_SHA
        or provenance.get("coarse_summary_sha256") != coarse.summary_sha
        or dict(provenance.get("coarse_table_hashes", {})) != dict(coarse.table_hashes)
        or provenance.get("direct_D_record_manifest_sha256")
        != summary.get("direct_D_record_manifest_sha256")
        or _bool(provenance.get("test_opened"), name="cascade provenance test_opened")
    ):
        raise TopOneAuthenticationError("top-one cascade provenance differs")
    raw_expert_hashes = provenance.get("source_tensor_hashes")
    if not isinstance(raw_expert_hashes, Mapping):
        raise TopOneAuthenticationError("top-one cascade lacks source expert hashes")
    for expert, digest in raw_expert_hashes.items():
        if coarse.source_tensor_hashes.get(int(expert)) != _sha(digest, name="source expert hash"):
            raise TopOneAuthenticationError("top-one coarse/cascade expert hash differs")

    raw_table_hashes = summary.get("table_hashes")
    if not isinstance(raw_table_hashes, Mapping):
        raise TopOneAuthenticationError("top-one cascade summary lacks table hashes")
    table_hashes: dict[str, str] = {}
    for name in REQUIRED_TOP_ONE_CASCADE_TABLES:
        expected = _sha(raw_table_hashes.get(name), name=f"top-one cascade table {name}")
        path = cascade_dir / "tables" / name
        if not path.is_file() or sha256_file(path) != expected:
            raise TopOneAuthenticationError(f"top-one cascade table hash differs: {name}")
        table_hashes[name] = expected

    result_rows = _read_csv(cascade_dir / "tables" / "direct_d_survivor_results.csv")
    if len(result_rows) != 32:
        raise TopOneAuthenticationError("top-one cascade result count differs")
    results: list[TopOneTokenResult] = []
    seen.clear()
    for row in result_rows:
        key = (str(row["sequence"]), int(row["token_position"]))
        if key in seen or key not in coarse_by_key:
            raise TopOneAuthenticationError("top-one cascade token identity differs")
        seen.add(key)
        coarse_token = coarse_by_key[key]
        survivors = _parse_ids(row.get("final_survivor_ids"))
        certified = _bool(row.get("certified"), name="top-one certified")
        logical_bytes = int(row["total_logical_bytes"])
        pages_4k = int(row["total_pages_4k"])
        if (
            int(row["candidate"]) != coarse_token.candidate
            or coarse_token.candidate in survivors
            or row.get("trace_sha") != coarse_token.trace_sha
            or row.get("evidence_grade") != GRADE_B2
            or row.get("containment_status") != "contained"
            or int(row.get("containment_failures", -1)) != 0
            or _bool(row.get("false_certificate"), name="top-one false_certificate")
            or _bool(row.get("test_opened"), name="top-one result test_opened")
            or certified != (len(survivors) == 0)
            or logical_bytes < 0
            or pages_4k < 0
            or pages_4k * PAGE_BYTES < logical_bytes
        ):
            raise TopOneAuthenticationError("top-one cascade result is invalid")
        results.append(
            TopOneTokenResult(
                sequence=key[0],
                position=key[1],
                trace_sha=coarse_token.trace_sha,
                candidate=coarse_token.candidate,
                certified=certified,
                final_survivors=survivors,
                logical_bytes=logical_bytes,
                pages_4k=pages_4k,
            )
        )
    if seen != set(coarse.selection):
        raise TopOneAuthenticationError("top-one cascade does not cover every validation token")
    result_by_key = {value.key: value for value in results}
    proof_rows = _read_csv(cascade_dir / "tables" / "proof_cascade.csv")
    proof_by_key: dict[tuple[str, int], list[dict[str, str]]] = {
        key: [] for key in coarse.selection
    }
    def stage_order(stage: str) -> int:
        if stage == "D0":
            return 0
        if stage == "D4":
            return 10
        if stage.startswith("DS") and stage[2:].isdigit():
            return 20 + int(stage[2:])
        if stage == "D6":
            return 1000
        if stage == "DEXACT":
            return 2000
        return -1
    for row in proof_rows:
        key = (str(row["sequence"]), int(row["token_position"]))
        if key not in proof_by_key:
            raise TopOneAuthenticationError("top-one proof row is outside validation selection")
        if (
            int(row["candidate"]) != coarse_by_key[key].candidate
            or row.get("trace_sha") != coarse_by_key[key].trace_sha
            or row.get("evidence_grade") != GRADE_B2
            or row.get("containment_status") != "contained"
            or int(row.get("containment_failures", -1)) != 0
            or _bool(row.get("false_certificate"), name="top-one proof false_certificate")
            or _bool(row.get("test_opened"), name="top-one proof test_opened")
            or stage_order(str(row.get("stage"))) < 0
        ):
            raise TopOneAuthenticationError("top-one proof-cascade row is invalid")
        proof_by_key[key].append(row)
    for key, rows in proof_by_key.items():
        if not rows:
            raise TopOneAuthenticationError("top-one proof cascade lacks a validation token")
        observed_orders = [stage_order(str(row["stage"])) for row in rows]
        if observed_orders != sorted(observed_orders):
            raise TopOneAuthenticationError("top-one proof stages are out of execution order")
        ordered = rows
        stages = [str(row["stage"]) for row in ordered]
        counts = [int(row["survivors_remaining"]) for row in ordered]
        initial_count = len(coarse_by_key[key].survivor_ids)
        result = result_by_key[key]
        if (
            stages[0] != "D0"
            or len(stages) != len(set(stages))
            or counts != sorted(counts, reverse=True)
            or counts[0] != initial_count
            or counts[-1] != len(result.final_survivors)
            or (initial_count > 0 and "D4" not in stages)
            or (counts[-1] > 0 and stages[-1] != "DEXACT")
            or int(ordered[-1]["cumulative_logical_bytes"]) != result.logical_bytes
            or int(ordered[-1]["cumulative_pages_4k"]) != result.pages_4k
        ):
            raise TopOneAuthenticationError("top-one proof cascade is incomplete or nonmonotone")
    results.sort(key=lambda item: coarse.selection.index(item.key))
    return AuthenticatedTopOneChain(
        coarse=coarse,
        coarse_artifact_hashes=coarse_artifact_hashes,
        cascade_run_id=selected_cascade,
        cascade_run_dir=cascade_dir,
        cascade_artifact_hashes=cascade_artifact_hashes,
        cascade_summary_sha=summary_sha,
        cascade_provenance_sha=cascade_artifact_hashes["provenance.json"],
        cascade_table_hashes=table_hashes,
        width512_scan_sha=sha256_file(scan_path),
        tokens=tuple(results),
    )


def derive_rank_two_token(
    token: SanitizedDeploymentToken,
) -> tuple[tuple[int, int], SanitizedDeploymentToken]:
    """Derive rank one/two from runtime base-score centres only."""

    if not isinstance(token, SanitizedDeploymentToken):
        raise TypeError("rank-two derivation requires SanitizedDeploymentToken")
    candidates = shadow_top_candidates(token.base_scores, 2)
    if candidates[0] != token.candidate:
        raise MultiCandidateError("reloaded top-one candidate differs from base-score ordering")
    return (candidates[0], candidates[1]), replace(token, candidate=candidates[1])


def _base_margin_chunk(
    token: SanitizedDeploymentToken, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray]:
    if not (0 <= start < stop <= V):
        raise ValueError("base-margin chunk is outside the vocabulary")
    scores = token.base_scores[start:stop]
    error = token.base_error[start:stop]
    candidate_score = float(token.base_scores[token.candidate])
    centre = np.asarray(candidate_score - scores, dtype=np.float64)
    subtraction = up(
        np.finfo(np.float64).eps * (abs(candidate_score) + np.abs(scores)) + MIN_SUBNORMAL
    )
    radius = up(float(token.base_error[token.candidate]) + error)
    return centre, up(radius + subtraction)


@dataclass(frozen=True)
class CandidateScreenResult:
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    survivor_ids: tuple[int, ...]
    lower: np.ndarray
    upper: np.ndarray
    chunk_ranges: tuple[tuple[int, int], ...]
    chunk_checksums: tuple[str, ...]
    scan_manifest_sha: str
    logical_bytes: int
    pages_4k: int
    minimum_lower_margin: float
    largest_upper_margin: float

    def __post_init__(self) -> None:
        lower = np.ascontiguousarray(np.asarray(self.lower, dtype=np.float64))
        upper = np.ascontiguousarray(np.asarray(self.upper, dtype=np.float64))
        if lower.shape != (V,) or upper.shape != (V,) or np.any(lower > upper):
            raise ValueError("candidate screen interval geometry is invalid")
        if tuple(sorted(set(self.survivor_ids))) != self.survivor_ids:
            raise ValueError("candidate screen survivors are not sorted and unique")
        if any(value < 0 or value >= V or value == self.candidate for value in self.survivor_ids):
            raise ValueError("candidate screen survivor ID is invalid")
        expected_survivors = tuple(
            map(
                int,
                np.flatnonzero(
                    (np.arange(V, dtype=np.int64) != int(self.candidate))
                    & (lower <= 0.0)
                ),
            )
        )
        if self.survivor_ids != expected_survivors:
            raise ValueError("candidate screen survivors do not equal the complete strict scan")
        validate_complete_coverage(self.chunk_ranges, V)
        if len(self.chunk_ranges) != len(self.chunk_checksums):
            raise ValueError("candidate screen chunk checksum count differs")
        for checksum in (*self.chunk_checksums, self.scan_manifest_sha):
            _sha(checksum, name="candidate screen checksum")
        if self.logical_bytes < 0 or self.pages_4k < 0:
            raise ValueError("candidate screen traffic cannot be negative")
        if self.pages_4k * PAGE_BYTES < self.logical_bytes:
            raise ValueError("candidate screen page count undercovers logical bytes")
        lower.flags.writeable = False
        upper.flags.writeable = False
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def key(self) -> tuple[str, int]:
        return self.sequence, self.position

    @property
    def certified(self) -> bool:
        return not self.survivor_ids


@dataclass(frozen=True)
class ScreenBundle:
    results: tuple[CandidateScreenResult, ...]
    build_rows: tuple[dict[str, Any], ...]
    route_soundness_rows: tuple[dict[str, Any], ...]
    chunks: int
    elapsed_seconds: float


CheckpointCallback = Callable[[Mapping[str, Any]], None]


def screen_rank_two_width512(
    *,
    tokens: Sequence[SanitizedDeploymentToken],
    g: np.ndarray,
    residuals: Mapping[int, np.ndarray],
    expert_hashes: Mapping[int, str],
    chunk_rows: int = CHUNK_ROWS,
    checkpoint: CheckpointCallback | None = None,
) -> ScreenBundle:
    """Run one bounded-memory, exactly complete width-512 scan per token.

    This deployment function has no AuditToken/target argument.  Width is a
    constant rather than a tunable parameter because top one already supplied
    the all-width validation comparison.
    """

    started_at = time.perf_counter()
    values = tuple(tokens)
    if not values or len({token.key for token in values}) != len(values):
        raise ValueError("rank-two tokens must be nonempty with unique keys")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if any(not isinstance(token, SanitizedDeploymentToken) for token in values):
        raise TypeError("rank-two screen accepts only SanitizedDeploymentToken")
    if np.asarray(g).shape != (V, 2048):
        raise ValueError("folded G geometry differs")

    chunks = tuple((start, min(V, start + int(chunk_rows))) for start in range(0, V, int(chunk_rows)))
    validate_complete_coverage(chunks, V)
    occurrences: dict[int, dict[int, list[tuple[int, int]]]] = {}
    activation_norms: dict[tuple[int, int], np.ndarray] = {}
    for token_index, token in enumerate(values):
        for slot, expert_raw in enumerate(token.selected_experts):
            expert = int(expert_raw)
            if expert not in residuals or expert not in expert_hashes:
                raise MultiCandidateError(f"rank-two screen lacks expert {expert} input/hash")
            occurrences.setdefault(expert, {}).setdefault(token.candidate, []).append(
                (token_index, slot)
            )
            activation_norms[(token_index, slot)] = activation_block_l2_norms_upper(
                token.activations[slot], WIDTH, dtype=np.float64
            )
    seeds = {
        expert: {
            candidate: candidate_seed(
                np.asarray(g[candidate], dtype=np.float64),
                np.asarray(residuals[expert], dtype=np.float64),
                candidate=candidate,
                expert=expert,
            )
            for candidate in sorted(by_candidate)
        }
        for expert, by_candidate in occurrences.items()
    }
    lowers = [np.empty(V, dtype=np.float64) for _ in values]
    uppers = [np.empty(V, dtype=np.float64) for _ in values]
    survivors: list[list[int]] = [[] for _ in values]
    scan_checksums: list[list[str]] = [[] for _ in values]
    build_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []

    for chunk_index, (start, stop) in enumerate(chunks):
        g_chunk = np.asarray(g[start:stop], dtype=np.float64)
        route_radii = [np.zeros(stop - start, dtype=np.float64) for _ in values]
        for expert in sorted(occurrences):
            residual = np.asarray(residuals[expert], dtype=np.float64)
            t_started = time.perf_counter()
            t = build_expert_t_chunk(g_chunk, residual, expert=expert, start=start)
            t_elapsed = time.perf_counter() - t_started
            for candidate, token_occurrences in sorted(occurrences[expert].items()):
                pair = direct_pair_from_t_chunk(t, seeds[expert][candidate])
                reference = block_norms_upper(pair.absolute_upper, (WIDTH,))[WIDTH]
                encoded = encode_float32_upper(reference)
                decoded = decode_float32_upper(encoded)
                if np.any(decoded < reference):
                    raise MultiCandidateError("float32 upward width-512 norm underestimated")
                checksum = encoded_chunk_checksum(
                    candidate=candidate,
                    expert=expert,
                    start=start,
                    width=WIDTH,
                    encoded=encoded,
                )
                for token_index, slot in token_occurrences:
                    token = values[token_index]
                    bound = np.asarray(
                        blockwise_l2_bound_from_norms(
                            decoded, activation_norms[(token_index, slot)], dtype=np.float64
                        ),
                        dtype=np.float64,
                    )
                    weighted = nonnegative_product_upper(
                        abs(float(token.routing_weights[slot])), bound
                    )
                    route_radii[token_index] = up(route_radii[token_index] + weighted)
                    soundness_rows.append(
                        {
                            "sequence": token.sequence,
                            "token_position": token.position,
                            "trace_sha": token.trace_sha,
                            "candidate": token.candidate,
                            "candidate_rank": 2,
                            "expert": expert,
                            "route_slot": slot,
                            "vocabulary_start": start,
                            "vocabulary_stop": stop,
                            "block_width": WIDTH,
                            "norm_encoding": "float32_upward",
                            "compared_rows": stop - start,
                            "failure_count": 0,
                            "minimum_slack": float(np.min(decoded - reference)),
                            "audited_quantity": (
                                "decoded_float32_norm_minus_binary64_outward_norm"
                            ),
                            "signed_direct_D_dot_evaluated": False,
                            "metadata_checksum": checksum,
                            "containment_status": "contained",
                            "test_opened": False,
                        }
                    )
                build_rows.append(
                    {
                        "candidate": candidate,
                        "candidate_rank": 2,
                        "expert": expert,
                        "vocabulary_start": start,
                        "vocabulary_stop": stop,
                        "block_width": WIDTH,
                        "norm_encoding": "float32_upward",
                        "values": int(encoded.size),
                        "payload_bytes": int(encoded.nbytes),
                        "metadata_checksum": checksum,
                        "T_centre_checksum": t.centre_checksum,
                        "T_radius_checksum": t.radius_checksum,
                        "direct_pair_centre_checksum": pair.centre_checksum,
                        "direct_pair_radius_checksum": pair.radius_checksum,
                        "source_tensor_sha256": expert_hashes[expert],
                        "arithmetic_method": pair.arithmetic_method,
                        "T_build_seconds": t_elapsed,
                        "persisted": False,
                        "test_opened": False,
                    }
                )
        ids = np.arange(start, stop, dtype=np.int64)
        for token_index, token in enumerate(values):
            base_centre, base_radius = _base_margin_chunk(token, start, stop)
            scanned = scan_chunk(
                candidate=token.candidate,
                ids=ids,
                centre_margin=base_centre,
                base_radius=base_radius,
                correction_radius=route_radii[token_index],
            )
            total_radius = up(base_radius + route_radii[token_index])
            lower = np.nextafter(base_centre - total_radius, -np.inf)
            upper = np.nextafter(base_centre + total_radius, np.inf)
            lowers[token_index][start:stop] = lower
            uppers[token_index][start:stop] = upper
            survivors[token_index].extend(map(int, scanned.survivor_ids))
            scan_checksums[token_index].append(
                _canonical_sha(
                    {
                        "candidate": token.candidate,
                        "vocabulary_start": start,
                        "vocabulary_stop": stop,
                        "scan_checksum": scanned.checksum,
                        "lower_sha256": _array_sha(lower.astype("<f8", copy=False)),
                        "upper_sha256": _array_sha(upper.astype("<f8", copy=False)),
                    }
                )
            )
        if checkpoint is not None:
            checkpoint(
                {
                    "status": "in_progress",
                    "stage": "rank2_width512_complete_vocabulary_scan",
                    "chunk_index": chunk_index,
                    "chunk_total": len(chunks),
                    "vocabulary_start": start,
                    "vocabulary_stop": stop,
                    "test_opened": False,
                }
            )

    # Every norm stream physically covers all V rows; candidate exclusion is a
    # logical scan decision and does not erase its stored value.  Page traffic
    # is rounded independently for the eight candidate/expert norm streams and
    # the base-score/error stream, matching the declared candidate-major layout.
    norm_stream_bytes = V * 4
    base_stream_bytes = V * 16
    logical_bytes = 8 * norm_stream_bytes + base_stream_bytes
    pages = 8 * math.ceil(norm_stream_bytes / PAGE_BYTES) + math.ceil(
        base_stream_bytes / PAGE_BYTES
    )
    results: list[CandidateScreenResult] = []
    all_ids = np.arange(V, dtype=np.int64)
    for index, token in enumerate(values):
        survivor_ids = tuple(survivors[index])
        if tuple(sorted(set(survivor_ids))) != survivor_ids:
            raise MultiCandidateError("rank-two survivor stream is not sorted and unique")
        survivor_array = np.asarray(survivor_ids, dtype="<i8")
        manifest = _canonical_sha(
            {
                "candidate": token.candidate,
                "width": WIDTH,
                "chunks": list(scan_checksums[index]),
                "survivor_ids_sha256": _array_sha(survivor_array),
            }
        )
        mask = all_ids != token.candidate
        results.append(
            CandidateScreenResult(
                sequence=token.sequence,
                position=token.position,
                trace_sha=token.trace_sha,
                candidate=token.candidate,
                survivor_ids=survivor_ids,
                lower=lowers[index],
                upper=uppers[index],
                chunk_ranges=chunks,
                chunk_checksums=tuple(scan_checksums[index]),
                scan_manifest_sha=manifest,
                logical_bytes=logical_bytes,
                pages_4k=pages,
                minimum_lower_margin=float(np.min(lowers[index][mask])),
                largest_upper_margin=float(np.max(uppers[index][mask])),
            )
        )
    return ScreenBundle(
        results=tuple(results),
        build_rows=tuple(build_rows),
        route_soundness_rows=tuple(soundness_rows),
        chunks=len(chunks),
        elapsed_seconds=time.perf_counter() - started_at,
    )


@dataclass(frozen=True)
class RankTwoDeploymentOutput:
    token: SanitizedDeploymentToken
    screen: CandidateScreenResult
    cascade: TokenCascadeOutput


def execute_rank_two_cascades(
    *,
    tokens: Sequence[SanitizedDeploymentToken],
    screens: Sequence[CandidateScreenResult],
    g: np.ndarray,
    residuals: Mapping[int, np.ndarray],
    expert_hashes: Mapping[int, str],
    database_root: Path,
    backend: Any,
    sparse_counts: Sequence[int] = DEFAULT_SPARSE_COUNTS,
    diagnostic_sparse_counts: Sequence[int] = DEFAULT_DIAGNOSTIC_SPARSE_COUNTS,
) -> tuple[tuple[RankTwoDeploymentOutput, ...], tuple[str, ...], int]:
    """Refine every rank-two survivor set without accepting audit inputs."""

    token_by_key = {token.key: token for token in tokens}
    screen_by_key = {screen.key: screen for screen in screens}
    if set(token_by_key) != set(screen_by_key) or len(token_by_key) != len(tokens):
        raise MultiCandidateError("rank-two token/screen keys differ")
    outputs: list[RankTwoDeploymentOutput] = []
    checksums: list[str] = []
    static_bytes = 0
    for token in tokens:
        screen = screen_by_key[token.key]
        if screen.candidate != token.candidate or screen.trace_sha != token.trace_sha:
            raise MultiCandidateError("rank-two screen identity differs")
        proposal = CoarseTokenSurvivors(
            sequence=token.sequence,
            position=token.position,
            trace_sha=token.trace_sha,
            candidate=token.candidate,
            survivor_ids=screen.survivor_ids,
            coarse_logical_bytes=screen.logical_bytes,
            coarse_pages_4k=screen.pages_4k,
            survivor_checksum=screen.scan_manifest_sha,
        )
        rows = construct_competitor_rows(
            token=token,
            competitors=screen.survivor_ids,
            g=g,
            residuals=residuals,
            expert_hashes=expert_hashes,
            database_root=database_root,
            backend=backend,
        )
        for competitor_rows in rows.values():
            for route in competitor_rows.routes:
                checksums.append(route.reference_checksum)
                static_bytes += route.static_bytes
        cascade = execute_token_cascade(
            token=token,
            coarse=proposal,
            proof_rows=rows,
            sparse_counts=sparse_counts,
            diagnostic_sparse_counts=diagnostic_sparse_counts,
            exact_pair_evaluator=None,
        )
        outputs.append(RankTwoDeploymentOutput(token, screen, cascade))
    return tuple(outputs), tuple(checksums), static_bytes


@dataclass(frozen=True)
class AuditedRankTwoOutput:
    deployment: RankTwoDeploymentOutput
    audited_cascade: AuditedTokenOutput
    screen_containment_failures: int
    screen_failure_ids: tuple[int, ...]
    candidate_correct: bool
    false_certificate: bool


def _rebase_audit(audit: AuditToken, candidate: int) -> AuditToken:
    scores = np.asarray(audit.exact_scores, dtype=np.float64)
    return AuditToken(
        sequence=audit.sequence,
        position=int(audit.position),
        exact_target=int(audit.exact_target),
        exact_scores=np.ascontiguousarray(scores),
        exact_score_error=np.ascontiguousarray(audit.exact_score_error),
        exact_margin_from_candidate=np.ascontiguousarray(scores[candidate] - scores),
    )


def audit_rank_two_output(
    deployment: RankTwoDeploymentOutput, audit: AuditToken
) -> AuditedRankTwoOutput:
    """Attach AuditToken only after the rank-two screen and cascade finish."""

    token = deployment.token
    if (audit.sequence, int(audit.position)) != token.key:
        raise MultiCandidateError("rank-two audit key differs")
    rebased = _rebase_audit(audit, token.candidate)
    audit_lower, audit_upper = audit_margin_interval(rebased, token.candidate)
    contained = (deployment.screen.lower <= audit_lower) & (
        deployment.screen.upper >= audit_upper
    )
    contained[token.candidate] = True
    failures = int(np.count_nonzero(~contained))
    failure_ids = tuple(map(int, np.flatnonzero(~contained)))
    audited_cascade = audit_token_output(token, deployment.cascade, rebased)
    candidate_correct = token.candidate == int(audit.exact_target)
    false_certificate = bool(
        audited_cascade.false_certificate
        or (deployment.cascade.certified and not candidate_correct)
    )
    return AuditedRankTwoOutput(
        deployment=deployment,
        audited_cascade=audited_cascade,
        screen_containment_failures=failures,
        screen_failure_ids=failure_ids,
        candidate_correct=candidate_correct,
        false_certificate=false_certificate,
    )


def _common(
    token: SanitizedDeploymentToken,
    *,
    run_id: str,
    competitor: object = "all_vocabulary",
    expert: object = "all_selected",
    stage: str = "D0",
    correction_count: int = 0,
    bound_family: str = "rank2_candidate_major_direct_pair_l2",
    evidence_grade: str = GRADE_B2,
    complete_status: str = COMPLETE_STATUS,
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
        "candidate_rank": 2,
        "competitor": competitor,
        "expert": expert,
        "evidence_grade": evidence_grade,
        "bound_family": bound_family,
        "block_width": WIDTH,
        "norm_encoding": "float32_upward",
        "direct_D_stage": stage,
        "correction_count": correction_count,
        "complete_vocabulary_status": complete_status,
        "containment_status": "contained",
        "test_opened": False,
    }


def _empty_table_row(
    *, run_id: str, table: str, stage: str, bound_family: str
) -> dict[str, Any]:
    """Emit an explicit schema-complete sentinel for an unneeded stage."""

    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable",
        "split": "validation",
        "sequence": "not_applicable",
        "token_position": "not_applicable",
        "candidate": "not_applicable",
        "candidate_rank": 2,
        "competitor": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": GRADE_B2,
        "bound_family": bound_family,
        "block_width": WIDTH,
        "norm_encoding": "float32_upward",
        "direct_D_stage": stage,
        "correction_count": 0,
        "complete_vocabulary_status": CASCADE_STATUS,
        "containment_status": "not_applicable",
        "test_opened": False,
        "status": "no_rows",
        "table": table,
    }


def _prepare_run(work_dir: Path, run_id: str) -> tuple[Path, Path]:
    run_dir = Path(work_dir) / "runs" / _safe_run_id(run_id)
    if (run_dir / "checkpoints" / "run_complete.json").is_file():
        raise MultiCandidateError(
            f"refusing to overwrite completed top-two run: {run_dir}"
        )
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    database = Path(work_dir) / "databases" / _safe_run_id(run_id) / "direct_D"
    database.mkdir(parents=True, exist_ok=True)
    return run_dir, database


def run(
    *,
    work_dir: Path,
    coarse_run_id: str = DEFAULT_COARSE_RUN,
    cascade_run_id: str = DEFAULT_CASCADE_RUN,
    output_run_id: str = DEFAULT_OUTPUT_RUN,
    chunk_rows: int = CHUNK_ROWS,
    sparse_counts: Sequence[int] = DEFAULT_SPARSE_COUNTS,
    diagnostic_sparse_counts: Sequence[int] = DEFAULT_DIAGNOSTIC_SPARSE_COUNTS,
) -> dict[str, Any]:
    """Run genuine top-two validation after the top-one chain is complete."""

    started = time.perf_counter()
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    chain = authenticate_top_one_chain(
        work, coarse_run_id=coarse_run_id, cascade_run_id=cascade_run_id
    )
    model_path = repo / "Qwen3.6-35B-A3B-Q8_0.gguf"
    if sha256_file(model_path) != MODEL_SHA:
        raise MultiCandidateError("authoritative GGUF content SHA-256 differs")
    implementation_hashes = _implementation_hashes(work, repo)
    driver_sha = implementation_hashes["src/genuine_multi_candidate.py"]
    output_id = _safe_run_id(output_run_id)
    if output_id in {chain.coarse.run_id, chain.cascade_run_id}:
        raise ValueError("top-two output run must differ from both reused runs")
    run_dir, database = _prepare_run(work, output_id)
    resolved = {
        "schema": "rankbounds-candidate-major-top-two-config-v1",
        "run_id": output_id,
        "coarse_run_id": chain.coarse.run_id,
        "coarse_summary_sha256": chain.coarse.summary_sha,
        "coarse_artifact_hashes": dict(chain.coarse_artifact_hashes),
        "top_one_cascade_run_id": chain.cascade_run_id,
        "top_one_cascade_summary_sha256": chain.cascade_summary_sha,
        "top_one_cascade_artifact_hashes": dict(chain.cascade_artifact_hashes),
        "selection": [list(value) for value in chain.coarse.selection],
        "candidate_source": "runtime_base_scores_top2_descending_score_ascending_token_id",
        "new_hypothesis_rank": 2,
        "block_widths_measured": [WIDTH],
        "norm_encoding": "float32_upward",
        "chunk_rows": int(chunk_rows),
        "sparse_counts": list(map(int, sparse_counts)),
        "diagnostic_sparse_counts": list(map(int, diagnostic_sparse_counts)),
        "signed_survivor_stages": [
            "D4",
            *(f"DS{value}" for value in sparse_counts),
            "D6",
            "DEXACT",
        ],
        "audit_policy": "AuditToken_posthoc_only_after_all_deployment_outputs",
        "target_routing": False,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "folded_g_sha256": G_SHA,
        "model_content_hash_verified": True,
        "implementation_hashes": implementation_hashes,
        "test_opened": False,
    }
    candidates_config = work / "config" / "candidates.json"
    if not candidates_config.is_file():
        raise MultiCandidateError("candidate-policy config is missing")
    candidate_policy = _load_json(candidates_config)
    if (
        candidate_policy.get("schema")
        != "rankbounds-candidate-major-candidate-config-v1"
        or candidate_policy.get("primary_candidate_source")
        != "shadow_top_1_lowest_id_tie"
        or candidate_policy.get("secondary_candidate_source")
        != "shadow_top_2_after_top_1_validation"
        or candidate_policy.get("target_label_routing_forbidden") is not True
    ):
        raise MultiCandidateError("candidate-policy config differs from the frozen top-two rule")
    candidates_config_sha = sha256_file(candidates_config)
    resolved["candidate_policy_config_sha256"] = candidates_config_sha
    resolved_sha = _write_json(run_dir / "resolved_config.json", resolved)
    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = open_folded_g(g_path, verify_hash=True)
    genuine = load_genuine_inputs(
        g=g,
        model_path=model_path,
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=chain.coarse.selection,
    )
    if (
        genuine.train_positions_authenticated != 64
        or genuine.validation_positions_authenticated != 32
        or genuine.test_positions_opened != 0
    ):
        raise MultiCandidateError("genuine corpus authentication or test gate differs")
    top_one_by_key = {value.key: value for value in chain.tokens}
    rank_two_tokens: list[SanitizedDeploymentToken] = []
    candidate_pairs: dict[tuple[str, int], tuple[int, int]] = {}
    for deployment in genuine.deployment:
        top_one_token = sanitize_deployment_token(deployment)
        pair, rank_two = derive_rank_two_token(top_one_token)
        reused = top_one_by_key.get(top_one_token.key)
        if (
            reused is None
            or pair[0] != reused.candidate
            or top_one_token.trace_sha != reused.trace_sha
        ):
            raise MultiCandidateError("runtime rank-one identity differs from reused chain")
        candidate_pairs[top_one_token.key] = pair
        rank_two_tokens.append(rank_two)
    if tuple(token.key for token in rank_two_tokens) != chain.coarse.selection:
        raise MultiCandidateError("rank-two token order differs from top-one selection")
    expert_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in genuine.expert_rows
    }
    for expert, digest in expert_hashes.items():
        if chain.coarse.source_tensor_hashes.get(expert) != digest:
            raise MultiCandidateError(f"expert {expert} hash differs from top-one run")

    def checkpoint(value: Mapping[str, Any]) -> None:
        _write_json(run_dir / "checkpoints" / "rank2_scan_progress.json", dict(value))

    screen_bundle = screen_rank_two_width512(
        tokens=rank_two_tokens,
        g=g,
        residuals=genuine.residuals,
        expert_hashes=expert_hashes,
        chunk_rows=chunk_rows,
        checkpoint=checkpoint,
    )
    backend = _source_backend(repo / "experiments" / "rankbounds_signed_dual_atlas_v1")
    deployment_outputs, record_checksums, static_bytes = execute_rank_two_cascades(
        tokens=rank_two_tokens,
        screens=screen_bundle.results,
        g=g,
        residuals=genuine.residuals,
        expert_hashes=expert_hashes,
        database_root=database,
        backend=backend,
        sparse_counts=sparse_counts,
        diagnostic_sparse_counts=diagnostic_sparse_counts,
    )

    # This is the first point at which AuditToken is consumed.
    audit_by_key = {
        (audit.sequence, int(audit.position)): audit for audit in genuine.audit
    }
    if (
        len(audit_by_key) != len(genuine.audit)
        or set(audit_by_key) != set(chain.coarse.selection)
    ):
        raise MultiCandidateError("rank-two post-hoc audit selection differs")
    audited = tuple(
        audit_rank_two_output(output, audit_by_key[output.token.key])
        for output in deployment_outputs
    )

    scan_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    precision_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    cascade_rows: list[dict[str, Any]] = []
    survivor_result_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []
    multi_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    top_one_by_key = {value.key: value for value in chain.tokens}

    for value in audited:
        token = value.deployment.token
        screen = value.deployment.screen
        cascade = value.deployment.cascade
        audit = audit_by_key[token.key]
        top_one = top_one_by_key[token.key]
        rank_one, rank_two = candidate_pairs[token.key]
        if rank_two != token.candidate or rank_one != top_one.candidate:
            raise MultiCandidateError("candidate-pair identity changed")
        if top_one.certified and cascade.certified:
            raise MultiCandidateError("two distinct candidates received strict certificates")
        certified_token = (
            rank_one if top_one.certified else (rank_two if cascade.certified else None)
        )
        false_certificate = bool(
            certified_token is not None and certified_token != int(audit.exact_target)
        )
        total_containment = (
            value.screen_containment_failures
            + value.audited_cascade.containment_failures
        )
        common = _common(token, run_id=output_id)
        soundness_rows.append(
            {
                **_common(
                    token,
                    run_id=output_id,
                    competitor="all_vocabulary",
                    bound_family="rank2_complete_scan_posthoc_containment",
                ),
                "rows_audited": V - 1,
                "failure_count": value.screen_containment_failures,
                "failure_ids": ";".join(map(str, value.screen_failure_ids)),
                "containment_status": (
                    "contained" if value.screen_containment_failures == 0 else "failure"
                ),
            }
        )
        for competitor in value.screen_failure_ids:
            failure_rows.append(
                {
                    **_common(
                        token,
                        run_id=output_id,
                        competitor=competitor,
                        bound_family="rank2_scan_failure_reproduction",
                    ),
                    "lower": float(screen.lower[competitor]),
                    "upper": float(screen.upper[competitor]),
                    "failure_kind": "exact_continuous_margin_outside_complete_scan_interval",
                    "containment_status": "failure",
                    "reproduction_command": (
                        f"run_multi_candidate.ps1 -CoarseRunId {chain.coarse.run_id} "
                        f"-CascadeRunId {chain.cascade_run_id} -OutputRunId {output_id}"
                    ),
                }
            )
        scan_rows.append(
            {
                **common,
                "hypothesis_source": "runtime_base_scores_rank2_lowest_id_ties",
                "rows_covered": V,
                "competitor_rows_covered": V - 1,
                "chunks": len(screen.chunk_ranges),
                "chunk_manifest_sha256": screen.scan_manifest_sha,
                "certified": screen.certified,
                "candidate_correct": value.candidate_correct,
                "false_certificate": bool(screen.certified and not value.candidate_correct),
                "survivors": len(screen.survivor_ids),
                "minimum_lower_margin": screen.minimum_lower_margin,
                "largest_competitor_upper": screen.largest_upper_margin,
                "survivor_checksum": _array_sha(
                    np.asarray(screen.survivor_ids, dtype="<i8")
                ),
                "logical_bytes": screen.logical_bytes,
                "pages_4k": screen.pages_4k,
                "packed_logical_pages_4k": math.ceil(
                    screen.logical_bytes / PAGE_BYTES
                ),
                "page_accounting": (
                    "eight_page_rounded_candidate_expert_norm_streams_plus_"
                    "one_page_rounded_base_score_error_stream"
                ),
                "containment_failures": value.screen_containment_failures,
            }
        )
        survivor_rows.extend(
            {
                **_common(
                    token,
                    run_id=output_id,
                    competitor=competitor,
                    bound_family="rank2_width512_survivor",
                ),
                "survivor": True,
                "scan_manifest_sha256": screen.scan_manifest_sha,
            }
            for competitor in screen.survivor_ids
        )
        for source, destination in (
            (value.audited_cascade.precision_rows, precision_rows),
            (value.audited_cascade.sparse_rows, sparse_rows),
            (value.audited_cascade.diagnostic_sparse_rows, sparse_rows),
            (value.audited_cascade.exact_rows, exact_rows),
        ):
            for row in source:
                destination.append(
                    {
                        **_common(
                            token,
                            run_id=output_id,
                            competitor=row["competitor"],
                            stage=str(row["stage"]),
                            correction_count=int(row["correction_count"]),
                            bound_family=(
                                "rank2_sparse_signed_direct_D"
                                if str(row["stage"]).startswith("DS")
                                else "rank2_progressive_direct_D"
                            ),
                            complete_status=CASCADE_STATUS,
                        ),
                        **row,
                    }
                )
        for row in cascade.cascade_rows:
            cascade_rows.append(
                {
                    **_common(
                        token,
                        run_id=output_id,
                        stage=str(row["stage"]),
                        correction_count=int(row["correction_count"]),
                        bound_family="rank2_complete_survivor_cascade",
                        complete_status=CASCADE_STATUS,
                    ),
                    **row,
                    "candidate_correct": value.candidate_correct,
                    "containment_failures": total_containment,
                    "pair_false_certificates": (
                        value.audited_cascade.pair_false_certificates
                    ),
                    "false_certificate": value.false_certificate,
                }
            )
        for row in value.audited_cascade.soundness_rows:
            soundness_rows.append(
                {
                    **_common(
                        token,
                        run_id=output_id,
                        competitor=row["competitor"],
                        stage=str(row["stage"]),
                        bound_family="rank2_posthoc_continuous_margin_audit",
                        complete_status=CASCADE_STATUS,
                    ),
                    **row,
                }
            )
            if row["containment_status"] != "contained":
                failure_rows.append(
                    {
                        **_common(
                            token,
                            run_id=output_id,
                            competitor=row["competitor"],
                            stage=str(row["stage"]),
                            bound_family="rank2_failure_reproduction",
                            complete_status=CASCADE_STATUS,
                        ),
                        **row,
                        "reproduction_command": (
                            f"run_multi_candidate.ps1 -CoarseRunId {chain.coarse.run_id} "
                            f"-CascadeRunId {chain.cascade_run_id} -OutputRunId {output_id}"
                        ),
                    }
                )
        stages = {str(row["stage"]): row for row in cascade.cascade_rows}
        after_d4 = int(
            stages.get("D4", {"survivors_remaining": len(cascade.initial_survivors)})[
                "survivors_remaining"
            ]
        )
        sparse_stage_rows = [
            row for row in cascade.cascade_rows if str(row["stage"]).startswith("DS")
        ]
        after_sparse = (
            int(sparse_stage_rows[-1]["survivors_remaining"])
            if sparse_stage_rows
            else after_d4
        )
        after_d6 = int(
            stages.get("D6", {"survivors_remaining": after_sparse})[
                "survivors_remaining"
            ]
        )
        survivor_result_rows.append(
            {
                **_common(
                    token,
                    run_id=output_id,
                    bound_family="rank2_token_survivor_result",
                    complete_status=CASCADE_STATUS,
                ),
                "survivors_entering_D4": len(cascade.initial_survivors),
                "survivors_after_D4": after_d4,
                "survivors_after_sparse": after_sparse,
                "survivors_after_D6": after_d6,
                "survivors_after_exact": len(cascade.final_survivors),
                "exact_D_fallback": "DEXACT" in stages,
                "uncertified_after_exact_D": bool(cascade.final_survivors),
                "final_survivor_ids": ";".join(map(str, cascade.final_survivors)),
                "certified": cascade.certified,
                "candidate_correct": value.candidate_correct,
                "total_logical_bytes": cascade.cumulative_logical_bytes,
                "total_pages_4k": cascade.cumulative_pages_4k,
                "packed_logical_pages_4k": math.ceil(
                    cascade.cumulative_logical_bytes / PAGE_BYTES
                ),
                "total_macs": cascade.cumulative_macs,
                "containment_failures": total_containment,
                "pair_false_certificates": (
                    value.audited_cascade.pair_false_certificates
                ),
                "false_certificate": value.false_certificate,
            }
        )
        runtime_rows.extend(
            {
                **_common(
                    token,
                    run_id=output_id,
                    stage=str(row["stage"]),
                    correction_count=int(row["correction_count"]),
                    bound_family="rank2_runtime_traffic",
                    complete_status=CASCADE_STATUS,
                ),
                "logical_bytes": row["incremental_logical_bytes"],
                "cumulative_logical_bytes": row["cumulative_logical_bytes"],
                "pages_4k": row["incremental_pages_4k"],
                "cumulative_pages_4k": row["cumulative_pages_4k"],
                "macs": row["incremental_macs"],
                "cumulative_macs": row["cumulative_macs"],
            }
            for row in cascade.cascade_rows
        )
        multi_rows.append(
            {
                **common,
                "record_type": "token",
                "candidate": "top_two_set",
                "candidate_rank": "1_and_2",
                "evidence_grade": GRADE_B2,
                "bound_family": "authenticated_top1_plus_rank2_width512_and_signed_D",
                "rank1_candidate": rank_one,
                "rank2_candidate": rank_two,
                "candidate_derivation": "runtime_base_scores_descending_score_ascending_token_id",
                "target_used_for_routing": False,
                "rank1_reused": True,
                "rank1_source_run": chain.cascade_run_id,
                "rank1_certified": top_one.certified,
                "rank1_final_survivors": len(top_one.final_survivors),
                "rank1_logical_bytes": top_one.logical_bytes,
                "rank2_full_vocabulary_rows_covered": V,
                "rank2_screen_survivors": len(screen.survivor_ids),
                "rank2_certified": cascade.certified,
                "rank2_final_survivors": len(cascade.final_survivors),
                "rank2_logical_bytes": cascade.cumulative_logical_bytes,
                "combined_logical_bytes": top_one.logical_bytes
                + cascade.cumulative_logical_bytes,
                "combined_pages_4k": top_one.pages_4k
                + cascade.cumulative_pages_4k,
                "certified_token": (
                    certified_token if certified_token is not None else "uncertified"
                ),
                "certified_shadow_rank": (
                    1 if top_one.certified else (2 if cascade.certified else "none")
                ),
                "exact_target_posthoc": int(audit.exact_target),
                "target_in_top_two": int(audit.exact_target) in {rank_one, rank_two},
                "certificate_correct": bool(
                    certified_token is not None
                    and certified_token == int(audit.exact_target)
                ),
                "false_certificate": false_certificate,
                "containment_failures": total_containment,
                "pair_false_certificates": (
                    value.audited_cascade.pair_false_certificates
                ),
                "full_vocabulary_status": CASCADE_STATUS,
            }
        )

    for row in screen_bundle.route_soundness_rows:
        token = next(
            token
            for token in rank_two_tokens
            if token.sequence == row["sequence"]
            and token.position == row["token_position"]
        )
        soundness_rows.append(
            {
                **_common(
                    token,
                    run_id=output_id,
                    competitor="chunk",
                    expert=row["expert"],
                    bound_family="rank2_width512_norm_decode_domination",
                ),
                **row,
            }
        )
    if not survivor_rows:
        survivor_rows = [
            {
                "run_id": output_id,
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": "not_applicable_no_survivors",
                "split": "validation",
                "sequence": "aggregate",
                "token_position": "aggregate",
                "candidate": "rank2_candidate_set",
                "status": "no_rank2_survivors",
                "candidate_rank": 2,
                "competitor": "none",
                "expert": "all_selected",
                "evidence_grade": GRADE_B2,
                "bound_family": "rank2_width512_survivor",
                "block_width": WIDTH,
                "norm_encoding": "float32_upward",
                "direct_D_stage": "D0",
                "correction_count": 0,
                "complete_vocabulary_status": COMPLETE_STATUS,
                "containment_status": "contained",
                "test_opened": False,
            }
        ]
    if not failure_rows:
        failure_rows = [
            {
                "run_id": output_id,
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": "not_applicable_no_failures",
                "split": "validation",
                "sequence": "aggregate",
                "token_position": "aggregate",
                "candidate": "rank2_candidate_set",
                "candidate_rank": 2,
                "competitor": "none",
                "expert": "all_selected",
                "evidence_grade": GRADE_B2,
                "bound_family": "rank2_failure_reproduction",
                "block_width": WIDTH,
                "norm_encoding": "float32_upward",
                "direct_D_stage": "complete_cascade",
                "correction_count": 0,
                "status": "no_failures",
                "complete_vocabulary_status": CASCADE_STATUS,
                "containment_status": "contained",
                "test_opened": False,
            }
        ]

    build_rows = [
        {
            "run_id": output_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "trace_sha": "static_model_derived_no_trace",
            "evidence_grade": GRADE_B2,
            "split": "validation",
            "sequence": "candidate_major_static_metadata",
            "token_position": "not_applicable",
            "candidate_rank": 2,
            "competitor": f"{row['vocabulary_start']}:{int(row['vocabulary_stop']) - 1}",
            "bound_family": "rank2_candidate_major_direct_pair_l2_metadata",
            "direct_D_stage": "D0",
            "correction_count": 0,
            "complete_vocabulary_status": "checksummed_complete_scan_chunk",
            "containment_status": "contained",
            **row,
        }
        for row in screen_bundle.build_rows
    ]
    precision_table_rows = [*precision_rows, *exact_rows] or [
        _empty_table_row(
            run_id=output_id,
            table="direct_d_precision_progression.csv",
            stage="not_needed",
            bound_family="rank2_progressive_direct_D",
        )
    ]
    sparse_table_rows = sparse_rows or [
        _empty_table_row(
            run_id=output_id,
            table="sparse_d_corrections.csv",
            stage="not_needed",
            bound_family="rank2_sparse_signed_direct_D",
        )
    ]
    exact_table_rows = exact_rows or [
        _empty_table_row(
            run_id=output_id,
            table="exact_d_fallback.csv",
            stage="not_needed",
            bound_family="rank2_exact_interval_complete_direct_D",
        )
    ]
    tables: dict[str, Sequence[Mapping[str, Any]]] = {
        "multi_candidate_results.csv": multi_rows,
        "full_vocabulary_scan.csv": scan_rows,
        "full_vocabulary_survivors.csv": survivor_rows,
        "candidate_major_build_progress.csv": build_rows,
        "direct_d_survivor_results.csv": survivor_result_rows,
        "direct_d_precision_progression.csv": precision_table_rows,
        "sparse_d_corrections.csv": sparse_table_rows,
        "exact_d_fallback.csv": exact_table_rows,
        "proof_cascade.csv": cascade_rows,
        "runtime_traffic.csv": runtime_rows,
        "soundness_audit.csv": soundness_rows,
        "failure_reproductions.csv": failure_rows,
    }
    table_hashes = {
        name: _write_csv(run_dir / "tables" / name, rows)
        for name, rows in tables.items()
    }
    containment_failures = sum(
        int(row["containment_failures"]) for row in multi_rows
    )
    false_certificates = sum(_bool(row["false_certificate"], name="false_certificate") for row in multi_rows)
    pair_false_certificates = sum(
        int(row["pair_false_certificates"]) for row in multi_rows
    )
    target_in_two = sum(_bool(row["target_in_top_two"], name="target_in_top_two") for row in multi_rows)
    correct_certificates = sum(_bool(row["certificate_correct"], name="certificate_correct") for row in multi_rows)
    rank2_survivors = [int(row["rank2_screen_survivors"]) for row in multi_rows]
    combined_bytes = [int(row["combined_logical_bytes"]) for row in multi_rows]
    combined_pages = [int(row["combined_pages_4k"]) for row in multi_rows]
    rank1_correct = sum(
        int(row["exact_target_posthoc"]) == int(row["rank1_candidate"])
        for row in multi_rows
    )
    rank1_correct_certificates = sum(
        _bool(row["rank1_certified"], name="rank1_certified")
        and int(row["exact_target_posthoc"]) == int(row["rank1_candidate"])
        for row in multi_rows
    )
    rank2_correct_certificates = sum(
        _bool(row["rank2_certified"], name="rank2_certified")
        and int(row["exact_target_posthoc"]) == int(row["rank2_candidate"])
        for row in multi_rows
    )
    aggregate_multi_rows = [
        {
            "run_id": output_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "trace_sha": "aggregate",
            "split": "validation",
            "sequence": "aggregate",
            "token_position": "aggregate",
            "candidate": "runtime_candidate_set",
            "candidate_rank": "aggregate",
            "competitor": "all_vocabulary",
            "expert": "all_selected",
            "evidence_grade": GRADE_B2,
            "bound_family": "authenticated_top1_signed_cascade",
            "block_width": "top1_selected_from_all_widths",
            "norm_encoding": "float32_upward",
            "direct_D_stage": "complete_cascade",
            "correction_count": "variable",
            "complete_vocabulary_status": CASCADE_STATUS,
            "containment_status": "contained",
            "test_opened": False,
            "record_type": "aggregate",
            "candidate_source": "shadow_top_1_lowest_id_tie",
            "candidate_count": 1,
            "positions": len(multi_rows),
            "correct_candidate_positions": rank1_correct,
            "certified_correct_positions": rank1_correct_certificates,
            "conditional_certificate_rate": (
                rank1_correct_certificates / rank1_correct if rank1_correct else None
            ),
            "unconditional_certificate_rate": rank1_correct_certificates / len(multi_rows),
            "target_routing_used": False,
            "containment_failures": 0,
            "false_certificates": 0,
            "pair_false_certificates": 0,
        },
        {
            "run_id": output_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "trace_sha": "aggregate",
            "split": "validation",
            "sequence": "aggregate",
            "token_position": "aggregate",
            "candidate": "runtime_candidate_set",
            "candidate_rank": "aggregate",
            "competitor": "all_vocabulary",
            "expert": "all_selected",
            "evidence_grade": GRADE_B2,
            "bound_family": "authenticated_top1_plus_rank2_width512_and_signed_D",
            "block_width": WIDTH,
            "norm_encoding": "float32_upward",
            "direct_D_stage": "complete_cascade",
            "correction_count": "variable",
            "complete_vocabulary_status": CASCADE_STATUS,
            "containment_status": (
                "contained"
                if containment_failures == 0
                and false_certificates == 0
                and pair_false_certificates == 0
                else "failure"
            ),
            "test_opened": False,
            "record_type": "aggregate",
            "candidate_source": "shadow_top_2_after_top_1_validation",
            "candidate_count": 2,
            "positions": len(multi_rows),
            "correct_candidate_positions": target_in_two,
            "certified_correct_positions": correct_certificates,
            "conditional_certificate_rate": (
                correct_certificates / target_in_two if target_in_two else None
            ),
            "unconditional_certificate_rate": correct_certificates / len(multi_rows),
            "target_routing_used": False,
            "containment_failures": containment_failures,
            "false_certificates": false_certificates,
            "pair_false_certificates": pair_false_certificates,
        },
    ]
    # Rewrite the already-created table input below with reporter-facing aggregate rows first.
    tables["multi_candidate_results.csv"] = [*aggregate_multi_rows, *multi_rows]
    table_hashes["multi_candidate_results.csv"] = _write_csv(
        run_dir / "tables" / "multi_candidate_results.csv",
        tables["multi_candidate_results.csv"],
    )
    status = (
        "complete"
        if containment_failures == 0
        and false_certificates == 0
        and pair_false_certificates == 0
        else "blocked"
    )
    elapsed = time.perf_counter() - started
    if _implementation_hashes(work, repo) != implementation_hashes:
        raise MultiCandidateError("top-two implementation changed during the run")
    if sha256_file(candidates_config) != candidates_config_sha:
        raise MultiCandidateError("candidate-policy config changed during the run")
    record_manifest = _canonical_sha({"checksums": sorted(record_checksums)})
    summary = {
        "schema": "rankbounds-candidate-major-genuine-top-two-v1",
        "status": status,
        "run_id": output_id,
        "coarse_run_id": chain.coarse.run_id,
        "coarse_summary_sha256": chain.coarse.summary_sha,
        "top_one_cascade_run_id": chain.cascade_run_id,
        "top_one_cascade_summary_sha256": chain.cascade_summary_sha,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_content_hash_verified": True,
        "folded_g_sha256": g_auth.sha256,
        "executing_driver_sha256": driver_sha,
        "implementation_hashes": implementation_hashes,
        "positions": len(multi_rows),
        "train_positions_authenticated": genuine.train_positions_authenticated,
        "validation_positions_authenticated": genuine.validation_positions_authenticated,
        "test_positions_opened": genuine.test_positions_opened,
        "candidate_hypotheses": 2 * len(multi_rows),
        "new_rank2_full_vocabulary_scans": len(scan_rows),
        "rank2_widths_measured": [WIDTH],
        "all_rank2_scans_cover_every_vocabulary_id": all(
            int(row["rows_covered"]) == V for row in scan_rows
        ),
        "target_routing_used": False,
        "candidate_set_target_coverage": target_in_two / len(multi_rows),
        "correct_certificates": correct_certificates,
        "conditional_certificate_rate_given_target_in_top_two": (
            correct_certificates / target_in_two if target_in_two else None
        ),
        "unconditional_certificate_rate": correct_certificates / len(multi_rows),
        "rank1_certificates_reused": sum(
            _bool(row["rank1_certified"], name="rank1_certified") for row in multi_rows
        ),
        "rank2_certificates": sum(
            _bool(row["rank2_certified"], name="rank2_certified") for row in multi_rows
        ),
        "rank2_correct_certificates": rank2_correct_certificates,
        "shadow_top_one_corrections": rank2_correct_certificates,
        "unconditional_certificate_improvement_over_top_one": (
            (correct_certificates - rank1_correct_certificates) / len(multi_rows)
        ),
        "rank2_survivors_p50": float(np.median(rank2_survivors)),
        "rank2_survivors_p95": float(np.quantile(rank2_survivors, 0.95)),
        "rank2_survivors_maximum": max(rank2_survivors),
        "median_combined_runtime_logical_bytes": float(np.median(combined_bytes)),
        "p95_combined_runtime_logical_bytes": float(np.quantile(combined_bytes, 0.95)),
        "median_combined_runtime_pages_4k": float(np.median(combined_pages)),
        "p95_combined_runtime_pages_4k": float(np.quantile(combined_pages, 0.95)),
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "pair_false_certificates": pair_false_certificates,
        "static_rank2_direct_D_bytes_observed": static_bytes,
        "static_rank2_direct_D_bytes_scope": (
            "materialized_validation_occurrence_records_not_complete_database_projection"
        ),
        "rank2_direct_D_record_count": len(record_checksums),
        "rank2_direct_D_record_manifest_sha256": record_manifest,
        "screen_chunks": screen_bundle.chunks,
        "screen_elapsed_seconds": screen_bundle.elapsed_seconds,
        "elapsed_seconds": elapsed,
        "resolved_config_sha256": resolved_sha,
        "candidate_policy_config_sha256": candidates_config_sha,
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    summary_sha = _write_json(run_dir / "summary.json", summary)
    provenance = {
        "schema": "rankbounds-candidate-major-genuine-top-two-provenance-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_content_hash_verified": True,
        "folded_g_sha256": g_auth.sha256,
        "executing_driver_sha256": driver_sha,
        "implementation_hashes": implementation_hashes,
        "resolved_config_sha256": resolved_sha,
        "candidate_policy_config_sha256": candidates_config_sha,
        "coarse_summary_sha256": chain.coarse.summary_sha,
        "coarse_artifact_hashes": dict(chain.coarse_artifact_hashes),
        "coarse_table_hashes": dict(chain.coarse.table_hashes),
        "top_one_width512_scan_sha256": chain.width512_scan_sha,
        "top_one_cascade_summary_sha256": chain.cascade_summary_sha,
        "top_one_cascade_provenance_sha256": chain.cascade_provenance_sha,
        "top_one_cascade_artifact_hashes": dict(chain.cascade_artifact_hashes),
        "top_one_cascade_table_hashes": dict(chain.cascade_table_hashes),
        "source_tensor_hashes": expert_hashes,
        "rank2_direct_D_record_manifest_sha256": record_manifest,
        "table_hashes": table_hashes,
        "audit_boundary": {
            "deployment_functions": [
                "derive_rank_two_token",
                "screen_rank_two_width512",
                "execute_rank_two_cascades",
            ],
            "audit_function": "audit_rank_two_output",
            "target_routing_used": False,
        },
        "test_opened": False,
    }
    provenance_sha = _write_json(run_dir / "provenance.json", provenance)
    (run_dir / "REPORT.md").write_text(
        "# Genuine top-two candidate proof\n\n"
        f"Authenticated reused top-one run: `{chain.cascade_run_id}`.\n\n"
        f"Rank-two scans: {len(scan_rows)}, each exactly {V:,} rows at width {WIDTH}.\n\n"
        f"Target-in-top-two coverage: {summary['candidate_set_target_coverage']}; "
        f"unconditional correct certification: {summary['unconditional_certificate_rate']}.\n\n"
        f"Containment failures: {containment_failures}; false certificates: {false_certificates}.\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        f"# Status\n\n{status}; test unopened; no target routing.\n", encoding="utf-8"
    )
    checkpoint_payload = {
        "schema": "rankbounds-candidate-major-genuine-top-two-checkpoint-v1",
        "status": status,
        "summary_sha256": summary_sha,
        "provenance_sha256": provenance_sha,
        "resolved_config_sha256": resolved_sha,
        "executing_driver_sha256": driver_sha,
        "table_hash_manifest_sha256": _canonical_sha(table_hashes),
        "test_opened": False,
    }
    _write_json(run_dir / "checkpoints" / "run_complete.json", checkpoint_payload)
    if status != "complete":
        raise MultiCandidateError(
            f"top-two run blocked: containment_failures={containment_failures}, "
            f"false_certificates={false_certificates}, "
            f"pair_false_certificates={pair_false_certificates}"
        )
    return summary


def deployment_api_has_no_audit_or_target_inputs() -> bool:
    """Machine-checkable guard used by controlled tests and provenance review."""

    forbidden = {"audit", "audits", "target", "targets", "exact_target", "audit_token"}
    functions = (
        derive_rank_two_token,
        screen_rank_two_width512,
        execute_rank_two_cascades,
    )
    return all(
        not forbidden.intersection(inspect.signature(function).parameters)
        for function in functions
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--coarse-run-id", default=DEFAULT_COARSE_RUN)
    parser.add_argument("--cascade-run-id", default=DEFAULT_CASCADE_RUN)
    parser.add_argument("--output-run-id", default=DEFAULT_OUTPUT_RUN)
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument(
        "--sparse-counts", default=",".join(map(str, DEFAULT_SPARSE_COUNTS))
    )
    parser.add_argument(
        "--diagnostic-sparse-counts",
        default=",".join(map(str, DEFAULT_DIAGNOSTIC_SPARSE_COUNTS)),
    )
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.sparse_counts.split(",") if value)
    diagnostic_counts = tuple(
        int(value) for value in args.diagnostic_sparse_counts.split(",") if value
    )
    summary = run(
        work_dir=args.work_dir,
        coarse_run_id=args.coarse_run_id,
        cascade_run_id=args.cascade_run_id,
        output_run_id=args.output_run_id,
        chunk_rows=args.chunk_rows,
        sparse_counts=counts,
        diagnostic_sparse_counts=diagnostic_counts,
    )
    print(
        json.dumps(
            {
                "run_id": summary["run_id"],
                "status": summary["status"],
                "candidate_set_target_coverage": summary[
                    "candidate_set_target_coverage"
                ],
                "unconditional_certificate_rate": summary[
                    "unconditional_certificate_rate"
                ],
                "containment_failures": summary["containment_failures"],
                "false_certificates": summary["false_certificates"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
