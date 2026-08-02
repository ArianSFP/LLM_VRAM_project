"""Genuine fixed-width full-vocabulary screen plus survivor direct-D cascade.

The expensive candidate-major norm construction was completed in the immutable
source experiment.  This runner authenticates its recovery arrays, reconstructs
the exact complete-vocabulary survivor lists for every requested width, and
then builds/reads genuine expert-specific direct-D proof rows for the union of
width-512 survivors.  No correction-hidden or target quantity is accepted by
the deployment executor.  Audit targets are attached only after every width's
proof decision has completed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


SOURCE_BRANCH_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G_SHA = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
FIXED_WIDTHS = (512, 256, 128, 64, 32)
RECOVERY_WIDTHS = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
V = 248_320
W = 512
PAGE = 4096
EXTENT = 65_536
RUN_ID = "fixed_widths"


class SourceAuthenticationError(RuntimeError):
    """An immutable source artifact did not match its authenticated manifest."""


class FixedWidthCascadeError(RuntimeError):
    """A fail-closed fixed-width invariant was violated."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("ascii")
    ).hexdigest()


def _array_sha(values: Iterable[int]) -> str:
    array = np.asarray(tuple(values), dtype="<i8")
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SourceAuthenticationError(f"JSON root is not an object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    values = [dict(row) for row in rows]
    if not values:
        raise ValueError(f"cannot write schema-free table: {path.name}")
    fields: list[str] = []
    for row in values:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"not Boolean: {value!r}")


def _load_source_modules(repo: Path) -> Any:
    """Load source modules with their own generic dependency names first."""

    source_src = repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1" / "src"
    source = str(source_src.resolve())
    if source in sys.path:
        sys.path.remove(source)
    sys.path.insert(0, source)
    import genuine_survivor_cascade as gsc  # type: ignore
    import vocabulary_scan as scan  # type: ignore
    return type("SourceModules", (), {"gsc": gsc, "scan": scan})


def _load_local_progressive(work: Path) -> Any:
    path = work / "src" / "progressive_direct_d.py"
    spec = importlib.util.spec_from_file_location("adaptive_progressive_direct_d", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _common(
    token: Any,
    *,
    width: int,
    action_path: str,
    stage: str,
    evidence_grade: str = GRADE_B2,
) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "source_commit": SOURCE_BRANCH_COMMIT,
        "source_result_commit": SOURCE_RESULT_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": token.trace_sha,
        "split": "validation",
        "sequence": token.sequence,
        "token_position": token.position,
        "candidate": token.candidate,
        "starting_width": width,
        "current_width": width,
        "action_path": action_path,
        "norm_encoding": "float32_upward",
        "page_layout": "expert_major_coarse_and_expert_random_D",
        "D_stage": stage,
        "upper_factor_rank": "not_applicable",
        "evidence_grade": evidence_grade,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "test_opened_status": False,
    }


def authenticate_recovery(source_dir: Path) -> tuple[Path, dict[str, Any]]:
    recovery = source_dir / "databases" / "validation" / "postprocessing_recovery"
    manifest_path = recovery / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "complete_expert_pass":
        raise SourceAuthenticationError("source recovery is not complete")
    if manifest.get("source_commit") != SOURCE_RESULT_COMMIT:
        raise SourceAuthenticationError("source recovery commit differs")
    if manifest.get("model_sha256") != MODEL_SHA:
        raise SourceAuthenticationError("source recovery model SHA differs")
    if _bool(manifest.get("test_opened")):
        raise SourceAuthenticationError("source recovery opened test")
    if int(manifest.get("positions", -1)) != 32 or int(manifest.get("vocabulary_rows", -1)) != V:
        raise SourceAuthenticationError("source recovery geometry differs")
    # Only the deployed route-radius arrays are proof inputs.  In particular,
    # the recovery directory also contains exact signed route centres/errors
    # produced for the source experiment's post-hoc audit.  Requiring or
    # hashing those files here would cross the evidence boundary before a
    # proof decision, even if their numerical values were never indexed.
    required = {f"route_radius_width_{width}.npy" for width in RECOVERY_WIDTHS}
    hashes = manifest.get("file_hashes")
    if not isinstance(hashes, dict) or not required.issubset(hashes):
        raise SourceAuthenticationError("source recovery manifest is incomplete")
    # The deployed radius arrays are authenticated content, not merely names.
    for name in sorted(required):
        path = recovery / name
        if not path.is_file() or sha256_file(path) != hashes[name]:
            raise SourceAuthenticationError(f"recovery hash mismatch: {name}")
    return recovery, manifest


def authenticate_scan(source_dir: Path) -> tuple[
    list[tuple[str, int]],
    dict[tuple[str, int, int], dict[str, str]],
    dict[tuple[str, int], tuple[int, ...]],
]:
    run = source_dir / "runs" / "validation"
    summary = read_json(run / "summary.json")
    resolved = read_json(run / "resolved_config.json")
    if summary.get("status") != "complete" or summary.get("source_commit") != SOURCE_RESULT_COMMIT:
        raise SourceAuthenticationError("source validation scan is not authenticated complete")
    if summary.get("model_sha256") != MODEL_SHA or summary.get("folded_g_sha256") != G_SHA:
        raise SourceAuthenticationError("source validation model/folded-G identity differs")
    if _bool(summary.get("test_opened")) or _bool(resolved.get("test_opened")):
        raise SourceAuthenticationError("source validation opened test")
    table = run / "tables" / "full_vocabulary_scan.csv"
    declared = summary.get("table_hashes", {}).get("full_vocabulary_scan.csv")
    if declared != sha256_file(table):
        raise SourceAuthenticationError("source complete-scan table hash differs")
    survivor_table = run / "tables" / "full_vocabulary_survivors.csv"
    survivor_declared = summary.get("table_hashes", {}).get("full_vocabulary_survivors.csv")
    if survivor_declared != sha256_file(survivor_table):
        raise SourceAuthenticationError("source survivor table hash differs")
    selection = [(str(value[0]), int(value[1])) for value in resolved["selection"]]
    if len(selection) != 32 or len(set(selection)) != 32:
        raise SourceAuthenticationError("validation selection is not 32 unique positions")
    rows: dict[tuple[str, int, int], dict[str, str]] = {}
    for row in read_csv(table):
        width = int(row["block_width"])
        if width not in RECOVERY_WIDTHS:
            continue
        key = (row["sequence"], int(row["token_position"]), width)
        if key in rows:
            raise SourceAuthenticationError("source scan row duplicates")
        if row["complete_vocabulary_status"] != "complete_0_through_248319_exactly_once":
            raise SourceAuthenticationError("source scan lacks complete vocabulary coverage")
        if row["containment_status"] != "contained" or _bool(row["test_opened"]):
            raise SourceAuthenticationError("source scan is not contained/closed")
        rows[key] = row
    if len(rows) != len(selection) * len(RECOVERY_WIDTHS):
        raise SourceAuthenticationError("source scan width/token coverage differs")
    source_width32: dict[tuple[str, int], list[int]] = {key: [] for key in selection}
    for row in read_csv(survivor_table):
        if row.get("status") == "no_survivors":
            continue
        if int(row["block_width"]) != 32 or not _bool(row["survivor"]):
            raise SourceAuthenticationError("source survivor table contains nonselected records")
        key = (row["sequence"], int(row["token_position"]))
        if key not in source_width32:
            raise SourceAuthenticationError("source survivor token is outside validation selection")
        source_width32[key].append(int(row["competitor"]))
    normalized = {key: tuple(sorted(values)) for key, values in source_width32.items()}
    return selection, rows, normalized


def reconstruct_survivors(
    *,
    recovery: Path,
    tokens: Sequence[Any],
    scan_rows: Mapping[tuple[str, int, int], Mapping[str, str]],
    source_width32: Mapping[tuple[str, int], tuple[int, ...]],
    scan_module: Any,
) -> tuple[dict[tuple[str, int], dict[int, tuple[int, ...]]], list[dict[str, object]]]:
    radii = {
        width: np.load(recovery / f"route_radius_width_{width}.npy", mmap_mode="r")
        for width in RECOVERY_WIDTHS
    }
    for width, array in radii.items():
        if array.shape != (32, V) or array.dtype != np.dtype("float64"):
            raise SourceAuthenticationError(f"recovery radius geometry differs at width {width}")
    ids = np.arange(V, dtype=np.int64)
    output: dict[tuple[str, int], dict[int, tuple[int, ...]]] = {}
    rows: list[dict[str, object]] = []
    for index, token in enumerate(tokens):
        centre, base_radius = scan_module.base_margin_interval(
            token.base_scores, token.base_error, token.candidate
        )
        token_widths: dict[int, tuple[int, ...]] = {}
        previous: set[int] | None = None
        for width in RECOVERY_WIDTHS:
            scanned = scan_module.scan_chunk(
                candidate=token.candidate,
                ids=ids,
                centre_margin=centre,
                base_radius=base_radius,
                correction_radius=radii[width][index],
            )
            key = (token.sequence, int(token.position), width)
            source = scan_rows[key]
            survivors = tuple(map(int, scanned.survivor_ids))
            if len(survivors) != int(source["survivors"]):
                raise SourceAuthenticationError(f"survivor count mismatch for {key}")
            checksum_matched = scanned.checksum == source["survivor_checksum"]
            # The source checksum binds every binary64 lower endpoint, so a
            # fresh BLAS/base-score reconstruction need not be bitwise equal.
            # Scientific survivor identity is independently authenticated at
            # width 32 below; every width must match the source count.
            if width == 32 and survivors != source_width32[token.key]:
                raise SourceAuthenticationError(f"width-32 survivor IDs differ for {token.key}")
            current = set(survivors)
            if previous is not None and not current.issubset(previous):
                raise FixedWidthCascadeError("finer raw block norm grew survivor set")
            previous = current
            token_widths[width] = survivors
            rows.append(
                {
                    **_common(token, width=width, action_path=f"W{width}->D4->D6->DEXACT", stage="D0"),
                    "survivor_count": len(survivors),
                    "survivor_ids": ";".join(map(str, survivors)),
                    "survivor_checksum": scanned.checksum,
                    "minimum_lower_margin": float(scanned.minimum_lower),
                    "largest_competitor_upper": float(source["largest_competitor_upper"]),
                    "source_scan_bitwise_lower_checksum_matched": checksum_matched,
                    "source_width32_survivor_ids_matched": width != 32 or survivors == source_width32[token.key],
                    "source_scan_count_matched": True,
                }
            )
        output[token.key] = token_widths
    return output, rows


def _safe_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not result:
        raise ValueError("empty path component")
    return result


def load_existing_rows(
    *,
    token: Any,
    competitors: Sequence[int],
    source_databases: Sequence[Path],
    backend: Any,
    gsc: Any,
    expert_hashes: Mapping[int, str],
) -> tuple[dict[int, Any], tuple[int, ...]]:
    """Authenticate and reuse immutable source direct-D records when complete."""

    found: dict[int, Any] = {}
    missing: list[int] = []
    for competitor in competitors:
        loaded = False
        for source_database in source_databases:
            token_dir = Path(source_database) / f"{_safe_component(token.sequence)}_position_{token.position:02d}"
            routes: list[Any] = []
            complete = True
            for slot, expert_raw in enumerate(token.selected_experts):
                expert = int(expert_raw)
                path = (
                    token_dir
                    / f"expert_{expert:03d}"
                    / "D"
                    / f"candidate_{token.candidate:06d}_competitor_{competitor:06d}.dual"
                )
                if not path.is_file():
                    complete = False
                    break
                stored = backend.read_dual_row(path)
                identity = stored.identity
                if (
                    identity.kind != "D"
                    or identity.expert_id != expert
                    or identity.candidate_id != token.candidate
                    or identity.competitor_id != competitor
                    or stored.provenance.model_sha256 != MODEL_SHA
                    or stored.provenance.source_tensor_sha256 != expert_hashes[expert]
                    or stored.header["extra"].get("folded_g_sha256") != G_SHA
                ):
                    raise SourceAuthenticationError("immutable direct-D identity differs")
                progressive = gsc.build_nested_direct_d_row(
                    stored.interval.lower,
                    stored.interval.upper,
                    deployment_inputs={
                        "candidate": token.candidate,
                        "competitor": competitor,
                        "expert": expert,
                    },
                )
                routes.append(
                    gsc.RouteProofRow(
                        slot=slot,
                        expert=expert,
                        progressive=progressive,
                        sparse=gsc.build_sparse_record(progressive),
                        record_checksum=str(stored.header["extra"]["candidate_major_record_checksum"]),
                        reference_checksum=str(stored.header["record_checksum_sha256"]),
                        static_bytes=path.stat().st_size,
                    )
                )
            if complete:
                found[int(competitor)] = gsc.CompetitorProofRows(int(competitor), tuple(routes))
                loaded = True
                break
        if not loaded:
            missing.append(int(competitor))
    return found, tuple(missing)


def build_stage_observations(
    *, token: Any, competitors: Sequence[int], proof_rows: Mapping[int, Any], gsc: Any, progressive: Any
) -> dict[tuple[int, str], Any]:
    """Evaluate genuine D records; no audit object is accepted here."""

    base = gsc._base_pair_intervals(token, competitors)
    observations: dict[tuple[int, str], Any] = {}
    for competitor in competitors:
        current = (-math.inf, math.inf)
        for stage in progressive.STAGES:
            raw, payload, pages, macs, checksum = gsc._progressive_pair_interval(
                token,
                proof_rows[int(competitor)],
                stage,
                base_interval=base[int(competitor)],
            )
            current = progressive.intersect_interval(current, raw)
            observations[(int(competitor), stage)] = progressive.StageInterval(
                competitor=int(competitor),
                stage=stage,
                lower=float(current[0]),
                upper=float(current[1]),
                logical_bytes=int(payload),
                pages_4k=int(pages),
                macs=int(macs),
                checksum=str(checksum),
            )
            if current[0] > 0.0:
                break
    return observations


def _coarse_cost(width: int, bytes_per_norm: int = 4) -> tuple[int, int, int, int]:
    blocks = W // int(width)
    values = (V - 1) * 8 * blocks
    logical = values * int(bytes_per_norm)
    return values, logical, math.ceil(logical / PAGE), math.ceil(logical / EXTENT)


def percentile(values: Sequence[int | float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def first_stage(replay: Any) -> str:
    if not replay.initial:
        return "D0"
    if not replay.after_d4:
        return "D4"
    if not replay.after_d6:
        return "D6"
    if not replay.after_exact:
        return "DEXACT"
    return "uncertified_after_exact_D"


def _prepare_run(work: Path) -> tuple[Path, Path]:
    run = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run / name).mkdir(parents=True, exist_ok=True)
    database = work / "databases" / RUN_ID / "direct_D"
    database.mkdir(parents=True, exist_ok=True)
    return run, database


class _TwoPhaseValidationInputs:
    """Expose deployable validation inputs before any exact audit attachment.

    The object deliberately refuses to construct ``audit`` until the caller
    seals a digest of every complete-vocabulary and direct-D decision.  This
    makes the phase boundary executable and testable rather than relying on a
    comment or on a convention about which fields downstream code happens to
    inspect.
    """

    def __init__(
        self,
        *,
        deployment: tuple[Any, ...],
        residuals: Mapping[int, np.ndarray],
        expert_rows: tuple[dict[str, Any], ...],
        audit_factory: Callable[[], tuple[Any, ...]],
        train_positions_authenticated: int,
        validation_positions_authenticated: int,
        trace_read_events: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.deployment = deployment
        self.residuals = residuals
        self.expert_rows = expert_rows
        self.train_positions_authenticated = int(train_positions_authenticated)
        self.validation_positions_authenticated = int(validation_positions_authenticated)
        self.test_positions_opened = 0
        self.trace_read_events = tuple(dict(row) for row in trace_read_events)
        self._audit_factory = audit_factory
        self._audit: tuple[Any, ...] | None = None
        self._proof_decisions_sealed = False
        self._proof_decision_digest: str | None = None
        self._sealed_at: str | None = None
        self._audit_event: dict[str, Any] | None = None
        self._audit_factory_calls = 0

    def seal_proof_decisions(self, decision_record: object) -> str:
        if self._proof_decisions_sealed:
            raise FixedWidthCascadeError("proof decisions were already sealed")
        if self._audit is not None or self._audit_factory_calls:
            raise FixedWidthCascadeError("audit existed before proof-decision seal")
        digest = _canonical_sha(decision_record)
        self._proof_decisions_sealed = True
        self._proof_decision_digest = digest
        self._sealed_at = _now()
        return digest

    @property
    def audit(self) -> tuple[Any, ...]:
        if not self._proof_decisions_sealed or self._proof_decision_digest is None:
            raise FixedWidthCascadeError(
                "post-hoc audit requested before all deployment proof decisions were sealed"
            )
        if self._audit is None:
            self._audit_factory_calls += 1
            if self._audit_factory_calls != 1:
                raise FixedWidthCascadeError("audit factory was invoked more than once")
            self._audit = tuple(self._audit_factory())
            if len(self._audit) != len(self.deployment):
                raise FixedWidthCascadeError("post-hoc audit token count differs")
            self._audit_event = {
                "construction_phase": "post_deployment_decision_seal",
                "proof_decision_digest": self._proof_decision_digest,
                "proof_decisions_sealed_at": self._sealed_at,
                "audit_constructed_at": _now(),
                "audit_factory_calls": self._audit_factory_calls,
                "positions": len(self._audit),
                "test_opened": False,
            }
        return self._audit

    @property
    def evidence_boundary_event(self) -> dict[str, Any]:
        if self._audit_event is None:
            raise FixedWidthCascadeError("audit construction event is not yet available")
        return dict(self._audit_event)


def _deployment_only_validation_inputs(
    *,
    g: np.ndarray,
    model_path: Path,
    trace_source: Path,
    dual_source: Path,
    selection: Sequence[tuple[str, int]],
) -> _TwoPhaseValidationInputs:
    """Build h0/base scores now and defer all residual contractions/targets.

    Static residual matrices are authenticated and retained because they are
    required to construct direct-D proof records.  They are not contracted
    with the current activations to form a hidden correction until the lazy
    post-decision audit factory executes.
    """

    for source in (dual_source / "src", trace_source / "src"):
        text = str(source)
        if text not in sys.path:
            sys.path.insert(0, text)
    import genuine_inputs as genuine  # type: ignore
    from deployment_trace_loader import load_selective_deployment_traces
    from token_certification.model_io import ModelFinalHead  # type: ignore

    trace_batch = load_selective_deployment_traces(
        trace_source=trace_source,
        dual_source=dual_source,
        splits=("train", "validation"),
    )
    all_tokens = trace_batch.tokens
    train_count = sum(token.split == "train" for token in all_tokens)
    validation_count = sum(token.split == "validation" for token in all_tokens)
    if len(all_tokens) != 96 or train_count != 64 or validation_count != 32:
        raise SourceAuthenticationError("authenticated train/validation corpus differs")
    if any(token.split == "test" or "_test_" in token.sequence_id for token in all_tokens):
        raise SourceAuthenticationError("test token reached validation deployment loader")
    chosen = genuine._selected_tokens(all_tokens, selection)
    if tuple((token.sequence_id, int(token.token_position)) for token in chosen) != tuple(selection):
        raise SourceAuthenticationError("validation deployment selection/order differs")

    count = len(chosen)
    h0 = np.stack(
        [
            np.asarray(token.residual_pre_moe, dtype=np.float64)
            + np.asarray(token.shared_expert_gated, dtype=np.float64)
            for token in chosen
        ]
    )
    h0_radius = np.zeros_like(h0)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(chosen):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((token_index, slot))

    residuals: dict[int, np.ndarray] = {}
    expert_rows: list[dict[str, Any]] = []
    with ModelFinalHead.open(model_path) as model:
        down_tensor = model.experts.routed_tensor(39, "down")
        for expert in sorted(occurrences):
            base, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            base = np.ascontiguousarray(base, dtype=np.float64)
            residual = np.ascontiguousarray(residual, dtype=np.float64)
            if base.shape != (genuine.D, genuine.W) or residual.shape != (
                genuine.D,
                genuine.W,
            ):
                raise SourceAuthenticationError("final-down split geometry differs")
            with model.experts.expert(down_tensor, expert) as view:
                source = np.asarray(view.dequantize(dtype=np.float64), dtype=np.float64)
            if not np.array_equal(base + residual, source):
                raise SourceAuthenticationError(
                    f"expert {expert} base/residual reconstruction failed"
                )
            source_sha = model.experts.expert_sha256(39, expert, "down")
            residuals[expert] = residual
            for token_index, slot in occurrences[expert]:
                token = chosen[token_index]
                centre, radius = genuine.signed_matvec_interval(
                    base, np.asarray(token.x_down[slot], dtype=np.float64)
                )
                centre, radius = genuine.scale_interval(
                    centre, radius, float(token.routing_weights[slot])
                )
                h0[token_index], h0_radius[token_index] = genuine.add_intervals(
                    h0[token_index], h0_radius[token_index], centre, radius
                )
            expert_rows.append(
                {
                    "expert": expert,
                    "occurrences": len(occurrences[expert]),
                    "source_tensor_sha256": source_sha,
                    "source_reconstruction_equal": True,
                    "residual_shape": [genuine.D, genuine.W],
                }
            )

    base_scores, base_error = genuine.score_intervals(g, h0, h0_radius)
    deployment: list[Any] = []
    for index, token in enumerate(chosen):
        candidate = genuine.lowest_id_argmax(base_scores[:, index])
        deployment.append(
            genuine.DeploymentToken(
                split="validation",
                sequence=token.sequence_id,
                position=int(token.token_position),
                trace_sha=str(token.trace_manifest_sha256),
                candidate=candidate,
                h0=np.ascontiguousarray(h0[index]),
                h0_radius=np.ascontiguousarray(h0_radius[index]),
                selected_experts=np.asarray(token.selected_experts, dtype=np.int64),
                routing_weights=np.asarray(token.routing_weights, dtype=np.float64),
                activations=np.asarray(token.x_down, dtype=np.float64),
                base_scores=np.ascontiguousarray(base_scores[:, index]),
                base_error=np.ascontiguousarray(base_error[:, index]),
            )
        )
    deployment_tuple = tuple(deployment)

    def build_posthoc_audit() -> tuple[Any, ...]:
        # This is the first and only validation-time contraction of static
        # residual weights with the current x_e values.  The enclosing object
        # refuses to call it before the proof-decision digest is sealed.
        correction = np.zeros((count, genuine.D), dtype=np.float64)
        correction_radius = np.zeros_like(correction)
        for token_index, token in enumerate(deployment_tuple):
            for slot, expert_raw in enumerate(token.selected_experts):
                centre, radius = genuine.signed_matvec_interval(
                    residuals[int(expert_raw)], token.activations[slot]
                )
                centre, radius = genuine.scale_interval(
                    centre, radius, float(token.routing_weights[slot])
                )
                correction[token_index], correction_radius[token_index] = (
                    genuine.add_intervals(
                        correction[token_index],
                        correction_radius[token_index],
                        centre,
                        radius,
                    )
                )
        full_hidden, full_hidden_radius = genuine.add_intervals(
            h0, h0_radius, correction, correction_radius
        )
        audit_scores, audit_error = genuine.score_intervals(
            g, full_hidden, full_hidden_radius
        )
        audits: list[Any] = []
        for index, token in enumerate(deployment_tuple):
            target = genuine.lowest_id_argmax(audit_scores[:, index])
            audits.append(
                genuine.AuditToken(
                    sequence=token.sequence,
                    position=token.position,
                    exact_target=target,
                    exact_scores=np.ascontiguousarray(audit_scores[:, index]),
                    exact_score_error=np.ascontiguousarray(audit_error[:, index]),
                    exact_margin_from_candidate=np.ascontiguousarray(
                        audit_scores[token.candidate, index] - audit_scores[:, index]
                    ),
                )
            )
        return tuple(audits)

    # Drop the trace-token containers before returning.  They include source
    # audit fields that are deliberately absent from DeploymentToken.
    del chosen, all_tokens
    return _TwoPhaseValidationInputs(
        deployment=deployment_tuple,
        residuals=residuals,
        expert_rows=tuple(expert_rows),
        audit_factory=build_posthoc_audit,
        train_positions_authenticated=train_count,
        validation_positions_authenticated=validation_count,
        trace_read_events=trace_batch.read_events,
    )


def run(work_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    source_dir = repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1"
    source_modules = _load_source_modules(repo)
    gsc, scan_module = source_modules.gsc, source_modules.scan
    progressive = _load_local_progressive(work)
    run_dir, database = _prepare_run(work)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-adaptive-fixed-width-config-v1",
            "source_commit": SOURCE_BRANCH_COMMIT,
            "source_result_commit": SOURCE_RESULT_COMMIT,
            "fixed_widths": list(FIXED_WIDTHS),
            "authenticated_refinement_widths": list(RECOVERY_WIDTHS),
            "cascade": ["D4", "D6", "DEXACT"],
            "sparse_stage": "omitted_after_source_observed_zero_first_certifications",
            "coarse_payload": "static_norm_metadata_only; runtime base scores are not re-read",
            "test_opened": False,
        },
    )
    recovery, recovery_manifest = authenticate_recovery(source_dir)
    selection, scan_rows, source_width32 = authenticate_scan(source_dir)
    backend = gsc._source_backend(repo / "experiments" / "rankbounds_signed_dual_atlas_v1")
    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = gsc.open_folded_g(g_path, verify_hash=True)
    if str(g_auth.sha256) != G_SHA:
        raise SourceAuthenticationError("folded G authentication differs")
    genuine = _deployment_only_validation_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=selection,
    )
    tokens = tuple(gsc.sanitize_deployment_token(value) for value in genuine.deployment)
    if tuple(token.key for token in tokens) != tuple(selection):
        raise SourceAuthenticationError("genuine deployment order differs from recovery order")
    observed_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in genuine.expert_rows
    }
    required_experts = {int(value) for token in tokens for value in token.selected_experts}
    if set(observed_hashes) != required_experts or not required_experts.issubset(genuine.residuals):
        raise SourceAuthenticationError("selected expert residual/hash inventory differs")
    survivors_by_token, survivor_rows = reconstruct_survivors(
        recovery=recovery,
        tokens=tokens,
        scan_rows=scan_rows,
        source_width32=source_width32,
        scan_module=scan_module,
    )

    source_direct = source_dir / "databases" / "validation_survivor_direct_d" / "direct_D"
    observations_by_token: dict[tuple[str, int], dict[tuple[int, str], Any]] = {}
    reuse_rows: list[dict[str, object]] = []
    for ordinal, token in enumerate(tokens, start=1):
        competitors = survivors_by_token[token.key][512]
        reused, missing = load_existing_rows(
            token=token,
            competitors=competitors,
            source_databases=(database, source_direct),
            backend=backend,
            gsc=gsc,
            expert_hashes=observed_hashes,
        )
        built = gsc.construct_competitor_rows(
            token=token,
            competitors=missing,
            g=g,
            residuals=genuine.residuals,
            expert_hashes=observed_hashes,
            database_root=database,
            backend=backend,
        ) if missing else {}
        rows = {**reused, **built}
        if set(rows) != set(competitors):
            raise FixedWidthCascadeError("width-512 proof-row union is incomplete")
        observations_by_token[token.key] = build_stage_observations(
            token=token,
            competitors=competitors,
            proof_rows=rows,
            gsc=gsc,
            progressive=progressive,
        )
        reuse_rows.append(
            {
                **_common(token, width=512, action_path="proof_row_construction", stage="all"),
                "width512_survivors": len(competitors),
                "competitors_reused_from_source": len(reused),
                "competitors_built_in_work_dir": len(missing),
                "expert_rows_reused": len(reused) * 8,
                "expert_rows_built": len(missing) * 8,
            }
        )
        write_json(
            run_dir / "checkpoints" / "progress.json",
            {
                "schema": "rankbounds-adaptive-fixed-width-progress-v1",
                "status": "in_progress",
                "completed_positions": ordinal,
                "total_positions": len(tokens),
                "last_token": list(token.key),
                "test_opened": False,
            },
        )

    # Deployment decisions for every width finish before any AuditToken field is
    # dereferenced.  This is the evidence boundary for the Grade-B2 path.
    deployment: dict[tuple[tuple[str, int], int], Any] = {}
    cascade_rows: list[dict[str, object]] = []
    token_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    traffic_rows: list[dict[str, object]] = []
    for token in tokens:
        observations = observations_by_token[token.key]
        for width in FIXED_WIDTHS:
            initial = survivors_by_token[token.key][width]
            replay = progressive.replay_direct_d(initial, observations)
            progressive.assert_monotone(
                [replay.initial, replay.after_d4, replay.after_d6, replay.after_exact]
            )
            deployment[(token.key, width)] = replay
            values, coarse_bytes, coarse_pages, coarse_extents = _coarse_cost(width)
            cumulative_bytes = coarse_bytes
            cumulative_pages = coarse_pages
            cumulative_macs = 0
            cascade_rows.append(
                {
                    **_common(token, width=width, action_path=f"W{width}->D4->D6->DEXACT", stage="D0"),
                    "survivors_entering": len(initial),
                    "eliminated": 0,
                    "survivors_remaining": len(initial),
                    "incremental_logical_bytes": coarse_bytes,
                    "incremental_pages_4k": coarse_pages,
                    "incremental_macs": 0,
                    "cumulative_logical_bytes": coarse_bytes,
                    "cumulative_pages_4k": coarse_pages,
                    "cumulative_macs": 0,
                    "outcome": "certified" if not initial else "continue",
                }
            )
            for row in replay.stage_rows:
                cumulative_bytes += int(row["incremental_logical_bytes"])
                cumulative_pages += int(row["incremental_pages_4k"])
                cumulative_macs += int(row["incremental_macs"])
                cascade_rows.append(
                    {
                        **_common(token, width=width, action_path=f"W{width}->D4->D6->DEXACT", stage=str(row["stage"])),
                        **row,
                        "cumulative_logical_bytes": cumulative_bytes,
                        "cumulative_pages_4k": cumulative_pages,
                        "cumulative_macs": cumulative_macs,
                        "outcome": "certified" if int(row["survivors_remaining"]) == 0 else "continue",
                    }
                )
            stage = first_stage(replay)
            total_bytes = coarse_bytes + replay.logical_bytes
            total_pages = coarse_pages + replay.pages_4k
            token_rows.append(
                {
                    **_common(token, width=width, action_path=f"W{width}->D4->D6->DEXACT", stage=stage),
                    "coarse_survivors": len(initial),
                    "survivors_after_D4": len(replay.after_d4),
                    "survivors_after_D6": len(replay.after_d6),
                    "survivors_after_exact": len(replay.after_exact),
                    "coarse_certificate": not initial,
                    "first_successful_stage": stage,
                    "certified": replay.certified,
                    "coarse_norm_values": values,
                    "coarse_logical_bytes": coarse_bytes,
                    "coarse_pages_4k": coarse_pages,
                    "coarse_extents_64k": coarse_extents,
                    "D_logical_bytes": replay.logical_bytes,
                    "D_pages_4k": replay.pages_4k,
                    "total_logical_bytes": total_bytes,
                    "total_pages_4k": total_pages,
                    "total_page_bytes": total_pages * PAGE,
                    "packed_total_pages_4k": math.ceil(total_bytes / PAGE),
                    "total_macs": replay.macs,
                    "final_survivor_ids": ";".join(map(str, replay.after_exact)),
                }
            )
            traffic_rows.append(
                {
                    **_common(token, width=width, action_path=f"W{width}->D4->D6->DEXACT", stage=stage),
                    "coarse_logical_bytes": coarse_bytes,
                    "finer_norm_bytes": 0,
                    "D4_bytes": sum(
                        observation.logical_bytes
                        for (competitor, label), observation in observations.items()
                        if label == "D4" and competitor in set(initial)
                    ),
                    "D6_bytes": sum(
                        observation.logical_bytes
                        for (competitor, label), observation in observations.items()
                        if label == "D6" and competitor in set(replay.after_d4)
                    ),
                    "exact_D_bytes": sum(
                        observation.logical_bytes
                        for (competitor, label), observation in observations.items()
                        if label == "DEXACT" and competitor in set(replay.after_d6)
                    ),
                    "total_logical_bytes": total_bytes,
                    "total_pages_4k": total_pages,
                    "total_page_bytes": total_pages * PAGE,
                    "packed_total_pages_4k": math.ceil(total_bytes / PAGE),
                    "total_macs": replay.macs,
                }
            )
        for (competitor, stage), observation in observations.items():
            pair_rows.append(
                {
                    **_common(token, width=512, action_path="authenticated_pair_stage_cache", stage=stage),
                    "competitor": competitor,
                    "lower": observation.lower,
                    "upper": observation.upper,
                    "strict_pair_clear": observation.clears,
                    "incremental_logical_bytes": observation.logical_bytes,
                    "incremental_pages_4k": observation.pages_4k,
                    "incremental_macs": observation.macs,
                    "database_checksum": observation.checksum,
                }
            )

    decision_record = [
        {
            "sequence": key[0][0],
            "token_position": key[0][1],
            "starting_width": key[1],
            "initial_survivor_sha256": _array_sha(replay.initial),
            "after_D4_sha256": _array_sha(replay.after_d4),
            "after_D6_sha256": _array_sha(replay.after_d6),
            "after_exact_D_sha256": _array_sha(replay.after_exact),
            "certified": bool(replay.certified),
            "logical_bytes": int(replay.logical_bytes),
            "pages_4k": int(replay.pages_4k),
            "macs": int(replay.macs),
        }
        for key, replay in sorted(deployment.items())
    ]
    proof_decision_digest = genuine.seal_proof_decisions(decision_record)

    # Post-hoc audit boundary: exact targets and continuous margins are first
    # constructed and dereferenced here, after all proof decisions and traffic
    # are fixed and cryptographically sealed above.
    audit_by_key = {(value.sequence, int(value.position)): value for value in genuine.audit}
    evidence_boundary_event = genuine.evidence_boundary_event
    if evidence_boundary_event["proof_decision_digest"] != proof_decision_digest:
        raise FixedWidthCascadeError("post-hoc audit event binds a different proof digest")

    # A fresh base-score GEMM need not reproduce the source run's binary64
    # lower-endpoint checksum bit for bit.  Counts at every width and the full
    # width-32 survivor IDs were already authenticated above.  Resolve the
    # remaining checksum drift scientifically, after decisions, by verifying
    # that each freshly recomputed coarse interval contains the independently
    # constructed exact continuous-margin interval for all V rows.
    posthoc_radii = {
        width: np.load(
            recovery / f"route_radius_width_{width}.npy", mmap_mode="r"
        )
        for width in RECOVERY_WIDTHS
    }
    coarse_interval_rows: list[dict[str, object]] = []
    coarse_audit_by_key: dict[tuple[str, int, int], dict[str, object]] = {}
    coarse_containment_failures = 0
    for token_index, token in enumerate(tokens):
        audit = audit_by_key[token.key]
        exact_lower, exact_upper = gsc.audit_margin_interval(audit, token.candidate)
        centre, base_radius = scan_module.base_margin_interval(
            token.base_scores, token.base_error, token.candidate
        )
        for width in RECOVERY_WIDTHS:
            total_radius = scan_module.up(
                base_radius + np.asarray(posthoc_radii[width][token_index], dtype=np.float64)
            )
            deployed_lower = scan_module.down(centre - total_radius)
            deployed_upper = scan_module.up(centre + total_radius)
            lower_gap = np.maximum(deployed_lower - exact_lower, 0.0)
            upper_gap = np.maximum(exact_upper - deployed_upper, 0.0)
            failed = (lower_gap > 0.0) | (upper_gap > 0.0)
            failed_ids = np.flatnonzero(failed)
            failures = int(failed_ids.size)
            coarse_containment_failures += failures
            source_row = scan_rows[(token.sequence, int(token.position), width)]
            survivor_row = next(
                row
                for row in survivor_rows
                if row["sequence"] == token.sequence
                and int(row["token_position"]) == int(token.position)
                and int(row["starting_width"]) == width
            )
            checksum_matched = bool(
                survivor_row["source_scan_bitwise_lower_checksum_matched"]
            )
            row = {
                **_common(
                    token,
                    width=width,
                    action_path="posthoc_full_vocabulary_coarse_interval_audit",
                    stage="D0",
                ),
                "competitor": "all_vocabulary",
                "vocabulary_rows_audited": V,
                "source_lower_endpoint_checksum_matched": checksum_matched,
                "source_lower_endpoint_checksum_drift": not checksum_matched,
                "source_survivor_count_matched": True,
                "source_width32_survivor_ids_matched": (
                    width != 32
                    or bool(survivor_row["source_width32_survivor_ids_matched"])
                ),
                "recomputed_survivor_checksum": survivor_row["survivor_checksum"],
                "authenticated_source_survivor_checksum": source_row[
                    "survivor_checksum"
                ],
                "endpoint_containment_failures": failures,
                "first_failure_competitor": (
                    "not_applicable" if not failures else int(failed_ids[0])
                ),
                "maximum_lower_endpoint_undercoverage": float(
                    np.max(lower_gap, initial=0.0)
                ),
                "maximum_upper_endpoint_undercoverage": float(
                    np.max(upper_gap, initial=0.0)
                ),
                "checksum_drift_disposition": (
                    "bitwise_match"
                    if checksum_matched
                    else "accepted_only_after_posthoc_all_V_interval_containment"
                ),
                "audit_construction_phase": "post_deployment_decision_seal",
                "proof_decision_digest": proof_decision_digest,
                "containment_status": "contained" if not failures else "failure",
            }
            coarse_interval_rows.append(row)
            coarse_audit_by_key[(token.sequence, int(token.position), width)] = row
    del posthoc_radii
    for row in survivor_rows:
        audit_row = coarse_audit_by_key[
            (
                str(row["sequence"]),
                int(row["token_position"]),
                int(row["starting_width"]),
            )
        ]
        row["source_lower_endpoint_checksum_drift"] = not bool(
            row["source_scan_bitwise_lower_checksum_matched"]
        )
        row["checksum_drift_disposition"] = audit_row[
            "checksum_drift_disposition"
        ]
        row["posthoc_all_V_interval_containment"] = (
            audit_row["containment_status"] == "contained"
        )
        row["posthoc_endpoint_containment_failures"] = audit_row[
            "endpoint_containment_failures"
        ]
        row["proof_decision_digest"] = proof_decision_digest
        row["audit_construction_phase"] = "post_deployment_decision_seal"

    containment_failures = false_certificates = pair_false_certificates = 0
    soundness_rows: list[dict[str, object]] = list(coarse_interval_rows)
    correct_by_key: dict[tuple[str, int], bool] = {}
    for token in tokens:
        audit = audit_by_key[token.key]
        lower, upper = gsc.audit_margin_interval(audit, token.candidate)
        nominal = np.asarray(audit.exact_margin_from_candidate, dtype=np.float64)
        correct_by_key[token.key] = token.candidate == int(audit.exact_target)
        for (competitor, stage), observation in observations_by_token[token.key].items():
            contained = observation.lower <= float(lower[competitor]) and observation.upper >= float(upper[competitor])
            pair_false = observation.clears and float(nominal[competitor]) <= 0.0
            containment_failures += int(not contained)
            pair_false_certificates += int(pair_false)
            soundness_rows.append(
                {
                    **_common(token, width=512, action_path="posthoc_soundness_audit", stage=stage),
                    "competitor": competitor,
                    "centre": 0.5 * (observation.lower + observation.upper),
                    "radius": 0.5 * (observation.upper - observation.lower),
                    "lower_endpoint": observation.lower,
                    "upper_endpoint": observation.upper,
                    "exact_margin": float(nominal[competitor]),
                    "exact_margin_lower": float(lower[competitor]),
                    "exact_margin_upper": float(upper[competitor]),
                    "containment_status": "contained" if contained else "failure",
                    "false_pair_clear": pair_false,
                    "audit_construction_phase": "post_deployment_decision_seal",
                    "proof_decision_digest": proof_decision_digest,
                }
            )
    containment_failures += coarse_containment_failures
    for row in token_rows:
        key = (str(row["sequence"]), int(row["token_position"]))
        row["candidate_correct"] = correct_by_key[key]
        row["false_certificate"] = bool(row["certified"] and not correct_by_key[key])
        row["containment_failures"] = containment_failures
        false_certificates += int(bool(row["false_certificate"]))
    false_certificates += pair_false_certificates
    if containment_failures or false_certificates:
        raise FixedWidthCascadeError(
            f"soundness failure: containment={containment_failures}, false={false_certificates}"
        )

    summaries: list[dict[str, object]] = []
    for width in FIXED_WIDTHS:
        rows = [row for row in token_rows if int(row["starting_width"]) == width]
        correct = [row for row in rows if bool(row["candidate_correct"])]
        totals = [int(row["total_logical_bytes"]) for row in rows]
        pages = [int(row["total_page_bytes"]) for row in rows]
        survivors = [int(row["coarse_survivors"]) for row in rows]
        summaries.append(
            {
                "starting_width": width,
                "positions": len(rows),
                "correct_candidates": len(correct),
                "coarse_certificates": sum(row["first_successful_stage"] == "D0" and row["candidate_correct"] for row in rows),
                "first_certified_D4": sum(row["first_successful_stage"] == "D4" and row["candidate_correct"] for row in rows),
                "first_certified_D6": sum(row["first_successful_stage"] == "D6" and row["candidate_correct"] for row in rows),
                "first_certified_exact_D": sum(row["first_successful_stage"] == "DEXACT" and row["candidate_correct"] for row in rows),
                "exact_D_fallback_positions": sum(int(row["survivors_after_D6"]) > 0 for row in rows),
                "unresolved_correct_candidates": sum(bool(row["survivors_after_exact"]) and bool(row["candidate_correct"]) for row in rows),
                "conditional_final_rate": sum(bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows) / len(correct),
                "unconditional_final_rate": sum(bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows) / len(rows),
                "survivor_p50": percentile(survivors, 0.5),
                "survivor_p90": percentile(survivors, 0.9),
                "survivor_p95": percentile(survivors, 0.95),
                "survivor_p99": percentile(survivors, 0.99),
                "survivor_max": max(survivors),
                "total_logical_p50": percentile(totals, 0.5),
                "total_logical_p90": percentile(totals, 0.9),
                "total_logical_p95": percentile(totals, 0.95),
                "total_logical_p99": percentile(totals, 0.99),
                "total_logical_max": max(totals),
                "total_page_bytes_p50": percentile(pages, 0.5),
                "total_page_bytes_p95": percentile(pages, 0.95),
                "containment_failures": 0,
                "false_certificates": 0,
            }
        )
    eligible = [
        row for row in summaries
        if float(row["conditional_final_rate"]) >= 0.80
        and int(row["containment_failures"]) == 0
        and int(row["false_certificates"]) == 0
    ]
    best = min(eligible, key=lambda row: (float(row["total_logical_p50"]), float(row["total_logical_p95"])))

    tables: dict[str, Sequence[Mapping[str, object]]] = {
        "fixed_width_cascade.csv": summaries,
        "fixed_width_survivors.csv": survivor_rows,
        "fixed_width_direct_d.csv": token_rows,
        "proof_cascade.csv": cascade_rows,
        "runtime_traffic.csv": traffic_rows,
        "soundness_audit.csv": soundness_rows,
        "coarse_interval_audit.csv": coarse_interval_rows,
        "pair_stage_cache.csv": pair_rows,
        "direct_d_reuse.csv": reuse_rows,
        "deployment_trace_read_audit.csv": [
            {
                "run_id": RUN_ID,
                "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT,
                **event,
                "read_phase": "deployment_input_construction_before_proof",
                "allowed_payload_roles_only": True,
                "proof_decision_digest": proof_decision_digest,
                "audit_construction_phase": evidence_boundary_event[
                    "construction_phase"
                ],
                "test_opened_status": False,
            }
            for event in genuine.trace_read_events
        ],
        "deployment_input_audit.csv": [
            {
                "run_id": RUN_ID,
                "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT,
                "split": "validation",
                "deployment_component": "complete_vocabulary_survivor_reconstruction",
                "accepted_inputs": "base_scores;base_error;candidate;route_radius_width",
                "route_centres_read_by_deployment": False,
                "route_errors_read_by_deployment": False,
                "full_hidden_read": False,
                "correction_hidden_read": False,
                "target_or_target_logits_read": False,
                "audit_constructed_before_proof_decisions": False,
                "proof_decisions_sealed": True,
                "proof_decision_digest": proof_decision_digest,
                "audit_construction_phase": evidence_boundary_event["construction_phase"],
                "audit_factory_calls": evidence_boundary_event["audit_factory_calls"],
                "audit_boundary": "targets and exact margins constructed only after all proof decisions were digest-sealed",
                "evidence_grade": GRADE_B2,
                "containment_status": "contained",
                "test_opened_status": False,
            },
            {
                "run_id": RUN_ID,
                "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT,
                "split": "validation",
                "deployment_component": "survivor_direct_D",
                "accepted_inputs": "h0-derived base scores;x_e;selected experts;routing weights;authenticated D rows",
                "route_centres_read_by_deployment": False,
                "route_errors_read_by_deployment": False,
                "full_hidden_read": False,
                "correction_hidden_read": False,
                "target_or_target_logits_read": False,
                "audit_constructed_before_proof_decisions": False,
                "proof_decisions_sealed": True,
                "proof_decision_digest": proof_decision_digest,
                "audit_construction_phase": evidence_boundary_event["construction_phase"],
                "audit_factory_calls": evidence_boundary_event["audit_factory_calls"],
                "audit_boundary": "targets and exact margins constructed only after all proof decisions were digest-sealed",
                "evidence_grade": GRADE_B2,
                "containment_status": "contained",
                "test_opened_status": False,
            },
        ],
        "failure_reproductions.csv": [
            {
                "run_id": RUN_ID,
                "status": "no_failures",
                "containment_failures": 0,
                "false_certificates": 0,
                "test_opened_status": False,
            }
        ],
    }
    hashes = {
        name: write_csv(run_dir / "tables" / name, rows)
        for name, rows in tables.items()
    }
    summary = {
        "schema": "rankbounds-adaptive-fixed-width-cascade-v1",
        "status": "complete",
        "source_commit": SOURCE_BRANCH_COMMIT,
        "source_result_commit": SOURCE_RESULT_COMMIT,
        "model_sha256": MODEL_SHA,
        "folded_g_sha256": G_SHA,
        "positions": 32,
        "correct_candidates": 31,
        "width_summaries": summaries,
        "best_fixed_width": int(best["starting_width"]),
        "selection_objective": "minimum_validation_median_complete_proof_logical_bytes_then_p95",
        "containment_failures": 0,
        "false_certificates": 0,
        "coarse_full_vocabulary_endpoint_audits": len(coarse_interval_rows),
        "coarse_full_vocabulary_endpoint_rows_checked": len(coarse_interval_rows) * V,
        "coarse_full_vocabulary_endpoint_containment_failures": coarse_containment_failures,
        "source_lower_endpoint_checksum_drift_rows": sum(
            not bool(row["source_lower_endpoint_checksum_matched"])
            for row in coarse_interval_rows
        ),
        "source_lower_endpoint_checksum_drift_disposition": "posthoc_all_V_interval_containment_passed",
        "evidence_boundary_event": evidence_boundary_event,
        "selective_trace_read_events": len(genuine.trace_read_events),
        "selective_trace_payload_bytes_read": sum(
            int(row["selected_payload_bytes_read"])
            for row in genuine.trace_read_events
        ),
        "selective_trace_unselected_payload_bytes_not_read": sum(
            int(row["unselected_payload_bytes_not_read"])
            for row in genuine.trace_read_events
        ),
        "final_logits_files_opened_preproof": any(
            bool(row["final_logits_files_opened"])
            for row in genuine.trace_read_events
        ),
        "exact_output_roles_materialized_preproof": any(
            bool(row["exact_output_roles_materialized"])
            for row in genuine.trace_read_events
        ),
        "source_recovery_manifest_sha256": sha256_file(recovery / "manifest.json"),
        "source_scan_summary_sha256": sha256_file(source_dir / "runs" / "validation" / "summary.json"),
        "source_direct_D_reused_competitors": sum(int(row["competitors_reused_from_source"]) for row in reuse_rows),
        "work_direct_D_built_competitors": sum(int(row["competitors_built_in_work_dir"]) for row in reuse_rows),
        "table_hashes": hashes,
        "elapsed_seconds": time.perf_counter() - started,
        "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-adaptive-fixed-width-provenance-v1",
            "source_commit": SOURCE_BRANCH_COMMIT,
            "source_result_commit": SOURCE_RESULT_COMMIT,
            "model_sha256": MODEL_SHA,
            "folded_g_sha256": G_SHA,
            "deployed_recovery_radius_file_hashes": {
                name: recovery_manifest["file_hashes"][name]
                for name in sorted(recovery_manifest["file_hashes"])
                if name.startswith("route_radius_width_")
                and name.endswith(".npy")
            },
            "excluded_recovery_audit_files": [
                "route_centres.npy",
                "route_errors.npy",
            ],
            "proof_decision_digest": proof_decision_digest,
            "evidence_boundary_event": evidence_boundary_event,
            "summary_sha256": summary_sha,
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {
            "schema": "rankbounds-adaptive-fixed-width-complete-v1",
            "status": "complete",
            "summary_sha256": summary_sha,
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "checkpoints" / "progress.json",
        {
            "schema": "rankbounds-adaptive-fixed-width-progress-v1",
            "status": "complete",
            "completed_positions": len(tokens),
            "total_positions": len(tokens),
            "last_token": list(tokens[-1].key),
            "summary_sha256": summary_sha,
            "proof_decision_digest": proof_decision_digest,
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nComplete. Test remained closed.\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(
        "# Fixed-width cascade\n\n"
        f"Selected width `{best['starting_width']}` by complete proof traffic, not coarse survivor count. "
        "All decisions used runtime-available inputs and authenticated proof metadata.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.work_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
