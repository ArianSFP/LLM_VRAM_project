"""Namespace-safe synthetic preflight for a *future* fresh held-out run.

This module intentionally has no trace-discovery API.  It loads each proof
dependency from an explicit file specification under an experiment-unique
module name, executes a deterministic synthetic WIDTH512 -> D4 -> empty sparse
schedule -> D6 -> DEXACT cascade, seals the proof decision, and only then
attaches an exact post-decision audit.

Passing this preflight is necessary but not sufficient to authorize held-out
access.  The generated authorization record remains ``NOT_AUTHORIZED``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SOURCE_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RUN_ID = "heldout_preflight"
SCHEMA = "rankbounds-multilayer-heldout-preflight-v1"
UNIQUE_PREFIX = "rbm_multilayer_dynamic_adjoint_v1__"
V_SYNTHETIC = 5
W = 512
SELECTED_EXPERTS = 8


class HeldoutPreflightError(RuntimeError):
    """A fail-closed held-out preflight invariant failed."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("ascii")
    ).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> str:
    atomic_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
    )
    return sha256_file(path)


def atomic_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise HeldoutPreflightError("preflight table cannot be empty")
    fields: list[str] = []
    for row in materialized:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _is_below(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


class NoTraceAccessAudit:
    """Deny trace discovery or reads for the lifetime of the preflight process."""

    def __init__(self, roots: Iterable[Path]) -> None:
        self.roots = tuple(Path(root).resolve() for root in roots)
        self.attempts: list[dict[str, str]] = []

    def _path(self, raw: object) -> Path | None:
        if isinstance(raw, int) or raw is None:
            return None
        try:
            return Path(os.fsdecode(raw)).resolve()
        except (OSError, TypeError, ValueError):
            return None

    def hook(self, event: str, arguments: tuple[object, ...]) -> None:
        if event not in {"open", "os.listdir", "os.scandir"} or not arguments:
            return
        path = self._path(arguments[0])
        if path is None or not any(_is_below(path, root) for root in self.roots):
            return
        self.attempts.append({"event": event, "path": str(path)})
        raise PermissionError(f"synthetic held-out preflight forbids trace access: {path}")


def load_file_module(unique_name: str, path: Path, forbidden_roots: Sequence[Path]) -> Any:
    """Load one dependency by explicit path under a collision-proof name."""

    if not unique_name.startswith(UNIQUE_PREFIX):
        raise HeldoutPreflightError(f"module name is not experiment-unique: {unique_name}")
    path = Path(path).resolve()
    if any(_is_below(path, root) for root in forbidden_roots):
        raise HeldoutPreflightError(f"dependency path enters trace storage: {path}")
    existing = sys.modules.get(unique_name)
    if existing is not None:
        existing_path = Path(getattr(existing, "__file__", "")).resolve()
        if existing_path != path:
            raise HeldoutPreflightError(f"module-name collision for {unique_name}")
        return existing
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    if Path(getattr(module, "__file__", "")).resolve() != path:
        raise HeldoutPreflightError(f"loaded module path differs: {unique_name}")
    return module


@dataclass(frozen=True)
class DependencySet:
    compact_final_down: Any
    compact_norms: Any
    progressive_direct_d: Any
    candidate_major_builder: Any
    manifests: tuple[dict[str, str], ...]


def load_dependencies(repo: Path, work: Path, forbidden_roots: Sequence[Path]) -> DependencySet:
    """Instantiate every dependency used by this synthetic proof path."""

    paths = {
        "compact_final_down": work / "src" / "compact_final_down.py",
        "compact_norms": (
            repo
            / "experiments"
            / "rankbounds_adaptive_survivor_refinement_v1"
            / "src"
            / "compact_norms.py"
        ),
        "progressive_direct_d": (
            repo
            / "experiments"
            / "rankbounds_adaptive_survivor_refinement_v1"
            / "src"
            / "progressive_direct_d.py"
        ),
        "candidate_major_builder": (
            repo
            / "experiments"
            / "rankbounds_candidate_major_direct_pair_v1"
            / "src"
            / "candidate_major_builder.py"
        ),
    }
    modules: dict[str, Any] = {}
    manifests: list[dict[str, str]] = []
    for short_name, path in paths.items():
        if not path.is_file():
            raise HeldoutPreflightError(f"missing preflight dependency: {path}")
        unique_name = UNIQUE_PREFIX + short_name
        modules[short_name] = load_file_module(unique_name, path, forbidden_roots)
        manifests.append(
            {
                "role": short_name,
                "module_name": unique_name,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
            }
        )
    if any(not row["module_name"].startswith(UNIQUE_PREFIX) for row in manifests):
        raise HeldoutPreflightError("generic dependency module name detected")
    return DependencySet(
        compact_final_down=modules["compact_final_down"],
        compact_norms=modules["compact_norms"],
        progressive_direct_d=modules["progressive_direct_d"],
        candidate_major_builder=modules["candidate_major_builder"],
        manifests=tuple(manifests),
    )


@dataclass(frozen=True)
class DecisionSeal:
    digest: str
    decision: Mapping[str, object]


def seal_decision(decision: Mapping[str, object]) -> DecisionSeal:
    if "exact_target" in decision or "exact_margins" in decision:
        raise HeldoutPreflightError("audit data entered the deployment decision")
    return DecisionSeal(canonical_sha(decision), dict(decision))


def attach_post_decision_audit(
    seal: DecisionSeal | None,
    *,
    exact_margins: np.ndarray,
    coarse_lower: np.ndarray,
    coarse_upper: np.ndarray,
    observations: Mapping[tuple[int, str], Any],
    replay: Any,
) -> dict[str, object]:
    """Attach exact diagnostics only after a proof decision has a digest."""

    if seal is None or not seal.digest:
        raise HeldoutPreflightError("post-decision audit requires a sealed decision")
    failures = 0
    for competitor in range(V_SYNTHETIC):
        if competitor == 2:
            continue
        exact = float(exact_margins[competitor])
        failures += int(not (coarse_lower[competitor] <= exact <= coarse_upper[competitor]))
    for (competitor, _stage), observation in observations.items():
        exact = float(exact_margins[competitor])
        failures += int(not (observation.lower <= exact <= observation.upper))
    false_certificate = bool(replay.certified and np.any(np.delete(exact_margins, 2) <= 0.0))
    if failures or false_certificate:
        raise HeldoutPreflightError(
            f"synthetic audit failed: containment={failures}, false={false_certificate}"
        )
    return {
        "proof_decision_digest": seal.digest,
        "exact_margin_sha256": hashlib.sha256(
            memoryview(np.ascontiguousarray(exact_margins, dtype="<f8")).cast("B")
        ).hexdigest(),
        "containment_failures": failures,
        "false_certificates": int(false_certificate),
        "audit_attached_after_decision": True,
    }


def _signed_interval(
    *,
    base_margin: float,
    weights: np.ndarray,
    activations: np.ndarray,
    exact_rows: np.ndarray,
    step: float | None,
    builder: Any,
) -> tuple[float, float]:
    """Construct a signed direct-D centre with an outward residual radius."""

    if step is None:
        approximation = exact_rows.copy()
    else:
        approximation = np.rint(exact_rows / step) * step
    residual = exact_rows - approximation
    centre = np.float64(base_margin)
    absolute_round_sum = np.float64(0.0)
    residual_radius = np.float64(0.0)
    for expert in range(SELECTED_EXPERTS):
        signed = np.dot(
            approximation[expert].astype(np.float64),
            activations[expert].astype(np.float64),
        )
        centre = np.float64(centre + np.float64(weights[expert] * signed))
        absolute_round_sum = np.float64(
            absolute_round_sum
            + abs(float(weights[expert]))
            * float(np.dot(np.abs(approximation[expert]), np.abs(activations[expert])))
        )
        residual_dot = builder.nonnegative_sum_upper(
            builder.nonnegative_product_upper(
                np.abs(residual[expert]), np.abs(activations[expert])
            )
        )
        residual_radius = builder.up(
            residual_radius
            + builder.nonnegative_product_upper(abs(float(weights[expert])), residual_dot)
        )
    arithmetic = builder.up(
        builder.gamma(2 * W * SELECTED_EXPERTS + SELECTED_EXPERTS + 2)
        * (abs(base_margin) + absolute_round_sum)
        + (2 * W * SELECTED_EXPERTS + SELECTED_EXPERTS + 2) * builder.MIN_SUBNORMAL
    )
    radius = float(builder.up(residual_radius + arithmetic))
    return float(builder.down(centre - radius)), float(builder.up(centre + radius))


def synthetic_chain(dependencies: DependencySet) -> dict[str, Any]:
    """Execute the deterministic no-I/O proof and return audit-ready records."""

    compact = dependencies.compact_norms
    progressive = dependencies.progressive_direct_d
    builder = dependencies.candidate_major_builder

    candidate = 2
    base_margins = np.asarray([0.30, 0.10, 0.0, -0.01, -0.01], dtype=np.float64)
    base_scores = -base_margins
    base_scores[candidate] = 0.0
    base_error = np.zeros(V_SYNTHETIC, dtype=np.float64)
    weights = np.full(SELECTED_EXPERTS, 1.0 / SELECTED_EXPERTS, dtype=np.float64)
    activations = np.zeros((SELECTED_EXPERTS, W), dtype=np.float64)
    activations[:, 0] = 1.0
    effects = np.asarray([0.20, 0.80, 0.0, 0.12, 0.02], dtype=np.float64)
    direct_rows = np.zeros((V_SYNTHETIC, SELECTED_EXPERTS, W), dtype=np.float64)
    direct_rows[:, :, 0] = effects[:, None]

    deployment_object = {
        "candidate": candidate,
        "base_scores": base_scores,
        "base_error": base_error,
        "routing_weights": weights,
        "activations": activations,
        "selected_experts": tuple(range(SELECTED_EXPERTS)),
        "static_direct_D": direct_rows,
    }
    builder.reject_forbidden_deployment_inputs(deployment_object)

    reference_norms = np.sqrt(
        np.sum(
            direct_rows.astype(np.longdouble) * direct_rows.astype(np.longdouble),
            axis=2,
            dtype=np.longdouble,
        )
    ).astype(np.float64)
    payload = compact.encode_float16_upper(reference_norms)
    decoded = compact.decode_float16_upper(payload)
    compact.verify_upper_decode(reference_norms, decoded)
    decoded_underestimates = int(np.count_nonzero(decoded < reference_norms))
    if decoded_underestimates:
        raise HeldoutPreflightError("FLOAT16_UPWARD decoded below synthetic reference")

    xnorms = builder.l2_upper_nonnegative(np.abs(activations), axis=1)
    coefficients = builder.nonnegative_product_upper(np.abs(weights), xnorms)
    contributions = builder.nonnegative_product_upper(decoded, coefficients[None, :])
    coarse_radius = builder.nonnegative_sum_upper(contributions, axis=1)
    candidate_score = float(base_scores[candidate])
    centre = candidate_score - base_scores
    subtraction = builder.up(
        np.finfo(np.float64).eps * (abs(candidate_score) + np.abs(base_scores))
        + builder.MIN_SUBNORMAL
    )
    base_radius = builder.up(base_error[candidate] + base_error + subtraction)
    total_radius = builder.up(base_radius + coarse_radius)
    coarse_lower = builder.down(centre - total_radius)
    coarse_upper = builder.up(centre + total_radius)

    visited = tuple(range(V_SYNTHETIC))
    if visited != tuple(range(V_SYNTHETIC)):
        raise HeldoutPreflightError("synthetic vocabulary coverage differs")
    candidate_seen_before_exclusion = candidate in visited
    survivors = tuple(
        token_id
        for token_id in visited
        if token_id != candidate and float(coarse_lower[token_id]) <= 0.0
    )
    if survivors != (1, 3, 4):
        raise HeldoutPreflightError(f"unexpected WIDTH512 survivors: {survivors}")

    stage_steps: dict[str, float | None] = {"D4": 0.25, "D6": 0.05, "DEXACT": None}
    stage_bytes = {"D4": 2816, "D6": 1792, "DEXACT": 33536}
    observations: dict[tuple[int, str], Any] = {}
    for competitor in survivors:
        for stage, step in stage_steps.items():
            lower, upper = _signed_interval(
                base_margin=float(base_margins[competitor]),
                weights=weights,
                activations=activations,
                exact_rows=direct_rows[competitor],
                step=step,
                builder=builder,
            )
            observations[(competitor, stage)] = progressive.StageInterval(
                competitor=competitor,
                stage=stage,
                lower=lower,
                upper=upper,
                logical_bytes=stage_bytes[stage],
                pages_4k=SELECTED_EXPERTS,
                macs=SELECTED_EXPERTS * W,
                checksum=canonical_sha(
                    {"competitor": competitor, "stage": stage, "lower": lower, "upper": upper}
                ),
            )

    sparse_schedule: tuple[int, ...] = ()
    if sparse_schedule:
        raise HeldoutPreflightError("held-out preflight sparse schedule must be empty")
    replay = progressive.replay_direct_d(survivors, observations)
    progressive.assert_monotone(
        [replay.initial, replay.after_d4, replay.after_d6, replay.after_exact]
    )
    if (
        replay.initial,
        replay.after_d4,
        replay.after_d6,
        replay.after_exact,
    ) != ((1, 3, 4), (3, 4), (4,), ()):
        raise HeldoutPreflightError("synthetic D4/D6/DEXACT progression differs")

    decision = {
        "schema": "synthetic-proof-decision-v1",
        "candidate": candidate,
        "vocabulary_ids_sha256": canonical_sha(list(visited)),
        "candidate_processed_before_exclusion": candidate_seen_before_exclusion,
        "width512_survivors": list(survivors),
        "after_D4": list(replay.after_d4),
        "empty_sparse_schedule": list(sparse_schedule),
        "after_D6": list(replay.after_d6),
        "after_DEXACT": list(replay.after_exact),
        "certified": bool(replay.certified),
        "decoded_underestimates": decoded_underestimates,
    }
    seal = seal_decision(decision)

    exact_correction = np.sum(
        weights[None, :, None].astype(np.longdouble)
        * direct_rows.astype(np.longdouble)
        * activations[None, :, :].astype(np.longdouble),
        axis=(1, 2),
        dtype=np.longdouble,
    )
    exact_margins = (base_margins.astype(np.longdouble) + exact_correction).astype(np.float64)
    audit = attach_post_decision_audit(
        seal,
        exact_margins=exact_margins,
        coarse_lower=np.asarray(coarse_lower, dtype=np.float64),
        coarse_upper=np.asarray(coarse_upper, dtype=np.float64),
        observations=observations,
        replay=replay,
    )
    return {
        "decision": decision,
        "decision_seal": seal,
        "audit": audit,
        "reference_norms": reference_norms,
        "decoded_norms": decoded,
        "coarse_lower": coarse_lower,
        "coarse_upper": coarse_upper,
        "observations": observations,
        "replay": replay,
        "exact_margins": exact_margins,
        "sparse_schedule": sparse_schedule,
    }


def validate_authorization_state(value: Mapping[str, object]) -> None:
    if value.get("authorization_state") != "NOT_AUTHORIZED":
        raise HeldoutPreflightError("preflight may run only before authorization")
    if value.get("heldout_payload_materialized") not in {False, 0}:
        raise HeldoutPreflightError("held-out payload was already materialized")
    if int(value.get("heldout_positions_evaluated", 0)) != 0:
        raise HeldoutPreflightError("held-out scientific positions already evaluated")
    if value.get("test_opened") not in {False, 0}:
        raise HeldoutPreflightError("held-out split was opened")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise HeldoutPreflightError(f"expected JSON object: {path}")
    return value


def run(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    authorization_path = work / "config" / "fresh_heldout_authorization.json"
    authorization = _read_json(authorization_path)
    validate_authorization_state(authorization)

    forbidden_roots = (
        repo
        / "experiments"
        / "rankbounds_token_certification_v1"
        / "traces",
        work / "traces",
    )
    access_audit = NoTraceAccessAudit(forbidden_roots)
    sys.addaudithook(access_audit.hook)
    dependencies = load_dependencies(repo, work, forbidden_roots)
    result = synthetic_chain(dependencies)
    if access_audit.attempts:
        raise HeldoutPreflightError("trace access occurred during synthetic preflight")

    dependency_manifest = list(dependencies.manifests)
    dependency_manifest_sha = canonical_sha(dependency_manifest)
    decision_seal: DecisionSeal = result["decision_seal"]
    audit = result["audit"]
    replay = result["replay"]
    rows: list[dict[str, object]] = []
    common = {
        "run_id": RUN_ID,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_accessed",
        "split": "deterministic_synthetic_preflight",
        "sequence": "synthetic_preflight_000",
        "token_position": 0,
        "candidate": 2,
        "competitor_or_count": "all_synthetic_vocabulary",
        "evidence_grade": "CONTROLLED_SYNTHETIC_PREFLIGHT_NOT_SCIENTIFIC_EVIDENCE",
        "suffix_depth": 1,
        "uncertainty_scope": "final_down_dependency_wiring",
        "layer": "synthetic",
        "projection": "down",
        "expert": "8_synthetic_selected",
        "basis": "not_applicable",
        "rank": 0,
        "landmark_count": 0,
        "storage_budget": "not_applicable",
        "complete_vocabulary_status": "complete_synthetic_ids_0_through_4",
        "containment_status": "contained",
        "test_opened_status": False,
        "authorization_state": "NOT_AUTHORIZED",
        "proof_decision_digest": decision_seal.digest,
    }
    stage_values = [
        ("DEPENDENCIES", V_SYNTHETIC - 1, V_SYNTHETIC - 1, 0),
        ("WIDTH512", V_SYNTHETIC - 1, len(replay.initial), 0),
        ("D4", len(replay.initial), len(replay.after_d4), 2816 * len(replay.initial)),
        ("EMPTY_SPARSE_SCHEDULE", len(replay.after_d4), len(replay.after_d4), 0),
        ("D6", len(replay.after_d4), len(replay.after_d6), 1792 * len(replay.after_d4)),
        ("DEXACT", len(replay.after_d6), len(replay.after_exact), 33536 * len(replay.after_d6)),
        ("POST_DECISION_AUDIT", len(replay.after_exact), len(replay.after_exact), 0),
        ("AUTHORIZATION", 0, 0, 0),
    ]
    for stage, entering, remaining, logical_bytes in stage_values:
        rows.append(
            {
                **common,
                "precision_stage": stage,
                "survivors_entering": entering,
                "survivors_remaining": remaining,
                "incremental_logical_bytes": logical_bytes,
                "decoded_underestimates": int(result["decision"]["decoded_underestimates"]),
                "trace_discovery_attempts": len(access_audit.attempts),
                "trace_payload_reads": 0,
                "audit_attached_after_decision": bool(audit["audit_attached_after_decision"]),
            }
        )

    table_hash = atomic_csv(run_dir / "tables" / "heldout_preflight.csv", rows)
    resolved_config = {
        "schema": SCHEMA,
        "source_commit": SOURCE_COMMIT,
        "dependency_manifest": dependency_manifest,
        "dependency_manifest_sha256": dependency_manifest_sha,
        "synthetic_geometry": {
            "vocabulary_rows": V_SYNTHETIC,
            "selected_experts": SELECTED_EXPERTS,
            "direct_D_width": W,
        },
        "stages": [value[0] for value in stage_values],
        "trace_roots_guarded": [str(path.resolve()) for path in forbidden_roots],
        "test_opened": False,
    }
    atomic_json(run_dir / "resolved_config.json", resolved_config)
    summary = {
        "schema": SCHEMA,
        "status": "PASS",
        "completed_utc": now(),
        "dependency_manifest_sha256": dependency_manifest_sha,
        "proof_decision_digest": decision_seal.digest,
        "stages_executed": [value[0] for value in stage_values],
        "width512_survivors": len(replay.initial),
        "after_D4": len(replay.after_d4),
        "empty_sparse_schedule": True,
        "after_D6": len(replay.after_d6),
        "after_DEXACT": len(replay.after_exact),
        "certified": bool(replay.certified),
        "decoded_underestimates": int(result["decision"]["decoded_underestimates"]),
        "containment_failures": int(audit["containment_failures"]),
        "false_certificates": int(audit["false_certificates"]),
        "audit_attached_after_decision": bool(audit["audit_attached_after_decision"]),
        "trace_discovery_attempts": len(access_audit.attempts),
        "trace_payload_reads": 0,
        "heldout_payload_materialized": False,
        "heldout_positions_evaluated": 0,
        "authorization_state": "NOT_AUTHORIZED",
        "test_opened": False,
        "table_sha256": table_hash,
    }
    summary_sha = atomic_json(run_dir / "summary.json", summary)
    provenance = {
        **summary,
        "summary_sha256": summary_sha,
        "dependency_manifest": dependency_manifest,
        "forbidden_trace_roots": [str(path.resolve()) for path in forbidden_roots],
        "scientific_payload_reads": [],
    }
    provenance_sha = atomic_json(work / "provenance" / "heldout_preflight.json", provenance)
    atomic_json(run_dir / "provenance.json", {**provenance, "provenance_sha256": provenance_sha})
    atomic_text(
        run_dir / "STATUS.md",
        "# Held-out preflight status\n\nPASS. Synthetic dependency and cascade preflight only; held-out authorization remains closed.\n",
    )
    atomic_text(
        run_dir / "REPORT.md",
        "# Held-out preflight report\n\n"
        "The namespace-safe synthetic WIDTH512 → D4 → empty sparse schedule → D6 → DEXACT cascade passed. "
        "The exact audit was attached only after the proof decision digest was sealed. No trace discovery or "
        "payload read occurred, and no held-out authorization was issued.\n",
    )
    for name in ("plots", "checkpoints", "logs", "failures"):
        readme = run_dir / name / "README.md"
        if not readme.exists():
            atomic_text(readme, f"# {name}\n\nNo {name} were required by the deterministic synthetic preflight.\n")

    authorization_update = {
        "schema": "rankbounds-multilayer-fresh-heldout-authorization-v1",
        "protocol_id": "fresh_heldout_multilayer_dynamic_adjoint_v1",
        "authorization_state": "NOT_AUTHORIZED",
        "preflight_status": "PASSED",
        "preflight_decision_digest": decision_seal.digest,
        "dependency_manifest_sha256": dependency_manifest_sha,
        "preflight_summary_sha256": summary_sha,
        "preflight_provenance_sha256": provenance_sha,
        "authorization_nonce": None,
        "authorized_payload_id": None,
        "heldout_payload_materialized": False,
        "heldout_positions_evaluated": 0,
        "test_opened": False,
    }
    atomic_json(authorization_path, authorization_update)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.work_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
