"""One-shot frozen test executor for the selected top-one candidate cascade.

The ``--preflight`` mode never opens a trace directory.  The scientific mode
is callable only after :mod:`operational_control` has atomically claimed the
single test opening and synchronized all three access-state records.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from blockwise_bounds import (
    activation_block_l2_norms_upper,
    blockwise_l2_bound_from_norms,
)
from candidate_major_builder import (
    V,
    W,
    block_norms_upper,
    build_expert_t_chunk,
    candidate_seed,
    direct_pair_from_t_chunk,
    interval_dot_rows,
    nonnegative_product_upper,
    up,
)
from compact_norms import decode_float32_upper, encode_float32_upper
from genuine_inputs import (
    AuditToken,
    add_intervals,
    audit_margin_interval,
    load_genuine_test_inputs,
    scale_interval,
)
from genuine_survivor_cascade import (
    CoarseTokenSurvivors,
    audit_token_output,
    construct_competitor_rows,
    execute_token_cascade,
    sanitize_deployment_token,
    _source_backend,
)
from interval_dual_cache import EXPECTED_SHA256 as FOLDED_G_SHA256
from interval_dual_cache import open_folded_g
from operational_control import MODEL_SHA256, SOURCE_COMMIT, hash_code_tree, sha256_file
from vocabulary_scan import base_margin_interval, scan_chunk


SCHEMA = "rankbounds-candidate-major-frozen-test-v1"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
PAGE_BYTES = 4096
DEFAULT_CHUNK_ROWS = 1024
DEFAULT_SPARSE_COUNTS = (4, 8, 16, 32)
DEFAULT_DIAGNOSTIC_COUNTS = (64, 128, 256, 512)


class FrozenTestFailure(RuntimeError):
    pass


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenTestFailure(f"invalid frozen-test JSON: {path}") from exc
    if not isinstance(value, dict):
        raise FrozenTestFailure(f"frozen-test JSON root is not an object: {path}")
    return value


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    values = [dict(row) for row in rows]
    if not values:
        raise FrozenTestFailure(f"refusing an empty frozen-test table: {path.name}")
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


def _bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized not in {"true", "false"}:
        raise FrozenTestFailure(f"{field} is not Boolean")
    return normalized == "true"


def _claim_authentication(work: Path) -> dict[str, Any]:
    frozen = _load_json(work / "config/frozen_operating_point.json")
    split = _load_json(work / "config/split_manifest.json")
    access = _load_json(work / "config/test_access.json")
    ledger = _load_json(work / "provenance/test_access_ledger.json")
    claim_path = work / "provenance/single_test_open.claim.json"
    claim = _load_json(claim_path)
    if not (
        frozen.get("frozen") is True
        and frozen.get("authorized") is True
        and frozen.get("test_opened") is True
        and split.get("test_authorized") is True
        and split.get("test_opened") is True
        and split.get("test_payload_reads") == 1
        and access.get("test_authorized") is True
        and access.get("test_opened") is True
        and access.get("test_payload_files_read") == 1
        and ledger.get("authorized") is True
        and ledger.get("opened") is True
        and ledger.get("payload_reads") == 1
        and claim.get("event") == "test_open_claimed"
    ):
        raise FrozenTestFailure("one-time test claim is absent or inconsistent")
    runner = Path(__file__).resolve()
    if claim.get("runner") != runner.relative_to(work).as_posix():
        raise FrozenTestFailure("test claim names a different runner")
    if claim.get("runner_sha256") != sha256_file(runner):
        raise FrozenTestFailure("test claim runner hash differs")
    events = ledger.get("events")
    if not isinstance(events, list):
        raise FrozenTestFailure("test access ledger events are invalid")
    authorizations = [row for row in events if row.get("event") == "test_authorized_at_freeze"]
    claims = [row for row in events if row.get("event") == "test_open_claimed"]
    if (
        len(authorizations) != 1
        or len(claims) != 1
        or claims[0] != claim
        or claim.get("frozen_record_sha256")
        != authorizations[0].get("frozen_record_sha256")
        or claim.get("runner_arguments") != frozen.get("test_runner", {}).get("arguments")
        or frozen.get("test_runner", {}).get("path")
        != runner.relative_to(work).as_posix()
        or frozen.get("test_runner", {}).get("sha256") != sha256_file(runner)
    ):
        raise FrozenTestFailure("authorization, claim, and frozen runner bindings differ")
    if hash_code_tree(work)["sha256"] != frozen.get("code_tree", {}).get("sha256"):
        raise FrozenTestFailure("code tree changed after operating-point freeze")
    selection = frozen.get("selection")
    if not isinstance(selection, Mapping):
        raise FrozenTestFailure("frozen selection is absent")
    if int(selection.get("selected_candidate_count", -1)) != 1:
        raise FrozenTestFailure("runner supports only the authenticated top-one operating point")
    if selection.get("selected_candidate_source") not in {
        "rank_zero_shadow_candidate",
        "rank_zero_shadow_top1",
    }:
        raise FrozenTestFailure("frozen candidate source is not the runtime shadow top one")
    return frozen


def preflight(work: Path) -> dict[str, Any]:
    """Check executable wiring without resolving or opening a test trace path."""

    work = work.resolve()
    if Path(__file__).resolve() != work / "src" / "frozen_test_runner.py":
        raise FrozenTestFailure("runner is not the WORK_DIR-pinned implementation")
    required = (
        work / "src/genuine_inputs.py",
        work / "src/genuine_survivor_cascade.py",
        work / "src/candidate_major_builder.py",
        work / "config/split_manifest.json",
        work / "config/test_access.json",
    )
    if not all(path.is_file() for path in required):
        raise FrozenTestFailure("frozen-test implementation dependency is missing")
    return {
        "schema": SCHEMA + "-preflight",
        "ready": True,
        "runner": Path(__file__).resolve().relative_to(work).as_posix(),
        "test_payload_reads": 0,
    }


def _common(token: Any, *, candidate: int, **updates: Any) -> dict[str, Any]:
    row = {
        "run_id": "frozen_test",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": token.trace_sha,
        "split": "test",
        "sequence": token.sequence,
        "token_position": token.position,
        "candidate": candidate,
        "competitor": "all_vocabulary",
        "expert": "all_selected",
        "evidence_grade": GRADE_B2,
        "bound_family": "candidate_major_direct_pair_then_signed_direct_D",
        "block_width": "not_applicable",
        "norm_encoding": "float32_upward",
        "direct_D_stage": "D0",
        "correction_count": 0,
        "complete_vocabulary_status": "coarse_complete_then_all_survivors_refined",
        "containment_status": "contained",
        "test_opened": True,
    }
    row.update(updates)
    return row


def _audit_for_candidate(audit: AuditToken, candidate: int) -> AuditToken:
    return replace(
        audit,
        exact_margin_from_candidate=np.ascontiguousarray(
            audit.exact_scores[candidate] - audit.exact_scores
        ),
    )


def run_frozen(work: Path, *, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> dict[str, Any]:
    started = time.perf_counter()
    work = work.resolve()
    frozen = _claim_authentication(work)
    selection = dict(frozen["selection"])
    width = int(selection["selected_block_width"])
    encoding = str(selection["selected_norm_encoding"])
    selected_stages = selection.get("selected_direct_d_cascade")
    if not isinstance(selected_stages, list):
        raise FrozenTestFailure("frozen direct-D cascade is absent")
    sparse_counts = tuple(
        int(stage[2:])
        for stage in selected_stages
        if isinstance(stage, str) and stage.startswith("DS") and stage[2:].isdigit()
    )
    if (
        not sparse_counts
        or tuple(sorted(set(sparse_counts))) != sparse_counts
        or selected_stages[0] != "D4"
        or selected_stages[-2:] != ["D6", "DEXACT"]
        or selection.get("selected_sparse_order")
        != "largest_absolute_residual_coefficient"
    ):
        raise FrozenTestFailure("frozen direct-D schedule is not executable by this runner")
    if width not in {512, 256, 128, 64, 32, 16, 8, 4, 2, 1}:
        raise FrozenTestFailure("frozen block width is unsupported")
    if encoding != "float32_upward":
        raise FrozenTestFailure("frozen norm encoding is unsupported")
    run_dir = work / "runs/frozen_test"
    if run_dir.exists():
        raise FrozenTestFailure("frozen-test run directory already exists")
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    database = work / "databases/frozen_test/direct_D"
    database.mkdir(parents=True, exist_ok=False)
    repo = work.parents[1]
    model_path = repo / "Qwen3.6-35B-A3B-Q8_0.gguf"
    if sha256_file(model_path) != MODEL_SHA256:
        raise FrozenTestFailure("authoritative model SHA-256 changed before test")
    g_path = (
        repo
        / "experiments/rankbounds_folded_mips_certificate_v1/databases"
        / "genuine_factor_validation/G_folded.f64"
    )
    g, g_auth = open_folded_g(g_path, verify_hash=True)
    if g_auth.sha256 != FOLDED_G_SHA256:
        raise FrozenTestFailure("folded G SHA-256 changed before test")
    genuine = load_genuine_test_inputs(
        g=g,
        model_path=model_path,
        trace_source=repo / "experiments/rankbounds_token_certification_v1",
        dual_source=repo / "experiments/rankbounds_signed_dual_atlas_v1",
    )
    if genuine.test_positions_opened != 32 or len(genuine.deployment) != 32:
        raise FrozenTestFailure("frozen test loader did not return exactly 32 positions")
    tokens = tuple(sanitize_deployment_token(value) for value in genuine.deployment)
    occurrences: dict[int, dict[int, list[tuple[int, int]]]] = {}
    for index, token in enumerate(tokens):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), {}).setdefault(token.candidate, []).append((index, slot))
    route_radii = [np.zeros(V, dtype=np.float64) for _ in tokens]
    route_centres = [np.zeros(V, dtype=np.float64) for _ in tokens]
    route_errors = [np.zeros(V, dtype=np.float64) for _ in tokens]
    activation_norms = {
        (index, slot): activation_block_l2_norms_upper(token.activations[slot], width)
        for index, token in enumerate(tokens)
        for slot in range(8)
    }
    chunks = [(start, min(V, start + chunk_rows)) for start in range(0, V, chunk_rows)]
    expert_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in genuine.expert_rows
    }
    for expert_ordinal, expert in enumerate(sorted(occurrences), 1):
        residual = genuine.residuals[expert]
        seeds = {
            candidate: candidate_seed(g[candidate], residual, candidate=candidate, expert=expert)
            for candidate in occurrences[expert]
        }
        for start, stop in chunks:
            t = build_expert_t_chunk(np.asarray(g[start:stop]), residual, expert=expert, start=start)
            for candidate, seed in seeds.items():
                pair = direct_pair_from_t_chunk(t, seed)
                reference = block_norms_upper(pair.absolute_upper, (width,))[width]
                encoded = encode_float32_upper(reference)
                decoded = decode_float32_upper(encoded)
                if np.any(decoded < reference):
                    raise FrozenTestFailure("float32 norm metadata underestimated on frozen test")
                for index, slot in occurrences[expert][candidate]:
                    bound = blockwise_l2_bound_from_norms(decoded, activation_norms[(index, slot)])
                    weighted = nonnegative_product_upper(
                        abs(float(tokens[index].routing_weights[slot])), bound
                    )
                    route_radii[index][start:stop] = up(route_radii[index][start:stop] + weighted)
                    dot_centre, dot_radius = interval_dot_rows(
                        pair.centre, pair.radius, tokens[index].activations[slot]
                    )
                    scaled_centre, scaled_radius = scale_interval(
                        dot_centre, dot_radius, float(tokens[index].routing_weights[slot])
                    )
                    exact_absolute = up(np.abs(scaled_centre) + scaled_radius)
                    if np.any(weighted < exact_absolute):
                        raise FrozenTestFailure("frozen-test expert/block bound containment failed")
                    accumulated_centre, accumulated_radius = add_intervals(
                        route_centres[index][start:stop],
                        route_errors[index][start:stop],
                        scaled_centre,
                        scaled_radius,
                    )
                    route_centres[index][start:stop] = accumulated_centre
                    route_errors[index][start:stop] = accumulated_radius
        _write_json(
            run_dir / "checkpoints" / f"expert_{expert:03d}_complete.json",
            {
                "status": "complete",
                "expert": expert,
                "ordinal": expert_ordinal,
                "expert_count": len(occurrences),
                "test_opened": True,
            },
        )

    backend = _source_backend(repo / "experiments/rankbounds_signed_dual_atlas_v1")
    coarse_rows: list[dict[str, Any]] = []
    proof_outputs: list[tuple[Any, Any, tuple[float, float] | None]] = []
    coarse_audit_intervals: list[tuple[np.ndarray, np.ndarray]] = []
    blocks = W // width
    coarse_logical_bytes = (V - 1) * 8 * blocks * 4 + V * 16
    coarse_pages = math.ceil(coarse_logical_bytes / PAGE_BYTES)
    for index, token in enumerate(tokens):
        exact_route_absolute = up(np.abs(route_centres[index]) + route_errors[index])
        if np.any(route_radii[index] < exact_route_absolute):
            raise FrozenTestFailure("frozen-test route-level containment failed")
        base_centre, base_radius = base_margin_interval(
            token.base_scores, token.base_error, token.candidate
        )
        total_radius = up(base_radius + route_radii[index])
        lower = np.nextafter(base_centre - total_radius, -np.inf)
        upper = np.nextafter(base_centre + total_radius, np.inf)
        ids = np.arange(V, dtype=np.int64)
        scan = scan_chunk(
            candidate=token.candidate,
            ids=ids,
            centre_margin=base_centre,
            base_radius=base_radius,
            correction_radius=route_radii[index],
        )
        coarse = CoarseTokenSurvivors(
            sequence=token.sequence,
            position=token.position,
            trace_sha=token.trace_sha,
            candidate=token.candidate,
            survivor_ids=tuple(map(int, scan.survivor_ids)),
            coarse_logical_bytes=coarse_logical_bytes,
            coarse_pages_4k=coarse_pages,
            survivor_checksum=scan.checksum,
        )
        rows = construct_competitor_rows(
            token=token,
            competitors=coarse.survivor_ids,
            g=g,
            residuals=genuine.residuals,
            expert_hashes=expert_hashes,
            database_root=database,
            backend=backend,
        )
        output = execute_token_cascade(
            token=token,
            coarse=coarse,
            proof_rows=rows,
            sparse_counts=sparse_counts,
            diagnostic_sparse_counts=DEFAULT_DIAGNOSTIC_COUNTS,
        )
        proof_outputs.append((token, output, None))
        coarse_audit_intervals.append((lower, upper))
        coarse_rows.append(
            _common(
                token,
                candidate=token.candidate,
                block_width=width,
                bound_family="selected_candidate_major_coarse_bound",
                survivors=len(coarse.survivor_ids),
                survivor_checksum=scan.checksum,
                logical_bytes=coarse_logical_bytes,
                pages_4k=coarse_pages,
            )
        )

    # Audit quantities are first dereferenced only after all deployable test
    # proof decisions have completed.
    audits = {(value.sequence, value.position): value for value in genuine.audit}
    result_rows: list[dict[str, Any]] = []
    cascade_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []
    failures = 0
    false_certificates = 0
    for index, (token, output, _) in enumerate(proof_outputs):
        audit = _audit_for_candidate(audits[token.key], token.candidate)
        audit_lower, audit_upper = audit_margin_interval(audit, token.candidate)
        coarse_lower, coarse_upper = coarse_audit_intervals[index]
        contained = (coarse_lower <= audit_lower) & (coarse_upper >= audit_upper)
        contained[token.candidate] = True
        coarse_failures = int(np.count_nonzero(~contained))
        audited = audit_token_output(token, output, audit)
        token_failures = coarse_failures + audited.containment_failures
        failures += token_failures
        false_certificates += int(audited.false_certificate)
        first_clear = next(
            (
                str(row["stage"])
                for row in output.cascade_rows
                if int(row["survivors_remaining"]) == 0
            ),
            "uncertified_after_exact_D",
        )
        result_rows.append(
            _common(
                token,
                candidate=token.candidate,
                block_width=width,
                candidate_correct=audited.candidate_correct,
                certified=output.certified,
                false_certificate=audited.false_certificate,
                containment_failures=token_failures,
                containment_status="contained" if token_failures == 0 else "failure",
                survivors_entering_D4=len(output.initial_survivors),
                survivors_after_exact=len(output.final_survivors),
                exact_D_fallback=any(row["stage"] == "DEXACT" for row in output.cascade_rows),
                uncertified_after_exact_D=bool(output.final_survivors),
                first_successful_stage=first_clear,
                total_logical_bytes=output.cumulative_logical_bytes,
                total_pages_4k=output.cumulative_pages_4k,
                total_macs=output.cumulative_macs,
            )
        )
        for row in output.cascade_rows:
            cascade_rows.append(
                _common(
                    token,
                    candidate=token.candidate,
                    block_width=width,
                    direct_D_stage=row["stage"],
                    **row,
                )
            )
        for row in audited.soundness_rows:
            soundness_rows.append(
                _common(
                    token,
                    candidate=token.candidate,
                    competitor=row["competitor"],
                    direct_D_stage=row["stage"],
                    **row,
                )
            )
    if failures or false_certificates:
        raise FrozenTestFailure(
            f"frozen test blocked: containment_failures={failures}, false_certificates={false_certificates}"
        )
    correct = sum(_bool(row["candidate_correct"], "candidate_correct") for row in result_rows)
    certified_correct = sum(
        _bool(row["candidate_correct"], "candidate_correct")
        and _bool(row["certified"], "certified")
        for row in result_rows
    )
    exact_fallback = sum(_bool(row["exact_D_fallback"], "exact_D_fallback") for row in result_rows)
    unresolved_correct = sum(
        _bool(row["candidate_correct"], "candidate_correct")
        and _bool(row["uncertified_after_exact_D"], "uncertified_after_exact_D")
        for row in result_rows
    )
    table_hashes = {
        "test_results.csv": _write_csv(run_dir / "tables/test_results.csv", result_rows),
        "full_vocabulary_scan.csv": _write_csv(run_dir / "tables/full_vocabulary_scan.csv", coarse_rows),
        "proof_cascade.csv": _write_csv(run_dir / "tables/proof_cascade.csv", cascade_rows),
        "soundness_audit.csv": _write_csv(
            run_dir / "tables/soundness_audit.csv",
            soundness_rows
            or [
                {
                    "run_id": "frozen_test",
                    "status": "no_survivors_required_direct_D",
                    "containment_status": "contained",
                    "test_opened": True,
                }
            ],
        ),
    }
    bytes_per_token = [int(row["total_logical_bytes"]) for row in result_rows]
    summary = {
        "schema": SCHEMA,
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "folded_g_sha256": FOLDED_G_SHA256,
        "positions": 32,
        "sequences": 4,
        "selected_candidate_count": 1,
        "selected_block_width": width,
        "correct_candidates": correct,
        "candidate_agreement": correct / 32,
        "certified_correct_candidates": certified_correct,
        "conditional_certificate_rate": certified_correct / correct if correct else None,
        "unconditional_certificate_rate": certified_correct / 32,
        "exact_D_fallback_rate": exact_fallback / 32,
        "unresolved_after_exact_D_correct_candidate_rate": (
            unresolved_correct / correct if correct else None
        ),
        "median_runtime_logical_bytes": float(np.median(bytes_per_token)),
        "p95_runtime_logical_bytes": float(np.quantile(bytes_per_token, 0.95)),
        "containment_failures": 0,
        "false_certificates": 0,
        "test_opened": True,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": table_hashes,
    }
    resolved = {
        "schema": SCHEMA + "-resolved-config",
        "frozen_record_sha256_at_claim": _load_json(
            work / "provenance/single_test_open.claim.json"
        )["frozen_record_sha256"],
        "selected_candidate_count": 1,
        "selected_block_width": width,
        "selected_norm_encoding": encoding,
        "sparse_counts": list(sparse_counts),
        "diagnostic_sparse_counts": list(DEFAULT_DIAGNOSTIC_COUNTS),
        "chunk_rows": chunk_rows,
        "test_opened": True,
    }
    resolved_sha = _write_json(run_dir / "resolved_config.json", resolved)
    summary_sha = _write_json(run_dir / "summary.json", summary)
    provenance_sha = _write_json(
        run_dir / "provenance.json",
        {
            "schema": SCHEMA + "-provenance",
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "folded_g_sha256": FOLDED_G_SHA256,
            "source_tensor_hashes": expert_hashes,
            "validation_table_hashes": frozen["validation_table_hashes"],
            "code_tree_sha256": frozen["code_tree"]["sha256"],
            "test_opened": True,
        },
    )
    _write_json(
        run_dir / "checkpoints/run_complete.json",
        {
            "status": "complete",
            "summary_sha256": summary_sha,
            "provenance_sha256": provenance_sha,
            "resolved_config_sha256": resolved_sha,
            "test_opened": True,
        },
    )
    (run_dir / "REPORT.md").write_text(
        "# Frozen test\n\n"
        f"Conditional certification: {summary['conditional_certificate_rate']}.\n\n"
        f"Containment failures: 0; false certificates: 0.\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\ncomplete; frozen test opened exactly once.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute-frozen-test", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(args.work_dir), sort_keys=True))
        return 0
    summary = run_frozen(args.work_dir, chunk_rows=args.chunk_rows)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
