"""Bounded genuine layer-39 exact-block refinement pilot.

The P2 base is an interval, not a point: it carries the directed continuous
P2-dot, routed-reduction, and authoritative-branch-add uncertainty.  Loaded
signed residual blocks update both endpoints, and only unloaded blocks remain
in the Cauchy tail.  Results are Grade B1 continuous certificates; comparison
with captured backend words is Grade A diagnostic evidence only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .common import (
    EXPECTED_MODEL_SHA256,
    SOURCE_COMMIT,
    WORK_DIR,
    make_run_directory,
    utc_now,
    write_json,
    write_text,
)
from .exact_block_repair import exact_block_candidates, order_exact_blocks
from .post_residual_seal import seal_post_residual
from .rounding_cells import same_float32_bits, unique_rounding_cell
from .routed_aggregate import routed_aggregate_interval
from .smoke_runner import (
    MODEL_PATH,
    ORIGINAL_SOURCE,
    TARGET_CONTRACT,
    _build_stage_cache,
    _common,
    _continuous_references,
    _load_layer,
    _write_observation_table,
)


POLICIES = (
    "largest_bound_contribution",
    "expert_major_contiguous",
    "block_major_contiguous",
    "byte_normalized_greedy",
    "oracle_signed_diagnostic",
)
TRACE_SHA256 = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"


@dataclass(frozen=True)
class PolicyResult:
    policy: str
    blocks_fetched: int
    fetched_bytes: int
    centre: float
    radius: float
    lower: float
    upper: float
    sealed: bool
    stored_word: np.float32 | None
    containment_failures: int
    signed_centre_change: float
    radius_reduction: float
    recovered_loaded_cancellation: float
    touched_experts: int


def _suffix_bound(candidates: Sequence[Any]) -> np.ndarray:
    suffix = np.zeros(len(candidates) + 1, dtype=np.float64)
    for index in range(len(candidates) - 1, -1, -1):
        value = float(suffix[index + 1]) + float(candidates[index].bound_upper)
        suffix[index] = np.nextafter(value, np.inf) if value != 0.0 else 0.0
    return suffix


def _simulate_policy(
    candidates: tuple[Any, ...],
    policy: str,
    base_lower: float,
    base_upper: float,
    exact_reference: float,
) -> PolicyResult:
    ordered = order_exact_blocks(candidates, policy)
    suffix = _suffix_bound(ordered)
    known_lower = float(base_lower)
    known_upper = float(base_upper)
    base_centre = base_lower + 0.5 * (base_upper - base_lower)
    initial_radius = max(base_centre - (base_lower - suffix[0]), (base_upper + suffix[0]) - base_centre)
    containment_failures = 0
    loaded_midpoints: list[float] = []
    touched_experts: set[int] = set()
    final_lower = np.nextafter(base_lower - suffix[0], -np.inf)
    final_upper = np.nextafter(base_upper + suffix[0], np.inf)
    final_word = unique_rounding_cell(
        final_lower, final_upper, backend_contract=TARGET_CONTRACT
    )
    fetched = 0
    if not (final_lower <= exact_reference <= final_upper):
        containment_failures += 1
    for index, candidate in enumerate(ordered):
        if final_word is not None:
            break
        fetched = index + 1
        touched_experts.add(int(candidate.expert))
        loaded_midpoints.append(float(candidate.diagnostic_signed_midpoint))
        if candidate.signed_lower != 0.0:
            known_lower = float(
                np.nextafter(known_lower + float(candidate.signed_lower), -np.inf)
            )
        if candidate.signed_upper != 0.0:
            known_upper = float(
                np.nextafter(known_upper + float(candidate.signed_upper), np.inf)
            )
        tail = float(suffix[index + 1])
        final_lower = known_lower - tail
        final_upper = known_upper + tail
        if tail != 0.0:
            final_lower = float(np.nextafter(final_lower, -np.inf))
            final_upper = float(np.nextafter(final_upper, np.inf))
        if not (final_lower <= exact_reference <= final_upper):
            containment_failures += 1
        final_word = unique_rounding_cell(
            final_lower, final_upper, backend_contract=TARGET_CONTRACT
        )
    centre = final_lower + 0.5 * (final_upper - final_lower)
    radius = max(centre - final_lower, final_upper - centre)
    loaded_abs = math.fsum(abs(item) for item in loaded_midpoints)
    loaded_signed = math.fsum(loaded_midpoints)
    return PolicyResult(
        policy=policy,
        blocks_fetched=fetched,
        fetched_bytes=fetched * 24,
        centre=centre,
        radius=radius,
        lower=final_lower,
        upper=final_upper,
        sealed=final_word is not None,
        stored_word=final_word,
        containment_failures=containment_failures,
        signed_centre_change=centre - base_centre,
        radius_reduction=initial_radius - radius,
        recovered_loaded_cancellation=loaded_abs - abs(loaded_signed),
        touched_experts=len(touched_experts),
    )


def _selected_rows(row_count: int) -> np.ndarray:
    if row_count == 2048:
        return np.arange(2048, dtype=np.int64)
    if not 1 <= row_count <= 2048:
        raise ValueError("row count must be in [1,2048]")
    # Endpoint-inclusive, deterministic coverage across the complete output
    # coordinate space; this is representative geometry, not a language CI.
    return np.unique(np.rint(np.linspace(0, 2047, row_count)).astype(np.int64))


def run(*, run_id: str, row_count: int = 2048, max_minutes: float = 20.0) -> dict[str, Any]:
    started = time.perf_counter()
    run_dir = make_run_directory("exact_block_refinement", run_id)
    if str(ORIGINAL_SOURCE) not in sys.path:
        sys.path.insert(0, str(ORIGINAL_SOURCE))
    from rankbounds.q8_store import Q8Store
    from source_adapter import authenticate_trace

    trace = authenticate_trace()
    store = Q8Store(MODEL_PATH)
    layer = _load_layer(trace, store, 39)
    stage = _build_stage_cache(layer, "R0")
    _expert_reference, _aggregate_reference, hidden_reference = _continuous_references(layer)
    continuous_words = hidden_reference.astype(np.float32)

    # Base interval contains only the P2 arithmetic uncertainty.  It excludes
    # all residual tails, which are represented by exact-block candidates.
    base_routed = routed_aggregate_interval(
        stage.centres,
        stage.centre_arithmetic_radius,
        layer.routing_weights,
        selected_order=np.arange(8),
    )
    base_post = seal_post_residual(
        base_routed, layer.z_continuous, backend_contract=TARGET_CONTRACT
    )
    rows = _selected_rows(row_count)
    output_rows: list[dict[str, Any]] = []
    policy_results: dict[str, list[PolicyResult]] = {policy: [] for policy in POLICIES}
    completed_rows = 0
    stopped_early = False

    for position, row in enumerate(rows):
        elapsed_minutes = (time.perf_counter() - started) / 60.0
        if elapsed_minutes > max_minutes:
            stopped_early = True
            break
        candidates = exact_block_candidates(
            stage.residual_tail[:, row, :],
            layer.activations,
            layer.routing_weights,
            32,
            bytes_per_block=24,
        )
        if len(candidates) != 128:
            raise AssertionError("B32 must yield 8x16 exact-block candidates")
        for policy in POLICIES:
            result = _simulate_policy(
                candidates,
                policy,
                float(base_post.interval.lower[row]),
                float(base_post.interval.upper[row]),
                float(hidden_reference[row]),
            )
            policy_results[policy].append(result)
            continuous_false_seal = bool(
                result.sealed
                and not same_float32_bits(
                    np.asarray([result.stored_word], dtype=np.float32),
                    np.asarray([continuous_words[row]], dtype=np.float32),
                )[0]
            )
            backend_false_seal = bool(
                result.sealed
                and not same_float32_bits(
                    np.asarray([result.stored_word], dtype=np.float32),
                    np.asarray([layer.captured_hidden[row]], dtype=np.float32),
                )[0]
            )
            grade = (
                "GRADE B diagnostic oracle (not deployable)"
                if policy == "oracle_signed_diagnostic"
                else "GRADE B1 exact-activation local row certificate"
            )
            base = _common(
                run_id,
                layer,
                row=int(row),
                grade=grade,
                location="H",
                block_width=32,
                encoding="float64_directed_block_norms",
                stage="exact_block_from_R0_P2",
                ambiguity="sealed" if result.sealed else "ambiguous",
                containment="pass" if result.containment_failures == 0 else "fail",
            )
            output_rows.append(
                {
                    **base,
                    "policy": policy,
                    "expert": "multiple",
                    "input_block": "ordered_progressive",
                    "blocks_fetched": result.blocks_fetched,
                    "payload_bytes": result.fetched_bytes,
                    "page_bytes": 4096 if result.blocks_fetched else 0,
                    "signed_centre_change": result.signed_centre_change,
                    "radius_reduction": result.radius_reduction,
                    "cross_block_cancellation_recovered": result.recovered_loaded_cancellation,
                    "touched_experts": result.touched_experts,
                    "total_candidate_blocks": 128,
                    "bytes_per_block": 24,
                    "base_interval_width": float(
                        base_post.interval.upper[row] - base_post.interval.lower[row]
                    ),
                    "final_radius": result.radius,
                    "continuous_false_seal": continuous_false_seal,
                    "backend_false_seal_diagnostic": backend_false_seal,
                    "sample_design": (
                        "complete_2048_rows"
                        if rows.size == 2048
                        else f"deterministic_endpoint_inclusive_linspace_{rows.size}_rows"
                    ),
                    "page_model": "aggregate-coordinate bundle; one 4-KiB page per coordinate when any block is fetched",
                }
            )
        completed_rows = position + 1

    _write_observation_table(run_dir / "tables" / "exact_block_refinement.csv", output_rows)
    _write_observation_table(WORK_DIR / "artifacts" / "tables" / "exact_block_refinement.csv", output_rows)
    containment_failures = sum(
        item.containment_failures
        for values in policy_results.values()
        for item in values
    )
    continuous_false_seals = sum(
        bool(
            item.sealed
            and not same_float32_bits(
                np.asarray([item.stored_word], dtype=np.float32),
                np.asarray([continuous_words[int(rows[index])]], dtype=np.float32),
            )[0]
        )
        for values in policy_results.values()
        for index, item in enumerate(values)
    )
    backend_false_seals = sum(
        str(row.get("backend_false_seal_diagnostic", "")).lower() == "true"
        or row.get("backend_false_seal_diagnostic") is True
        for row in output_rows
    )
    summaries: dict[str, Any] = {}
    for policy, values in policy_results.items():
        blocks = np.asarray([item.blocks_fetched for item in values], dtype=np.int64)
        summaries[policy] = {
            "rows": len(values),
            "sealed_rows": int(sum(item.sealed for item in values)),
            "p50_blocks": float(np.quantile(blocks, 0.50)) if blocks.size else None,
            "p95_blocks": float(np.quantile(blocks, 0.95)) if blocks.size else None,
            "maximum_blocks": int(blocks.max()) if blocks.size else None,
            "p50_payload_bytes": float(np.quantile(blocks * 24, 0.50)) if blocks.size else None,
            "p95_payload_bytes": float(np.quantile(blocks * 24, 0.95)) if blocks.size else None,
            "containment_failures": int(sum(item.containment_failures for item in values)),
            "backend_false_seals_diagnostic": int(
                sum(
                    bool(row["backend_false_seal_diagnostic"])
                    for row in output_rows
                    if row["policy"] == policy
                )
            ),
        }
    status = (
        "pass"
        if not stopped_early
        and completed_rows == rows.size
        and containment_failures == 0
        and continuous_false_seals == 0
        else ("partial_time_limit" if stopped_early else "fail")
    )
    summary = {
        "schema": "rankbounds-genuine-exact-block-pilot-v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "status": status,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "layer": 39,
        "block_width": 32,
        "requested_rows": int(rows.size),
        "completed_rows": completed_rows,
        "sample_rows": rows[:completed_rows].tolist(),
        "sample_design": "complete" if rows.size == 2048 else "deterministic coordinate-space sample",
        "base_uncertainty": "directed P2 per-expert dot arithmetic + routed interval + outward z addition",
        "residual_tail": "full source-code R=W8-W2 split into 8x16 signed B32 candidates per row",
        "bytes_per_candidate": 24,
        "policies": summaries,
        "containment_failures": containment_failures,
        "continuous_false_seals": continuous_false_seals,
        "backend_false_seals_diagnostic": backend_false_seals,
        "backend_false_seal_interpretation": "continuous exact-block words use a different arithmetic contract; this blocks Grade C and is not a Grade-B1 failure",
        "evidence_grade": "GRADE B1 except oracle policy GRADE B diagnostic",
        "heldout_opened": False,
        "stopped_early": stopped_early,
        "wall_seconds": time.perf_counter() - started,
    }
    write_json(run_dir / "resolved_config.json", {
        "run_id": run_id,
        "layer": 39,
        "block_width": 32,
        "row_count": row_count,
        "max_minutes": max_minutes,
        "policies": list(POLICIES),
        "bytes_per_block": 24,
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": trace.manifest_sha256,
        "inputs_read_only": True,
    })
    write_json(run_dir / "summary.json", summary)
    write_text(
        run_dir / "STATUS.md",
        "# Exact-block pilot status\n\n"
        f"- status: `{status}`\n"
        f"- rows: `{completed_rows}/{rows.size}`\n"
        f"- containment failures: `{containment_failures}`\n"
        f"- continuous false seals: `{continuous_false_seals}`\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# Genuine B32 exact-block refinement\n\n"
        "The base is a directed P2 arithmetic interval, not a point. Each loaded signed block updates the interval; only unloaded blocks remain in the Cauchy radius. Deployable policies are Grade B1 continuous certificates. The oracle ordering is diagnostic only, and captured backend comparisons are not promoted to Grade C.\n",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="genuine-l39-b32-exact-block-20260802-01")
    parser.add_argument("--row-count", type=int, default=2048)
    parser.add_argument("--max-minutes", type=float, default=20.0)
    args = parser.parse_args(argv)
    summary = run(
        run_id=args.run_id,
        row_count=args.row_count,
        max_minutes=args.max_minutes,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
