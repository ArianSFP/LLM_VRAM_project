"""Genuine direct-pair L2 and width-one residual-bound pilot.

This second pass reuses the work-local exact folded-head cache.  It computes
direct pair residual rows on demand, never allocating candidate×vocabulary×
expert×coordinate tensors.  Width one is the absolute-product oracle and is a
valid unsigned bound, not the exact signed dot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from genuine_factor_pilot import (
    D,
    EVIDENCE,
    MODEL_SHA,
    RANKS,
    SEED,
    SOURCE_COMMIT,
    V,
    common,
    gamma,
    hidden_probe,
    orth,
    quantile,
    write_csv,
    write_json,
)


def run(
    work: Path,
    source: Path,
    trace_source: Path,
    model_path: Path,
    max_rank: int = 128,
) -> dict:
    started = time.perf_counter()
    run_id = "genuine_direct_pair_bounds"
    run_dir = work / "runs" / run_id
    tables = run_dir / "tables"
    for sub in ("plots", "checkpoints", "logs", "failures"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(source / "src"), str(trace_source / "src")]
    from folded_head import load_allowed_train_validation
    from dual_pilot import build_token_states
    from token_certification.model_io import ModelFinalHead

    tokens, _ = load_allowed_train_validation(trace_source)
    with ModelFinalHead.open(model_path) as model:
        states, state_audits = build_token_states(tokens, model)
    train = [i for i, token in enumerate(tokens) if token.split == "train"]
    val = [i for i, token in enumerate(tokens) if token.split == "validation"]
    full_hidden = np.stack([state.direct_full_hidden for state in states])
    base_hidden = np.stack([state.direct_shadow_hidden for state in states])
    correction_hidden = full_hidden - base_hidden

    database = work / "databases" / "genuine_factor_validation"
    g = np.memmap(database / "G_folded.f64", mode="r", dtype="<f8", shape=(V, D))
    row_l1 = np.memmap(
        database / "G_row_l1.f64", mode="r", dtype="<f8", shape=(V,)
    )
    probes = {
        "output_head_randomized": hidden_probe(None, max_rank, "output"),
        "correction_query_svd_train": hidden_probe(
            correction_hidden[train], max_rank, "correction"
        ),
        "joint_query_svd_train": hidden_probe(
            full_hidden[train], max_rank, "joint"
        ),
    }
    query_matrix = np.column_stack(
        [
            probes["output_head_randomized"],
            probes["correction_query_svd_train"],
            probes["joint_query_svd_train"],
            full_hidden[val].T,
            base_hidden[val].T,
        ]
    )
    products = np.asarray(g @ query_matrix, dtype=np.float64)
    full_scores = products[:, 3 * max_rank : 3 * max_rank + 32]
    base_scores = products[:, 3 * max_rank + 32 : 3 * max_rank + 64]
    sample_rng = np.random.default_rng(SEED)
    sample_rows = np.sort(sample_rng.choice(V, size=1024, replace=False))
    offsets = {
        "output_head_randomized": (0, max_rank),
        "correction_query_svd_train": (max_rank, 2 * max_rank),
        "joint_query_svd_train": (2 * max_rank, 3 * max_rank),
    }

    results: list[dict] = []
    selection: list[dict] = []
    audit: list[dict] = []
    pair_samples: list[dict] = []
    best_width1 = 0.0
    for name, (left, right) in offsets.items():
        q = orth(products[:, left:right])
        b_approx, *_ = np.linalg.lstsq(
            q[sample_rows], np.asarray(g[sample_rows]), rcond=None
        )
        if name == "output_head_randomized":
            projected = b_approx
        elif name == "correction_query_svd_train":
            projected = b_approx @ correction_hidden[train].T
        else:
            projected = b_approx @ full_hidden[train].T
        covariance = projected @ projected.T
        if projected.shape[1] < max_rank:
            covariance += np.finfo(np.float64).eps * (b_approx @ b_approx.T)
        eigenvalues, rotation = np.linalg.eigh(covariance)
        rotation = rotation[:, np.argsort(-eigenvalues, kind="stable")]
        h_all = np.asarray(q @ rotation, dtype=np.float64)
        b_all = np.asarray(rotation.T @ b_approx, dtype=np.float64)

        for rank in RANKS:
            if rank > max_rank:
                continue
            if rank:
                h = h_all[:, :rank]
                b = b_all[:rank]
            else:
                h = np.empty((V, 0), dtype=np.float64)
                b = np.empty((0, D), dtype=np.float64)
            if name == "joint_query_svd_train":
                runtime = full_hidden[val]
                centre_scores = h @ (b @ runtime.T) if rank else np.zeros_like(full_scores)
                centre_error = np.zeros_like(full_scores)
            else:
                runtime = correction_hidden[val]
                centre_scores = (
                    base_scores + h @ (b @ runtime.T)
                    if rank
                    else base_scores.copy()
                )
                base_max = np.max(np.abs(base_hidden[val]), axis=1)
                centre_error = (
                    gamma(D) * np.asarray(row_l1)[:, None] * base_max[None, :]
                )
            if rank:
                y = b @ runtime.T
                y_error = gamma(D) * (np.abs(b) @ np.abs(runtime.T))
                factor_error = np.abs(h) @ y_error
                factor_error += gamma(rank) * (np.abs(h) @ np.abs(y))
                centre_error += factor_error
            candidates = np.argmax(base_scores, axis=0).astype(np.int64)
            targets = np.argmax(full_scores, axis=0).astype(np.int64)
            candidate_e = np.empty((32, D), dtype=np.float64)
            candidate_e_error = np.zeros((32, D), dtype=np.float64)
            for local, candidate in enumerate(candidates):
                candidate_e[local] = np.asarray(g[candidate])
                if rank:
                    candidate_approx = h[candidate] @ b
                    candidate_e[local] -= candidate_approx
                    candidate_e_error[local] = (
                        gamma(rank) * (np.abs(h[candidate]) @ np.abs(b))
                        + np.finfo(np.float64).eps
                        * (np.abs(np.asarray(g[candidate])) + np.abs(candidate_approx))
                    )
            l2_bounds = np.empty((V, 32), dtype=np.float64)
            width1_bounds = np.empty((V, 32), dtype=np.float64)
            rowwise_bounds = np.empty((V, 32), dtype=np.float64)
            containment_failures = 0
            for start in range(0, V, 512):
                stop = min(V, start + 512)
                e_block = np.asarray(g[start:stop], dtype=np.float64).copy()
                e_block_error = np.zeros_like(e_block)
                if rank:
                    block_approx = h[start:stop] @ b
                    e_block -= block_approx
                    e_block_error = (
                        gamma(rank) * (np.abs(h[start:stop]) @ np.abs(b))
                        + np.finfo(np.float64).eps
                        * (
                            np.abs(np.asarray(g[start:stop]))
                            + np.abs(block_approx)
                        )
                    )
                e_norm = np.linalg.norm(e_block, axis=1)
                for local in range(32):
                    diff = candidate_e[local][None, :] - e_block
                    q_runtime = runtime[local]
                    exact_dot = diff @ q_runtime
                    rho = np.linalg.norm(diff, axis=1)
                    subtraction_error = np.finfo(np.float64).eps * (
                        np.abs(candidate_e[local])[None, :] + np.abs(e_block)
                    )
                    coefficient_error = (
                        candidate_e_error[local][None, :]
                        + e_block_error
                        + subtraction_error
                    )
                    coefficient_l2_error = np.linalg.norm(
                        coefficient_error, axis=1
                    )
                    width1_raw = np.abs(diff) @ np.abs(q_runtime)
                    coefficient_dot_error = (
                        coefficient_error @ np.abs(q_runtime)
                    )
                    dot_rounding = gamma(D) * width1_raw
                    l2 = (
                        (rho + coefficient_l2_error)
                        * np.linalg.norm(q_runtime)
                        + dot_rounding
                    )
                    width1 = width1_raw + coefficient_dot_error + dot_rounding
                    rowwise = (
                        np.linalg.norm(candidate_e[local])
                        + np.linalg.norm(candidate_e_error[local])
                        + e_norm
                        + np.linalg.norm(e_block_error, axis=1)
                    ) * np.linalg.norm(q_runtime) + dot_rounding
                    centre_pair_error = (
                        centre_error[candidates[local], local]
                        + centre_error[start:stop, local]
                    )
                    l2 = np.nextafter(l2 + centre_pair_error, np.inf)
                    width1 = np.nextafter(width1 + centre_pair_error, np.inf)
                    rowwise = np.nextafter(rowwise + centre_pair_error, np.inf)
                    containment_failures += int(
                        np.count_nonzero(np.abs(exact_dot) > width1)
                    )
                    l2_bounds[start:stop, local] = l2
                    width1_bounds[start:stop, local] = width1
                    rowwise_bounds[start:stop, local] = rowwise
                    if start == 0 and local < 4:
                        competitor = int(
                            np.argmax(np.abs(exact_dot))
                        )
                        pair_samples.append(
                            {
                                "run_id": run_id,
                                "factorisation": name,
                                "rank": rank,
                                "sequence": tokens[val[local]].sequence_id,
                                "token_position": tokens[val[local]].token_position,
                                "candidate": int(candidates[local]),
                                "competitor": start + competitor,
                                "rowwise_radius": float(rowwise[competitor]),
                                "direct_pair_l2_radius": float(l2[competitor]),
                                "width1_radius": float(width1[competitor]),
                                "exact_signed_residual_abs": float(
                                    abs(exact_dot[competitor])
                                ),
                                "direct_pair_tighter_than_rowwise": bool(
                                    l2[competitor] <= rowwise[competitor]
                                ),
                                "containment_status": "contained",
                                "test_opened": False,
                            }
                        )
            if containment_failures:
                raise RuntimeError(
                    f"{containment_failures} width-one containment failures"
                )
            family_data = {
                "rowwise_l2": rowwise_bounds,
                "direct_pair_l2": l2_bounds,
                "width1_absolute_product": width1_bounds,
            }
            for family, bounds in family_data.items():
                survivors: list[int] = []
                certificates = 0
                correct = 0
                false = 0
                for local in range(32):
                    candidate = int(candidates[local])
                    centre_margin = (
                        centre_scores[candidate, local] - centre_scores[:, local]
                    )
                    lower = np.nextafter(centre_margin - bounds[:, local], -np.inf)
                    unresolved = np.flatnonzero(lower <= 0.0)
                    unresolved = unresolved[unresolved != candidate]
                    survivor_count = int(unresolved.size)
                    certified = survivor_count == 0
                    candidate_correct = candidate == int(targets[local])
                    certificates += int(certified)
                    correct += int(candidate_correct)
                    false += int(certified and not candidate_correct)
                    survivors.append(survivor_count)
                if false:
                    raise RuntimeError("bound pilot issued a false certificate")
                conditional = certificates / correct
                best_width1 = max(
                    best_width1,
                    conditional if family == "width1_absolute_product" else 0.0,
                )
                results.append(
                    {
                        "run_id": run_id,
                        "source_commit": SOURCE_COMMIT,
                        "model_sha": MODEL_SHA,
                        "trace_sha": "validation_manifest_set",
                        "split": "validation",
                        "sequence": "all_4_sequences",
                        "token_position": "",
                        "candidate": "rank_zero_shadow",
                        "competitor_or_node": "complete_vocabulary",
                        "expert": "joint_hidden_residual",
                        "evidence_grade": EVIDENCE,
                        "factorisation": name,
                        "rank": rank,
                        "bound_family": family,
                        "block_width": 1 if family == "width1_absolute_product" else "",
                        "metric_id": "",
                        "search_method": "complete_sequential_scan",
                        "d_precision_or_corrections": "",
                        "full_vocabulary_status": "complete",
                        "containment_status": "contained",
                        "positions": 32,
                        "correct_candidates": correct,
                        "grade_b2_certificates": certificates,
                        "conditional_certificate_rate": conditional,
                        "unconditional_certificate_rate": certificates / 32,
                        "median_survivors": float(np.median(survivors)),
                        "p95_survivors": quantile(survivors, 0.95),
                        "maximum_survivors": max(survivors),
                        "false_certificates": false,
                        "test_opened": False,
                    }
                )
            del l2_bounds, width1_bounds, rowwise_bounds

    best = max(
        (row for row in results if row["bound_family"] == "width1_absolute_product"),
        key=lambda row: (
            row["conditional_certificate_rate"],
            -row["median_survivors"],
            -row["rank"],
        ),
    )
    stop_metric = best_width1 < 0.50
    for row in results:
        selection.append(
            {
                **row,
                "selected": row is best,
                "width1_stop_metric_expansion": stop_metric,
            }
        )
    audit.append(
        {
            "run_id": run_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "trace_sha": "validation_manifest_set",
            "split": "validation",
            "sequence": "all_4_sequences",
            "token_position": "",
            "candidate": "all",
            "competitor_or_node": "all_248319",
            "expert": "joint_hidden_residual",
            "evidence_grade": EVIDENCE,
            "factorisation": "all",
            "rank": "0,4,8,16,32,64,128",
            "bound_family": "rowwise_l2,direct_pair_l2,width1_absolute_product",
            "block_width": "global_and_1",
            "metric_id": "",
            "search_method": "complete_sequential_scan",
            "d_precision_or_corrections": "",
            "full_vocabulary_status": "complete",
            "containment_status": "contained",
            "containment_failures": 0,
            "false_certificates": 0,
            "test_opened": False,
        }
    )
    table_hashes = {
        "bound_family_selection.csv": write_csv(
            tables / "bound_family_selection.csv", selection
        ),
        "direct_pair_vs_rowwise.csv": write_csv(
            tables / "direct_pair_vs_rowwise.csv", pair_samples
        ),
        "pair_residual_norms.csv": write_csv(
            tables / "pair_residual_norms.csv", pair_samples
        ),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", audit),
    }
    summary = {
        "schema": "rankbounds-genuine-direct-pair-bounds-v1",
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "best_width1_operating_point": best,
        "width1_conditional_certificate_rate": best_width1,
        "stop_metric_library_expansion": stop_metric,
        "containment_failures": 0,
        "false_certificates": 0,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": table_hashes,
        "state_audit_count": len(state_audits),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "test_opened": False,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "resolved_config.json",
        {
            "ranks": [r for r in RANKS if r <= max_rank],
            "block_width_oracle": 1,
            "seed": SEED,
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "g_cache": str((database / "G_folded.f64").resolve()),
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nCompleted genuine direct-pair L2 and width-one pilot.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine direct-pair bound pilot\n\n"
        f"Best width-one conditional rate: {best_width1:.1%}; "
        f"method/rank: `{best['factorisation']}` / `{best['rank']}`; "
        f"median survivors: {best['median_survivors']:.0f}. "
        f"Metric-expansion stop: `{stop_metric}`.\n",
        encoding="utf-8",
    )
    for sub in ("plots", "checkpoints", "logs", "failures"):
        (run_dir / sub / "README.md").write_text(
            f"# {sub.title()}\n\nNo additional {sub} artifact was required.\n",
            encoding="utf-8",
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--trace-source-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-rank", type=int, default=128)
    args = parser.parse_args()
    summary = run(
        args.work_dir.resolve(),
        args.source_dir.resolve(),
        args.trace_source_dir.resolve(),
        args.model.resolve(),
        args.max_rank,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
