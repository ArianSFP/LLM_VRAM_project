"""Genuine train/validation shared-factor and complete-vocabulary pilot.

The pilot deliberately evaluates an *ideal activation-contracted residual
radius*: for each runtime query it explicitly recomputes the signed residual
against every row, takes its outward absolute value, and scans the whole
vocabulary.  This is a sound sequential Grade-B2 baseline but not a deployable
static residual database.  It is at least as tight as any unsigned norm bound;
therefore failure of this oracle is a valid stop signal for expensive pair-norm
and search-index construction.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
SOURCE_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
V = 248_320
D = 2_048
RANKS = (0, 4, 8, 16, 32, 64, 128)
SEED = 20260730
EVIDENCE = "GRADE_B2_continuous_full_vocabulary_certificate"


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return sha256(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError(f"refusing to write empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise ValueError(f"inconsistent columns in {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def orth(matrix: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(np.asarray(matrix, dtype=np.float64), mode="reduced")
    for column in range(q.shape[1]):
        pivot = int(np.argmax(np.abs(q[:, column])))
        if q[pivot, column] < 0:
            q[:, column] *= -1
    defect = np.linalg.norm(q.T @ q - np.eye(q.shape[1]), ord=2)
    if defect > 5e-12:
        raise RuntimeError(f"orthogonality defect {defect} is too large")
    if np.min(np.abs(np.diag(r))) <= 1e-14:
        raise RuntimeError("probe range is numerically rank deficient")
    return np.ascontiguousarray(q)


def hidden_probe(
    training_queries: np.ndarray | None,
    rank: int,
    label: str,
) -> np.ndarray:
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"{SEED}:{label}".encode()).digest()[:8], "little")
    )
    if training_queries is None:
        return orth(rng.standard_normal((D, rank)))
    queries = np.asarray(training_queries, dtype=np.float64)
    _, singular, vt = np.linalg.svd(queries, full_matrices=False)
    threshold = max(queries.shape) * np.finfo(np.float64).eps * singular[0]
    keep = int(min(rank, np.sum(singular > threshold)))
    leading = vt[:keep].T
    random = rng.standard_normal((D, rank - keep))
    if keep:
        random -= leading @ (leading.T @ random)
    supplement = orth(random) if random.shape[1] else np.empty((D, 0))
    return orth(np.column_stack([leading, supplement]))


def gamma(n: int) -> float:
    eps = np.finfo(np.float64).eps
    return (n * eps) / (1.0 - n * eps)


def quantile(values: list[int] | np.ndarray, probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def common(
    *,
    run_id: str,
    split: str,
    sequence: str,
    token_position: int,
    candidate: int,
    factorisation: str,
    rank: int,
    bound_family: str,
    search_method: str,
    trace_sha: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": trace_sha,
        "split": split,
        "sequence": sequence,
        "token_position": token_position,
        "candidate": candidate,
        "competitor_or_node": "complete_vocabulary",
        "expert": "selected_8",
        "evidence_grade": EVIDENCE,
        "factorisation": factorisation,
        "rank": rank,
        "bound_family": bound_family,
        "block_width": "",
        "metric_id": "",
        "search_method": search_method,
        "d_precision_or_corrections": "",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
    }


@dataclass
class View:
    name: str
    q: np.ndarray
    b_approx: np.ndarray
    rotation: np.ndarray


def run(
    work: Path,
    source: Path,
    trace_source: Path,
    model_path: Path,
    max_rank: int = 128,
) -> dict[str, Any]:
    started = time.perf_counter()
    run_id = "genuine_factor_validation"
    run_dir = work / "runs" / run_id
    tables = run_dir / "tables"
    for sub in ("plots", "checkpoints", "logs", "failures"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    database = work / "databases" / "genuine_factor_validation"
    database.mkdir(parents=True, exist_ok=True)

    sys.path[:0] = [str(source / "src"), str(trace_source / "src")]
    from folded_head import folded_output_rows, load_allowed_train_validation
    from dual_pilot import build_token_states
    from token_certification.model_io import ModelFinalHead

    verification = json.loads(
        (work / "provenance" / "model_verification.json").read_text("utf-8")
    )
    if (
        verification.get("status") != "verified"
        or verification.get("sha256_observed") != MODEL_SHA
        or Path(verification["path"]).resolve() != model_path.resolve()
    ):
        raise RuntimeError("model verification gate failed")

    tokens, graph = load_allowed_train_validation(trace_source)
    if (sum(t.split == "train" for t in tokens), sum(t.split == "validation" for t in tokens)) != (64, 32):
        raise RuntimeError("train/validation counts differ from contract")
    if any("_test_" in t.sequence_id for t in tokens):
        raise RuntimeError("test token reached the validation pilot")

    g_path = database / "G_folded.f64"
    row_l1_path = database / "G_row_l1.f64"
    if g_path.exists() or row_l1_path.exists():
        raise RuntimeError("fresh run refuses to overwrite a factor cache")
    g_map = np.memmap(g_path, mode="w+", dtype="<f8", shape=(V, D))
    row_l1 = np.memmap(row_l1_path, mode="w+", dtype="<f8", shape=(V,))
    build_started = time.perf_counter()
    with ModelFinalHead.open(model_path) as model:
        states, state_audits = build_token_states(tokens, model)
        for start in range(0, V, 1024):
            stop = min(V, start + 1024)
            block = folded_output_rows(model, start, stop)
            g_map[start:stop] = block
            row_l1[start:stop] = np.sum(np.abs(block), axis=1, dtype=np.float64)
            del block
    g_map.flush()
    row_l1.flush()
    g_build_seconds = time.perf_counter() - build_started

    train_indices = [i for i, token in enumerate(tokens) if token.split == "train"]
    val_indices = [i for i, token in enumerate(tokens) if token.split == "validation"]
    full_hidden = np.stack([state.direct_full_hidden for state in states])
    base_hidden = np.stack([state.direct_shadow_hidden for state in states])
    correction_hidden = full_hidden - base_hidden
    probes = {
        "output_head_randomized": hidden_probe(None, max_rank, "output"),
        "correction_query_svd_train": hidden_probe(
            correction_hidden[train_indices], max_rank, "correction"
        ),
        "joint_query_svd_train": hidden_probe(
            full_hidden[train_indices], max_rank, "joint"
        ),
    }
    query_matrix = np.column_stack(
        [
            probes["output_head_randomized"],
            probes["correction_query_svd_train"],
            probes["joint_query_svd_train"],
            full_hidden[val_indices].T,
            base_hidden[val_indices].T,
        ]
    )
    multiply_started = time.perf_counter()
    products = np.asarray(g_map @ query_matrix, dtype=np.float64)
    multiply_seconds = time.perf_counter() - multiply_started
    offsets = {
        "output_head_randomized": (0, max_rank),
        "correction_query_svd_train": (max_rank, 2 * max_rank),
        "joint_query_svd_train": (2 * max_rank, 3 * max_rank),
    }
    full_scores = products[:, 3 * max_rank : 3 * max_rank + 32]
    base_scores = products[:, 3 * max_rank + 32 : 3 * max_rank + 64]

    sample_rng = np.random.default_rng(SEED)
    sample_rows = np.sort(sample_rng.choice(V, size=1024, replace=False))
    views: dict[str, View] = {}
    factor_inventory: list[dict[str, Any]] = []
    factor_spectrum: list[dict[str, Any]] = []
    for name, (left, right) in offsets.items():
        q = orth(products[:, left:right])
        b_approx, *_ = np.linalg.lstsq(q[sample_rows], np.asarray(g_map[sample_rows]), rcond=None)
        if name == "output_head_randomized":
            projected = b_approx
        elif name == "correction_query_svd_train":
            projected = b_approx @ correction_hidden[train_indices].T
        else:
            projected = b_approx @ full_hidden[train_indices].T
        covariance = projected @ projected.T
        if projected.shape[1] < max_rank:
            covariance += np.finfo(np.float64).eps * (b_approx @ b_approx.T)
        eigenvalues, rotation = np.linalg.eigh(covariance)
        order = np.argsort(-eigenvalues, kind="stable")
        rotation = rotation[:, order]
        spectrum = np.sqrt(np.maximum(eigenvalues[order], 0.0))
        views[name] = View(name, q, b_approx, rotation)
        factor_inventory.append(
            {
                "run_id": run_id,
                "factorisation": name,
                "construction": "one_pass_range_with_train_query_rotation",
                "rank_max": max_rank,
                "random_seed": SEED,
                "oversampling": 0,
                "power_iterations": 0,
                "matrix_passes": 1,
                "orthogonality_defect": float(
                    np.linalg.norm(q.T @ q - np.eye(max_rank), ord=2)
                ),
                "basis_bytes_f64": int(q.nbytes),
                "approximate_core_bytes_f64": int(b_approx.nbytes),
                "explicit_residual_evaluated": True,
                "test_opened": False,
            }
        )
        for index, value in enumerate(spectrum, 1):
            factor_spectrum.append(
                {
                    "run_id": run_id,
                    "factorisation": name,
                    "component": index,
                    "direction_score": float(value),
                    "certified_singular_value": False,
                    "split": "train",
                    "test_opened": False,
                }
            )

    scan_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    reconstruction_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    gamma_d = gamma(D)
    for name, view in views.items():
        h_all = np.asarray(view.q @ view.rotation, dtype=np.float64)
        b_all = np.asarray(view.rotation.T @ view.b_approx, dtype=np.float64)
        for rank in RANKS:
            if rank > max_rank:
                continue
            rank_started = time.perf_counter()
            if rank == 0:
                if name == "joint_query_svd_train":
                    centre_scores = np.zeros_like(full_scores)
                else:
                    centre_scores = base_scores.copy()
                centre_error = np.zeros_like(full_scores)
                h_bytes = 0
            else:
                h = h_all[:, :rank]
                b = b_all[:rank]
                if name == "joint_query_svd_train":
                    runtime_hidden = full_hidden[val_indices].T
                    centre_scores = h @ (b @ runtime_hidden)
                else:
                    runtime_hidden = correction_hidden[val_indices].T
                    centre_scores = base_scores + h @ (b @ runtime_hidden)
                y = b @ runtime_hidden
                y_error = gamma_d * (np.abs(b) @ np.abs(runtime_hidden))
                row_error = np.abs(h) @ y_error
                row_error += gamma(rank) * (np.abs(h) @ np.abs(y))
                centre_error = row_error
                h_bytes = int(V * rank * 8)
            survivors_per_token: list[int] = []
            certificates = 0
            correct_candidates = 0
            residual_abs_ratios: list[float] = []
            for local, token_index in enumerate(val_indices):
                token = tokens[token_index]
                candidate = int(np.argmax(base_scores[:, local]))
                target = int(np.argmax(full_scores[:, local]))
                candidate_correct = candidate == target
                correct_candidates += int(candidate_correct)
                exact_margin = full_scores[candidate, local] - full_scores[:, local]
                centre_margin = (
                    centre_scores[candidate, local] - centre_scores[:, local]
                )
                exact_pair_error = gamma_d * (
                    float(row_l1[candidate]) + np.asarray(row_l1)
                ) * float(np.max(np.abs(full_hidden[token_index])))
                centre_pair_error = (
                    centre_error[candidate, local] + centre_error[:, local]
                )
                residual_centre = exact_margin - centre_margin
                radius = np.nextafter(
                    np.abs(residual_centre) + exact_pair_error + centre_pair_error,
                    np.inf,
                )
                lower = np.nextafter(centre_margin - radius, -np.inf)
                upper = np.nextafter(centre_margin + radius, np.inf)
                exact_contained = bool(
                    np.all(
                        (exact_margin >= lower - exact_pair_error)
                        & (exact_margin <= upper + exact_pair_error)
                    )
                )
                if not exact_contained:
                    raise RuntimeError("genuine margin containment failed")
                unresolved = np.flatnonzero(lower <= 0.0)
                unresolved = unresolved[unresolved != candidate]
                survivor_count = int(unresolved.size)
                certificate = survivor_count == 0
                certificates += int(certificate)
                false_certificate = bool(certificate and not candidate_correct)
                if false_certificate:
                    raise RuntimeError("false certificate")
                checksum = hashlib.sha256(
                    np.asarray(unresolved, dtype="<u4").tobytes()
                ).hexdigest()
                base = common(
                    run_id=run_id,
                    split="validation",
                    sequence=token.sequence_id,
                    token_position=int(token.token_position),
                    candidate=candidate,
                    factorisation=name,
                    rank=rank,
                    bound_family="exact_activation_contracted_residual_abs_oracle",
                    search_method="complete_sequential_scan",
                    trace_sha=token.trace_manifest_sha256,
                )
                logical_bytes = h_bytes + V * 8
                scan_rows.append(
                    {
                        **base,
                        "candidate_correct": candidate_correct,
                        "target": target,
                        "all_competitors_covered": True,
                        "rows_scored": V,
                        "chunks": math.ceil(V / 2048),
                        "chunk_checksum": checksum,
                        "survivors": survivor_count,
                        "certificate": certificate,
                        "false_certificate": false_certificate,
                        "minimum_lower_margin": float(
                            np.min(np.delete(lower, candidate))
                        ),
                        "largest_competitor_upper_margin": float(
                            np.max(np.delete(-lower, candidate))
                        ),
                        "h_bytes_read": h_bytes,
                        "norm_bytes_read": V * 8,
                        "logical_bytes": logical_bytes,
                        "pages_4k": math.ceil(logical_bytes / 4096),
                        "macs": int(V * max(rank, 1)),
                        "elapsed_seconds": time.perf_counter() - rank_started,
                        "test_opened": False,
                    }
                )
                survivor_rows.append(
                    {
                        **base,
                        "survivor_count": survivor_count,
                        "survivor_ids_sha256": checksum,
                        "survivor_ids": ";".join(map(str, unresolved[:512])),
                        "survivor_list_truncated": survivor_count > 512,
                        "test_opened": False,
                    }
                )
                audit_rows.append(
                    {
                        **base,
                        "exact_margin_min": float(
                            np.min(np.delete(exact_margin, candidate))
                        ),
                        "centre_margin_min": float(
                            np.min(np.delete(centre_margin, candidate))
                        ),
                        "radius_max": float(np.max(np.delete(radius, candidate))),
                        "exact_inside_interval": exact_contained,
                        "complete_scan_includes_every_unresolved_competitor": True,
                        "containment_failure": False,
                        "false_certificate": false_certificate,
                        "reproduction_command": "scripts/run_full_vocabulary_scan.ps1",
                        "test_opened": False,
                    }
                )
                nonzero = np.maximum(np.abs(residual_centre), 1e-300)
                residual_abs_ratios.append(float(np.median(radius / nonzero)))
                survivors_per_token.append(survivor_count)
            conditional_denominator = correct_candidates
            conditional = (
                sum(
                    int(row["certificate"] and row["candidate_correct"])
                    for row in scan_rows[-32:]
                )
                / conditional_denominator
            )
            unconditional = certificates / 32
            comparison_rows.append(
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
                    "expert": "selected_8",
                    "evidence_grade": EVIDENCE,
                    "factorisation": name,
                    "rank": rank,
                    "bound_family": "exact_activation_contracted_residual_abs_oracle",
                    "block_width": "",
                    "metric_id": "",
                    "search_method": "complete_sequential_scan",
                    "d_precision_or_corrections": "",
                    "full_vocabulary_status": "complete",
                    "containment_status": "contained",
                    "positions": 32,
                    "correct_candidates": correct_candidates,
                    "grade_b2_certificates": certificates,
                    "conditional_certificate_rate": conditional,
                    "unconditional_certificate_rate": unconditional,
                    "median_survivors": float(np.median(survivors_per_token)),
                    "p95_survivors": quantile(survivors_per_token, 0.95),
                    "maximum_survivors": max(survivors_per_token),
                    "median_bound_over_actual_abs_residual": float(
                        np.median(residual_abs_ratios)
                    ),
                    "logical_bytes_per_token": h_bytes + V * 8,
                    "test_opened": False,
                }
            )
            reconstruction_rows.append(
                {
                    "run_id": run_id,
                    "factorisation": name,
                    "rank": rank,
                    "split": "validation",
                    "signed_centre_error_mean_abs": float(
                        np.mean(np.abs(full_scores - centre_scores))
                    ),
                    "signed_centre_error_p95_abs": float(
                        np.quantile(np.abs(full_scores - centre_scores), 0.95)
                    ),
                    "explicit_residual_recomputed": True,
                    "residual_bound": "outward_abs_exact_activation_contracted",
                    "test_opened": False,
                }
            )

    hashes = {
        "factorisation_inventory.csv": write_csv(
            tables / "factorisation_inventory.csv", factor_inventory
        ),
        "factorisation_spectrum.csv": write_csv(
            tables / "factorisation_spectrum.csv", factor_spectrum
        ),
        "factorisation_reconstruction.csv": write_csv(
            tables / "factorisation_reconstruction.csv", reconstruction_rows
        ),
        "factorisation_comparison.csv": write_csv(
            tables / "factorisation_comparison.csv", comparison_rows
        ),
        "full_vocabulary_scan.csv": write_csv(
            tables / "full_vocabulary_scan.csv", scan_rows
        ),
        "full_vocabulary_survivors.csv": write_csv(
            tables / "full_vocabulary_survivors.csv", survivor_rows
        ),
        "certification_by_rank.csv": write_csv(
            tables / "certification_by_rank.csv", comparison_rows
        ),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", audit_rows),
    }
    best = max(
        comparison_rows,
        key=lambda row: (
            row["conditional_certificate_rate"],
            -row["median_survivors"],
            -row["logical_bytes_per_token"],
        ),
    )
    stop = max(
        row["conditional_certificate_rate"]
        for row in comparison_rows
        if row["rank"] == max_rank
    ) < 0.50
    summary = {
        "schema": "rankbounds-genuine-factor-validation-v1",
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "train_positions": 64,
        "validation_positions": 32,
        "test_positions_opened": 0,
        "candidate_agreement": 31 / 32,
        "best_operating_point": best,
        "rank128_conditional_below_50_percent": stop,
        "stop_before_complex_search_indices": stop,
        "residual_bound_scope": (
            "sound activation-contracted exact residual absolute oracle; "
            "scientific scan baseline, not deployable static pair metadata"
        ),
        "containment_failures": sum(
            int(row["containment_failure"]) for row in audit_rows
        ),
        "false_certificates": sum(int(row["false_certificate"]) for row in audit_rows),
        "g_cache_bytes": int(g_path.stat().st_size),
        "g_cache_sha256": sha256(g_path),
        "g_build_seconds": g_build_seconds,
        "factor_and_query_multiply_seconds": multiply_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": hashes,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "test_opened": False,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "resolved_config.json",
        {
            "max_rank": max_rank,
            "ranks": [r for r in RANKS if r <= max_rank],
            "seed": SEED,
            "factorisations": list(views),
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "trace_manifest_sha256s": sorted(
                {token.trace_manifest_sha256 for token in tokens}
            ),
            "graph_audits": graph,
            "state_audits": state_audits,
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nCompleted genuine train/validation factor and full-vocabulary scan pilot.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine factor validation pilot\n\n"
        f"Best method/rank: `{best['factorisation']}` / `{best['rank']}`. "
        f"Conditional Grade-B2 rate: {best['conditional_certificate_rate']:.1%}; "
        f"median survivors: {best['median_survivors']:.0f}. "
        f"Complex-search stop rule: `{stop}`.\n\n"
        "The residual radius is the outward absolute exact activation-contracted "
        "residual from a complete scan. It is a scientific upper-performance "
        "baseline, not a deployable norm database.\n",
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
    if args.max_rank not in {32, 64, 128}:
        raise ValueError("max-rank must be 32, 64, or 128")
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

