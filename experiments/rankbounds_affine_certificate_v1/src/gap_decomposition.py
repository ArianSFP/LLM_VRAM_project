"""Signed gap decomposition on the genuine PR #2 final-down traces.

This module deliberately imports the source experiment read-only.  It never
writes beneath SOURCE_DIR.  The evaluator groups occurrences by expert, opens
one residual at a time, and releases it before advancing to the next expert.

Evidence boundary
-----------------
All rows emitted here are Grade B/B2 diagnostics for the documented
continuous float64 RMSNorm plus dequantized-Q8 real output-head surrogate.
They are not Grade-C token certificates.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np


SOURCE_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RANKS = (0, 2, 4, 8, 16, 32, 64)


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def _safe_ratio(numerator: float, denominator: float) -> tuple[float | None, bool]:
    if denominator == 0.0:
        return None, True
    return numerator / denominator, False


def _quantiles(values: Iterable[float | None]) -> dict[str, float | None]:
    finite = np.asarray(
        [float(value) for value in values if value is not None and math.isfinite(value)],
        dtype=np.float64,
    )
    if not finite.size:
        return {
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "maximum": None,
        }
    q = np.quantile(finite, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "p10": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "maximum": float(np.max(finite)),
    }


def _source_imports(source_dir: Path) -> dict[str, Any]:
    source_python = source_dir / "src"
    sys.path.insert(0, str(source_python))
    from rankbounds_nvme.bounds import (  # type: ignore
        nonnegative_product_upper,
        nonnegative_sum_upper,
        orthogonality_defect_upper,
        quantize_coefficients,
        vector_norm_upper,
    )
    from token_certification.final_down import rmsnorm_vjp  # type: ignore
    from token_certification.intervals import greedy_argmax, rmsnorm  # type: ignore
    from token_certification.model_io import ModelFinalHead  # type: ignore
    from token_certification.traces import load_raw_final_layer  # type: ignore

    return {
        "ModelFinalHead": ModelFinalHead,
        "greedy_argmax": greedy_argmax,
        "load_raw_final_layer": load_raw_final_layer,
        "nonnegative_product_upper": nonnegative_product_upper,
        "nonnegative_sum_upper": nonnegative_sum_upper,
        "orthogonality_defect_upper": orthogonality_defect_upper,
        "quantize_coefficients": quantize_coefficients,
        "rmsnorm": rmsnorm,
        "rmsnorm_vjp": rmsnorm_vjp,
        "vector_norm_upper": vector_norm_upper,
    }


def _load_nominal_rows(path: Path) -> dict[tuple[str, int, int, int, int], dict[str, Any]]:
    result: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["sequence_id"],
                int(row["token_position"]),
                int(row["rank"]),
                int(row["candidate_token"]),
                int(row["competitor_token"]),
            )
            if key in result:
                raise ValueError(f"duplicate source nominal key {key}")
            result[key] = row
    return result


def _trace_paths(trace_root: Path, split: str) -> list[Path]:
    suffix = "_train_01__offset_000" if split == "train" else "_val_01__offset_000"
    paths = sorted(path for path in trace_root.iterdir() if path.is_dir() and suffix in path.name)
    expected = 8 if split == "train" else 4
    if len(paths) != expected:
        raise ValueError(f"{split} trace directory count {len(paths)} != {expected}")
    return paths


def _load_records(loader: Any, paths: Iterable[Path]) -> list[Any]:
    result: list[Any] = []
    keys: set[tuple[str, int]] = set()
    for path in paths:
        for record in loader(path):
            key = (record.sequence_id, int(record.token_position))
            if key in keys:
                raise ValueError(f"duplicate trace record {key}")
            keys.add(key)
            result.append(record)
    return result


def _basis_from_source(path: Path) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"))
    basis = np.asarray(raw["basis"], dtype=np.float64)
    if basis.shape[0] != 512 or basis.shape[1] < 64:
        raise ValueError(f"source basis has unexpected shape {basis.shape}")
    basis = basis[:, :64]
    defect = float(np.max(np.abs(basis.T @ basis - np.eye(64))))
    if defect > 1e-10:
        raise ValueError(f"source basis orthogonality defect {defect}")
    return basis


def _top_competitors(logits: np.ndarray, candidate: int, count: int = 2) -> list[int]:
    ids = np.arange(logits.size, dtype=np.int64)
    order = np.lexsort((ids, -np.asarray(logits, dtype=np.float64)))
    return [int(value) for value in order if int(value) != candidate][:count]


@dataclass
class Pair:
    split: str
    trace: Any
    candidate: int
    competitor: int
    shadow_margin_by_rank: dict[int, float | None]
    source_bound_by_rank: dict[int, float | None]
    hidden_vjp: np.ndarray
    exact_continuous_margin: float
    exact_authoritative_margin: float
    trace_sha: str


@dataclass
class Occurrence:
    pair_index: int
    slot: int
    expert: int
    routing_weight: float
    x: np.ndarray
    a: np.ndarray
    captured_output: np.ndarray


def _common(
    *,
    run_id: str,
    split: str,
    pair: Pair,
    expert: int | None,
    rank: int,
    method: str,
    grade: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": pair.trace_sha,
        "split": split,
        "sequence": pair.trace.sequence_id,
        "sequence_id": pair.trace.sequence_id,
        "token_position": int(pair.trace.token_position),
        "prompt_domain": pair.trace.prompt_domain,
        "evidence_grade": grade,
        "candidate": pair.candidate,
        "candidate_token": pair.candidate,
        "competitor": pair.competitor,
        "competitor_token": pair.competitor,
        "expert": expert,
        "basis_method": "activation_pca",
        "right_rank": rank,
        "rank": rank,
        "output_rank": 0,
        "block_size": 512,
        "generator_count": 0,
        "coefficient_precision": "int16_row_scaled",
        "method": method,
        "oracle_deployable_status": "oracle_only",
    }


def run(args: argparse.Namespace) -> int:
    work = Path(args.work_dir).resolve()
    source = Path(args.source_dir).resolve()
    model_path = Path(args.model).resolve()
    out = work / "runs" / "gap_decomposition"
    tables = out / "tables"
    checkpoints = out / "checkpoints"
    logs = out / "logs"
    failures_dir = out / "failures"
    for path in (tables, checkpoints, logs, failures_dir, out / "plots"):
        path.mkdir(parents=True, exist_ok=True)

    source_api = _source_imports(source)
    basis_path = (
        source
        / "runs"
        / "nominal_validation_top2_corrected_ranks0_64_20260730"
        / "basis_training.json"
    )
    nominal_path = (
        source
        / "runs"
        / "nominal_validation_top2_corrected_ranks0_64_20260730"
        / "tables"
        / "nominal_vjp_oracle.csv"
    )
    trace_root = source / "traces" / "pilot_128_q8_contract_20260730"
    for required in (basis_path, nominal_path, trace_root, model_path):
        if not required.exists():
            raise FileNotFoundError(required)

    basis = _basis_from_source(basis_path)
    nominal = _load_nominal_rows(nominal_path)
    train_records = _load_records(
        source_api["load_raw_final_layer"], _trace_paths(trace_root, "train")
    )
    validation_records = _load_records(
        source_api["load_raw_final_layer"], _trace_paths(trace_root, "validation")
    )
    if len(train_records) != 64 or len(validation_records) != 32:
        raise ValueError(
            f"record counts train={len(train_records)}, validation={len(validation_records)}"
        )
    if {r.sequence_id for r in train_records} & {r.sequence_id for r in validation_records}:
        raise ValueError("train/validation whole-sequence overlap")

    resolved = {
        "run_id": args.run_id,
        "source_dir": str(source),
        "source_commit": SOURCE_COMMIT,
        "model": str(model_path),
        "model_sha": MODEL_SHA,
        "trace_root": str(trace_root),
        "basis_path": str(basis_path),
        "basis_sha256": sha256_file(basis_path),
        "nominal_path": str(nominal_path),
        "nominal_sha256": sha256_file(nominal_path),
        "splits": {"train_tokens": 64, "validation_tokens": 32, "test_opened": False},
        "ranks": list(RANKS),
        "evidence_boundary": ["nominal_vjp_oracle", "nominal_affine_geometry"],
        "certificate_claim": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out / "resolved_config.json", resolved)
    write_json(out / "provenance.json", resolved)

    pairs: list[Pair] = []
    occurrences_by_expert: dict[int, list[Occurrence]] = {}
    exact_margin_by_pair: list[float] = []

    started = time.perf_counter()
    with source_api["ModelFinalHead"].open(model_path) as model:
        for split, records in (("train", train_records), ("validation", validation_records)):
            for trace in records:
                if not trace.level3_available:
                    raise ValueError(f"missing Level-3 arrays for {trace.sequence_id}")
                exact_logits = np.asarray(trace.exact_logits, dtype=np.float64)
                candidate = int(source_api["greedy_argmax"](exact_logits))
                if split == "validation":
                    token_rows = [
                        row
                        for key, row in nominal.items()
                        if key[0] == trace.sequence_id and key[1] == int(trace.token_position)
                    ]
                    candidates = {int(row["candidate_token"]) for row in token_rows}
                    if len(candidates) != 1:
                        raise ValueError(f"source candidate ambiguity for {trace.sequence_id}")
                    candidate = next(iter(candidates))
                    # Competitor membership can change with rank.  Build the
                    # deterministic union, then emit a pair/rank row only
                    # when the source run actually selected that competitor.
                    competitors = list(
                        dict.fromkeys(int(row["competitor_token"]) for row in token_rows)
                    )
                else:
                    competitors = _top_competitors(exact_logits, candidate, 2)

                candidate_row = model.unembedding.rows(candidate, candidate + 1)[0]
                exact_hidden = np.asarray(trace.final_residual_exact, dtype=np.float64)
                exact_normalized = source_api["rmsnorm"](
                    exact_hidden, model.output_norm, model.epsilon
                )
                for competitor in competitors:
                    competitor_row = model.unembedding.rows(competitor, competitor + 1)[0]
                    downstream = candidate_row - competitor_row
                    vjp = source_api["rmsnorm_vjp"](
                        exact_hidden, model.output_norm, downstream, model.epsilon
                    )
                    exact_cont = float(np.dot(downstream, exact_normalized))
                    exact_auth = float(exact_logits[candidate] - exact_logits[competitor])
                    shadow: dict[int, float | None] = {}
                    source_bound: dict[int, float | None] = {}
                    for rank in RANKS:
                        key = (
                            trace.sequence_id,
                            int(trace.token_position),
                            rank,
                            candidate,
                            competitor,
                        )
                        row = nominal.get(key)
                        shadow[rank] = None if row is None else float(row["shadow_margin"])
                        source_bound[rank] = None if row is None else float(row["nominal_bound"])
                    pair = Pair(
                        split=split,
                        trace=trace,
                        candidate=candidate,
                        competitor=competitor,
                        shadow_margin_by_rank=shadow,
                        source_bound_by_rank=source_bound,
                        hidden_vjp=vjp,
                        exact_continuous_margin=exact_cont,
                        exact_authoritative_margin=exact_auth,
                        trace_sha=trace.trace_manifest_sha256,
                    )
                    pair_index = len(pairs)
                    pairs.append(pair)
                    exact_margin_by_pair.append(exact_auth)
                    for slot, expert_raw in enumerate(trace.selected_experts):
                        expert = int(expert_raw)
                        weight = float(np.float32(trace.routing_weights[slot]))
                        occurrence = Occurrence(
                            pair_index=pair_index,
                            slot=slot,
                            expert=expert,
                            routing_weight=weight,
                            x=np.asarray(trace.x_down[slot], dtype=np.float64),
                            a=weight * vjp,
                            captured_output=np.asarray(
                                trace.exact_down_outputs[slot], dtype=np.float64
                            ),
                        )
                        occurrences_by_expert.setdefault(expert, []).append(occurrence)

        expert_rows: list[dict[str, Any]] = []
        accum: dict[tuple[int, int], dict[str, float]] = {}
        failures: list[dict[str, Any]] = []
        max_rank = max(RANKS)
        unique_experts = sorted(occurrences_by_expert)
        for expert_number, expert in enumerate(unique_experts, 1):
            expert_started = time.perf_counter()
            w0, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            coefficients = residual @ basis[:, :max_rank]
            quantized_by_rank: dict[int, Any] = {
                rank: (
                    None
                    if rank == 0
                    else source_api["quantize_coefficients"](
                        coefficients[:, :rank], 16
                    )
                )
                for rank in RANKS
            }
            for occurrence in occurrences_by_expert[expert]:
                pair = pairs[occurrence.pair_index]
                x = occurrence.x
                a = occurrence.a
                dual = residual.T @ a
                y0 = w0 @ x
                exact_real = y0 + residual @ x
                backend_projection_signed = float(
                    np.dot(a, occurrence.captured_output - exact_real)
                )
                norm_x = source_api["vector_norm_upper"](x)
                norm_dual = source_api["vector_norm_upper"](dual)
                for rank in RANKS:
                    if (
                        pair.split == "validation"
                        and pair.shadow_margin_by_rank[rank] is None
                    ):
                        continue
                    p = basis[:, :rank]
                    if rank:
                        px = p.T @ x
                        pv = p.T @ dual
                        qx = x - p @ px
                        qdual = dual - p @ pv
                        exact_rank = float(np.dot(pv, px))
                        quantized = quantized_by_rank[rank]
                        quant_rank = float(
                            np.dot(a, quantized.decoded @ px)
                        )
                        centre = y0 + quantized.decoded @ px
                        defect = float(source_api["orthogonality_defect_upper"](p))
                    else:
                        px = np.empty(0, dtype=np.float64)
                        qx = x
                        qdual = dual
                        exact_rank = 0.0
                        quant_rank = 0.0
                        centre = y0
                        defect = 0.0
                    delta = float(np.dot(qdual, qx))
                    nx = source_api["vector_norm_upper"](qx)
                    nv = source_api["vector_norm_upper"](qdual)
                    central = float(source_api["nonnegative_product_upper"](nx, nv))
                    defect_term = (
                        0.0
                        if rank == 0
                        else float(
                            source_api["nonnegative_product_upper"](
                                norm_dual, defect, norm_x
                            )
                        )
                    )
                    bound = float(
                        source_api["nonnegative_sum_upper"](central, defect_term)
                    )
                    if abs(delta) > bound:
                        failures.append(
                            {
                                "sequence_id": pair.trace.sequence_id,
                                "token_position": int(pair.trace.token_position),
                                "candidate": pair.candidate,
                                "competitor": pair.competitor,
                                "expert": expert,
                                "rank": rank,
                                "signed_tail": delta,
                                "bound": bound,
                                "excess": abs(delta) - bound,
                                "reproduction": (
                                    f"powershell -File scripts/run_gap_decomposition.ps1"
                                ),
                            }
                        )
                    coeff_signed = exact_rank - quant_rank
                    local_signed = float(
                        np.dot(a, occurrence.captured_output - centre)
                    )
                    cos = abs(delta) / bound if bound > 0.0 else None
                    row = _common(
                        run_id=args.run_id,
                        split=pair.split,
                        pair=pair,
                        expert=expert,
                        rank=rank,
                        method="signed_gap_decomposition",
                        grade="nominal_vjp_oracle",
                    )
                    row.update(
                        {
                            "selected_expert_slot": occurrence.slot,
                            "routing_weight": occurrence.routing_weight,
                            "x_norm_l2": norm_x,
                            "q_x_norm_l2": nx,
                            "rt_a_norm_l2": norm_dual,
                            "q_rt_a_norm_l2": nv,
                            "delta_tail_e": delta,
                            "abs_delta_tail_e": abs(delta),
                            "b_tail_e": bound,
                            "cos_abs_e": cos,
                            "signed_exact_rank_centre_contribution": exact_rank,
                            "signed_quantized_rank_centre_contribution": quant_rank,
                            "signed_coefficient_quantization_error": coeff_signed,
                            "signed_projection_arithmetic_discrepancy": None,
                            "projection_arithmetic_discrepancy_available": False,
                            "signed_backend_projection_discrepancy": backend_projection_signed,
                            "signed_total_local_expert_error": local_signed,
                            "tail_contained": abs(delta) <= bound,
                            "basis_orthogonality_defect_upper": defect,
                        }
                    )
                    expert_rows.append(row)
                    key = (occurrence.pair_index, rank)
                    bucket = accum.setdefault(
                        key,
                        {
                            "B_cs": 0.0,
                            "A_expert": 0.0,
                            "signed_tail": 0.0,
                            "signed_linear_local_error": 0.0,
                            "signed_coefficient_error": 0.0,
                            "signed_backend_projection_error": 0.0,
                        },
                    )
                    bucket["B_cs"] = float(
                        source_api["nonnegative_sum_upper"](bucket["B_cs"], bound)
                    )
                    bucket["A_expert"] += abs(delta)
                    bucket["signed_tail"] += delta
                    bucket["signed_linear_local_error"] += local_signed
                    bucket["signed_coefficient_error"] += coeff_signed
                    bucket["signed_backend_projection_error"] += backend_projection_signed
            write_json(
                checkpoints / f"expert_{expert:03d}.json",
                {
                    "expert": expert,
                    "occurrences": len(occurrences_by_expert[expert]),
                    "elapsed_seconds": time.perf_counter() - expert_started,
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(
                f"expert {expert_number}/{len(unique_experts)} id={expert} "
                f"occurrences={len(occurrences_by_expert[expert])}",
                flush=True,
            )
            del coefficients, quantized_by_rank, w0, residual

    token_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    for (pair_index, rank), values in sorted(accum.items()):
        pair = pairs[pair_index]
        b_cs = values["B_cs"]
        a_expert = values["A_expert"]
        s_signed = abs(values["signed_tail"])
        g_cs, zero_a = _safe_ratio(b_cs, a_expert)
        g_cancel, zero_s_a = _safe_ratio(a_expert, s_signed)
        g_total, zero_s_b = _safe_ratio(b_cs, s_signed)
        identity_error = (
            None
            if g_cs is None or g_cancel is None or g_total is None
            else abs(g_cs * g_cancel - g_total)
        )
        shadow_margin = pair.shadow_margin_by_rank[rank]
        exact_cont_error = (
            None
            if shadow_margin is None
            else pair.exact_continuous_margin - shadow_margin
        )
        exact_auth_error = (
            None
            if shadow_margin is None
            else pair.exact_authoritative_margin - shadow_margin
        )
        curvature = (
            None
            if exact_cont_error is None
            else exact_cont_error - values["signed_linear_local_error"]
        )
        backend = pair.exact_authoritative_margin - pair.exact_continuous_margin
        if s_signed == 0.0:
            diagnosis = "undefined_due_to_zero_actual_error"
        elif g_cs is not None and g_cs >= 4.0 and (g_cancel or 0.0) < 2.0:
            diagnosis = "primarily_within_expert_cauchy"
        elif g_cancel is not None and g_cancel >= 4.0 and (g_cs or 0.0) < 2.0:
            diagnosis = "primarily_cross_expert_cancellation"
        elif curvature is not None and abs(curvature) > max(s_signed, 1e-12) * 2.0:
            diagnosis = "primarily_nonlinear_suffix"
        elif abs(backend) > max(abs(exact_cont_error or 0.0), 1e-12) * 2.0:
            diagnosis = "primarily_backend_contract"
        elif g_total is not None and g_total <= 2.0:
            diagnosis = "already_tight"
        else:
            diagnosis = "mixed"
        row = _common(
            run_id=args.run_id,
            split=pair.split,
            pair=pair,
            expert=None,
            rank=rank,
            method="signed_gap_decomposition",
            grade="nominal_vjp_oracle",
        )
        row.update(
            {
                **values,
                "S_signed": s_signed,
                "G_cs": g_cs,
                "G_cancel": g_cancel,
                "G_total": g_total,
                "G_cs_zero_denominator": zero_a,
                "G_cancel_zero_denominator": zero_s_a,
                "G_total_zero_denominator": zero_s_b,
                "ratio_identity_absolute_error": identity_error,
                "shadow_margin": shadow_margin,
                "active_source_top2_competitor": shadow_margin is not None,
                "source_nominal_bound": pair.source_bound_by_rank[rank],
                "exact_continuous_surrogate_margin": pair.exact_continuous_margin,
                "exact_authoritative_margin": pair.exact_authoritative_margin,
                "exact_continuous_surrogate_margin_error": exact_cont_error,
                "exact_authoritative_margin_error": exact_auth_error,
                "curvature_residual": curvature,
                "abs_curvature_residual": None if curvature is None else abs(curvature),
                "backend_residual": backend,
                "abs_backend_residual": abs(backend),
                "diagnosis_threshold_g": 4.0,
                "diagnosis_threshold_residual_multiplier": 2.0,
                "gap_diagnosis": diagnosis,
            }
        )
        token_rows.append(row)
        oracles = (
            ("oracle_0_global_cauchy", b_cs, shadow_margin is not None and shadow_margin - b_cs > 0.0, False),
            ("oracle_1_exact_absolute_experts", a_expert, shadow_margin is not None and shadow_margin - a_expert > 0.0, False),
            ("oracle_2_signed_expert_aggregation", values["signed_tail"], shadow_margin is not None and shadow_margin + values["signed_tail"] > 0.0, False),
            ("oracle_3_exact_continuous_suffix", pair.exact_continuous_margin, pair.exact_continuous_margin > 0.0, False),
            ("oracle_4_authoritative_target_margin", pair.exact_authoritative_margin, pair.exact_authoritative_margin > 0.0, False),
        )
        for name, value, clears, deployable in oracles:
            oracle_row = _common(
                run_id=args.run_id,
                split=pair.split,
                pair=pair,
                expert=None,
                rank=rank,
                method=name,
                grade="nominal_vjp_oracle" if name.startswith("oracle_0") else "nominal_affine_geometry",
            )
            oracle_row.update(
                {
                    "oracle_value": value,
                    "pair_clear": bool(clears),
                    "deployable": deployable,
                    "why_not_deployable": (
                        "requires exact omitted-tail or exact suffix/authoritative label"
                        if not deployable
                        else None
                    ),
                    "shadow_margin": shadow_margin,
                    "active_source_top2_competitor": shadow_margin is not None,
                }
            )
            oracle_rows.append(oracle_row)

    write_csv(tables / "expert_gap_decomposition.csv", expert_rows)
    write_csv(tables / "token_gap_decomposition.csv", token_rows)
    write_csv(tables / "gap_oracles.csv", oracle_rows)
    write_csv(
        tables / "cauchy_angle_distribution.csv",
        [
            {"rank": rank, **_quantiles(row["cos_abs_e"] for row in expert_rows if row["rank"] == rank)}
            for rank in RANKS
        ],
    )
    write_csv(
        tables / "cross_expert_cancellation.csv",
        [
            {"rank": rank, **_quantiles(row["G_cancel"] for row in token_rows if row["rank"] == rank)}
            for rank in RANKS
        ],
    )
    write_csv(
        tables / "nonlinear_gap.csv",
        [
            {"rank": rank, **_quantiles(row["abs_curvature_residual"] for row in token_rows if row["rank"] == rank)}
            for rank in RANKS
        ],
    )
    write_csv(
        tables / "backend_gap.csv",
        [
            {"rank": rank, **_quantiles(row["abs_backend_residual"] for row in token_rows if row["rank"] == rank)}
            for rank in RANKS
        ],
    )
    write_csv(
        tables / "gap_diagnosis.csv",
        [
            {
                "rank": rank,
                "diagnosis": diagnosis,
                "count": sum(
                    row["rank"] == rank and row["gap_diagnosis"] == diagnosis
                    for row in token_rows
                ),
            }
            for rank in RANKS
            for diagnosis in sorted({row["gap_diagnosis"] for row in token_rows})
        ],
    )
    write_csv(tables / "soundness_audit.csv", [
        {
            "method": "global_cauchy",
            "rows_checked": len(expert_rows),
            "containment_failures": len(failures),
            "passed": len(failures) == 0,
            "test_split_opened": False,
            "evidence_grade": "nominal_vjp_oracle",
        }
    ])
    write_csv(tables / "failure_reproductions.csv", failures)

    validation_rank64 = [
        row for row in token_rows if row["split"] == "validation" and row["rank"] == 64
    ]
    summary = {
        "status": "complete" if not failures else "soundness_failure",
        "run_id": args.run_id,
        "evidence_grade": "nominal_vjp_oracle_and_nominal_affine_geometry",
        "certificate_claim": False,
        "test_split_opened": False,
        "train_sequences": len({r.sequence_id for r in train_records}),
        "train_tokens": len(train_records),
        "validation_sequences": len({r.sequence_id for r in validation_records}),
        "validation_tokens": len(validation_records),
        "competitor_pairs": len(pairs),
        "unique_experts": len(occurrences_by_expert),
        "expert_rows": len(expert_rows),
        "token_pair_rank_rows": len(token_rows),
        "containment_failures": len(failures),
        "validation_rank64": {
            "G_cs": _quantiles(row["G_cs"] for row in validation_rank64),
            "G_cancel": _quantiles(row["G_cancel"] for row in validation_rank64),
            "G_total": _quantiles(row["G_total"] for row in validation_rank64),
            "abs_curvature_residual": _quantiles(
                row["abs_curvature_residual"] for row in validation_rank64
            ),
            "abs_backend_residual": _quantiles(
                row["abs_backend_residual"] for row in validation_rank64
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out / "summary.json", summary)
    (out / "STATUS.md").write_text(
        "# Gap decomposition status\n\n"
        f"Status: **{summary['status']}**\n\n"
        "Evidence: Grade B/B2 only; no token certificate claim.\n\n"
        f"Containment failures: {len(failures)}\n",
        encoding="utf-8",
    )
    (out / "REPORT.md").write_text(
        "# Signed gap decomposition\n\n"
        "The run used genuine train and validation traces and kept the test split "
        "closed. See `tables/token_gap_decomposition.csv` for unfloored ratios "
        "and signed residuals. This is nominal continuous-surrogate evidence, "
        "not an authoritative token certificate.\n",
        encoding="utf-8",
    )
    return 0 if not failures else 3


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--work-dir", required=True)
    result.add_argument("--source-dir", required=True)
    result.add_argument("--model", required=True)
    result.add_argument("--run-id", default="gap_decomposition_20260730")
    return result


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
