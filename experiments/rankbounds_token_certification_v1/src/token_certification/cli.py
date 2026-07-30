"""Command-line entry points for isolated Level-2/Level-3 offline runs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np

from backend_contract import reconstruct_dynamic_q8_0_x86
from .basis import BASIS_METHODS, BasisTrainingResult, train_basis
from .final_down import (
    BackendEnvelope,
    FinalDownToken,
    RANK_SCHEDULE,
    SoundnessError,
    certify_final_down_token,
    nominal_final_down_vjp,
)
from .intervals import streamed_row_norms
from .model_io import (
    AUTHORITATIVE_SHA256,
    ModelFinalHead,
    require_verified_model,
)
from .traces import FinalLayerTraceRecord, load_raw_final_layer, load_v2_final_layer


WORK_DIR = Path(__file__).resolve().parents[2]
REPOSITORY = WORK_DIR.parents[1]
DEFAULT_MODEL = REPOSITORY / "Qwen3.6-35B-A3B-Q8_0.gguf"
DEFAULT_VERIFICATION = WORK_DIR / "provenance" / "model_verification.json"


def _inside_work(path: Path) -> bool:
    try:
        path.resolve().relative_to(WORK_DIR.resolve())
        return True
    except ValueError:
        return False


def _require_output(path: Path) -> Path:
    resolved = path.resolve()
    if not _inside_work(resolved):
        raise ValueError(f"all outputs must remain under WORK_DIR: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _load_trace(path: str) -> tuple[FinalLayerTraceRecord, ...]:
    source = Path(path).resolve()
    if source.is_dir():
        return load_raw_final_layer(source)
    if source.name == "manifest.json":
        return load_v2_final_layer(source)
    raise ValueError(f"trace must be a raw directory or v2 manifest: {source}")


def _load_traces(paths: Iterable[str]) -> tuple[FinalLayerTraceRecord, ...]:
    records: list[FinalLayerTraceRecord] = []
    keys: set[tuple[str, int]] = set()
    for path in paths:
        for record in _load_trace(path):
            key = (record.sequence_id, record.token_position)
            if key in keys:
                raise ValueError(f"duplicate trace token {key}")
            keys.add(key)
            records.append(record)
    return tuple(records)


def _contract_value(value: Any, root: Path) -> Any:
    if isinstance(value, str) and value.endswith(".npy"):
        path = (root / value).resolve() if not Path(value).is_absolute() else Path(value)
        return np.load(path, allow_pickle=False)
    return value


def _load_backend_contract(path: str | None) -> BackendEnvelope:
    if path is None:
        return BackendEnvelope("missing", "no backend contract supplied")
    contract_path = Path(path).resolve()
    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    kind = str(raw.get("kind", "missing"))
    if kind == "analytical" and raw.get("terms_analytically_proved") is not True:
        raise ValueError(
            "analytical backend contract must assert terms_analytically_proved=true"
        )
    if kind == "empirical_capture" and not raw.get(
        "calibration_sequences_disjoint_from_eval", False
    ):
        raise ValueError(
            "empirical backend envelope must declare disjoint calibration sequences"
        )
    if kind == "real_arithmetic_control":
        raise ValueError("real_arithmetic_control is reserved for unit tests")
    if raw.get("rmsnorm_contract_proved", False) or raw.get(
        "unembedding_contract_proved", False
    ):
        raise ValueError(
            "this build has no pinned F32 RMSNorm or dynamic-Q8 output-head "
            "contract; whole-token authorization is intentionally disabled"
        )
    return BackendEnvelope(
        kind=kind,  # type: ignore[arg-type]
        provenance=str(raw.get("provenance", contract_path)),
        down_coordinate=_contract_value(
            raw.get("down_coordinate", 0.0), contract_path.parent
        ),
        aggregate_coordinate=_contract_value(
            raw.get("aggregate_coordinate", 0.0), contract_path.parent
        ),
        rmsnorm_l2=float(raw.get("rmsnorm_l2", 0.0)),
        rmsnorm_coordinate=_contract_value(
            raw.get("rmsnorm_coordinate", 0.0), contract_path.parent
        ),
        unembedding_margin=_contract_value(
            raw.get("unembedding_margin", 0.0), contract_path.parent
        ),
        aggregate_contract_proved=bool(
            raw.get("aggregate_contract_proved", False)
        ),
        residual_add_contract_proved=bool(
            raw.get("residual_add_contract_proved", False)
        ),
        rmsnorm_contract_proved=False,
        unembedding_contract_proved=False,
    )


def _residual_covariance(
    model: ModelFinalHead,
    records: Sequence[FinalLayerTraceRecord],
    codec: str,
) -> np.ndarray:
    experts = sorted(
        {
            int(expert)
            for record in records
            for expert in record.selected_experts
        }
    )
    covariance = np.zeros((512, 512), dtype=np.float64)
    for expert in experts:
        _base, residual = model.experts.base_and_residual(
            39, expert, "down", codec
        )
        covariance += residual.T @ residual
    return covariance


def _train_basis(
    model: ModelFinalHead,
    records: Sequence[FinalLayerTraceRecord],
    *,
    method: str,
    rank: int,
    codec: str,
    seed: int,
) -> BasisTrainingResult:
    if rank == 0:
        # A declared training sequence is still retained in provenance when
        # available. A zero-rank smoke may have no training records.
        sequences = (
            tuple(sorted({record.sequence_id for record in records}))
            if records
            else ("zero_rank_no_training",)
        )
        activations = (
            np.concatenate(
                [
                    np.stack(
                        [
                            reconstruct_dynamic_q8_0_x86(value).values_float64
                            for value in record.x_down
                        ]
                    )
                    for record in records
                ],
                axis=0,
            )
            if records
            else np.zeros((1, 512), dtype=np.float64)
        )
        return train_basis(
            method,
            0,
            activations,
            training_sequences=sequences,
            random_seed=seed,
        )
    if not records:
        raise ValueError("nonzero rank requires --train-trace")
    activations = np.concatenate(
        [
            np.stack(
                [
                    reconstruct_dynamic_q8_0_x86(value).values_float64
                    for value in record.x_down
                ]
            )
            for record in records
        ],
        axis=0,
    )
    sequences = tuple(sorted({record.sequence_id for record in records}))
    covariance = None
    if method in {"residual_svd", "joint_greedy", "certificate_greedy"}:
        covariance = _residual_covariance(model, records, codec)
    if method in {"dual_pca", "primal_dual_pca", "certificate_greedy"}:
        return BasisTrainingResult(
            method=method,
            requested_rank=rank,
            supported_rank=0,
            available=False,
            reason=(
                "CLI dual collection requires enriched multi-sequence training "
                "and batched base-shadow logits; use train_basis with explicitly "
                "constructed shadow-candidate R.T@a vectors"
            ),
            basis=np.empty((512, 0)),
            training_sequences=sequences,
            training_samples=activations.shape[0],
            basis_sha256=None,
        )
    return train_basis(
        method,
        rank,
        activations,
        training_sequences=sequences,
        residual_covariance=covariance,
        random_seed=seed,
    )


def _row_norm_cache(
    model: ModelFinalHead, output: Path, *, chunk_rows: int
) -> np.ndarray:
    path = output / "unembedding_row_norms.f64.npy"
    if path.is_file():
        values = np.load(path, allow_pickle=False)
        if values.shape != (model.unembedding.shape[0],):
            raise ValueError("cached unembedding row norms have wrong shape")
        return np.asarray(values, dtype=np.float64)
    values = streamed_row_norms(model.unembedding, chunk_rows=chunk_rows)
    np.save(path, values, allow_pickle=False)
    return values


def _common_row(
    args: argparse.Namespace,
    trace: FinalLayerTraceRecord,
    rank: int,
    evidence_grade: str | None,
) -> dict[str, Any]:
    precision_name = {
        64: "float64",
        32: "float32",
        16: "int16_row_scaled",
        8: "int8_row_scaled",
        4: "int4_row_scaled",
    }.get(int(args.coefficient_precision), f"{args.coefficient_precision}_bit")
    return {
        "run_id": args.run_id,
        "model_sha": AUTHORITATIVE_SHA256,
        # This authenticated manifest binds every raw payload, including the
        # separately stored full logits used for labels and margins.
        "trace_sha": trace.trace_manifest_sha256,
        "split": args.split,
        "evidence_grade": evidence_grade or "not_certificate_missing_contract",
        "candidate_source": (
            "q8fp2_progressive_rank_dequantized_q8_real_head_shadow"
        ),
        "suffix_depth": 1,
        "approximation_scope": "final_selected_expert_down_only",
        "codec": args.codec,
        "basis": args.basis_method,
        "rank": rank,
        "coefficient_precision": precision_name,
        "competitor_K": args.competitor_k,
        "target_dtype": "authoritative_q8_backend_f32_output",
        "sequence_id": trace.sequence_id,
        "token_position": trace.token_position,
        "prompt_domain": trace.prompt_domain,
    }


def _resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: _jsonable(value)
        for key, value in vars(args).items()
        if key != "handler"
    }


def _prepare(args: argparse.Namespace) -> tuple[
    Path,
    tuple[FinalLayerTraceRecord, ...],
    tuple[FinalLayerTraceRecord, ...],
    BackendEnvelope,
]:
    output = _require_output(args.output)
    require_verified_model(args.model, args.verification)
    train = _load_traces(args.train_trace)
    evaluate = _load_traces(args.eval_trace)
    train_sequences = {record.sequence_id for record in train}
    eval_sequences = {record.sequence_id for record in evaluate}
    overlap = train_sequences & eval_sequences
    if overlap and args.split not in {"smoke", "correctness_only"}:
        raise ValueError(
            f"whole-sequence split violation between train/eval: {sorted(overlap)}"
        )
    backend = _load_backend_contract(args.backend_contract)
    _write_json(output / "resolved_config.json", _resolved_config(args))
    return output, train, evaluate, backend


def command_final_down(args: argparse.Namespace) -> int:
    output, train, evaluate, backend = _prepare(args)
    if not evaluate:
        raise ValueError("at least one --eval-trace is required")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ModelFinalHead.open(args.model) as model:
        maximum_rank = max(args.ranks)
        training = _train_basis(
            model,
            train,
            method=args.basis_method,
            rank=maximum_rank,
            codec=args.codec,
            seed=args.seed,
        )
        _write_json(output / "basis_training.json", asdict(training))
        if not training.available:
            _write_json(
                output / "summary.json",
                {
                    "status": "blocked",
                    "blocker": training.reason,
                    "evidence_grade": None,
                },
            )
            return 2
        need_head = any(record.level3_available for record in evaluate)
        row_norms = (
            _row_norm_cache(model, output, chunk_rows=args.chunk_rows)
            if need_head
            else None
        )
        for trace in evaluate:
            token = FinalDownToken.from_trace(trace)
            for rank in args.ranks:
                basis = training.basis[:, :rank]
                try:
                    result = certify_final_down_token(
                        token,
                        model,
                        basis,
                        basis_method=args.basis_method,
                        codec=args.codec,
                        coefficient_precision=args.coefficient_precision,
                        competitor_k=args.competitor_k,
                        backend=backend,
                        unembedding_row_norms=row_norms,
                        chunk_rows=args.chunk_rows,
                        fail_closed=True,
                    )
                except SoundnessError as exc:
                    failure = {
                        **_common_row(args, trace, rank, backend.evidence_grade),
                        "failure": str(exc),
                    }
                    failures.append(failure)
                    _write_json(output / "failures.json", failures)
                    raise
                row = _common_row(args, trace, rank, result.evidence_grade)
                row.update(
                    {
                        "certificate_authorized": result.certificate_authorized,
                        "authorization_reason": result.authorization_reason,
                        "exact_target_token": result.exact_target_token,
                        "shadow_candidate": (
                            result.l2_certificate.candidate
                            if result.l2_certificate
                            else None
                        ),
                        "candidate_correct": (
                            result.l2_certificate.candidate
                            == result.exact_target_token
                            if result.l2_certificate
                            and result.exact_target_token is not None
                            else None
                        ),
                        "l2_certified": (
                            result.certificate_authorized
                            and bool(result.l2_certificate.certified)
                            if result.l2_certificate
                            else False
                        ),
                        "coordinate_certified": (
                            result.certificate_authorized
                            and bool(result.coordinate_certificate.certified)
                            if result.coordinate_certificate
                            else False
                        ),
                        "l2_certificate_slack": (
                            result.l2_certificate.certificate_slack
                            if result.l2_certificate
                            else None
                        ),
                        "coordinate_certificate_slack": (
                            result.coordinate_certificate.certificate_slack
                            if result.coordinate_certificate
                            else None
                        ),
                        "false_certificate": (
                            result.soundness.l2_false_certificate
                            or result.soundness.coordinate_false_certificate
                        ),
                        "soundness_passed": result.soundness.passed,
                        "coefficient_bytes": result.coefficient_bytes,
                        "basis_bytes": result.basis_bytes,
                        "hidden_l2_radius": result.final_hidden_l2_radius,
                        "normalized_l2_radius": result.normalized_l2_radius,
                        "projection_backend_bitwise_match_all": all(
                            state.predicted_backend_bitwise_match is not False
                            for state in result.expert_states
                        ),
                        "projection_backend_discrepancy_contained_all": all(
                            state.backend_discrepancy_contained is not False
                            for state in result.expert_states
                        ),
                        "raw_to_effective_activation_l2_max": max(
                            state.raw_to_effective_activation_l2
                            for state in result.expert_states
                        ),
                        **{
                            f"{name}_l2": value
                            for name, value in result.bound_component_l2.items()
                        },
                    }
                )
                rows.append(row)
    _write_csv(output / "token_certification_by_rank.csv", rows)
    _write_csv(output / "soundness_audit.csv", rows)
    _write_csv(output / "failure_reproductions.csv", failures)
    summary = {
        "status": "complete",
        "run_id": args.run_id,
        "records": len(rows),
        "genuine_sequences": len({row["sequence_id"] for row in rows}),
        "genuine_tokens": len(
            {(row["sequence_id"], row["token_position"]) for row in rows}
        ),
        "authorized_certificates": sum(bool(row["l2_certified"]) for row in rows),
        "false_certificates": sum(bool(row["false_certificate"]) for row in rows),
        "all_soundness_passed": all(bool(row["soundness_passed"]) for row in rows),
        "evidence_grade": (
            next(iter({row["evidence_grade"] for row in rows}))
            if len({row["evidence_grade"] for row in rows}) == 1
            else "mixed_explicitly_row_labelled"
        ),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output / "summary.json", summary)
    return 0


def command_empirical(args: argparse.Namespace) -> int:
    """Emit Grade-A candidate agreement rows from the leak-free shadow graph."""

    output, train, evaluate, backend = _prepare(args)
    if not evaluate:
        raise ValueError("at least one --eval-trace is required")
    rows: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    with ModelFinalHead.open(args.model) as model:
        maximum_rank = max(args.ranks)
        training = _train_basis(
            model,
            train,
            method=args.basis_method,
            rank=maximum_rank,
            codec=args.codec,
            seed=args.seed,
        )
        _write_json(output / "basis_training.json", asdict(training))
        if not training.available:
            _write_json(
                output / "summary.json",
                {
                    "status": "blocked",
                    "blocker": training.reason,
                    "evidence_grade": "empirical_shadow_agreement",
                    "certificate_claim": False,
                },
            )
            return 2
        for trace in evaluate:
            if not trace.level3_available:
                blocked.append(
                    {
                        "sequence_id": trace.sequence_id,
                        "token_position": trace.token_position,
                        "blocker": (
                            "empirical shadow logits require attn_residual, "
                            "shared_gated, l_out, result_norm, and full logits"
                        ),
                    }
                )
                continue
            token = FinalDownToken.from_trace(trace)
            for rank in args.ranks:
                started = time.perf_counter()
                result = certify_final_down_token(
                    token,
                    model,
                    training.basis[:, :rank],
                    basis_method=args.basis_method,
                    codec=args.codec,
                    coefficient_precision=args.coefficient_precision,
                    competitor_k=args.competitor_k,
                    backend=backend,
                    chunk_rows=args.chunk_rows,
                    fail_closed=False,
                    compute_vocabulary_certificates=False,
                )
                elapsed = time.perf_counter() - started
                if (
                    result.shadow_logits is None
                    or result.exact_target_token is None
                    or trace.exact_logits is None
                ):
                    raise AssertionError(
                        "enriched empirical record failed to produce logits"
                    )
                shadow = np.asarray(result.shadow_logits, dtype=np.float64)
                exact = np.asarray(trace.exact_logits, dtype=np.float64)
                token_ids = np.arange(shadow.size, dtype=np.int64)
                shadow_order = np.lexsort((token_ids, -shadow))
                candidate = int(shadow_order[0])
                runner_up = int(shadow_order[1])
                target_rank_matches = np.flatnonzero(
                    shadow_order == int(result.exact_target_token)
                )
                if target_rank_matches.size != 1:
                    raise AssertionError(
                        "exact target must occur exactly once in shadow order"
                    )
                exact_target_shadow_rank = int(target_rank_matches[0]) + 1
                exact_order = np.lexsort((token_ids, -exact))
                exact_runner_up = int(exact_order[1])
                shadow_margins = shadow[candidate] - shadow
                exact_margins = exact[candidate] - exact
                margin_errors = np.abs(exact_margins - shadow_margins)
                margin_errors[candidate] = -np.inf
                worst_competitor = int(np.argmax(margin_errors))
                row = _common_row(
                    args, trace, rank, "empirical_shadow_agreement"
                )
                row.update(
                    {
                        "exact_target_token": result.exact_target_token,
                        "shadow_candidate": candidate,
                        "candidate_correct": (
                            candidate == result.exact_target_token
                        ),
                        "exact_target_shadow_rank": exact_target_shadow_rank,
                        "target_in_shadow_top2": (
                            exact_target_shadow_rank <= 2
                        ),
                        "target_in_shadow_top4": (
                            exact_target_shadow_rank <= 4
                        ),
                        "target_in_shadow_top8": (
                            exact_target_shadow_rank <= 8
                        ),
                        "target_in_shadow_top16": (
                            exact_target_shadow_rank <= 16
                        ),
                        "target_in_shadow_top32": (
                            exact_target_shadow_rank <= 32
                        ),
                        "target_in_shadow_top64": (
                            exact_target_shadow_rank <= 64
                        ),
                        "target_in_shadow_top128": (
                            exact_target_shadow_rank <= 128
                        ),
                        "shadow_top2_competitor": runner_up,
                        "shadow_top2_margin": float(
                            shadow[candidate] - shadow[runner_up]
                        ),
                        "exact_top1_top2_margin": float(
                            exact[result.exact_target_token]
                            - exact[exact_runner_up]
                        ),
                        "worst_margin_error_competitor": worst_competitor,
                        "exact_candidate_vs_worst_margin_error": float(
                            margin_errors[worst_competitor]
                        ),
                        "exact_candidate_margin_at_worst_error": float(
                            exact_margins[worst_competitor]
                        ),
                        "shadow_candidate_margin_at_worst_error": float(
                            shadow_margins[worst_competitor]
                        ),
                        "coefficient_bytes": result.coefficient_bytes,
                        "basis_bytes": result.basis_bytes,
                        "rank_bytes": (
                            result.coefficient_bytes + result.basis_bytes
                        ),
                        "rank_compute_seconds": elapsed,
                        "shadow_head_arithmetic": (
                            "dequantized_Q8_0_weights_float64_matvec"
                        ),
                        "router_mode": "exact_route_held_fixed_by_scope",
                        # This final-down-only shadow does not recompute the
                        # router. Holding the authoritative route fixed is a
                        # scope condition, not a measured agreement result.
                        "router_agreement": None,
                        "final_hidden_error_l2": (
                            float(np.linalg.norm(
                                np.asarray(
                                    trace.final_residual_exact,
                                    dtype=np.float64,
                                )
                                - np.asarray(
                                    result.final_hidden_centre,
                                    dtype=np.float64,
                                )
                            ))
                            if trace.final_residual_exact is not None
                            and result.final_hidden_centre is not None
                            else None
                        ),
                        "projection_backend_bitwise_match_all": all(
                            state.predicted_backend_bitwise_match is not False
                            for state in result.expert_states
                        ),
                        "raw_to_effective_activation_l2_max": max(
                            state.raw_to_effective_activation_l2
                            for state in result.expert_states
                        ),
                    }
                )
                rows.append(row)
    _write_csv(output / "candidate_agreement.csv", rows)
    _write_csv(output / "blocked_records.csv", blocked)
    _write_json(
        output / "summary.json",
        {
            "status": "complete" if rows else "blocked",
            "run_id": args.run_id,
            "records": len(rows),
            "tokens": len(
                {
                    (row["sequence_id"], row["token_position"])
                    for row in rows
                }
            ),
            "sequences": len({row["sequence_id"] for row in rows}),
            "candidate_correct": sum(
                bool(row["candidate_correct"]) for row in rows
            ),
            "agreement_rate": (
                sum(bool(row["candidate_correct"]) for row in rows) / len(rows)
                if rows
                else None
            ),
            "evidence_grade": "empirical_shadow_agreement",
            "certificate_claim": False,
            "blocked_tokens": len(blocked),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return 0 if rows else 2


def command_nominal(args: argparse.Namespace) -> int:
    output, train, evaluate, backend = _prepare(args)
    if not evaluate:
        raise ValueError("at least one --eval-trace is required")
    rows: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    with ModelFinalHead.open(args.model) as model:
        maximum_rank = max(args.ranks)
        training = _train_basis(
            model,
            train,
            method=args.basis_method,
            rank=maximum_rank,
            codec=args.codec,
            seed=args.seed,
        )
        _write_json(output / "basis_training.json", asdict(training))
        if not training.available:
            _write_json(
                output / "summary.json",
                {"status": "blocked", "blocker": training.reason},
            )
            return 2
        for trace in evaluate:
            if not trace.level3_available:
                blocked.append(
                    {
                        "sequence_id": trace.sequence_id,
                        "token_position": trace.token_position,
                        "blocker": "missing final residual/result_norm/full logits",
                    }
                )
                continue
            token = FinalDownToken.from_trace(trace)
            for rank in args.ranks:
                records = nominal_final_down_vjp(
                    token,
                    model,
                    training.basis[:, :rank],
                    basis_method=args.basis_method,
                    codec=args.codec,
                    coefficient_precision=args.coefficient_precision,
                    competitors=(),
                    competitor_count=args.competitor_k,
                    backend=backend,
                    chunk_rows=args.chunk_rows,
                )
                for record in records:
                    row = _common_row(
                        args, trace, rank, "nominal_vjp_oracle"
                    )
                    row.update(asdict(record))
                    row["vjp_target_contract"] = (
                        "continuous_float64_rmsnorm_plus_"
                        "dequantized_q8_real_unembedding_surrogate"
                    )
                    rows.append(row)
    _write_csv(output / "nominal_vjp_oracle.csv", rows)
    _write_csv(output / "blocked_records.csv", blocked)
    _write_json(
        output / "summary.json",
        {
            "status": "complete" if rows else "blocked",
            "records": len(rows),
            "blocked_tokens": len(blocked),
            "evidence_grade": "nominal_vjp_oracle",
            "certificate_claim": False,
            "vjp_target_contract": (
                "continuous_float64_rmsnorm_plus_"
                "dequantized_q8_real_unembedding_surrogate"
            ),
            "authoritative_backend_vjp": False,
        },
    )
    return 0 if rows else 2


def command_inspect(args: argparse.Namespace) -> int:
    output = _require_output(args.output)
    records = _load_traces(args.eval_trace)
    rows = []
    for record in records:
        rows.append(
            {
                "sequence_id": record.sequence_id,
                "token_position": record.token_position,
                "prompt_domain": record.prompt_domain,
                **record.coverage(),
                "exact_target_token": record.exact_target_token,
                "trace_manifest_sha256": record.trace_manifest_sha256,
                "trace_payload_sha256": record.trace_payload_sha256,
            }
        )
    _write_csv(output / "trace_coverage.csv", rows)
    _write_json(
        output / "summary.json",
        {
            "status": "complete",
            "sequences": len({row["sequence_id"] for row in rows}),
            "tokens": len(rows),
            "level2_tokens": sum(bool(row["exact_down_outputs"]) for row in rows),
            "level3_tokens": sum(
                bool(row["final_residual_exact"] and row["exact_full_logits"])
                for row in rows
            ),
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="token-certification")
    subcommands = parser.add_subparsers(dest="command", required=True)

    inspect = subcommands.add_parser("inspect")
    inspect.add_argument("--eval-trace", action="append", required=True)
    inspect.add_argument("--output", type=Path, required=True)
    inspect.set_defaults(handler=command_inspect)

    for name, handler in (
        ("empirical", command_empirical),
        ("final-down", command_final_down),
        ("nominal", command_nominal),
    ):
        command = subcommands.add_parser(name)
        command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        command.add_argument(
            "--verification", type=Path, default=DEFAULT_VERIFICATION
        )
        command.add_argument("--train-trace", action="append", default=[])
        command.add_argument("--eval-trace", action="append", required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument(
            "--split",
            default="correctness_only",
            choices=("train", "validation", "test", "smoke", "correctness_only"),
        )
        command.add_argument(
            "--basis-method", choices=BASIS_METHODS, default="activation_pca"
        )
        command.add_argument(
            "--ranks",
            type=int,
            nargs="+",
            default=list(RANK_SCHEDULE),
        )
        command.add_argument("--codec", default="high2_centered")
        command.add_argument(
            "--coefficient-precision",
            type=int,
            choices=(4, 8, 16, 32, 64),
            default=16,
        )
        command.add_argument("--competitor-k", type=int, default=32)
        command.add_argument("--backend-contract")
        command.add_argument("--seed", type=int, default=20260730)
        command.add_argument("--chunk-rows", type=int, default=4096)
        command.set_defaults(handler=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
