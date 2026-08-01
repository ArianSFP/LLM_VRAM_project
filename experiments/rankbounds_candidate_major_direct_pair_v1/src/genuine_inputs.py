"""Genuine train/validation loading with a hard deployment/audit separation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

import numpy as np

from candidate_major_builder import (
    D,
    MIN_SUBNORMAL,
    V,
    W,
    gamma,
    nonnegative_matmul_upper,
    nonnegative_product_upper,
    signed_matmul_interval,
    signed_matvec_interval,
    up,
)


@dataclass(frozen=True)
class DeploymentToken:
    split: str
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    h0: np.ndarray
    h0_radius: np.ndarray
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    activations: np.ndarray
    base_scores: np.ndarray
    base_error: np.ndarray

    def __post_init__(self) -> None:
        if self.split not in {"validation", "test"}:
            raise ValueError("deployment token split must be validation or test")
        if self.h0.shape != (D,) or self.h0_radius.shape != (D,):
            raise ValueError("h0 geometry mismatch")
        if self.selected_experts.shape != (8,):
            raise ValueError("selected expert geometry mismatch")
        if self.routing_weights.shape != (8,) or self.activations.shape != (8, W):
            raise ValueError("route input geometry mismatch")
        if self.base_scores.shape != (V,) or self.base_error.shape != (V,):
            raise ValueError("base vocabulary score geometry mismatch")


@dataclass(frozen=True)
class AuditToken:
    sequence: str
    position: int
    exact_target: int
    exact_scores: np.ndarray
    exact_score_error: np.ndarray
    exact_margin_from_candidate: np.ndarray


@dataclass(frozen=True)
class GenuineInputs:
    deployment: tuple[DeploymentToken, ...]
    audit: tuple[AuditToken, ...]
    residuals: Mapping[int, np.ndarray]
    expert_rows: tuple[dict[str, Any], ...]
    train_positions_authenticated: int
    validation_positions_authenticated: int
    test_positions_opened: int


def lowest_id_argmax(scores: np.ndarray) -> int:
    values = np.asarray(scores, dtype=np.float64)
    maximum = np.max(values)
    return int(np.flatnonzero(values == maximum)[0])


def add_intervals(
    left_centre: np.ndarray,
    left_radius: np.ndarray,
    right_centre: np.ndarray,
    right_radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    centre = np.asarray(left_centre + right_centre, dtype=np.float64)
    rounding = up(
        np.finfo(np.float64).eps
        * (np.abs(left_centre) + np.abs(right_centre))
        + MIN_SUBNORMAL
    )
    radius = up(np.asarray(left_radius, dtype=np.float64) + np.asarray(right_radius, dtype=np.float64))
    return centre, up(radius + rounding)


def scale_interval(
    centre: np.ndarray,
    radius: np.ndarray,
    coefficient: float,
) -> tuple[np.ndarray, np.ndarray]:
    weight = float(coefficient)
    if not math.isfinite(weight):
        raise ValueError("routing weight is non-finite")
    scaled = np.asarray(weight * centre, dtype=np.float64)
    rounding = up(np.finfo(np.float64).eps * np.abs(scaled) + MIN_SUBNORMAL)
    propagated = nonnegative_product_upper(abs(weight), radius)
    return scaled, up(propagated + rounding)


def score_intervals(
    g: np.ndarray,
    hidden_centre: np.ndarray,
    hidden_radius: np.ndarray,
    *,
    chunk_rows: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    centre_hidden = np.asarray(hidden_centre, dtype=np.float64)
    radius_hidden = np.asarray(hidden_radius, dtype=np.float64)
    if centre_hidden.ndim != 2 or centre_hidden.shape != radius_hidden.shape or centre_hidden.shape[1] != D:
        raise ValueError("hidden interval geometry mismatch")
    count = centre_hidden.shape[0]
    scores = np.empty((V, count), dtype=np.float64)
    errors = np.empty_like(scores)
    for start in range(0, V, chunk_rows):
        stop = min(V, start + chunk_rows)
        rows = np.asarray(g[start:stop], dtype=np.float64)
        centre, rounding = signed_matmul_interval(rows, centre_hidden.T)
        propagation = nonnegative_matmul_upper(np.abs(rows), radius_hidden.T)
        scores[start:stop] = centre
        errors[start:stop] = up(rounding + propagation)
    return scores, errors


def _selected_tokens(all_tokens: Iterable[Any], selection: Iterable[tuple[str, int]]) -> list[Any]:
    lookup = {(str(sequence), int(position)) for sequence, position in selection}
    if len(lookup) == 0:
        raise ValueError("pilot selection is empty")
    chosen = [
        token
        for token in all_tokens
        if token.split == "validation" and (token.sequence_id, int(token.token_position)) in lookup
    ]
    observed = {(token.sequence_id, int(token.token_position)) for token in chosen}
    if observed != lookup or len(chosen) != len(lookup):
        raise RuntimeError(f"pilot selection mismatch: missing={sorted(lookup - observed)}")
    return sorted(chosen, key=lambda token: (token.sequence_id, int(token.token_position)))


def load_genuine_inputs(
    *,
    g: np.ndarray,
    model_path: Path,
    trace_source: Path,
    dual_source: Path,
    selection: Iterable[tuple[str, int]],
) -> GenuineInputs:
    """Load only runtime inputs into DeploymentToken; attach exact audit later."""

    for source in (dual_source / "src", trace_source / "src"):
        text = str(source)
        if text not in sys.path:
            sys.path.insert(0, text)
    from folded_head import load_allowed_train_validation
    from token_certification.model_io import ModelFinalHead

    all_tokens, _ = load_allowed_train_validation(trace_source)
    train_count = sum(token.split == "train" for token in all_tokens)
    validation_count = sum(token.split == "validation" for token in all_tokens)
    if len(all_tokens) != 96 or train_count != 64 or validation_count != 32:
        raise RuntimeError("authenticated train/validation corpus differs from contract")
    if any(token.split == "test" or "_test_" in token.sequence_id for token in all_tokens):
        raise RuntimeError("test token reached candidate-major loader")
    chosen = _selected_tokens(all_tokens, selection)
    count = len(chosen)
    h0 = np.stack(
        [
            np.asarray(token.residual_pre_moe, dtype=np.float64)
            + np.asarray(token.shared_expert_gated, dtype=np.float64)
            for token in chosen
        ]
    )
    h0_radius = np.zeros_like(h0)
    audit_correction = np.zeros_like(h0)
    audit_correction_radius = np.zeros_like(h0)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(chosen):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((token_index, slot))
    residuals: dict[int, np.ndarray] = {}
    expert_rows: list[dict[str, Any]] = []
    with ModelFinalHead.open(model_path) as model:
        down_tensor = model.experts.routed_tensor(39, "down")
        for expert in sorted(occurrences):
            base, residual = model.experts.base_and_residual(39, expert, "down", "high2_centered")
            base = np.ascontiguousarray(base, dtype=np.float64)
            residual = np.ascontiguousarray(residual, dtype=np.float64)
            if base.shape != (D, W) or residual.shape != (D, W):
                raise RuntimeError("final-down split geometry differs from contract")
            with model.experts.expert(down_tensor, expert) as view:
                source = np.asarray(view.dequantize(dtype=np.float64), dtype=np.float64)
            if not np.array_equal(base + residual, source):
                raise RuntimeError(f"expert {expert} base/residual reconstruction failed")
            source_sha = model.experts.expert_sha256(39, expert, "down")
            residuals[expert] = residual
            for token_index, slot in occurrences[expert]:
                token = chosen[token_index]
                x = np.asarray(token.x_down[slot], dtype=np.float64)
                weight = float(token.routing_weights[slot])
                base_centre, base_error = signed_matvec_interval(base, x)
                base_centre, base_error = scale_interval(base_centre, base_error, weight)
                h0[token_index], h0_radius[token_index] = add_intervals(
                    h0[token_index], h0_radius[token_index], base_centre, base_error
                )
                # Audit-only exact residual interval. It is never placed in a
                # DeploymentToken or passed to the bound builder.
                correction_centre, correction_error = signed_matvec_interval(residual, x)
                correction_centre, correction_error = scale_interval(
                    correction_centre, correction_error, weight
                )
                audit_correction[token_index], audit_correction_radius[token_index] = add_intervals(
                    audit_correction[token_index],
                    audit_correction_radius[token_index],
                    correction_centre,
                    correction_error,
                )
            expert_rows.append(
                {
                    "expert": expert,
                    "occurrences": len(occurrences[expert]),
                    "source_tensor_sha256": source_sha,
                    "source_reconstruction_equal": True,
                    "residual_shape": [D, W],
                }
            )
    base_scores, base_error = score_intervals(g, h0, h0_radius)
    full_hidden, full_hidden_radius = add_intervals(
        h0,
        h0_radius,
        audit_correction,
        audit_correction_radius,
    )
    audit_scores, audit_score_error = score_intervals(g, full_hidden, full_hidden_radius)
    deployment: list[DeploymentToken] = []
    audits: list[AuditToken] = []
    for index, token in enumerate(chosen):
        candidate = lowest_id_argmax(base_scores[:, index])
        target = lowest_id_argmax(audit_scores[:, index])
        deployment.append(
            DeploymentToken(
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
        audits.append(
            AuditToken(
                sequence=token.sequence_id,
                position=int(token.token_position),
                exact_target=target,
                exact_scores=np.ascontiguousarray(audit_scores[:, index]),
                exact_score_error=np.ascontiguousarray(audit_score_error[:, index]),
                exact_margin_from_candidate=np.ascontiguousarray(
                    audit_scores[candidate, index] - audit_scores[:, index]
                ),
            )
        )
    return GenuineInputs(
        deployment=tuple(deployment),
        audit=tuple(audits),
        residuals=residuals,
        expert_rows=tuple(expert_rows),
        train_positions_authenticated=train_count,
        validation_positions_authenticated=validation_count,
        test_positions_opened=0,
    )


TEST_SEQUENCE_IDS = (
    "code_test_01",
    "technical_test_01",
    "dialogue_test_01",
    "long_context_test_01",
)


def load_genuine_test_inputs(
    *,
    g: np.ndarray,
    model_path: Path,
    trace_source: Path,
    dual_source: Path,
) -> GenuineInputs:
    """Open the four fixed test shards only after the one-time gate is claimed.

    This function is intentionally not called by any validation entry point.
    It uses an explicit four-sequence allowlist, never enumerates the corpus,
    and returns the same deployment/audit separation as the validation loader.
    """

    for source in (dual_source / "src", trace_source / "src"):
        text = str(source)
        if text not in sys.path:
            sys.path.insert(0, text)
    from folded_head import _audit_output_graph, _token_from_trace
    from token_certification.model_io import ModelFinalHead
    from token_certification.traces import load_raw_final_layer

    trace_root = (
        Path(trace_source)
        / "traces"
        / "pilot_128_q8_contract_20260730"
    ).resolve()
    chosen: list[Any] = []
    seen: set[tuple[str, int]] = set()
    for sequence in TEST_SEQUENCE_IDS:
        path = (trace_root / f"{sequence}__offset_000").resolve()
        if path.parent != trace_root or path.name != f"{sequence}__offset_000":
            raise RuntimeError("fixed test path escaped the authenticated corpus root")
        records = tuple(load_raw_final_layer(path))
        if len(records) != 8 or sorted(int(row.token_position) for row in records) != list(range(8)):
            raise RuntimeError(f"test sequence {sequence} does not contain positions 0..7")
        manifest_sha = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
        if {str(row.trace_manifest_sha256) for row in records} != {manifest_sha}:
            raise RuntimeError(f"test sequence {sequence} manifest binding differs")
        graph = _audit_output_graph(path, sequence)
        if not graph.get("passed"):
            raise RuntimeError(f"test sequence {sequence} output graph audit failed")
        for record in records:
            token = _token_from_trace("test", sequence, record)
            key = (token.sequence_id, int(token.token_position))
            if key in seen:
                raise RuntimeError(f"duplicate test token {key}")
            seen.add(key)
            chosen.append(token)
    if len(chosen) != 32:
        raise RuntimeError("fixed test corpus does not contain 32 positions")

    h0 = np.stack(
        [
            np.asarray(token.residual_pre_moe, dtype=np.float64)
            + np.asarray(token.shared_expert_gated, dtype=np.float64)
            for token in chosen
        ]
    )
    h0_radius = np.zeros_like(h0)
    audit_correction = np.zeros_like(h0)
    audit_correction_radius = np.zeros_like(h0)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(chosen):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((token_index, slot))
    residuals: dict[int, np.ndarray] = {}
    expert_rows: list[dict[str, Any]] = []
    with ModelFinalHead.open(model_path) as model:
        down_tensor = model.experts.routed_tensor(39, "down")
        for expert in sorted(occurrences):
            base, residual = model.experts.base_and_residual(39, expert, "down", "high2_centered")
            base = np.ascontiguousarray(base, dtype=np.float64)
            residual = np.ascontiguousarray(residual, dtype=np.float64)
            if base.shape != (D, W) or residual.shape != (D, W):
                raise RuntimeError("test final-down split geometry differs from contract")
            with model.experts.expert(down_tensor, expert) as view:
                source = np.asarray(view.dequantize(dtype=np.float64), dtype=np.float64)
            if not np.array_equal(base + residual, source):
                raise RuntimeError(f"test expert {expert} base/residual reconstruction failed")
            source_sha = model.experts.expert_sha256(39, expert, "down")
            residuals[expert] = residual
            for token_index, slot in occurrences[expert]:
                token = chosen[token_index]
                x = np.asarray(token.x_down[slot], dtype=np.float64)
                weight = float(token.routing_weights[slot])
                base_centre, base_error = signed_matvec_interval(base, x)
                base_centre, base_error = scale_interval(base_centre, base_error, weight)
                h0[token_index], h0_radius[token_index] = add_intervals(
                    h0[token_index], h0_radius[token_index], base_centre, base_error
                )
                correction_centre, correction_error = signed_matvec_interval(residual, x)
                correction_centre, correction_error = scale_interval(
                    correction_centre, correction_error, weight
                )
                audit_correction[token_index], audit_correction_radius[token_index] = add_intervals(
                    audit_correction[token_index], audit_correction_radius[token_index],
                    correction_centre, correction_error,
                )
            expert_rows.append(
                {
                    "expert": expert,
                    "occurrences": len(occurrences[expert]),
                    "source_tensor_sha256": source_sha,
                    "source_reconstruction_equal": True,
                    "residual_shape": [D, W],
                }
            )
    base_scores, base_error = score_intervals(g, h0, h0_radius)
    full_hidden, full_hidden_radius = add_intervals(
        h0, h0_radius, audit_correction, audit_correction_radius
    )
    audit_scores, audit_score_error = score_intervals(g, full_hidden, full_hidden_radius)
    deployment: list[DeploymentToken] = []
    audits: list[AuditToken] = []
    for index, token in enumerate(chosen):
        candidate = lowest_id_argmax(base_scores[:, index])
        target = lowest_id_argmax(audit_scores[:, index])
        deployment.append(
            DeploymentToken(
                split="test",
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
        audits.append(
            AuditToken(
                sequence=token.sequence_id,
                position=int(token.token_position),
                exact_target=target,
                exact_scores=np.ascontiguousarray(audit_scores[:, index]),
                exact_score_error=np.ascontiguousarray(audit_score_error[:, index]),
                exact_margin_from_candidate=np.ascontiguousarray(
                    audit_scores[candidate, index] - audit_scores[:, index]
                ),
            )
        )
    return GenuineInputs(
        deployment=tuple(deployment),
        audit=tuple(audits),
        residuals=residuals,
        expert_rows=tuple(expert_rows),
        train_positions_authenticated=0,
        validation_positions_authenticated=0,
        test_positions_opened=32,
    )


def audit_margin_interval(audit: AuditToken, candidate: int) -> tuple[np.ndarray, np.ndarray]:
    nominal = np.asarray(audit.exact_margin_from_candidate, dtype=np.float64)
    candidate_score = float(audit.exact_scores[candidate])
    subtraction = up(
        np.finfo(np.float64).eps * (abs(candidate_score) + np.abs(audit.exact_scores))
        + MIN_SUBNORMAL
    )
    radius = up(audit.exact_score_error[candidate] + audit.exact_score_error)
    radius = up(radius + subtraction)
    return np.nextafter(nominal - radius, -np.inf), np.nextafter(nominal + radius, np.inf)
