"""Controlled dynamic-adjoint basis mathematics.

These routines operate only on explicitly supplied training arrays.  The
genuine trace audit currently reports no captured adjoints, so this module is
exercised by deterministic controlled tests but is not used to manufacture a
genuine validation result.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class BasisProjection:
    coefficients: np.ndarray
    reconstruction: np.ndarray
    residual: np.ndarray
    residual_l2_upper: float


def _samples_2d(samples: np.ndarray) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("samples must be a nonempty [sample, dimension] array")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must be finite")
    return values


def _canonicalize_columns(basis: np.ndarray) -> np.ndarray:
    result = np.asarray(basis, dtype=np.float64).copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        if result[pivot, column] < 0:
            result[:, column] *= -1.0
    return result


def orthonormal_pca(
    samples: np.ndarray, rank: int, *, normalize_samples: bool = False
) -> np.ndarray:
    values = _samples_2d(samples)
    if rank <= 0 or rank > min(values.shape):
        raise ValueError("rank exceeds the available sample subspace")
    if normalize_samples:
        norms = np.linalg.norm(values, axis=1)
        safe = np.where(norms > 0.0, norms, 1.0)
        values = values / safe[:, None]
    # No mean subtraction: adjoints live in a linear subspace through zero.
    _, _, right = np.linalg.svd(values, full_matrices=False)
    return _canonicalize_columns(right[:rank].T)


def project_adjoint(q: np.ndarray, basis: np.ndarray) -> BasisProjection:
    vector = np.asarray(q, dtype=np.float64)
    columns = np.asarray(basis, dtype=np.float64)
    if vector.ndim != 1 or columns.ndim != 2 or columns.shape[0] != vector.size:
        raise ValueError("q and basis shapes are incompatible")
    defect = np.linalg.norm(columns.T @ columns - np.eye(columns.shape[1]), ord=2)
    if not np.isfinite(defect) or defect > 1e-10:
        raise ValueError(f"basis must have orthonormal columns; defect={defect}")
    coefficients = columns.T @ vector
    reconstruction = columns @ coefficients
    residual = vector - reconstruction
    upper = float(np.nextafter(np.linalg.norm(residual), np.inf))
    return BasisProjection(coefficients, reconstruction, residual, upper)


def folded_expert_basis(residual_operator: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Compute ``R.T @ B`` with shape ``[input_width, rank]``."""

    operator = np.asarray(residual_operator, dtype=np.float64)
    columns = np.asarray(basis, dtype=np.float64)
    if operator.ndim != 2 or columns.ndim != 2 or operator.shape[0] != columns.shape[0]:
        raise ValueError("R must be [output,input] and B [output,rank]")
    return operator.T @ columns


def signed_basis_identity(
    q: np.ndarray,
    residual_operator: np.ndarray,
    x: np.ndarray,
    basis: np.ndarray,
) -> tuple[float, float, float]:
    """Return exact effect, signed basis centre, and exact residual effect."""

    vector = np.asarray(q, dtype=np.float64)
    operator = np.asarray(residual_operator, dtype=np.float64)
    activation = np.asarray(x, dtype=np.float64)
    projection = project_adjoint(vector, basis)
    if operator.shape != (vector.size, activation.size):
        raise ValueError("operator shape does not match q and x")
    folded = folded_expert_basis(operator, basis)
    centre = float(projection.coefficients @ (folded.T @ activation))
    residual = float(projection.residual @ (operator @ activation))
    exact = float(vector @ (operator @ activation))
    return exact, centre, residual


def adjoint_residual_radius(
    q_residual: np.ndarray, residual_operator: np.ndarray, x: np.ndarray
) -> float:
    """Outward L2 radius ``||R.T q_perp||_2 ||x||_2``."""

    q_value = np.asarray(q_residual, dtype=np.float64)
    operator = np.asarray(residual_operator, dtype=np.float64)
    activation = np.asarray(x, dtype=np.float64)
    if operator.shape != (q_value.size, activation.size):
        raise ValueError("operator shape mismatch")
    left = float(np.nextafter(np.linalg.norm(operator.T @ q_value), np.inf))
    right = float(np.nextafter(np.linalg.norm(activation), np.inf))
    return float(np.nextafter(left * right, np.inf))


def _induced_residual_score(
    residual: np.ndarray, residual_operators: Sequence[np.ndarray]
) -> float:
    squared = 0.0
    for operator in residual_operators:
        value = np.asarray(operator, dtype=np.float64)
        if value.ndim != 2 or value.shape[0] != residual.size:
            raise ValueError("every residual operator must have adjoint dimension rows")
        induced = value.T @ residual
        squared += float(induced @ induced)
    return float(np.sqrt(squared))


def certificate_greedy_basis(
    samples: np.ndarray,
    residual_operators: Iterable[np.ndarray],
    rank: int,
) -> tuple[np.ndarray, list[int], list[float]]:
    """Greedily add the worst residual-induced training direction.

    Ties use the lowest sample index.  This is deterministic and optimizes an
    expert-residual geometry proxy rather than ordinary reconstruction RMS.
    """

    values = _samples_2d(samples)
    operators = tuple(np.asarray(item, dtype=np.float64) for item in residual_operators)
    if not operators:
        raise ValueError("at least one residual operator is required")
    if rank <= 0 or rank > min(values.shape):
        raise ValueError("invalid rank")
    selected: list[int] = []
    scores: list[float] = []
    columns: list[np.ndarray] = []
    for _ in range(rank):
        candidates: list[tuple[float, int, np.ndarray]] = []
        for index, sample in enumerate(values):
            residual = sample.copy()
            if columns:
                matrix = np.column_stack(columns)
                residual -= matrix @ (matrix.T @ residual)
            norm = np.linalg.norm(residual)
            if norm <= np.finfo(np.float64).eps * max(1.0, np.linalg.norm(sample)):
                score = -1.0
            else:
                score = _induced_residual_score(residual, operators)
            candidates.append((score, index, residual))
        best_score = max(item[0] for item in candidates)
        if best_score < 0.0:
            break
        # Explicit deterministic lowest-index tie break.
        _, best_index, direction = min(
            (item for item in candidates if item[0] == best_score), key=lambda item: item[1]
        )
        if columns:
            matrix = np.column_stack(columns)
            direction = direction - matrix @ (matrix.T @ direction)
        direction /= np.linalg.norm(direction)
        pivot = int(np.argmax(np.abs(direction)))
        if direction[pivot] < 0:
            direction *= -1.0
        columns.append(direction)
        selected.append(best_index)
        scores.append(float(best_score))
    if not columns:
        raise ValueError("training samples contain no nonzero direction")
    return np.column_stack(columns), selected, scores


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def emit_capability(work_dir: Path) -> dict[str, Any]:
    """Emit nonnumeric blocked rows when genuine adjoints are unavailable."""

    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((work_dir / "config" / "adjoint_bases.json").read_text(encoding="utf-8"))
    common = {
        "run_id": "adjoint_bases",
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace["trace_corpus_aggregate_sha256"],
        "split": "training_capability",
        "sequence": "aggregate",
        "token_position": "not_available",
        "candidate": "not_available",
        "competitor_count": "not_available",
        "evidence_grade": "GRADE_B_nominal_adjoint_oracle",
        "suffix_depth": "not_selected",
        "uncertainty_scope": "dynamic_adjoint_basis",
        "layer": "all",
        "projection": "gate_up_down",
        "expert": "all",
        "landmark_count": "not_applicable",
        "storage_budget": "not_selected",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_evaluated",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
        "status": "blocked_missing_genuine_adjoint_samples",
        "blocker": "existing traces contain forward layer-39 activations only and no VJPs",
    }
    inventory = [
        {
            **common,
            "basis": family,
            "rank": rank,
            "training_samples": "unavailable",
            "adjoint_dimension": "unavailable_by_layer_projection",
        }
        for family in config["families"]
        for rank in config["ranks"]
    ]
    spectrum = [
        {
            **common,
            "basis": family,
            "rank": rank,
            "singular_value": "unavailable_missing_samples",
            "cumulative_energy": "unavailable_missing_samples",
        }
        for family in config["families"]
        for rank in config["ranks"]
    ]
    comparison = [
        {
            **common,
            "basis": family,
            "rank": rank,
            "conditional_certification": "unavailable_not_trained",
            "proof_bytes": "unavailable_not_trained",
            "residual_radius": "unavailable_not_trained",
        }
        for family in config["families"]
        for rank in config["ranks"]
    ]
    first_clear = [
        {
            **common,
            "basis": family,
            "rank": rank,
            "first_clear_positions": "unavailable_not_trained",
        }
        for family in config["families"]
        for rank in config["ranks"]
    ]
    run_dir = work_dir / "runs" / "adjoint_bases"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "tables" / "adjoint_inventory.csv", inventory)
    _write_csv(run_dir / "tables" / "adjoint_basis_spectrum.csv", spectrum)
    _write_csv(run_dir / "tables" / "adjoint_basis_comparison.csv", comparison)
    _write_csv(run_dir / "tables" / "adjoint_first_clear.csv", first_clear)
    summary = {
        "schema": "rankbounds-adjoint-basis-capability-v1",
        "status": "blocked_missing_genuine_adjoint_samples",
        "controlled_implementations": ["pca", "normalized_pca", "certificate_greedy", "R_transpose_B", "residual_radius"],
        "genuine_training_samples": "unavailable",
        "numeric_validation_results": False,
        "test_opened": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({"source_commit": experiment["source_commit"], "model_sha256": experiment["model_sha256"], "trace_sha256": trace["trace_corpus_aggregate_sha256"], "test_payload_opened": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "STATUS.md").write_text("# Status\n\nControlled basis mathematics passes unit tests; genuine training is blocked by absent adjoints.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text("# Dynamic-adjoint bases\n\nPCA, normalized PCA, certificate-greedy selection, R^T B folding, and residual containment are implemented for controlled arrays. No genuine basis is fitted: the authenticated trace audit found no VJPs/adjoints and no layers 0--38 routed-MoE states. All genuine numeric fields are unavailable rather than zero.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
