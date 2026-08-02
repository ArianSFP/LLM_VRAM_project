"""Deterministic signed adjoint landmarks with fail-closed residual bounds."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .adjoint_bases import adjoint_residual_radius


@dataclass(frozen=True)
class LandmarkDecomposition:
    landmark_index: int
    landmark: np.ndarray
    residual: np.ndarray


def _points(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
        raise ValueError("landmark samples must be nonempty and two-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError("landmark samples must be finite")
    return result


def farthest_first(samples: np.ndarray, count: int) -> tuple[np.ndarray, list[int]]:
    values = _points(samples)
    if count <= 0 or count > values.shape[0]:
        raise ValueError("invalid landmark count")
    norms = np.sum(values * values, axis=1)
    first = int(np.argmax(norms))  # np.argmax provides lowest-index tie break.
    selected = [first]
    distances = np.sum((values - values[first]) ** 2, axis=1)
    while len(selected) < count:
        distances[np.asarray(selected, dtype=np.int64)] = -1.0
        next_index = int(np.argmax(distances))
        selected.append(next_index)
        candidate = np.sum((values - values[next_index]) ** 2, axis=1)
        distances = np.minimum(distances, candidate)
    return values[np.asarray(selected)].copy(), selected


def residual_induced_distances(
    queries: np.ndarray, landmarks: np.ndarray, residual_operators: Iterable[np.ndarray]
) -> np.ndarray:
    q_values = _points(queries)
    c_values = _points(landmarks)
    if q_values.shape[1] != c_values.shape[1]:
        raise ValueError("query and landmark dimensions differ")
    operators = tuple(np.asarray(item, dtype=np.float64) for item in residual_operators)
    if not operators:
        raise ValueError("at least one residual operator is required")
    distances = np.zeros((q_values.shape[0], c_values.shape[0]), dtype=np.float64)
    for operator in operators:
        if operator.ndim != 2 or operator.shape[0] != q_values.shape[1]:
            raise ValueError("residual operator output dimension mismatch")
        q_folded = q_values @ operator
        c_folded = c_values @ operator
        distances += np.sum((q_folded[:, None, :] - c_folded[None, :, :]) ** 2, axis=2)
    return np.sqrt(distances)


def assign_landmark(
    q: np.ndarray,
    landmarks: np.ndarray,
    *,
    residual_operators: Iterable[np.ndarray] | None = None,
) -> LandmarkDecomposition:
    vector = np.asarray(q, dtype=np.float64)
    values = _points(landmarks)
    if vector.ndim != 1 or vector.size != values.shape[1]:
        raise ValueError("q dimension does not match landmarks")
    if residual_operators is None:
        distances = np.linalg.norm(values - vector[None, :], axis=1)
    else:
        distances = residual_induced_distances(
            vector[None, :], values, tuple(residual_operators)
        )[0]
    index = int(np.argmin(distances))
    landmark = values[index].copy()
    return LandmarkDecomposition(index, landmark, vector - landmark)


def signed_landmark_interval(
    q: np.ndarray,
    residual_operator: np.ndarray,
    x: np.ndarray,
    landmark: np.ndarray,
) -> tuple[float, float, float]:
    """Return signed centre, outward radius, and exact effect for auditing."""

    vector = np.asarray(q, dtype=np.float64)
    centre_vector = np.asarray(landmark, dtype=np.float64)
    operator = np.asarray(residual_operator, dtype=np.float64)
    activation = np.asarray(x, dtype=np.float64)
    if vector.shape != centre_vector.shape:
        raise ValueError("landmark shape mismatch")
    centre = float(centre_vector @ (operator @ activation))
    radius = adjoint_residual_radius(vector - centre_vector, operator, activation)
    exact = float(vector @ (operator @ activation))
    return centre, radius, exact


def emit_capability(work_dir: Path) -> dict[str, Any]:
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((work_dir / "config" / "adjoint_landmarks.json").read_text(encoding="utf-8"))
    common = {
        "run_id": "adjoint_landmarks",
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
        "uncertainty_scope": "dynamic_adjoint_landmarks",
        "layer": "all",
        "projection": "gate_up_down",
        "expert": "all",
        "basis": "landmark",
        "rank": "not_applicable",
        "storage_budget": "not_selected",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_evaluated",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
        "status": "blocked_missing_genuine_adjoint_samples",
        "blocker": "existing traces contain no downstream adjoints",
    }
    rows = [
        {
            **common,
            "method": method,
            "landmark_count": count,
            "training_samples": "unavailable",
            "assignment_rate": "unavailable_not_trained",
            "residual_radius": "unavailable_not_trained",
            "proof_bytes": "unavailable_not_trained",
        }
        for method in config["methods"]
        for count in config["counts"]
    ]
    run_dir = work_dir / "runs" / "adjoint_landmarks"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    table = run_dir / "tables" / "adjoint_landmarks.csv"
    temporary = table.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, table)
    summary = {
        "schema": "rankbounds-adjoint-landmark-capability-v1",
        "status": "blocked_missing_genuine_adjoint_samples",
        "controlled_implementations": ["farthest_first", "nearest_landmark", "residual_induced_distance", "signed_landmark_interval"],
        "numeric_validation_results": False,
        "test_opened": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({"source_commit": experiment["source_commit"], "model_sha256": experiment["model_sha256"], "trace_sha256": trace["trace_corpus_aggregate_sha256"], "test_payload_opened": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "STATUS.md").write_text("# Status\n\nControlled landmark mathematics is implemented; genuine training is blocked by absent adjoints.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text("# Adjoint landmarks\n\nFarthest-first selection, Euclidean and residual-induced assignment, and signed-centre plus residual-radius containment are implemented and controlled-tested. No genuine codebook is fitted because the corpus contains no nominal adjoints.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
