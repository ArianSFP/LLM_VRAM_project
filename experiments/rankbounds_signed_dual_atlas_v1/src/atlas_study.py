"""Train-only exact-route proof-atlas study over genuine contained D rows."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dual_database import read_dual_row
from dual_pilot import (
    MODEL_SHA256,
    _database_path,
    _source_api,
    _token_key,
    build_token_states,
    load_top129,
)
from dual_reference import IntervalVector, block_l2_radii
from folded_head import load_allowed_train_validation, sha256_file
from pair_difference import (
    folded_binary_product_row_exact,
    subtract_intervals,
)
from proof_atlas import (
    ProofAtlas,
    ProofAtlasCell,
    RouteSignature,
    build_block_l2_cell,
)


SCHEMA = "rankbounds-proof-atlas-genuine-v1"
EVIDENCE_GRADE = "grade_b_contained_topk_atlas_incomplete_vocabulary"
ROUTING_CONTRACT = (
    "captured ordered selected experts; captured normalized F32 routing "
    "weights widened exactly to binary64"
)


@dataclass(frozen=True)
class QueryInterval:
    center: np.ndarray
    radius: np.ndarray
    route: RouteSignature
    candidate: int


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError(f"refusing empty atlas table {path.name}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise ValueError("atlas table rows have inconsistent fields")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _exact_product_vector(left: np.ndarray, scalar: float) -> IntervalVector:
    return folded_binary_product_row_exact(
        np.asarray(left, dtype=np.float64),
        np.full(np.asarray(left).shape, float(scalar), dtype=np.float64),
    )


def make_query_interval(
    token: Any,
    state: Any,
    candidate: int,
) -> QueryInterval:
    centers = [state.h0.center]
    radii = [state.h0.radius]
    for slot in range(8):
        weighted = _exact_product_vector(
            token.x_down[slot], float(token.routing_weights[slot])
        )
        centers.append(weighted.center)
        radii.append(weighted.radius)
    route = RouteSignature(
        tuple(map(int, token.selected_experts)),
        ROUTING_CONTRACT,
        model_sha256=MODEL_SHA256,
        trace_sha256=str(token.trace_payload_sha256).lower(),
    )
    return QueryInterval(
        np.ascontiguousarray(np.concatenate(centers)),
        np.ascontiguousarray(np.concatenate(radii)),
        route,
        int(candidate),
    )


def make_pair_feature_rows(
    *,
    token: Any,
    candidate: int,
    competitors: Sequence[int],
    model: Any,
    database_root: Path,
) -> dict[int, IntervalVector]:
    gamma = np.asarray(model.output_norm, dtype=np.float64)
    candidate_g = folded_binary_product_row_exact(
        model.unembedding.rows(candidate, candidate + 1)[0],
        gamma,
    )
    result: dict[int, IntervalVector] = {}
    for competitor in competitors:
        competitor_g = folded_binary_product_row_exact(
            model.unembedding.rows(competitor, competitor + 1)[0],
            gamma,
        )
        direction = subtract_intervals(candidate_g, competitor_g)
        centers = [direction.center]
        radii = [direction.radius]
        for expert_id in map(int, token.selected_experts):
            record = read_dual_row(
                _database_path(
                    database_root,
                    expert_id=expert_id,
                    kind="D",
                    candidate_id=candidate,
                    competitor_id=int(competitor),
                )
            )
            centers.append(record.interval.center)
            radii.append(record.interval.radius)
        result[int(competitor)] = IntervalVector(
            np.ascontiguousarray(np.concatenate(centers)),
            np.ascontiguousarray(np.concatenate(radii)),
            "route_specific_folded_pair_feature_outward",
        )
    return result


def _cell_storage_bytes(cell: ProofAtlasCell) -> int:
    arrays = (
        cell.center,
        cell.query_block_radii,
        cell.center_margin_center,
        cell.center_margin_radius,
        cell.cell_support_upper,
        cell.certified_lower_margins,
    )
    payload = sum(np.asarray(value).nbytes for value in arrays)
    index = 256 + len(cell.competitors) * (4 + 32)
    return ((payload + index + 4095) // 4096) * 4096


def _contains_query_interval(
    cell: ProofAtlasCell,
    query: QueryInterval,
) -> tuple[bool, np.ndarray]:
    difference = subtract_intervals(
        IntervalVector(
            query.center,
            query.radius,
            "runtime_query_interval",
        ),
        IntervalVector(
            cell.center,
            np.zeros_like(cell.center),
            "atlas_center",
        ),
    )
    magnitude = np.nextafter(
        np.abs(difference.center) + difference.radius,
        np.inf,
    )
    distances = block_l2_radii(magnitude, cell.block_size)
    return bool(np.all(distances <= cell.query_block_radii)), distances


def _query_distance_to_center(
    query: QueryInterval,
    center: np.ndarray,
    block_size: int,
) -> np.ndarray:
    difference = subtract_intervals(
        IntervalVector(
            query.center,
            query.radius,
            "runtime_query_interval",
        ),
        IntervalVector(
            np.asarray(center, dtype=np.float64),
            np.zeros_like(query.center),
            "proposed_atlas_center",
        ),
    )
    magnitude = np.nextafter(
        np.abs(difference.center) + difference.radius,
        np.inf,
    )
    return block_l2_radii(magnitude, block_size)


def run_atlas_study(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str = "proof_atlas",
    competitors_k: int = 8,
    block_size: int = 32,
) -> dict[str, Any]:
    work = work_dir.resolve()
    source = source_dir.resolve()
    database_root = work / "databases" / "dual_pilot_k8"
    prerequisite = work / "runs" / "dual_pilot_k8" / "summary.json"
    if not prerequisite.is_file():
        raise FileNotFoundError(
            "dual_pilot_k8 must complete before the atlas study"
        )
    prerequisite_summary = json.loads(
        prerequisite.read_text(encoding="utf-8")
    )
    if prerequisite_summary.get("status") != "pass":
        raise ValueError("dual pilot prerequisite did not pass")
    if competitors_k <= 0 or competitors_k > 8:
        raise ValueError("atlas K must lie in [1,8] for this pilot")
    if 6144 % block_size:
        raise ValueError("atlas block size does not divide route query")

    run_dir = work / "runs" / run_id
    tables_dir = run_dir / "tables"
    for child in (
        tables_dir,
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    ):
        child.mkdir(parents=True, exist_ok=True)
    rankings = load_top129(
        work / "runs" / "folded_head" / "tables" / "top129_candidates.csv"
    )
    tokens, _graph = load_allowed_train_validation(source)
    api = _source_api(source)
    started = time.perf_counter()
    with api["ModelFinalHead"].open(model_path) as model:
        states, _state_audit = build_token_states(tokens, model)
        train_cells: list[ProofAtlasCell] = []
        cell_rows: list[dict[str, Any]] = []
        for token_index, (token, state) in enumerate(
            zip(tokens, states, strict=True)
        ):
            if token.split != "train":
                continue
            key = _token_key(
                token.split, token.sequence_id, token.token_position
            )
            shadow = rankings[(key, "high2_centered_shadow")]
            candidate = shadow[0].token_id
            competitors = tuple(
                row.token_id for row in shadow[1 : competitors_k + 1]
            )
            query = make_query_interval(token, state, candidate)
            pair_rows = make_pair_feature_rows(
                token=token,
                candidate=candidate,
                competitors=competitors,
                model=model,
                database_root=database_root,
            )
            # The smallest honest cell contains the complete construction
            # interval of its training center.  A tiny outward pad prevents
            # endpoint equality from depending on a single rounding.
            uncertainty = _query_distance_to_center(
                query, query.center, block_size
            )
            radii = np.where(
                uncertainty == 0.0,
                0.0,
                np.nextafter(uncertainty, np.inf),
            )
            cell = build_block_l2_cell(
                cell_id=f"train_{token.sequence_id}_{token.token_position:03d}",
                route_signature=query.route,
                candidate=candidate,
                center=query.center,
                block_size=block_size,
                query_block_radii=radii,
                pair_rows=pair_rows,
            )
            train_cells.append(cell)
            self_contained, _ = _contains_query_interval(cell, query)
            cell_rows.append(
                {
                    "run_id": run_id,
                    "model_sha": MODEL_SHA256,
                    "trace_sha": token.trace_payload_sha256,
                    "split": "train",
                    "sequence": token.sequence_id,
                    "token_position": token.token_position,
                    "route_signature": query.route.sha256,
                    "candidate": candidate,
                    "competitor_or_node": f"shadow_top_{competitors_k}",
                    "expert": "ordered_route_8",
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": cell.representation,
                    "precision_stage": "exact_interval_D",
                    "block_size": block_size,
                    "codebook": "",
                    "atlas_cell": cell.cell_id,
                    "tree_depth": -1,
                    "static_database_bytes": _cell_storage_bytes(cell),
                    "runtime_bytes": 0,
                    "containment_status": (
                        "contained" if self_contained else "failure"
                    ),
                    "cell_valid": cell.valid,
                    "training_query_contained": self_contained,
                    "minimum_lower_margin": float(
                        np.min(cell.certified_lower_margins)
                    ),
                    "maximum_block_radius": float(
                        np.max(cell.query_block_radii)
                    ),
                    "proof_sha256": cell.proof_sha256,
                }
            )
            if not self_contained:
                raise RuntimeError("train atlas cell lost its center interval")

        atlas = ProofAtlas(train_cells)
        validation_rows: list[dict[str, Any]] = []
        failure_rows: list[dict[str, Any]] = []
        for token, state in zip(tokens, states, strict=True):
            if token.split != "validation":
                continue
            key = _token_key(
                token.split, token.sequence_id, token.token_position
            )
            candidate = rankings[
                (key, "high2_centered_shadow")
            ][0].token_id
            query = make_query_interval(token, state, candidate)
            proposals = atlas.propose_nearest(query.center, limit=1)
            result = atlas.try_certify(
                query.center,
                route_signature=query.route,
                candidate=candidate,
                proposed_cell_ids=proposals,
            )
            proposed_cell = next(
                cell for cell in train_cells if cell.cell_id == proposals[0]
            )
            interval_contained, distances = _contains_query_interval(
                proposed_cell, query
            )
            certified = bool(
                result.certified
                and interval_contained
                and proposed_cell.valid
            )
            check = result.checks[0]
            row = {
                "run_id": run_id,
                "model_sha": MODEL_SHA256,
                "trace_sha": token.trace_payload_sha256,
                "split": "validation",
                "sequence": token.sequence_id,
                "token_position": token.token_position,
                "route_signature": query.route.sha256,
                "candidate": candidate,
                "competitor_or_node": f"shadow_top_{competitors_k}",
                "expert": "ordered_route_8",
                "evidence_grade": EVIDENCE_GRADE,
                "representation": "exact_route_train_only_atlas",
                "precision_stage": "exact_interval_D",
                "block_size": block_size,
                "codebook": "",
                "atlas_cell": proposals[0],
                "tree_depth": -1,
                "static_database_bytes": sum(
                    _cell_storage_bytes(cell) for cell in train_cells
                ),
                "runtime_bytes": 4096,
                "containment_status": (
                    "contained" if interval_contained else "outside"
                ),
                "retrieval_hit": check.metadata_match,
                "point_contained": check.contained,
                "interval_contained": interval_contained,
                "cell_valid": proposed_cell.valid,
                "certified": certified,
                "false_cell_retrieval": not check.metadata_match,
                "failure_reason": (
                    "" if certified else check.reason
                ),
                "maximum_query_block_distance": float(
                    np.max(distances)
                ),
                "test_opened": False,
            }
            validation_rows.append(row)
            if not certified:
                failure_rows.append(dict(row))

    if not failure_rows:
        failure_rows.append(
            {
                **validation_rows[0],
                "certified": True,
                "failure_reason": "none",
            }
        )
    table_hashes = {
        "tables/proof_atlas_cells.csv": _write_csv(
            tables_dir / "proof_atlas_cells.csv", cell_rows
        ),
        "tables/proof_atlas_results.csv": _write_csv(
            tables_dir / "proof_atlas_results.csv", validation_rows
        ),
        "tables/proof_atlas_failures.csv": _write_csv(
            tables_dir / "proof_atlas_failures.csv", failure_rows
        ),
    }
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "train_cells": len(train_cells),
        "valid_train_cells": sum(cell.valid for cell in train_cells),
        "validation_tokens": len(validation_rows),
        "retrieval_hits": sum(
            bool(row["retrieval_hit"]) for row in validation_rows
        ),
        "interval_containment_hits": sum(
            bool(row["interval_contained"]) for row in validation_rows
        ),
        "immediate_certifications": sum(
            bool(row["certified"]) for row in validation_rows
        ),
        "false_cell_retrievals": sum(
            bool(row["false_cell_retrieval"]) for row in validation_rows
        ),
        "static_bytes": sum(_cell_storage_bytes(cell) for cell in train_cells),
        "elapsed_seconds": time.perf_counter() - started,
        "full_vocabulary_status": "incomplete_topk_cells_only",
        "grade_b2_claim": False,
        "new_method_test_opened": False,
        "outputs": table_hashes,
    }
    config_hash = _write_json(
        run_dir / "resolved_config.json",
        {
            "schema": SCHEMA,
            "run_id": run_id,
            "competitors_k": competitors_k,
            "block_size": block_size,
            "atlas": "exact_route_train_only",
            "retrieval": "nearest_center_proposal_then_exact_metadata_and_interval_check",
            "test_opened": False,
        },
    )
    provenance_hash = _write_json(
        run_dir / "provenance.json",
        {
            "schema": SCHEMA,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "dual_pilot_summary_sha256": sha256_file(prerequisite),
            "top129_sha256": sha256_file(
                work
                / "runs"
                / "folded_head"
                / "tables"
                / "top129_candidates.csv"
            ),
            "source_hashes": {
                name: sha256_file(work / "src" / name)
                for name in (
                    "atlas_study.py",
                    "proof_atlas.py",
                    "dual_pilot.py",
                )
            },
            "test_opened": False,
        },
    )
    summary["outputs"].update(
        {
            "resolved_config.json": config_hash,
            "provenance.json": provenance_hash,
        }
    )
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nPASS — train-only exact-route atlas evaluated "
        "fail-closed on validation. Full vocabulary is not covered.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Proof atlas\n\nCells are proven only for the stored top-K pair "
        "rows and exact ordered route metadata. Nearest retrieval is a "
        "proposal; every mismatch failed closed. No Grade-B2 token "
        "certificate is claimed.\n",
        encoding="utf-8",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        marker = run_dir / child / "README.md"
        if not marker.exists():
            marker.write_text(
                f"# {child.title()}\n\nNo additional material.\n",
                encoding="utf-8",
            )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default="proof_atlas")
    parser.add_argument("--competitors-k", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=32)
    args = parser.parse_args(argv)
    summary = run_atlas_study(
        work_dir=Path(args.work_dir),
        source_dir=Path(args.source_dir),
        model_path=Path(args.model),
        run_id=args.run_id,
        competitors_k=args.competitors_k,
        block_size=args.block_size,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
