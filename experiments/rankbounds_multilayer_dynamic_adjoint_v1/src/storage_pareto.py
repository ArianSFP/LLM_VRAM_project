"""Generate authenticated R^T B storage projections and budget capacity rows.

No runtime saving is imputed: the trace audit reports that genuine adjoints are
absent.  Storage capacity is exact geometry arithmetic; validation benefit and
build rate remain explicitly unavailable science.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

from .expert_basis_database import (
    PROJECTIONS,
    aggregate_rank,
    assert_closed_form,
    authenticated_geometry,
    database_inventory,
)


RUN_ID = "storage_budget_sweep"
RANKS = (8, 16, 32, 64, 128, 256)
BUDGETS = (1, 3, 10, 30, 100)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _common(experiment: dict[str, Any], trace_sha: str) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace_sha,
        "split": "not_applicable_static_geometry",
        "sequence": "not_applicable",
        "token_position": "not_applicable",
        "candidate": "not_applicable",
        "competitor_count": "not_applicable",
        "evidence_grade": "static_authenticated_geometry_not_certificate",
        "suffix_depth": "all_40_layers",
        "uncertainty_scope": "gate_up_down_dynamic_adjoint_metadata",
        "layer": "all",
        "expert": "all_256_per_layer",
        "landmark_count": "not_materialized",
        "precision_stage": "binary16_storage_projection",
        "complete_vocabulary_status": "not_applicable_static_metadata",
        "containment_status": "not_applicable_no_numeric_bounds",
        "test_opened_status": False,
    }


def run(work_dir: Path) -> dict[str, Any]:
    experiment = _json(work_dir / "config" / "experiment.json")
    trace = _json(work_dir / "runs" / "trace_capability_audit" / "summary.json")
    trace_sha = str(trace["trace_corpus_aggregate_sha256"])
    geometry, model_bytes = authenticated_geometry(work_dir)
    inventory = database_inventory(geometry, RANKS, scalar_bits=16)
    aggregate = aggregate_rank(inventory)
    for row in aggregate:
        assert_closed_form(geometry, row["rank"], row["rtb_coefficients"])

    common = _common(experiment, trace_sha)
    inventory_rows: list[dict[str, Any]] = []
    for row in inventory:
        enriched = dict(common)
        enriched.update(row)
        enriched.update(
            {
                "basis": "layer_projection_specific_untrained_capacity_projection",
                "storage_budget": "not_applicable_per_rank_inventory",
                "static_gib": float(row["logical_bytes"]) / (1 << 30),
                "status": "authenticated_geometry_projection",
            }
        )
        inventory_rows.append(enriched)

    aggregate_by_rank = {int(row["rank"]): row for row in aggregate}
    pareto_rows: list[dict[str, Any]] = []
    for multiple in BUDGETS:
        budget_bytes = model_bytes * multiple
        fitting = [rank for rank, row in aggregate_by_rank.items() if row["logical_bytes"] <= budget_bytes]
        selected_rank = max(fitting) if fitting else None
        selected_bytes = aggregate_by_rank[selected_rank]["logical_bytes"] if selected_rank else None
        row = dict(common)
        row.update(
            {
                "basis": "untrained_capacity_projection",
                "rank": selected_rank if selected_rank is not None else "none_fits",
                "storage_budget": f"{multiple}x_q8_model",
                "budget_multiple": multiple,
                "budget_bytes": budget_bytes,
                "budget_gib": budget_bytes / (1 << 30),
                "selected_database_bytes": selected_bytes if selected_bytes is not None else "unavailable",
                "selected_database_gib": selected_bytes / (1 << 30) if selected_bytes is not None else "unavailable",
                "unused_budget_bytes": budget_bytes - selected_bytes if selected_bytes is not None else "unavailable",
                "validation_proof_bytes": "unavailable_missing_genuine_adjoints",
                "validation_certification_rate": "unavailable_missing_genuine_adjoints",
                "bytes_saved_per_additional_static_gib": "unavailable_missing_runtime_measurement",
                "status": "capacity_only_not_pareto_evidence",
                "blocker": "existing corpus contains no nominal adjoints and no layers 0-38 activations",
            }
        )
        pareto_rows.append(row)

    build_rows: list[dict[str, Any]] = []
    for row in aggregate:
        rank = int(row["rank"])
        # Each projection has the same 2048*512 residual coefficient count.
        macs = geometry.layers * geometry.experts_per_layer * 3 * 2048 * 512 * rank
        build = dict(common)
        build.update(
            {
                "basis": "untrained_capacity_projection",
                "rank": rank,
                "storage_budget": "not_applicable",
                "projection": "gate_up_down",
                "rtb_build_macs": macs,
                "logical_bytes": row["logical_bytes"],
                "observed_build_rate_macs_per_second": "unavailable_not_built",
                "projected_wall_seconds": "unavailable_without_observed_rate",
                "basis_training_cost": "unavailable_missing_adjoint_samples",
                "status": "operation_count_only",
            }
        )
        build_rows.append(build)

    run_dir = work_dir / "runs" / RUN_ID
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    inventory_fields = list(inventory_rows[0])
    pareto_fields = list(pareto_rows[0])
    build_fields = list(build_rows[0])
    _write_csv(run_dir / "tables" / "expert_projection_storage.csv", inventory_rows, inventory_fields)
    _write_csv(run_dir / "tables" / "storage_budget_pareto.csv", pareto_rows, pareto_fields)
    _write_csv(run_dir / "tables" / "database_build_cost.csv", build_rows, build_fields)

    summary = {
        "schema": "rankbounds-multilayer-storage-capacity-v1",
        "status": "complete_static_capacity_only",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": experiment["model_sha256"],
        "source_commit": experiment["source_commit"],
        "authenticated_model_bytes": model_bytes,
        "ranks": list(RANKS),
        "budgets": list(BUDGETS),
        "rank_storage_bytes": {str(row["rank"]): row["logical_bytes"] for row in aggregate},
        "rank256_fits_one_model_extra_budget": aggregate_by_rank[256]["logical_bytes"] <= model_bytes,
        "runtime_pareto_available": False,
        "blocker": "dynamic-adjoint training is blocked by absent genuine adjoints and multilayer traces",
        "test_opened": False,
    }
    _atomic_json(run_dir / "summary.json", summary)
    _atomic_json(run_dir / "resolved_config.json", _json(work_dir / "config" / "storage_budgets.json"))
    _atomic_json(
        run_dir / "provenance.json",
        {
            "source_commit": experiment["source_commit"],
            "model_sha256": experiment["model_sha256"],
            "trace_sha256": trace_sha,
            "model_geometry_authenticated": True,
            "test_payload_opened": False,
        },
    )
    report = f"""# Storage-budget capacity sweep

The R^T B storage arithmetic is authenticated to the fully hashed model and
verified 40-layer/256-expert geometry. At rank 256, all gate/up/down expert
projections plus layer-specific bases require {aggregate_by_rank[256]['logical_bytes']:,}
logical bytes ({aggregate_by_rank[256]['logical_bytes'] / (1 << 30):.3f} GiB), so
the geometry-only database fits inside one additional Q8-model-sized budget.

This is not a measured storage/runtime Pareto result. The trace audit found no
captured adjoints and no expert activations for layers 0--38; basis training,
validation proof traffic, certification benefit, and build time are therefore
unavailable rather than reported as zero.
"""
    _atomic_text(run_dir / "REPORT.md", report)
    _atomic_text(run_dir / "STATUS.md", "# Status\n\nComplete static capacity arithmetic; runtime Pareto evidence blocked by trace capability.\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

