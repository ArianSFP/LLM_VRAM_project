"""Controlled, Grade-B-only diagonal metric-library pilot.

This driver authenticates a completed validation scan for context, but it does
not pretend that a complete candidate-major metric database exists.  Metric
training and containment use deterministic controlled vectors.  The output is
therefore a survivor-only/economic diagnostic, explicitly not selected for
Grade-B2 certification.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from candidate_major_builder import V
from genuine_survivor_cascade import AuthenticatedCoarseRun, authenticate_coarse_run
from metric_bounds import (
    exact_dot_absolute,
    library_bound,
    l2_bound,
    train_metric_dictionary,
    width_one_bound,
)


SCHEMA = "rankbounds-candidate-major-controlled-metric-pilot-v1"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
GRADE_B = "GRADE_B_nominal_geometry_or_oracle"
SEED = 20260730
EXPERTS = 256
PAGE_BYTES = 4096
EXTENT_BYTES = 65536


class MetricPilotError(RuntimeError):
    """The diagnostic input, containment audit, or evidence boundary failed."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MetricPilotError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise MetricPilotError(f"JSON root is not an object: {path}")
    return value


def _bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise MetricPilotError(f"{name} is not Boolean")


def assert_test_closed(work_dir: Path) -> dict[str, Any]:
    observations: list[tuple[str, bool | int]] = []
    for relative, authorized_flag, opened_flag, counter in (
        ("config/split_manifest.json", "test_authorized", "test_opened", "test_payload_reads"),
        ("config/test_access.json", "test_authorized", "test_opened", "test_payload_files_read"),
        ("provenance/test_access_ledger.json", "authorized", "opened", "payload_reads"),
    ):
        payload = _load_json(work_dir / relative)
        authorized = _bool(payload.get(authorized_flag), name=f"{relative}:{authorized_flag}")
        opened = _bool(payload.get(opened_flag), name=f"{relative}:{opened_flag}")
        reads = payload.get(counter)
        if not isinstance(reads, int) or isinstance(reads, bool) or reads < 0:
            raise MetricPilotError(f"invalid test read counter: {relative}:{counter}")
        observations.extend(
            (
                (f"{relative}:{authorized_flag}", authorized),
                (f"{relative}:{opened_flag}", opened),
                (f"{relative}:{counter}", reads),
            )
        )
        if authorized or opened or reads:
            raise MetricPilotError("metric diagnostic requires pristine closed test access")
    if (work_dir / "provenance" / "single_test_open.claim.json").exists():
        raise MetricPilotError("metric diagnostic refuses a prior single-test-open claim")
    return {
        "test_authorized": False,
        "test_opened": False,
        "test_payload_reads": 0,
        "observations": observations,
    }


def _safe_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(value)):
        raise MetricPilotError("unsafe run ID")
    return str(value)


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    values = [dict(row) for row in rows]
    if not values:
        raise MetricPilotError(f"refusing to write empty diagnostic table: {path.name}")
    fields: list[str] = []
    for row in values:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def _prepare_run(work_dir: Path, run_id: str) -> Path:
    run_dir = work_dir / "runs" / _safe_run_id(run_id)
    if (run_dir / "checkpoints" / "run_complete.json").exists():
        raise MetricPilotError(f"metric diagnostic run already completed: {run_id}")
    if run_dir.is_dir() and any(run_dir.iterdir()):
        raise MetricPilotError(
            "metric diagnostic run is partial; refusing to overwrite or resume "
            f"without authentication: {run_id}"
        )
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir


def _common(*, run_id: str, bound_family: str, **updates: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable_controlled_diagnostic",
        "split": "controlled",
        "sequence": "controlled_metric_pilot",
        "token_position": "aggregate",
        "candidate": "not_applicable",
        "competitor": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": GRADE_B,
        "bound_family": bound_family,
        "block_width": "not_applicable",
        "norm_encoding": "float64_outward_controlled",
        "direct_D_stage": "not_applicable",
        "correction_count": "not_applicable",
        "complete_vocabulary_status": "not_available_metric_metadata_not_materialized",
        "containment_status": "controlled_only",
        "test_opened": False,
        "status": "diagnostic_not_selected",
        "reason": (
            "Controlled metric tightness diagnostic only; no complete-vocabulary "
            "candidate-major metric metadata was materialized."
        ),
    }
    row.update(updates)
    return row


def controlled_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic train/audit vectors with anisotropic magnitudes."""

    rng = np.random.default_rng(SEED)
    dimension = 32
    train_count = 64
    audit_count = 24
    coordinate_scale = np.exp(np.linspace(-2.2, 2.2, dimension))
    train_v = rng.normal(size=(train_count, dimension)) * coordinate_scale[None, :]
    train_x = rng.normal(size=(train_count, dimension)) / np.sqrt(coordinate_scale[None, :])
    audit_v = rng.normal(size=(audit_count, dimension)) * coordinate_scale[None, :]
    audit_x = rng.normal(size=(audit_count, dimension)) / np.sqrt(coordinate_scale[None, :])
    return train_v, train_x, audit_v, audit_x


def _round_pages(value: int, unit: int) -> int:
    return (int(value) + unit - 1) // unit


def run(
    work_dir: Path,
    *,
    coarse_run_id: str = "validation",
    output_run_id: str = "metric_library",
    dictionary_sizes: Sequence[int] = (1, 2, 4),
    authenticator: Callable[[Path, str], AuthenticatedCoarseRun] = authenticate_coarse_run,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    access = assert_test_closed(work)
    coarse = authenticator(work, _safe_run_id(coarse_run_id))
    if coarse.stage != "validation" or len(coarse.tokens) != 32:
        raise MetricPilotError("metric diagnostic requires authenticated 32-position validation")
    sizes = tuple(sorted({int(value) for value in dictionary_sizes}))
    if not sizes or sizes[0] <= 0 or sizes[-1] > 16:
        raise MetricPilotError("controlled metric dictionary sizes must be within 1..16")
    run_id = _safe_run_id(output_run_id)
    run_dir = _prepare_run(work, run_id)
    metrics_config_path = work / "config" / "metrics.json"
    metrics_config = _load_json(metrics_config_path)
    if metrics_config.get("schema") != "rankbounds-candidate-major-metric-config-v1":
        raise MetricPilotError("metric config schema differs")

    train_v, train_x, audit_v, audit_x = controlled_dataset()
    dictionary_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    improvement_by_size: dict[str, float] = {}
    for size in sizes:
        metrics = train_metric_dictionary(train_v, train_x, count=size, iterations=180)
        for metric in metrics:
            for coordinate, (log_value, diagonal, inverse_diagonal) in enumerate(
                zip(
                    metric.log_diagonal,
                    metric.diagonal,
                    metric.inverse_diagonal,
                    strict=True,
                )
            ):
                dictionary_rows.append(
                    _common(
                        run_id=run_id,
                        bound_family="controlled_diagonal_mahalanobis_dictionary",
                        metric_id=metric.metric_id,
                        dictionary_size=size,
                        coordinate=coordinate,
                        log_diagonal=float(log_value),
                        diagonal=float(diagonal),
                        inverse_diagonal_upper=float(inverse_diagonal),
                        reciprocal_product=float(diagonal * inverse_diagonal),
                        positive=bool(diagonal > 0.0),
                        gauge_sum=metric.gauge_sum,
                        training_rows=train_v.shape[0],
                    )
                )
        l2_values: list[float] = []
        metric_values: list[float] = []
        for sample, (residual, activation) in enumerate(zip(audit_v, audit_x, strict=True)):
            exact = exact_dot_absolute(residual, activation)
            l2 = l2_bound(residual, activation)
            width_one = width_one_bound(residual, activation)
            selected, metric_id = library_bound(residual, activation, metrics)
            contained = selected >= exact and l2 >= exact and width_one >= exact
            if not contained:
                failures.append(
                    _common(
                        run_id=run_id,
                        bound_family="controlled_metric_containment_failure",
                        metric_id=metric_id,
                        dictionary_size=size,
                        token_position=sample,
                        exact_absolute_dot=exact,
                        selected_metric_bound=selected,
                        l2_bound=l2,
                        width_one_bound=width_one,
                        containment_status="failure",
                        status="blocked",
                    )
                )
            result_rows.append(
                _common(
                    run_id=run_id,
                    bound_family="controlled_diagonal_mahalanobis_bound",
                    metric_id=metric_id,
                    dictionary_size=size,
                    token_position=sample,
                    exact_absolute_dot=exact,
                    selected_metric_bound=selected,
                    l2_bound=l2,
                    width_one_bound=width_one,
                    metric_over_l2=(selected / l2 if l2 else None),
                    metric_over_width_one=(selected / width_one if width_one else None),
                    containment_status="contained" if contained else "failure",
                )
            )
            l2_values.append(l2)
            metric_values.append(selected)
        improvement_by_size[str(size)] = float(
            np.median(np.asarray(metric_values) / np.asarray(l2_values))
        )
    if failures:
        _write_csv(run_dir / "failures" / "controlled_metric_failures.csv", failures)
        raise MetricPilotError("controlled metric containment failed")

    observed_candidates = len({token.candidate for token in coarse.tokens})
    observed_experts = len(coarse.source_tensor_hashes)
    observed_survivors = sum(len(token.survivor_ids) for token in coarse.tokens)
    storage_rows: list[dict[str, Any]] = []
    for size in sizes:
        for scope, candidates, experts, competitors in (
            ("validation_survivor_only", observed_candidates, observed_experts, observed_survivors),
            ("complete_candidate_indexed", V, EXPERTS, V - 1),
        ):
            values = (
                observed_survivors * 8 * size
                if scope == "validation_survivor_only"
                else candidates * experts * competitors * size
            )
            payload = values * 4
            headers = max(1, candidates * experts) * 64
            checksums = max(1, candidates * experts) * 32
            total = payload + headers + checksums
            storage_rows.append(
                _common(
                    run_id=run_id,
                    bound_family="metric_static_storage_projection",
                    dictionary_size=size,
                    scope=scope,
                    candidate_count=candidates,
                    expert_count=experts,
                    competitor_or_survivor_count=competitors,
                    value_count=values,
                    scalar_representation="float32_upward_projected",
                    payload_bytes=payload,
                    header_bytes=headers,
                    checksum_bytes=checksums,
                    total_bytes=total,
                    pages_4k=_round_pages(total, PAGE_BYTES),
                    extents_64k=_round_pages(total, EXTENT_BYTES),
                )
            )

    soundness_rows = [
        _common(
            run_id=run_id,
            bound_family="controlled_metric_soundness_audit",
            dictionary_size=size,
            compared_rows=audit_v.shape[0],
            failure_count=0,
            containment_status="contained_controlled_only",
        )
        for size in sizes
    ]
    selection_rows = [
        _common(
            run_id=run_id,
            bound_family="metric_validation_selection",
            dictionary_size=size,
            selected=False,
            status="not_selected",
            reason=(
                "Complete-vocabulary candidate-major metric metadata was not materialized; "
                "controlled and survivor-only evidence cannot issue Grade B2 certificates."
            ),
        )
        for size in sizes
    ]
    failure_rows = [
        _common(
            run_id=run_id,
            bound_family="metric_failure_inventory",
            status="no_controlled_failures",
            reason="No controlled containment failure was observed; genuine Grade-B2 was not evaluated.",
        )
    ]
    tables = {
        "metric_dictionary.csv": dictionary_rows,
        "metric_bound_results.csv": result_rows,
        "storage_accounting.csv": storage_rows,
        "validation_selection.csv": selection_rows,
        "soundness_audit.csv": soundness_rows,
        "failure_reproductions.csv": failure_rows,
    }
    table_hashes = {
        name: _write_csv(run_dir / "tables" / name, rows) for name, rows in tables.items()
    }
    resolved = {
        "schema": SCHEMA + "-resolved-config",
        "run_id": run_id,
        "coarse_run_id": coarse.run_id,
        "coarse_summary_sha256": coarse.summary_sha,
        "dictionary_sizes": list(sizes),
        "training_source": "deterministic_controlled_vectors_only",
        "validation_use": "authenticated_survivor_counts_and_storage_projection_only",
        "selected": False,
        "evidence_grade": GRADE_B,
        "test_opened": False,
    }
    resolved_sha = _write_json(run_dir / "resolved_config.json", resolved)
    summary = {
        "schema": SCHEMA,
        "status": "complete",
        "scientific_status": "diagnostic_not_selected",
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "coarse_run_id": coarse.run_id,
        "coarse_summary_sha256": coarse.summary_sha,
        "validation_positions_authenticated": len(coarse.tokens),
        "controlled_training_rows": train_v.shape[0],
        "controlled_audit_rows": audit_v.shape[0],
        "dictionary_sizes": list(sizes),
        "median_metric_over_l2_by_size": improvement_by_size,
        "controlled_containment_failures": 0,
        "selected": False,
        "evidence_grade": GRADE_B,
        "grade_b2_status": "not_evaluated_no_complete_vocabulary_metric_metadata",
        "full_vocabulary_status": "not_available_metric_metadata_not_materialized",
        "observed_validation_survivors": observed_survivors,
        "test_opened": False,
        "table_hashes": table_hashes,
        "resolved_config_sha256": resolved_sha,
    }
    summary_sha = _write_json(run_dir / "summary.json", summary)
    provenance_sha = _write_json(
        run_dir / "provenance.json",
        {
            "schema": SCHEMA + "-provenance",
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "coarse_summary_sha256": coarse.summary_sha,
            "coarse_table_hashes": dict(coarse.table_hashes),
            "metrics_config_sha256": sha256_file(metrics_config_path),
            "driver_sha256": sha256_file(Path(__file__)),
            "metric_bounds_sha256": sha256_file(Path(__file__).with_name("metric_bounds.py")),
            "access_state": access,
            "table_hashes": table_hashes,
            "test_opened": False,
        },
    )
    (run_dir / "REPORT.md").write_text(
        "# Controlled metric-library pilot\n\n"
        "This run is Grade B and was not selected. It trained deterministic controlled "
        "diagonal metrics and audited weighted-Cauchy containment, while using genuine "
        "validation only to authenticate survivor counts and storage projections.\n\n"
        "No complete-vocabulary metric metadata was materialized and no Grade-B2 "
        "certificate was evaluated or issued.\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\ncomplete diagnostic; Grade B; not selected; test unopened.\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {
            "schema": SCHEMA + "-checkpoint",
            "status": "complete",
            "summary_sha256": summary_sha,
            "provenance_sha256": provenance_sha,
            "resolved_config_sha256": resolved_sha,
            "table_hashes": table_hashes,
            "test_opened": False,
        },
    )
    (run_dir / "plots" / "README.md").write_text(
        "Final normalized metric plots are generated by scripts/generate_report.ps1.\n",
        encoding="utf-8",
    )
    (run_dir / "logs" / "README.md").write_text(
        "The controlled driver emits its concise status to stdout.\n", encoding="utf-8"
    )
    (run_dir / "failures" / "README.md").write_text(
        "No controlled containment failure was emitted.\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--coarse-run-id", default="validation")
    parser.add_argument("--output-run-id", default="metric_library")
    parser.add_argument("--dictionary-sizes", default="1,2,4")
    args = parser.parse_args()
    sizes = tuple(int(value) for value in args.dictionary_sizes.split(",") if value)
    summary = run(
        args.work_dir,
        coarse_run_id=args.coarse_run_id,
        output_run_id=args.output_run_id,
        dictionary_sizes=sizes,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "scientific_status": summary["scientific_status"],
                "evidence_grade": summary["evidence_grade"],
                "selected": summary["selected"],
                "grade_b2_status": summary["grade_b2_status"],
                "test_opened": summary["test_opened"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
