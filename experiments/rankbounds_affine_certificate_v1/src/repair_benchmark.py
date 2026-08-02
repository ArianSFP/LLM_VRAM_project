"""Bounded validation-only CPU repair microbenchmark.

This is a present-machine diagnostic, not an authoritative backend result.
It times the source experiment's read-only float64 residual reconstruction,
one full ``R @ x`` projection, and two downstream margin dots for a
deterministic sample of genuine validation experts.  The OS page-cache state
is not controlled, so timings are labelled ``low_memory_nvme_experiment_timing``
and must not be presented as production throughput or physical NVMe traffic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np


SOURCE_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return _sha256(path)


def _quantile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def select_validation_cases(
    metadata: dict[str, Any], *, expert_limit: int
) -> list[tuple[int, list[int]]]:
    """Return deterministic frequent-expert cases from rank-zero validation."""

    if metadata.get("test_opened") is not False:
        raise RuntimeError("geometry cache does not prove that test stayed closed")
    pairs = {
        int(pair["pair_index"]): pair
        for pair in metadata["pairs"]
        if pair["split"] == "validation" and 0 in pair["active_ranks"]
    }
    occurrences = [
        occurrence
        for occurrence in metadata["occurrences"]
        if occurrence["split"] == "validation"
        and int(occurrence["pair_index"]) in pairs
    ]
    by_expert: dict[int, list[dict[str, Any]]] = {}
    for occurrence in occurrences:
        by_expert.setdefault(int(occurrence["expert"]), []).append(occurrence)
    ordered = sorted(by_expert, key=lambda expert: (-len(by_expert[expert]), expert))

    cases: list[tuple[int, list[int]]] = []
    for expert in ordered[:expert_limit]:
        rows = sorted(
            by_expert[expert],
            key=lambda row: (
                row["sequence_id"],
                int(row["token_position"]),
                int(row["slot"]),
                int(row["pair_index"]),
            ),
        )
        first = rows[0]
        same_projection = [
            row
            for row in rows
            if row["sequence_id"] == first["sequence_id"]
            and int(row["token_position"]) == int(first["token_position"])
            and int(row["slot"]) == int(first["slot"])
        ]
        unique_indices: list[int] = []
        seen_pairs: set[int] = set()
        for row in same_projection:
            pair_index = int(row["pair_index"])
            if pair_index not in seen_pairs:
                seen_pairs.add(pair_index)
                unique_indices.append(int(row["occurrence_index"]))
            if len(unique_indices) == 2:
                break
        if len(unique_indices) != 2:
            raise RuntimeError(
                f"expert {expert} lacks two rank-zero competitor directions"
            )
        cases.append((expert, unique_indices))
    return cases


def _process_counters() -> tuple[int | None, int | None]:
    try:
        import psutil  # type: ignore

        process = psutil.Process()
        return int(process.io_counters().read_bytes), int(process.memory_info().rss)
    except Exception:
        return None, None


def run_benchmark(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    expert_limit: int = 16,
) -> dict[str, Any]:
    if expert_limit <= 0:
        raise ValueError("expert_limit must be positive")
    metadata_path = work_dir / "artifacts/genuine_train_validation_geometry.json"
    arrays_path = work_dir / "artifacts/genuine_train_validation_geometry.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_sha") != MODEL_SHA:
        raise RuntimeError("geometry-cache model SHA mismatch")
    cases = select_validation_cases(metadata, expert_limit=expert_limit)

    sys.path.insert(0, str(source_dir / "src"))
    from token_certification.final_down import ModelFinalHead  # type: ignore

    run_dir = work_dir / "runs/repair_benchmark"
    tables = run_dir / "tables"
    for directory in (
        tables,
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    arrays = np.load(arrays_path, allow_pickle=False)
    try:
        with ModelFinalHead.open(model_path) as model:
            for case_index, (expert, occurrence_indices) in enumerate(cases):
                x = np.asarray(arrays["x"][occurrence_indices[0]], dtype=np.float64)
                directions = [
                    np.asarray(arrays["a"][index], dtype=np.float64)
                    for index in occurrence_indices
                ]
                io_before, rss_before = _process_counters()
                decode_start = time.perf_counter()
                _base, residual = model.experts.base_and_residual(
                    39, expert, "down", "high2_centered"
                )
                decode_seconds = time.perf_counter() - decode_start

                projection_start = time.perf_counter()
                output = residual @ x
                projection_seconds = time.perf_counter() - projection_start

                scalar_start = time.perf_counter()
                scalars = [float(direction @ output) for direction in directions]
                scalar_seconds = time.perf_counter() - scalar_start
                io_after, rss_after = _process_counters()
                expected = [
                    float(arrays["exact_scalar"][index])
                    for index in occurrence_indices
                ]
                maximum_error = max(
                    abs(observed - target)
                    for observed, target in zip(scalars, expected)
                )
                tolerance = 256.0 * np.finfo(np.float64).eps * max(
                    *(abs(value) for value in expected),
                    1.0,
                )
                rows.append(
                    {
                        "run_id": "repair_benchmark_20260730",
                        "source_commit": SOURCE_COMMIT,
                        "model_sha": MODEL_SHA,
                        "trace_sha": metadata["array_sha256"],
                        "split": "validation",
                        "sequence": metadata["occurrences"][
                            occurrence_indices[0]
                        ]["sequence_id"],
                        "token_position": metadata["occurrences"][
                            occurrence_indices[0]
                        ]["token_position"],
                        "evidence_grade": "nominal_affine_geometry",
                        "candidate": "",
                        "competitor": "two_rank0_competitors",
                        "expert": expert,
                        "basis_method": "",
                        "right_rank": 0,
                        "output_rank": 0,
                        "block_size": 512,
                        "generator_count": 0,
                        "coefficient_precision": "exact_float64",
                        "method": "python_float64_exact_projection_then_margin_dots",
                        "oracle_deployable_status": (
                            "non_authoritative_backend_microbenchmark"
                        ),
                        "case_index": case_index,
                        "decode_seconds": decode_seconds,
                        "projection_seconds": projection_seconds,
                        "two_margin_dot_seconds": scalar_seconds,
                        "total_seconds": (
                            decode_seconds + projection_seconds + scalar_seconds
                        ),
                        "residual_materialized_bytes": int(residual.nbytes),
                        "logical_q8_projection_bytes": 1_114_112,
                        "logical_six_bit_residual_bytes": 786_432,
                        "projection_macs": 2048 * 512,
                        "margin_dot_macs": 2 * 2048,
                        "observed_process_read_bytes": (
                            None
                            if io_before is None or io_after is None
                            else max(io_after - io_before, 0)
                        ),
                        "rss_before_bytes": rss_before,
                        "rss_after_bytes": rss_after,
                        "maximum_scalar_reproduction_error": maximum_error,
                        "reproduction_tolerance": tolerance,
                        "reproduction_passed": maximum_error <= tolerance,
                        "timing_label": "low_memory_nvme_experiment_timing",
                        "cache_state": "uncontrolled_mixed_page_cache",
                        "physical_nvme_bytes": None,
                        "physical_nvme_state": "unavailable_not_measured",
                    }
                )
    finally:
        arrays.close()

    failures = sum(not bool(row["reproduction_passed"]) for row in rows)
    decode = [float(row["decode_seconds"]) for row in rows]
    projection = [float(row["projection_seconds"]) for row in rows]
    dots = [float(row["two_margin_dot_seconds"]) for row in rows]
    totals = [float(row["total_seconds"]) for row in rows]
    table_hash = _write_csv(tables / "repair_benchmark.csv", rows)
    summary = {
        "run_id": "repair_benchmark_20260730",
        "status": "complete" if failures == 0 else "blocked_reproduction_failure",
        "evidence_grade": "nominal_affine_geometry",
        "timing_label": "low_memory_nvme_experiment_timing",
        "backend_status": "non_authoritative_python_float64_microbenchmark",
        "test_opened": False,
        "expert_cases": len(rows),
        "competitors_per_case": 2,
        "reproduction_failures": failures,
        "decode_seconds": {
            "mean": statistics.fmean(decode),
            "p50": statistics.median(decode),
            "p90": _quantile(decode, 0.90),
        },
        "projection_seconds": {
            "mean": statistics.fmean(projection),
            "p50": statistics.median(projection),
            "p90": _quantile(projection, 0.90),
        },
        "two_margin_dot_seconds": {
            "mean": statistics.fmean(dots),
            "p50": statistics.median(dots),
            "p90": _quantile(dots, 0.90),
        },
        "total_seconds_per_expert": {
            "mean": statistics.fmean(totals),
            "p50": statistics.median(totals),
            "p90": _quantile(totals, 0.90),
        },
        "modeled_eight_expert_seconds_from_sample_mean": (
            8.0 * statistics.fmean(totals)
        ),
        "wall_seconds": time.perf_counter() - started,
        "table_sha256": table_hash,
        "cache_state": "uncontrolled_mixed_page_cache",
        "physical_nvme_bytes": None,
    }
    _write_json(run_dir / "summary.json", summary)
    _write_json(
        run_dir / "resolved_config.json",
        {
            "expert_limit": expert_limit,
            "layer": 39,
            "projection": "down",
            "codec": "high2_centered",
            "split": "validation",
            "competitor_count": 2,
            "test_opened": False,
        },
    )
    _write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "geometry_cache_sha256": metadata["array_sha256"],
            "model_open_mode": "read_only_mmap_via_source_reader",
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Repair benchmark status\n\n"
        + ("COMPLETE\n" if failures == 0 else f"BLOCKED: {failures} failures\n"),
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Exact-repair microbenchmark\n\n"
        "Validation-only, non-authoritative Python float64 timing. Page-cache "
        "state was uncontrolled and physical NVMe bytes were unavailable. "
        "These values are `low_memory_nvme_experiment_timing`, not production "
        "throughput or Grade-C evidence.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expert-limit", type=int, default=16)
    arguments = parser.parse_args()
    summary = run_benchmark(
        work_dir=arguments.work_dir.resolve(),
        source_dir=arguments.source_dir.resolve(),
        model_path=arguments.model.resolve(),
        expert_limit=arguments.expert_limit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
