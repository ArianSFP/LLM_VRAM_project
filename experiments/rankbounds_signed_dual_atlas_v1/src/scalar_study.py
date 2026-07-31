"""Genuine validation scalar-lookup pilot for selected train-only codebooks."""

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
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from activation_codebook import (
    CodebookStudyConfiguration,
    ResidualVQModel,
    encode_activation,
    load_persisted_residual_vq_model,
)
from dual_database import read_dual_row
from dual_pilot import (
    MODEL_SHA256,
    _database_path,
    _folded_row_cache,
    _source_api,
    _token_key,
    build_token_states,
    load_top129,
)
from dual_reference import (
    IntervalVector,
    adjacent_rounding_radius,
)
from folded_head import load_allowed_train_validation, sha256_file
from pair_difference import (
    bilinear_dot_interval,
    scalar_interval_sum,
    subtract_intervals,
)
from scalar_lookup import (
    ScalarLookupTable,
    build_scalar_lookup_table,
    evaluate_scalar_lookup,
)


SCHEMA = "rankbounds-scalar-lookup-genuine-v1"
EVIDENCE_GRADE = "grade_b_contained_topk_scalar_lookup_incomplete_vocabulary"
PAGE_BYTES = 4096
SELECTED_MODEL_IDS = (
    "activation_rpq_b008_k0016_s04_i06_seed20260730",
    "activation_rpq_b016_k0064_s04_i06_seed20260730",
)


@dataclass(frozen=True)
class PersistedScalarTable:
    path: Path
    static_bytes: int
    checksum: str
    created: bool


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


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
        raise ValueError(f"refusing empty scalar table {path.name}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise ValueError("scalar result columns differ")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _align(value: int) -> int:
    return ((value + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES


def persist_scalar_table(
    *,
    path: Path,
    table: ScalarLookupTable,
    source_dual_checksum: str,
    model_id: str,
) -> PersistedScalarTable:
    """Write one immutable page-aligned scalar table with payload hashes."""

    stage_records: list[dict[str, Any]] = []
    payloads: list[tuple[int, bytes]] = []
    offset = PAGE_BYTES
    for stage in table.stages:
        center = np.ascontiguousarray(stage.center.astype("<f8", copy=False))
        radius = np.ascontiguousarray(stage.radius.astype("<f8", copy=False))
        for kind, array in (("center", center), ("radius", radius)):
            payload = array.tobytes(order="C")
            stage_records.append(
                {
                    "stage": stage.stage_index,
                    "kind": kind,
                    "shape": list(array.shape),
                    "offset": offset,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
            payloads.append((offset, payload))
            offset += _align(len(payload))
    header_core = {
        "magic": "RANKBOUNDS_SCALAR_LOOKUP_V1",
        "model_id": model_id,
        "codebook_sha256": table.codebook_sha256,
        "source_dual_checksum": source_dual_checksum,
        "block_size": table.block_size,
        "dimension": table.dimension,
        "stages": stage_records,
        "total_bytes": offset,
        "alignment_bytes": PAGE_BYTES,
    }
    combined = _canonical_json(header_core) + b"".join(
        payload for _, payload in payloads
    )
    header = {
        **header_core,
        "record_checksum_sha256": hashlib.sha256(combined).hexdigest(),
    }
    encoded_header = _canonical_json(header) + b"\n"
    if len(encoded_header) > PAGE_BYTES:
        raise ValueError("scalar table header exceeds one page")
    encoded_header += b"\0" * (PAGE_BYTES - len(encoded_header))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size != offset:
            raise ValueError("existing scalar table size mismatch")
        with path.open("rb", buffering=0) as stream:
            existing = stream.read(PAGE_BYTES).split(b"\0", 1)[0].rstrip(b"\n")
            for record in stage_records:
                stream.seek(int(record["offset"]))
                payload = stream.read(int(record["bytes"]))
                if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                    raise ValueError("existing scalar table payload checksum mismatch")
        if json.loads(existing.decode("ascii")) != header:
            raise ValueError("existing scalar table header mismatch")
        return PersistedScalarTable(
            path, offset, header["record_checksum_sha256"], False
        )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("xb", buffering=0) as stream:
        stream.write(encoded_header)
        cursor = PAGE_BYTES
        for payload_offset, payload in payloads:
            if cursor != payload_offset:
                raise AssertionError("scalar payload offset drift")
            stream.write(payload)
            padding = _align(len(payload)) - len(payload)
            stream.write(b"\0" * padding)
            cursor += len(payload) + padding
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return PersistedScalarTable(
        path, offset, header["record_checksum_sha256"], True
    )


def _load_codebook(work: Path, model_id: str) -> tuple[ResidualVQModel, dict[str, Any]]:
    directory = work / "codebooks" / model_id
    metadata = json.loads(
        (directory / "model.json").read_text(encoding="utf-8")
    )
    configuration = CodebookStudyConfiguration(
        int(metadata["block_size"]),
        int(metadata["codebook_size"]),
        int(metadata["stage_count"]),
        int(metadata["iterations"]),
        int(metadata["seed"]),
    )
    return load_persisted_residual_vq_model(
        directory,
        configuration=configuration,
        training_pool_sha256=str(metadata["training_pool_sha256"]),
    )


def _weighted_lookup_margin(
    base_center: float,
    base_radius: float,
    evaluations: Sequence[tuple[float, Any]],
) -> tuple[float, float]:
    centers = [float(base_center)]
    radii = [float(base_radius)]
    for weight, evaluation in evaluations:
        center = float(weight) * float(evaluation.center)
        rounding = (
            0.0
            if weight == 0.0 or evaluation.center == 0.0
            else float(
                adjacent_rounding_radius(
                    np.asarray([center], dtype=np.float64)
                )[0]
            )
        )
        radius = float(
            np.nextafter(
                abs(float(weight)) * float(evaluation.radius) + rounding,
                np.inf,
            )
        )
        centers.append(center)
        radii.append(radius)
    return scalar_interval_sum(centers, radii)


def run_scalar_study(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str = "scalar_lookup",
    competitors_k: int = 2,
) -> dict[str, Any]:
    work = work_dir.resolve()
    prerequisite = work / "runs" / "dual_pilot_k8" / "summary.json"
    if not prerequisite.is_file():
        raise FileNotFoundError("dual_pilot_k8 is incomplete")
    if json.loads(prerequisite.read_text(encoding="utf-8")).get(
        "status"
    ) != "pass":
        raise ValueError("dual pilot prerequisite did not pass")
    if competitors_k != 2:
        raise ValueError("frozen scalar pilot uses exactly two competitors")
    database_root = work / "databases" / "dual_pilot_k8"
    scalar_root = work / "databases" / "scalar_lookup"
    run_dir = work / "runs" / run_id
    tables_dir = run_dir / "tables"
    for child in (
        tables_dir,
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
        scalar_root,
    ):
        child.mkdir(parents=True, exist_ok=True)

    rankings = load_top129(
        work / "runs" / "folded_head" / "tables" / "top129_candidates.csv"
    )
    tokens, _graph = load_allowed_train_validation(source_dir)
    api = _source_api(source_dir)
    models = [
        (model_id, *_load_codebook(work, model_id))
        for model_id in SELECTED_MODEL_IDS
    ]
    started = time.perf_counter()
    result_rows: list[dict[str, Any]] = []
    table_inventory: dict[Path, PersistedScalarTable] = {}
    with api["ModelFinalHead"].open(model_path) as model_head:
        states, _state_audits = build_token_states(tokens, model_head)
        needed_token_ids: set[int] = set()
        validation_specs: list[tuple[int, int, tuple[int, ...]]] = []
        for token_index, token in enumerate(tokens):
            if token.split != "validation":
                continue
            key = _token_key(
                token.split, token.sequence_id, token.token_position
            )
            shadow = rankings[(key, "high2_centered_shadow")]
            candidate = shadow[0].token_id
            competitors = tuple(
                row.token_id for row in shadow[1 : competitors_k + 1]
            )
            needed_token_ids.update((candidate, *competitors))
            validation_specs.append((token_index, candidate, competitors))
        folded = _folded_row_cache(model_head, needed_token_ids)

        encoding_cache: dict[tuple[str, int, int], Any] = {}
        scalar_cache: dict[tuple[str, Path], ScalarLookupTable] = {}
        for model_id, codebook, codebook_metadata in models:
            for token_index, candidate, competitors in validation_specs:
                token = tokens[token_index]
                state = states[token_index]
                for competitor_rank, competitor in enumerate(
                    competitors, 1
                ):
                    direction = subtract_intervals(
                        folded[candidate], folded[competitor]
                    )
                    base_center, base_radius = bilinear_dot_interval(
                        direction, state.h0
                    )
                    depth_evaluations: dict[
                        int, list[tuple[float, Any]]
                    ] = {
                        depth: [] for depth in range(1, len(codebook.stages) + 1)
                    }
                    lookup_containment = True
                    pair_static_bytes = 0
                    for slot, expert_id_raw in enumerate(
                        token.selected_experts
                    ):
                        expert_id = int(expert_id_raw)
                        dual_path = _database_path(
                            database_root,
                            expert_id=expert_id,
                            kind="D",
                            candidate_id=candidate,
                            competitor_id=competitor,
                        )
                        dual = read_dual_row(dual_path)
                        cache_key = (model_id, dual_path)
                        table = scalar_cache.get(cache_key)
                        scalar_path = (
                            scalar_root
                            / model_id
                            / f"expert_{expert_id:03d}"
                            / (
                                f"candidate_{candidate:06d}_"
                                f"competitor_{competitor:06d}.scalar"
                            )
                        )
                        if table is None:
                            table = build_scalar_lookup_table(
                                dual.interval, codebook
                            )
                            scalar_cache[cache_key] = table
                            persisted = persist_scalar_table(
                                path=scalar_path,
                                table=table,
                                source_dual_checksum=str(
                                    dual.header["record_checksum_sha256"]
                                ),
                                model_id=model_id,
                            )
                            table_inventory[scalar_path] = persisted
                        else:
                            persisted = table_inventory[scalar_path]
                        pair_static_bytes += persisted.static_bytes
                        encoding_key = (model_id, token_index, slot)
                        encoding = encoding_cache.get(encoding_key)
                        if encoding is None:
                            encoding = encode_activation(
                                codebook, token.x_down[slot]
                            )
                            encoding_cache[encoding_key] = encoding
                        nominal_dot = float(
                            dual.interval.center @ token.x_down[slot]
                        )
                        for depth in depth_evaluations:
                            evaluation = evaluate_scalar_lookup(
                                table, encoding, depth=depth
                            )
                            lookup_containment = bool(
                                lookup_containment
                                and evaluation.contains(nominal_dot)
                            )
                            depth_evaluations[depth].append(
                                (
                                    float(token.routing_weights[slot]),
                                    evaluation,
                                )
                            )
                    if not lookup_containment:
                        raise RuntimeError("scalar lookup containment failed")
                    for depth, evaluations in depth_evaluations.items():
                        center, radius = _weighted_lookup_margin(
                            base_center, base_radius, evaluations
                        )
                        lower = float(
                            np.nextafter(center - radius, -np.inf)
                        )
                        block_count = codebook.block_count
                        index_bits = math.ceil(
                            math.log2(codebook.stages[0].codebook_size)
                        )
                        lookup_bytes = (
                            8
                            * depth
                            * block_count
                            * (16 + (index_bits + 7) // 8)
                        )
                        # One contiguous center/radius table per stage and
                        # expert row; blocks are packed within those pages.
                        pages = (
                            8
                            * depth
                            * max(
                                1,
                                (
                                    block_count
                                    * codebook.stages[0].codebook_size
                                    * 16
                                    + PAGE_BYTES
                                    - 1
                                )
                                // PAGE_BYTES,
                            )
                        )
                        result_rows.append(
                            {
                                "run_id": run_id,
                                "model_sha": MODEL_SHA256,
                                "trace_sha": token.trace_payload_sha256,
                                "split": "validation",
                                "sequence": token.sequence_id,
                                "token_position": token.token_position,
                                "route_signature": state.route_signature,
                                "candidate": candidate,
                                "competitor_or_node": competitor,
                                "expert": "selected_8",
                                "evidence_grade": EVIDENCE_GRADE,
                                "representation": "scalar_lookup_plus_residual_tail",
                                "precision_stage": depth,
                                "block_size": codebook.block_size,
                                "codebook": model_id,
                                "atlas_cell": "",
                                "tree_depth": -1,
                                "static_database_bytes": pair_static_bytes,
                                "runtime_bytes": lookup_bytes,
                                "containment_status": "contained",
                                "competitor_rank": competitor_rank,
                                "lookup_count": sum(
                                    evaluation.lookup_count
                                    for _, evaluation in evaluations
                                ),
                                "margin_center": center,
                                "margin_radius": radius,
                                "margin_lower": lower,
                                "pair_clear": lower > 0.0,
                                "pages_4k": pages,
                                "macs": 0,
                                "containment_failure": False,
                                "false_certificate": False,
                                "test_opened": False,
                            }
                        )

    token_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    for row in result_rows:
        groups.setdefault(
            (
                str(row["codebook"]),
                str(row["sequence"]),
                int(row["token_position"]),
                int(row["precision_stage"]),
            ),
            [],
        ).append(row)
    for (model_id, sequence, position, depth), rows in sorted(groups.items()):
        if len(rows) != competitors_k:
            raise ValueError("scalar token group is incomplete")
        token_rows.append(
            {
                "run_id": run_id,
                "model_sha": MODEL_SHA256,
                "trace_sha": rows[0]["trace_sha"],
                "split": "validation",
                "sequence": sequence,
                "token_position": position,
                "route_signature": rows[0]["route_signature"],
                "candidate": rows[0]["candidate"],
                "competitor_or_node": "shadow_top_2_competitors",
                "expert": "selected_8",
                "evidence_grade": EVIDENCE_GRADE,
                "representation": "scalar_lookup_token_clearance",
                "precision_stage": depth,
                "block_size": rows[0]["block_size"],
                "codebook": model_id,
                "atlas_cell": "",
                "tree_depth": -1,
                "static_database_bytes": sum(
                    int(row["static_database_bytes"]) for row in rows
                ),
                "runtime_bytes": sum(
                    int(row["runtime_bytes"]) for row in rows
                ),
                "containment_status": "contained",
                "top2_clear": all(bool(row["pair_clear"]) for row in rows),
                "minimum_margin_lower": min(
                    float(row["margin_lower"]) for row in rows
                ),
                "pages_4k": sum(int(row["pages_4k"]) for row in rows),
                "test_opened": False,
            }
        )

    table_hashes = {
        "tables/scalar_lookup_results.csv": _write_csv(
            tables_dir / "scalar_lookup_results.csv", result_rows
        ),
        "tables/scalar_lookup_token_results.csv": _write_csv(
            tables_dir / "scalar_lookup_token_results.csv", token_rows
        ),
    }
    best_rows = [
        row
        for row in token_rows
        if row["codebook"] == SELECTED_MODEL_IDS[0]
        and int(row["precision_stage"]) == 4
    ]
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "models": list(SELECTED_MODEL_IDS),
        "validation_tokens": 32,
        "pairs": len(result_rows)
        // sum(len(model.stages) for _, model, _ in models),
        "contained_rows": len(result_rows),
        "containment_failures": 0,
        "false_certificates": 0,
        "scalar_database_files": len(table_inventory),
        "scalar_database_static_bytes": sum(
            row.static_bytes for row in table_inventory.values()
        ),
        "best_reconstruction_model_depth4": {
            "model_id": SELECTED_MODEL_IDS[0],
            "top2_clear_tokens": sum(
                bool(row["top2_clear"]) for row in best_rows
            ),
            "tokens": len(best_rows),
            "median_runtime_bytes": float(
                np.median([row["runtime_bytes"] for row in best_rows])
            ),
            "p95_runtime_bytes": float(
                np.percentile(
                    [row["runtime_bytes"] for row in best_rows],
                    95,
                    method="higher",
                )
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "full_vocabulary_status": "incomplete_top2_only",
        "grade_b2_claim": False,
        "new_method_test_opened": False,
        "outputs": table_hashes,
    }
    config_hash = _write_json(
        run_dir / "resolved_config.json",
        {
            "schema": SCHEMA,
            "models": list(SELECTED_MODEL_IDS),
            "competitors_k": competitors_k,
            "scalar_value_format": "binary64_center_plus_binary64_radius",
            "test_opened": False,
        },
    )
    provenance_hash = _write_json(
        run_dir / "provenance.json",
        {
            "schema": SCHEMA,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "dual_pilot_sha256": sha256_file(prerequisite),
            "source_hashes": {
                name: sha256_file(work / "src" / name)
                for name in (
                    "scalar_study.py",
                    "scalar_lookup.py",
                    "activation_codebook.py",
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
        "# Status\n\nPASS — contained validation top-two scalar-lookup "
        "pilot complete. Full vocabulary remains uncovered.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Scalar lookup pilot\n\nTrain-only codebooks select lookup paths; "
        "explicit activation residual and dual norms provide correctness. "
        "Results cover two shadow competitors only and are not token "
        "certificates.\n",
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
    parser.add_argument("--run-id", default="scalar_lookup")
    args = parser.parse_args(argv)
    summary = run_scalar_study(
        work_dir=Path(args.work_dir),
        source_dir=Path(args.source_dir),
        model_path=Path(args.model),
        run_id=args.run_id,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
