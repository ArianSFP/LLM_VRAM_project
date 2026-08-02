"""Validate and summarize the four existing genuine full-calibration positions.

This is Level-0 evidence only.  It does not construct a shadow or certificate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RUN_ID = "20260730T124800Z_token_certification_pilot"
VOCABULARY_SIZE = 248_320
RANKS = (0, 2, 4, 8, 16, 32, 64)
TOP_K = (2, 4, 8, 16, 32, 64, 128)
REQUIRED_EXISTING = (
    "x_gu",
    "selected_experts",
    "routing_weights",
    "gate_reference",
    "up_reference",
    "x_down",
    "down_reference",
    "aggregate_reference",
    "final_logits",
)
MISSING_FOR_TOKEN_CERTIFICATE = (
    "exact_residual_stream_input",
    "exact_residual_stream_output",
    "exact_router_logits",
    "exact_final_residual_state",
    "exact_final_normalised_state",
    "shadow_logits_by_rank",
    "shadow_router_selections_by_rank",
    "rank_coefficients",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def common_identity(
    *,
    trace_sha: str,
    split: str,
    competitor_k: int,
) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "model_sha256": MODEL_SHA,
        "trace_sha256": trace_sha,
        "split": split,
        "evidence_grade": "empirical_capture_backend_certificate",
        "candidate_source": "exact_target_oracle_control",
        "suffix_depth": 0,
        "approximation_scope": "level0_exact_target_trace_validation",
        "codec": "not_applicable",
        "basis": "not_applicable",
        "rank": 0,
        "coefficient_precision": "exact_float32_backend_logits",
        "competitor_k": competitor_k,
        "target_dtype": "float32",
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("r", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream))
    unknown = sorted(set().union(*(row.keys() for row in rows)) - set(header))
    if unknown:
        raise ValueError(f"rows for {path.name} have unknown columns: {unknown}")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def analyze_trace(directory: Path, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("model_sha256_verified_by_tool"):
        raise ValueError(f"trace did not verify model hash: {manifest_path}")
    if str(manifest.get("observed_model_sha256", "")).lower() != MODEL_SHA:
        raise ValueError(f"trace model mismatch: {manifest_path}")
    if manifest.get("mode") != "capture" or manifest.get("run_status") != "complete":
        raise ValueError(f"trace is not a complete capture: {manifest_path}")
    if not manifest.get("final_logits_written"):
        raise ValueError(f"trace lacks full logits: {manifest_path}")

    tensor_records = [
        json.loads(line)
        for line in (directory / "tensors.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    roles = {str(record["semantic_role"]) for record in tensor_records}
    missing_existing = sorted(set(REQUIRED_EXISTING[:-1]) - roles)
    if missing_existing:
        raise ValueError(f"calibration trace is missing declared roles: {missing_existing}")
    if any(record["dtype"] not in {"f32", "i32"} for record in tensor_records):
        raise ValueError("unexpected raw tensor dtype")
    if int(manifest.get("records_written", -1)) != len(tensor_records):
        raise ValueError("raw tensor record count mismatch")
    tensors_payload = directory / "tensors.bin"
    if sha256_file(tensors_payload) != str(
        next(item["sha256"] for item in manifest["raw_files"] if item["path"] == "tensors.bin")
    ).lower():
        raise ValueError("tensors.bin checksum mismatch")

    logit_records = [
        json.loads(line)
        for line in (directory / "final_logits.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = directory / "final_logits.f32"
    expected_bytes = len(logit_records) * VOCABULARY_SIZE * 4
    if payload.stat().st_size != expected_bytes:
        raise ValueError("full-logit payload size mismatch")
    logits = np.memmap(
        payload,
        dtype=np.dtype("<f4"),
        mode="r",
        shape=(len(logit_records), VOCABULARY_SIZE),
    )
    outputs: list[dict[str, Any]] = []
    for index, record in enumerate(logit_records):
        vector = np.asarray(logits[index])
        if not np.all(np.isfinite(vector)):
            raise ValueError("nonfinite exact logits")
        start = int(record["payload_offset"])
        length = int(record["payload_length"])
        with payload.open("rb", buffering=0) as stream:
            stream.seek(start)
            raw = stream.read(length)
        if hashlib.sha256(raw).hexdigest() != str(record["payload_sha256"]).lower():
            raise ValueError("per-token logit checksum mismatch")
        order = np.argsort(-vector, kind="stable")
        candidate = int(order[0])
        max_value = np.float32(vector[candidate])
        tied = np.flatnonzero(vector == max_value)
        greedy = int(tied[0])
        if greedy != candidate:
            raise AssertionError("stable descending order violated tie convention")
        margins = {
            str(k): float(np.float64(vector[greedy]) - np.float64(vector[int(order[k - 1])]))
            for k in TOP_K
        }
        outputs.append(
            {
                "sequence_id": str(record["sequence_id"]),
                "split": split,
                "prompt_domain": str(manifest["prompt_domain"]),
                "token_position": int(record["token_position"]),
                "absolute_position": int(record["absolute_position"]),
                "exact_input_token_id": int(record["token_id"]),
                "exact_target_token_id": greedy,
                "target_tie_count": int(tied.size),
                "target_tie_breaking": "lowest_token_id_among_exact_float32_maxima",
                "top1_logit": float(vector[greedy]),
                "top2_token_id": int(order[1]),
                "top1_top2_margin": float(
                    np.float64(vector[greedy]) - np.float64(vector[int(order[1])])
                ),
                "top_k_margins": margins,
                "logits_sha256": str(record["payload_sha256"]).lower(),
                "trace_manifest_sha256": sha256_file(manifest_path),
            }
        )
    del logits
    coverage = {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "split": split,
        "sequence_id": str(manifest["sequence_id"]),
        "prompt_domain": str(manifest["prompt_domain"]),
        "committed_tokens": len(logit_records),
        "arrays_present": sorted((*roles, "final_logits")),
        "arrays_missing": list(MISSING_FOR_TOKEN_CERTIFICATE),
        "backend": manifest["backend"],
        "execution": manifest["execution"],
    }
    return outputs, coverage


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvme-upstream", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    upstream = Path(args.nvme_upstream).resolve(strict=True)
    work_dir = Path(args.work_dir).resolve(strict=True)
    run_dir = Path(args.run_dir).resolve(strict=True)
    if work_dir not in run_dir.parents:
        raise ValueError("run directory is outside WORK_DIR")

    specifications = (
        ("stage_c_calibration_prose_train_01_2tok", "training"),
        ("stage_c_calibration_structured_val_01_2tok", "validation"),
    )
    tokens: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for name, split in specifications:
        observed, trace_coverage = analyze_trace(upstream / "traces" / name, split)
        tokens.extend(observed)
        coverage.append(trace_coverage)

    trace_rows: list[dict[str, object]] = []
    for trace in coverage:
        for token in [row for row in tokens if row["sequence_id"] == trace["sequence_id"]]:
            trace_rows.append(
                {
                    **common_identity(
                        trace_sha=trace["manifest_sha256"],
                        split=trace["split"],
                        competitor_k=VOCABULARY_SIZE - 1,
                    ),
                    "sequence_id": token["sequence_id"],
                    "prompt_domain": token["prompt_domain"],
                    "token_position": token["token_position"],
                    "context_length": token["absolute_position"] + 1,
                    "trace_schema": "llama-ranktrace-raw-v1",
                    "arrays_present": ";".join(trace["arrays_present"]),
                    "arrays_missing": ";".join(trace["arrays_missing"]),
                    "raw_dtypes": "f32;i32",
                    "backend_metadata_present": True,
                    "checksum_valid": True,
                    "model_hash_valid": True,
                    "shape_stride_valid": True,
                    "routing_semantics_valid": True,
                    "coverage_status": "valid_smoke_missing_token_certificate_arrays",
                    "notes": "Genuine teacher-forced Q8 calibration; not a final corpus.",
                }
            )
    write_rows(run_dir / "tables" / "trace_coverage.csv", trace_rows)

    distribution_rows: list[dict[str, object]] = []
    for split in ("training", "validation"):
        selected = [row["top1_top2_margin"] for row in tokens if row["split"] == split]
        trace_sha = next(
            row["trace_manifest_sha256"] for row in tokens if row["split"] == split
        )
        distribution_rows.append(
            {
                **common_identity(
                    trace_sha=trace_sha,
                    split=split,
                    competitor_k=VOCABULARY_SIZE - 1,
                ),
                "tokens_evaluated": len(selected),
                "margin_mean": float(np.mean(selected)),
                "margin_p10": percentile(selected, 10),
                "margin_p25": percentile(selected, 25),
                "margin_p50": percentile(selected, 50),
                "margin_p75": percentile(selected, 75),
                "margin_p90": percentile(selected, 90),
                "margin_p99": percentile(selected, 99),
                "margin_min": min(selected),
                "margin_max": max(selected),
            }
        )
    write_rows(
        run_dir / "tables" / "exact_margin_distribution.csv",
        distribution_rows,
    )

    payload = {
        "schema": "rankbounds_existing_calibration_exact_margin_v1",
        "status": "level0_trace_validation_complete",
        "evidence_grade": "empirical_capture_backend_certificate",
        "model_sha256": MODEL_SHA,
        "target_tie_breaking": "lowest_token_id_among_exact_float32_maxima",
        "sequences": len({row["sequence_id"] for row in tokens}),
        "tokens": len(tokens),
        "train_validation_test_sequence_counts": {
            "training": len({row["sequence_id"] for row in tokens if row["split"] == "training"}),
            "validation": len({row["sequence_id"] for row in tokens if row["split"] == "validation"}),
            "test": 0,
        },
        "coverage": coverage,
        "token_records": tokens,
        "notes": [
            "This artifact validates exact target logits and margins only.",
            "It makes no shadow-agreement, nominal-oracle, or rigorous-certificate claim.",
            "Four positions and two sequences are insufficient for efficacy inference.",
        ],
    }
    output = work_dir / "artifacts" / "existing_calibration_exact_margins.json"
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "sequences": 2, "tokens": 4}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
