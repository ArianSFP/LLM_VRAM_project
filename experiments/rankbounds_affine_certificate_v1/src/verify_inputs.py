"""Verify immutable source inputs and write local provenance."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


EXPECTED_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
EXPECTED_MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(8 << 20):
            value.update(block)
    return value.hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(args: argparse.Namespace) -> int:
    work = Path(args.work_dir).resolve()
    repo = Path(args.repository).resolve()
    source = Path(args.source_dir).resolve()
    model = Path(args.model).resolve()
    snapshot = json.loads(
        (work / "provenance" / "repository_outside_before.json").read_text(
            encoding="utf-8"
        )
    )
    model_entries = [
        row for row in snapshot["files"] if row["path"] == model.relative_to(repo).as_posix()
    ]
    if len(model_entries) != 1:
        raise ValueError("model missing or duplicated in repository snapshot")
    model_entry = model_entries[0]
    if model_entry["sha256"] != EXPECTED_MODEL_SHA:
        raise ValueError(
            f"model SHA {model_entry['sha256']} != {EXPECTED_MODEL_SHA}"
        )

    commit = subprocess.check_output(
        [
            "git",
            "-c",
            f"safe.directory={repo.as_posix()}",
            "rev-parse",
            "HEAD",
        ],
        cwd=repo,
        text=True,
    ).strip()
    if commit != EXPECTED_COMMIT:
        raise ValueError(f"source commit {commit} != {EXPECTED_COMMIT}")

    source_src = source / "src"
    sys.path.insert(0, str(source_src))
    from token_certification.model_io import ModelFinalHead  # type: ignore
    from token_certification.traces import load_raw_final_layer  # type: ignore

    trace_root = source / "traces" / "pilot_128_q8_contract_20260730"
    trace_dirs = sorted(path for path in trace_root.iterdir() if path.is_dir())
    if len(trace_dirs) != 16:
        raise ValueError(f"trace sequence count {len(trace_dirs)} != 16")
    trace_rows: list[dict[str, Any]] = []
    sequence_ids: set[str] = set()
    token_count = 0
    for path in trace_dirs:
        records = load_raw_final_layer(path)
        if len(records) != 8:
            raise ValueError(f"{path.name} has {len(records)} positions, expected 8")
        sequence_ids.update(record.sequence_id for record in records)
        token_count += len(records)
        trace_rows.append(
            {
                "source_path": str(path),
                "manifest_sha256": digest(path / "manifest.json"),
                "trace_payload_sha256_values": sorted(
                    {record.trace_payload_sha256 for record in records}
                ),
                "tokens": len(records),
                "sequence_ids": sorted({record.sequence_id for record in records}),
                "all_level3_available": all(record.level3_available for record in records),
            }
        )
    if len(sequence_ids) != 16 or token_count != 128:
        raise ValueError(f"trace corpus has {len(sequence_ids)} sequences/{token_count} tokens")

    with ModelFinalHead.open(model) as opened:
        metadata = opened.gguf.metadata
        geometry = {
            "layers": int(metadata["qwen35moe.block_count"]),
            "experts": int(metadata["qwen35moe.expert_count"]),
            "selected_experts": int(metadata["qwen35moe.expert_used_count"]),
            "residual_width": int(metadata["qwen35moe.embedding_length"]),
            "expert_intermediate_width": int(
                metadata["qwen35moe.expert_feed_forward_length"]
            ),
            "unembedding_shape": list(opened.unembedding.shape),
            "epsilon": opened.epsilon,
        }
    expected_geometry = {
        "layers": 40,
        "experts": 256,
        "selected_experts": 8,
        "residual_width": 2048,
        "expert_intermediate_width": 512,
    }
    for key, expected in expected_geometry.items():
        if geometry[key] != expected:
            raise ValueError(f"geometry {key}={geometry[key]} != {expected}")

    verification = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "model": {
            "absolute_path": str(model),
            "file_size_bytes": int(model_entry["bytes"]),
            "observed_sha256": model_entry["sha256"],
            "expected_sha256": EXPECTED_MODEL_SHA,
            "sha256_verified": True,
            "hash_source": "full repository_outside_before streaming snapshot",
            "opened_read_only_mmap": True,
        },
        "geometry": geometry,
        "trace_set": {
            "root": str(trace_root),
            "sequences": len(sequence_ids),
            "tokens": token_count,
            "all_payloads_authenticated_by_source_reader": True,
            "records": trace_rows,
        },
    }
    write(work / "provenance" / "model_verification.json", verification)

    reused: list[dict[str, Any]] = []
    paths = [
        source / "REPORT.md",
        source / "MATHEMATICAL_CONTRACT.md",
        source / "BACKEND_ARITHMETIC_CONTRACT_NOTES.md",
        source / "BUILD_BLOCKER.md",
        source
        / "runs"
        / "nominal_validation_top2_corrected_ranks0_64_20260730"
        / "tables"
        / "nominal_vjp_oracle.csv",
        source
        / "runs"
        / "nominal_validation_top2_corrected_ranks0_64_20260730"
        / "basis_training.json",
    ]
    for path in paths:
        reused.append(
            {
                "source_path": str(path),
                "sha256": digest(path),
                "source_run_id": (
                    "nominal_validation_top2_corrected_ranks0_64_20260730"
                    if "nominal_validation" in str(path)
                    else "source_experiment_documentation"
                ),
                "evidence_grade": (
                    "nominal_vjp_oracle" if "nominal_validation" in str(path) else "correctness_only"
                ),
                "model_sha256": EXPECTED_MODEL_SHA,
                "trace_schema": "authenticated_raw_callback_v1",
                "sequence_split": "train_and_validation_only",
                "use": "baseline_reproduction_or_method_input",
                "opened_read_only": True,
            }
        )
    for row in trace_rows:
        reused.append(
            {
                "source_path": row["source_path"],
                "sha256": row["manifest_sha256"],
                "source_run_id": "pilot_128_q8_contract_20260730",
                "evidence_grade": "genuine_activation_input",
                "model_sha256": EXPECTED_MODEL_SHA,
                "trace_schema": "authenticated_raw_callback_v1",
                "sequence_split": row["sequence_ids"][0].split("_")[-2],
                "use": "train_validation_or_frozen_test_by_sequence_manifest",
                "opened_read_only": True,
            }
        )
    write(work / "provenance" / "reused_artifacts.json", reused)

    environment = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "processor": platform.processor(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "low_memory_nvme_experiment_timing": True,
        "timing_not_production_throughput": True,
    }
    write(work / "provenance" / "environment.json", environment)
    print(json.dumps({"commit": commit, "model_sha": model_entry["sha256"], "tokens": token_count}))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--work-dir", required=True)
    result.add_argument("--repository", required=True)
    result.add_argument("--source-dir", required=True)
    result.add_argument("--model", required=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main(parser().parse_args()))
