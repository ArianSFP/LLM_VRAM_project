"""Orchestration for the completed real-weight stage and blocked trace stage."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Callable

import pandas as pd

from .diagnostics import (
    t01_rows,
    t02_rows,
    t18_weight_memory_rows,
    t20_reconstruction_rows,
    t20_reference_unit_rows,
)
from .gguf import read_gguf
from .provenance import (
    environment_json,
    environment_row,
    load_model_config,
    resolve_model_path,
    verify_configured_hash,
    write_json_atomic,
)
from .q8_store import Q8Store
from .report import generate_report
from .tables import create_all_tables, table_path, write_rows_atomic


TRACE_BLOCKER = (
    "no genuine activation/reference trace and no locally installed "
    "trace-capable llama.cpp build for this exact GGUF"
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_blocker(
    destination: str | Path,
    *,
    project_root: Path,
    model_path: Path,
    model_sha256: str,
) -> Path:
    path = Path(destination)
    content = f"""# Blocked Real-Qwen Scientific Run

## Missing resource

A genuine activation/reference trace for the exact model below, or a
trace-only llama.cpp backend capable of capturing it.

- Model: `{model_path}`
- SHA-256: `{model_sha256}`

The GGUF itself is available and has been used for real-weight T00-T02.

## Exact commands attempted

```powershell
Get-Command llama-cli,llama-server,llama-bench,ollama,lms,cmake,ninja,nvcc,cl,clang,gcc -ErrorAction SilentlyContinue | Select-Object Name,Source,Version
```

Result: no matching executable was found; PowerShell returned exit code 1
with no rows.

```powershell
rg --files -g '*.npz' -g '*.npy' -g '*.h5' -g '*.hdf5' -g '*.parquet' -g '*.safetensors' .
```

Result: no trace-like file was found; `rg` returned exit code 1 with no
matches. A capture/inference command could not be attempted because no
trace-capable backend executable or build toolchain exists locally.

## Files and paths inspected

- Project root: `{project_root}`
- `QWEN_Q8_GGUF_PATH`: checked by the resolver
- `LLAMA_CPP_ROOT`: checked; no usable checkout was configured
- `llama-cli`, `llama-server`, `llama-bench`, CMake, Ninja, MSVC, GCC,
  Clang, CUDA toolkit, Ollama, and LM Studio: no local trace-capable toolchain
  was found during the environment audit
- Workspace trace formats (`.npz`, `.npy`, HDF5, Parquet, safetensors):
  none supplied

## Valid implemented components

- safe GGUF v2/v3 metadata and tensor parser;
- source-preserving Q8_0 scale-bit/code reader;
- exact Q8FP2 codec splits and real-weight reconstruction diagnostics;
- exact IEEE float16/float32 rounding-cell containment;
- float64 rank/tail/metadata intervals and exact residual-row fallback;
- routed aggregate intervals;
- fixed-basis and path-orthogonal tree structures;
- versioned trace adapter with hash/shape/finite validation;
- T00-T22 schemas and honest header-only blocked tables;
- deterministic unit tests.

The generic training, selector, occurrence-evaluation, and table-writing
libraries are implemented and tested. A concrete trace-to-pilot CLI is not
claimed complete: it must bind to the captured backend arithmetic envelope
and exact tensor semantics after T04 replay agreement is established.

## Exact next action

Pin a current llama.cpp commit supporting `qwen35moe`, build a separate
trace-only executable around `llama_context_params.cb_eval`, and capture only:

```text
attn_post_norm-L
ffn_moe_topk-L
ffn_moe_weights_norm/scaled-L
ffn_moe_gate/up-L or fused ffn_moe_gate_up-L
ffn_moe_swiglu-L
ffn_moe_down-L
ffn_moe_weighted-L
ffn_moe_out-L
```

Preserve dtype bits, dimensions, strides, selected expert IDs, and routing
weights; shard by sequence/layer and checksum every shard. First run an
uninstrumented-versus-callback output comparison. Then validate the resulting
manifest and wire its measured arithmetic envelope into the existing
training/evaluation harness:

```powershell
python -m rankbounds.cli trace-check --manifest <manifest.json>
```

Do not use the trace build for performance timing.
"""
    _write_text_atomic(path, content)
    return path


def run_real_weight_stage(
    project_root: str | Path,
    output_dir: str | Path,
    *,
    model: str | Path | None = None,
    layers: tuple[int, ...] = (0, 13, 26, 39),
    experts: tuple[int, ...] = (0, 1, 31, 63, 127, 191, 254, 255),
    codecs: tuple[str, ...] = (
        "high2_trunc",
        "high2_centered",
        "four_level_exact_residual",
    ),
    verify_hash: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    tables_dir = destination / "tables"
    plots_dir = destination / "plots"
    plots_dir.mkdir(exist_ok=True)
    create_all_tables(tables_dir, overwrite=True)

    config = load_model_config(root)
    model_path = resolve_model_path(root, model)
    model_sha = (
        verify_configured_hash(root, model_path)
        if verify_hash
        else str(config.get("model_sha256", "unverified"))
    )
    hash_verification = (
        "verified_full_sha256"
        if verify_hash
        else "skipped_using_configured_digest"
    )
    gguf = read_gguf(model_path)
    gguf.validate_layout(strict_tensor_types=True)
    routed = gguf.discover_routed_expert_tensors()
    run_id = (
        "real_qwen_weight_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    arithmetic_contract = str(
        config.get(
            "arithmetic_contract",
            "q8_0_binary16_scale_int8_codes_float64_matvec",
        )
    )
    rounding_dtype = str(config.get("target_rounding_dtype", "float32"))
    seed = int(config.get("seed", 20260729))

    environment = environment_row(
        root,
        gguf,
        model_sha256=model_sha,
        run_id=run_id,
        arithmetic_contract=arithmetic_contract,
        target_rounding_dtype=rounding_dtype,
        seed=seed,
    )
    write_rows_atomic(tables_dir, "T00", [environment])

    inventory = t01_rows(gguf)
    write_rows_atomic(tables_dir, "T01", inventory)
    shutil.copy2(
        table_path(tables_dir, "T01"), destination / "model_inventory.csv"
    )

    store = Q8Store(gguf)
    decomposition, audit = t02_rows(
        store,
        layers=layers,
        experts=experts,
        codec_names=codecs,
        progress=progress,
    )
    write_rows_atomic(tables_dir, "T02", decomposition)
    decomposition_frame = pd.DataFrame(decomposition)
    codec_summary = (
        decomposition_frame.groupby("codec", as_index=False)
        .agg(
            rms_residual=("rms_residual", "mean"),
            mean_abs_residual=("mean_abs_residual", "mean"),
            dequant_mismatches=("dequant_mismatch_count", "sum"),
        )
        .sort_values(["dequant_mismatches", "rms_residual", "codec"])
    )
    primary_codec = str(codec_summary.iloc[0]["codec"])

    source_bytes_read = int(audit["weights_per_codec"] // 32 * 34)
    write_rows_atomic(
        tables_dir,
        "T16",
        [
            {
                "stage": "real_q8_decomposition_validation",
                "projection": "gate_up_down_subset",
                "cumulative_rank": 0,
                "coefficient_precision": 0,
                "macs": 0,
                "scalar_ops": int(
                    audit["weights_per_codec"] * len(audit["codecs"])
                ),
                "bytes_read_vram": 0,
                "bytes_read_host": source_bytes_read,
                "kernel_or_call_count": int(audit["matrices"]),
                "cpu_ms_measured": float(audit["elapsed_seconds"]) * 1000,
                "gpu_ms_measured": "",
                "h2d_ms_measured": "",
                "sync_ms_measured": "",
                "samples": int(audit["matrices"]),
                "timing_status": "measured_cpu_weight_validation_not_inference",
            }
        ],
    )
    write_rows_atomic(
        tables_dir,
        "T18",
        t18_weight_memory_rows(
            routed, model_bytes=gguf.file_size, codec_name=primary_codec
        ),
    )
    soundness = t20_reconstruction_rows(
        audit, decomposition
    ) + t20_reference_unit_rows(seed)
    write_rows_atomic(tables_dir, "T20", soundness)

    resolved = {
        "run_id": run_id,
        "project_root": str(root),
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "model_hash_verification": hash_verification,
        "layers": list(layers),
        "experts": list(experts),
        "projections": ["gate", "up", "down"],
        "codecs": list(codecs),
        "primary_codec_from_t02": primary_codec,
        "arithmetic_contract": arithmetic_contract,
        "target_rounding_dtype": rounding_dtype,
        "seed": seed,
        "trace_manifest": None,
        "scientific_stage": "blocked_before_activation_dependent_evaluation",
    }
    # JSON is valid YAML 1.2 and avoids an undeclared PyYAML dependency.
    _write_text_atomic(
        destination / "config_resolved.yaml",
        json.dumps(resolved, indent=2, sort_keys=True) + "\n",
    )
    environment_payload = environment_json(environment, gguf)
    environment_payload["model_hash_verification"] = hash_verification
    write_json_atomic(destination / "environment.json", environment_payload)

    failures = [row for row in soundness if int(row["failures"]) != 0]
    q8_reconstruction_mismatches = sum(
        int(row["failures"])
        for row in soundness
        if row["check"] == "q8_reconstruction"
    )
    soundness_violations = sum(
        int(row["failures"])
        for row in soundness
        if row["check"] != "q8_reconstruction"
    )
    blocking_failures = q8_reconstruction_mismatches + soundness_violations
    pd.DataFrame(
        failures,
        columns=[
            "check",
            "projection",
            "codec",
            "method",
            "rank",
            "precision",
            "cases",
            "failures",
            "worst_violation",
            "status",
            "notes",
        ],
    ).to_csv(destination / "soundness_failures.csv", index=False)
    shutil.copy2(
        table_path(tables_dir, "T21"), destination / "hard_cases.csv"
    )
    shutil.copy2(
        table_path(tables_dir, "T03"), destination / "trace_coverage.csv"
    )
    blocker = write_blocker(
        destination / "BLOCKED_REAL_QWEN.md",
        project_root=root,
        model_path=model_path,
        model_sha256=model_sha,
    )
    write_blocker(
        root / "BLOCKED_REAL_QWEN.md",
        project_root=root,
        model_path=model_path,
        model_sha256=model_sha,
    )
    blocked_reason = (
        f"{blocking_failures} blocking correctness failure(s) recorded in T20"
        if blocking_failures
        else TRACE_BLOCKER
    )
    report = generate_report(
        destination,
        blocked_reason=blocked_reason,
        primary_codec=primary_codec,
    )
    summary = {
        "run_id": run_id,
        "status": (
            "blocked_soundness_failure"
            if blocking_failures
            else "blocked_real_activation_trace"
        ),
        "completed_tables": ["T00", "T01", "T02"],
        "partial_tables": ["T16", "T18", "T20"],
        "model_sha256": model_sha,
        "model_hash_verification": hash_verification,
        "gguf_version": gguf.version,
        "tensors": gguf.tensor_count,
        "routed_tensors": len(routed),
        "inventory_rows": len(inventory),
        "t02_rows": len(decomposition),
        "t02_real_matrices": int(audit["matrices"]),
        "t02_real_weights_per_codec": int(audit["weights_per_codec"]),
        "q8_reconstruction_mismatches": int(q8_reconstruction_mismatches),
        "soundness_violations": int(soundness_violations),
        "blocking_failures": int(blocking_failures),
        "primary_codec_from_weight_residual_rms": primary_codec,
        "report": str(report),
        "blocker": str(blocker),
    }
    write_json_atomic(destination / "summary.json", summary)
    return summary
