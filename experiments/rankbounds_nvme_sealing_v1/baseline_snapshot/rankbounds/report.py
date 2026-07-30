"""Compact Markdown reporting without optional rendering dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .tables import read_table, summarize_availability


def _markdown_table(
    frame: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    max_rows: int = 20,
) -> str:
    selected = frame if columns is None else frame[list(columns)]
    selected = selected.head(max_rows)
    if selected.empty:
        return "_Unavailable: zero rows._"

    def clean(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    labels = [str(column) for column in selected.columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join("---" for _ in labels) + " |",
    ]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(clean(value) for value in values) + " |")
    return "\n".join(lines)


def generate_report(
    run_dir: str | Path,
    *,
    blocked_reason: str | None,
    primary_codec: str | None,
) -> Path:
    directory = Path(run_dir)
    tables_dir = directory / "tables"
    availability = summarize_availability(
        tables_dir,
        evidence_kinds={
            "T00": "measured",
            "T01": "measured_from_GGUF",
            "T02": "measured_real_weights",
            "T16": "partial_measured_weight_validation",
            "T18": "partial_measured_and_derived_weight_memory",
            "T20": "partial_real_weight_and_controlled_unit_soundness",
        },
    )
    t00 = read_table(tables_dir, "T00")
    t01 = read_table(tables_dir, "T01")
    t02 = read_table(tables_dir, "T02")
    t16 = read_table(tables_dir, "T16")
    t18 = read_table(tables_dir, "T18")
    t20 = read_table(tables_dir, "T20")

    lines = [
        "# Rank-Bound Qwen3.6 Q8 Report",
        "",
        "## Scope and evidence",
        "",
        (
            "This run uses the authoritative local Qwen3.6-35B-A3B Q8_0 "
            "GGUF from its source codes and binary16 block scales. Synthetic "
            "data appears only in correctness tests; no synthetic sealing "
            "rate is reported as a Qwen result."
        ),
        "",
    ]
    if blocked_reason:
        lines.extend(
            (
                f"**Activation-dependent scientific stages are blocked:** "
                f"{blocked_reason}",
                "",
                "Accordingly, T03-T15, T17, and T19 plus activation-dependent "
                "parts of T16/T20 remain header-only. No values were imputed.",
                "",
            )
        )
    if primary_codec:
        lines.extend(
            (
                f"Primary codec selected from real-weight T02 evidence: "
                f"`{primary_codec}`. This is a weight-residual choice only; "
                "real-trace sealing/traffic evidence is still required before "
                "a production choice.",
                "",
            )
        )

    lines.extend(
        (
            "## T00 — Environment and provenance",
            "",
            _markdown_table(
                t00,
                columns=(
                    "run_id",
                    "model_path",
                    "model_sha256",
                    "model_bytes",
                    "gguf_version",
                    "gpu",
                    "gpu_vram_bytes",
                    "cpu",
                    "ram_bytes",
                    "arithmetic_contract",
                    "target_rounding_dtype",
                ),
            ),
            "",
            "## T01 — Real routed Q8 tensor inventory",
            "",
        )
    )
    if t01.empty:
        lines.append("_Unavailable: zero rows._")
    else:
        aggregate = (
            t01.groupby(["projection", "quant_type"], as_index=False)
            .agg(
                expert_matrices=("tensor_name", "size"),
                layers=("layer", "nunique"),
                experts_per_layer=("expert", "nunique"),
                output_dim=("output_dim", "first"),
                input_dim=("input_dim", "first"),
                encoded_bytes=("encoded_bytes", "sum"),
            )
            .sort_values(["projection", "quant_type"])
        )
        lines.append(_markdown_table(aggregate))
    lines.extend(("", "## T02 — Q8FP2 reconstruction and residuals", ""))
    if t02.empty:
        lines.append("_Unavailable: zero rows._")
    else:
        aggregate = (
            t02.groupby("codec", as_index=False)
            .agg(
                real_matrices=("weights", "size"),
                real_weights=("weights", "sum"),
                dequant_mismatches=("dequant_mismatch_count", "sum"),
                max_reconstruction_error=(
                    "max_abs_reconstruction_error",
                    "max",
                ),
                mean_abs_residual=("mean_abs_residual", "mean"),
                rms_residual=("rms_residual", "mean"),
                max_abs_residual=("max_abs_residual", "max"),
                residual_encoded_bytes=("residual_encoded_bytes", "sum"),
            )
            .sort_values("rms_residual")
        )
        lines.append(_markdown_table(aggregate))

    requested_summaries = (
        ("T03", "Trace coverage"),
        ("T04", "Offline/backend agreement"),
        ("T06", "Core unresolved fractions"),
        ("T07", "First-seal waterfall"),
        ("T08", "Complete-vector/layer sealing"),
        ("T11", "Error budget"),
        ("T13", "Selector regret"),
        ("T15", "Traffic and PCIe model"),
    )
    for table_id, title in requested_summaries:
        frame = read_table(tables_dir, table_id)
        lines.extend(("", f"## {table_id} — {title}", "", _markdown_table(frame)))

    lines.extend(
        (
            "",
            "## T16 — Compute and measured timing",
            "",
            _markdown_table(t16),
            "",
            "## T18 — Memory footprint",
            "",
            _markdown_table(t18),
            "",
            (
                "T18 is partial: it measures/derives the authoritative GGUF "
                "and routed base/residual storage only. Basis trees, root "
                "coefficients, previews, metadata ring buffers, activation "
                "traces, and evaluation temporaries are unavailable until "
                "the real-trace stage is integrated."
            ),
            "",
            "## T19 — Throughput projection",
            "",
            _markdown_table(read_table(tables_dir, "T19")),
            "",
            "## T20 — Soundness audit",
            "",
            _markdown_table(t20),
            "",
            "## Table availability",
            "",
            _markdown_table(
                availability,
                columns=(
                    "table_id",
                    "row_count",
                    "availability",
                    "evidence_kind",
                    "units",
                ),
                max_rows=30,
            ),
            "",
            "## Interpretation limit",
            "",
            (
                "T00-T02 establish authentic model provenance, tensor geometry, "
                "source Q8_0 access, and exact Q8FP2 reconstruction. They do "
                "not establish any of u_g, u_u, u_d^expert, or u_d^aggregate. "
                "Those statistics require genuine held-out Qwen traces and "
                "backend agreement evidence."
            ),
            "",
        )
    )
    destination = directory / "REPORT.md"
    temporary = destination.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(destination)
    return destination
