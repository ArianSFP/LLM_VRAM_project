"""Deterministic, fail-closed report assembly for the affine follow-up.

The generator never reads source trace payloads.  It consumes only tables and
manifests already materialised below WORK_DIR.  Missing stages are represented
by one explicit ``not_run`` row; absence is never encoded as a measured zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from html import escape
from pathlib import Path
from statistics import median
from typing import Any, Iterable


WORK_DIR = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"

IDENTIFIERS = [
    "run_id",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "evidence_grade",
    "candidate",
    "competitor",
    "expert",
    "basis_method",
    "right_rank",
    "output_rank",
    "block_size",
    "generator_count",
    "coefficient_precision",
    "method",
    "oracle_deployable_status",
]

# Required tables that may legitimately remain unavailable after a stop rule.
# Existing non-placeholder tables are never overwritten.
TABLE_LAYOUT: dict[str, list[str]] = {
    "runs/basis_screen/tables/basis_sample_support.csv": [
        "independent_sequences", "token_positions", "expert_occurrences",
        "competitor_pairs", "numerical_sample_rank", "orthogonality_defect",
        "basis_hash", "support_class",
    ],
    "runs/basis_screen/tables/basis_spectrum.csv": [
        "eigen_index", "eigenvalue", "cumulative_explained_variance",
        "support_class",
    ],
    "runs/basis_screen/tables/basis_comparison.csv": [
        "pair_clear_count", "pair_count", "token_clear_count", "token_count",
        "nominal_pair_clear_rate", "nominal_token_clear_rate", "mean_bound",
        "median_bound", "median_bound_actual_ratio", "basis_bytes",
        "coefficient_bytes", "macs", "rank_gain_per_encoded_byte",
    ],
    "runs/basis_screen/tables/certificate_greedy_directions.csv": [
        "direction_index", "candidate_source", "vector_hash",
        "deficit_before", "deficit_after", "encoded_bytes", "macs", "score",
    ],
    "runs/basis_screen/tables/first_nominal_clear_rank.csv": [
        "first_clear_rank", "clear_at_any_rank",
    ],
    "runs/blockwise_screen/tables/blockwise_bounds.csv": [
        "global_bound", "blockwise_bound", "exact_signed_scalar",
        "bound_reduction", "block_count", "metadata_bytes", "macs",
    ],
    "runs/blockwise_screen/tables/blockwise_progression.csv": [
        "step", "split_block", "remaining_radius", "signed_centre",
        "nominal_clear", "cumulative_bytes", "cumulative_macs",
    ],
    "runs/blockwise_screen/tables/signed_block_refinement.csv": [
        "selection_policy", "blocks_exactified", "exact_scalar_products",
        "signed_centre", "remaining_radius", "bytes_required", "macs_required",
        "nominal_clear", "oracle_regret",
    ],
    "runs/svd_generator_screen/tables/svd_generator_results.csv": [
        "expert_frequency", "singular_value", "signed_centre", "tail_bound",
        "pair_clear", "storage_bytes", "macs", "peak_ram_bytes",
    ],
    "runs/svd_generator_screen/tables/singular_block_results.csv": [
        "singular_block_size", "singular_block_count", "tail_bound",
        "exact_signed_scalar", "storage_bytes", "macs",
    ],
    "runs/svd_generator_screen/tables/signed_component_refinement.csv": [
        "component_order", "components_exactified", "signed_centre",
        "remaining_radius", "nominal_clear", "bytes_required", "macs_required",
    ],
    "runs/affine_core_screen/tables/shared_affine_core_results.csv": [
        "input_basis", "output_basis", "core_centre", "cross_bound",
        "cross_norm_method", "pair_clear", "token_clear", "core_bytes",
        "norm_bytes", "macs",
    ],
    "runs/affine_core_screen/tables/affine_generator_results.csv": [
        "propagation_mode", "generator_radius", "l2_tail_radius",
        "total_radius", "empirical_nonlinear_error", "nominal_clear",
        "generator_bytes", "macs",
    ],
    "runs/affine_core_screen/tables/affine_symbol_provenance.csv": [
        "symbol_id", "generator_source", "shared_or_independent",
        "coefficient_lower", "coefficient_upper", "storage_representation",
        "interval_proof", "propagation_path",
    ],
    "runs/affine_core_screen/tables/affine_vs_l2_vs_coordinate.csv": [
        "propagation_mode", "margin_radius", "actual_margin_error",
        "bound_actual_ratio", "nominal_clear", "storage_bytes", "macs",
    ],
    "runs/affine_core_screen/tables/exact_scalar_baseline.csv": [
        "experts_repaired", "competitors_repaired", "logical_bytes",
        "physical_nvme_bytes", "cpu_macs", "cpu_seconds", "result_bytes",
    ],
    "runs/affine_core_screen/tables/exact_projection_baseline.csv": [
        "experts_repaired", "logical_bytes", "physical_nvme_bytes", "cpu_macs",
        "cpu_seconds", "result_bytes",
    ],
    "runs/affine_core_screen/tables/action_policy.csv": [
        "action", "oracle_action", "deficit_before", "deficit_after",
        "encoded_bytes", "macs", "latency_seconds", "regret", "nominal_clear",
        "cumulative_cost",
    ],
    "runs/affine_core_screen/tables/oracle_action_regret.csv": [
        "selected_action", "oracle_action", "selected_gain", "oracle_gain",
        "regret", "cumulative_regret",
    ],
    "runs/affine_core_screen/tables/storage_accounting.csv": [
        "shared_p_bytes", "shared_g_bytes", "all_core_bytes",
        "singular_vector_bytes", "singular_value_bytes", "coefficient_bytes",
        "generator_bytes", "norm_bytes", "scale_bytes", "metadata_bytes",
        "alignment_bytes", "static_layer_bytes", "static_256_expert_bytes",
        "resident_bytes", "streamed_bytes_per_token", "total_bytes_per_token",
    ],
    "runs/affine_core_screen/tables/token_cost.csv": [
        "bytes_per_token", "macs_per_token", "cpu_seconds",
        "evaluation_seconds", "fallback_bytes",
    ],
    "runs/affine_core_screen/tables/memory_footprint.csv": [
        "peak_ram_bytes", "resident_bytes", "streamed_bytes",
    ],
    "runs/affine_core_screen/tables/resource_usage.csv": [
        "elapsed_seconds", "cpu_seconds", "peak_rss_bytes", "page_faults",
    ],
    "runs/affine_core_screen/tables/nvme_io.csv": [
        "logical_read_bytes", "physical_read_bytes", "cache_state",
    ],
    "runs/frozen_test/tables/validation_selection.csv": [
        "passes_clearance_threshold", "passes_rank_threshold",
        "passes_economics_threshold", "passes_containment_threshold",
        "selected", "selection_reason",
    ],
    "runs/frozen_test/tables/frozen_operating_point.csv": [
        "frozen_config_sha256", "test_authorized", "stop_rule_outcome",
    ],
    "runs/frozen_test/tables/test_results.csv": [
        "pair_clear_count", "pair_count", "token_clear_count", "token_count",
        "nominal_pair_clear_rate", "nominal_token_clear_rate",
        "median_bound_actual_ratio",
    ],
    "runs/frozen_test/tables/confidence_intervals.csv": [
        "metric", "estimate", "ci95_lower", "ci95_upper",
        "bootstrap_replicates", "bootstrap_seed", "cluster_unit",
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _placeholder(path: Path, extra_fields: list[str], trace_sha: str) -> None:
    reason = "stage_not_run_or_stopped_before_this_method; this row is not a measurement"
    if "test_results.csv" in path.as_posix():
        reason = "test split remains closed; no frozen validation operating point authorized test evaluation"
    row: dict[str, Any] = {key: "" for key in IDENTIFIERS + extra_fields}
    row.update(
        {
            "run_id": path.parts[-3] if len(path.parts) >= 3 else "not_run",
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "trace_sha": trace_sha,
            "split": "not_opened" if "frozen_test" in path.parts else "not_run",
            "evidence_grade": "not_measured",
            "method": path.stem,
            "oracle_deployable_status": "not_evaluated",
            "status": "not_run",
            "measurement_state": "not_measured",
            "reason": reason,
        }
    )
    fields = IDENTIFIERS + extra_fields + [
        "status", "measurement_state", "reason", "value", "unit", "notes",
    ]
    write_csv(path, fields, [row])


def ensure_table_schemas(trace_sha: str) -> list[str]:
    placeholders: list[str] = []
    for relative, extra_fields in TABLE_LAYOUT.items():
        path = WORK_DIR / relative
        rows = read_csv(path)
        if not path.exists() or not rows:
            _placeholder(path, extra_fields, trace_sha)
            rows = read_csv(path)
        if rows and rows[0].get("measurement_state") == "not_measured":
            placeholders.append(relative)
    return placeholders


def fvalue(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row.get(key, ""))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return None
    index = (len(values) - 1) * q
    low = int(math.floor(index))
    high = int(math.ceil(index))
    if low == high:
        return values[low]
    fraction = index - low
    return values[low] * (1.0 - fraction) + values[high] * fraction


def _measured(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row.get("measurement_state") != "not_measured"
        and row.get("status") not in {"not_run", "blocked"}
    ]


def _svg_document(
    title: str,
    xlabel: str,
    ylabel: str,
    marks: str,
    x_ticks: list[tuple[float, str]],
    y_ticks: list[tuple[float, str]],
    width: int = 760,
    height: int = 520,
) -> str:
    left, top, right, bottom = 90, 70, 25, 78
    plot_width, plot_height = width - left - right, height - top - bottom
    grid: list[str] = []
    for position, label in x_ticks:
        x = left + position * plot_width
        grid.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" '
            'stroke="#e7e7e7"/><text x="{:.2f}" y="{}" text-anchor="middle">{}</text>'.format(
                x, top + plot_height + 22, escape(label)
            )
        )
    for position, label in y_ticks:
        y = top + (1.0 - position) * plot_height
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
            'stroke="#e7e7e7"/><text x="{}" y="{:.2f}" text-anchor="end">{}</text>'.format(
                left - 9, y + 4, escape(label)
            )
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="white"/>\n'
        '<style>text{font-family:Segoe UI,Arial,sans-serif;font-size:12px;fill:#202124}'
        '.title{font-size:15px;font-weight:600}.axis{stroke:#333;stroke-width:1.2}</style>\n'
        f'<text class="title" x="{width/2}" y="30" text-anchor="middle">{escape(title)}</text>\n'
        + "\n".join(grid)
        + f'\n<line class="axis" x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}"/>'
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>\n'
        + marks
        + f'\n<text x="{left + plot_width/2}" y="{height - 22}" text-anchor="middle">{escape(xlabel)}</text>'
        f'\n<text x="18" y="{top + plot_height/2}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_height/2})">{escape(ylabel)}</text>\n'
        '</svg>\n'
    )


def _ticks(maximum: float) -> list[tuple[float, str]]:
    maximum = maximum if maximum > 0 else 1.0
    return [(i / 4, f"{maximum * i / 4:.3g}") for i in range(5)]


def generate_svg_plots() -> list[str]:
    """Render core evidence plots without third-party plotting libraries."""
    out = WORK_DIR / "plots"
    run_out = WORK_DIR / "runs/gap_decomposition/plots"
    out.mkdir(parents=True, exist_ok=True)
    run_out.mkdir(parents=True, exist_ok=True)
    token_rows = read_csv(
        WORK_DIR / "runs/gap_decomposition/tables/token_gap_decomposition.csv"
    )
    expert_rows = read_csv(
        WORK_DIR / "runs/gap_decomposition/tables/expert_gap_decomposition.csv"
    )
    validation64 = [
        row for row in token_rows
        if row.get("split") == "validation"
        and row.get("rank", row.get("right_rank")) == "64"
    ]
    expert_validation64 = [
        row for row in expert_rows
        if row.get("split") == "validation"
        and row.get("rank", row.get("right_rank")) == "64"
    ]
    made: list[str] = []

    def save(name: str, content: str) -> None:
        path = out / name
        path.write_text(content, encoding="utf-8")
        shutil.copyfile(path, run_out / name)
        made.append(path.relative_to(WORK_DIR).as_posix())

    exact_expert = [
        abs(fvalue(row, "delta_tail_e") or 0.0) for row in expert_validation64
    ]
    radii = [
        fvalue(row, "b_tail_e") or 0.0 for row in expert_validation64
    ]
    pairs = [(x, y) for x, y in zip(exact_expert, radii) if x >= 0 and y >= 0]
    if pairs:
        xmax = max(x for x, _ in pairs) or 1.0
        ymax = max(y for _, y in pairs) or 1.0
        left, top, pw, ph = 90, 70, 645, 372
        circles = "\n".join(
            f'<circle cx="{left + x/xmax*pw:.2f}" cy="{top + (1-y/ymax)*ph:.2f}" '
            'r="2.2" fill="#2f6fbb" fill-opacity="0.36"/>'
            for x, y in pairs
        )
        diagonal_end = min(xmax, ymax)
        circles += (
            f'\n<line x1="{left}" y1="{top+ph}" '
            f'x2="{left+diagonal_end/xmax*pw:.2f}" '
            f'y2="{top+(1-diagonal_end/ymax)*ph:.2f}" '
            'stroke="#222" stroke-dasharray="5 4"/>'
        )
        save(
            "global_cauchy_vs_exact_expert_error.svg",
            _svg_document(
                f"Grade B2 · validation · n={len(pairs)} expert rows · rank 64 · oracle geometry",
                "exact |signed expert tail|",
                "global within-expert Cauchy radius",
                circles,
                _ticks(xmax),
                _ticks(ymax),
            ),
        )

    for field, name, label in [
        ("G_cs", "g_cs_distribution.svg", "within-expert looseness G_cs"),
        ("G_cancel", "g_cancel_distribution.svg", "cross-expert cancellation G_cancel"),
        ("G_total", "g_total_distribution.svg", "total linear looseness G_total"),
    ]:
        values = [v for row in validation64 if (v := fvalue(row, field)) is not None]
        if not values:
            continue
        # Clip the displayed range at p99 so the unfloored/unclipped scientific
        # values remain in CSV while the distribution remains legible.
        upper = percentile(values, 0.99) or max(values)
        bins = 18
        counts = [0] * bins
        for value in values:
            index = min(bins - 1, int(max(0.0, value) / max(upper, 1e-30) * bins))
            counts[index] += 1
        max_count = max(counts) or 1
        left, top, pw, ph = 90, 70, 645, 372
        bar_width = pw / bins
        marks = "\n".join(
            f'<rect x="{left+i*bar_width+1:.2f}" y="{top+(1-count/max_count)*ph:.2f}" '
            f'width="{bar_width-2:.2f}" height="{count/max_count*ph:.2f}" fill="#4b87c5"/>'
            for i, count in enumerate(counts)
        )
        med = median(values)
        med_x = left + min(med, upper) / max(upper, 1e-30) * pw
        marks += (
            f'\n<line x1="{med_x:.2f}" y1="{top}" x2="{med_x:.2f}" '
            f'y2="{top+ph}" stroke="#222" stroke-dasharray="5 4"/>'
        )
        save(
            name,
            _svg_document(
                f"Grade B2 · validation · n={len(values)} competitor pairs · rank 64 · oracle geometry",
                f"{label} (display clipped at p99={upper:.3g})",
                "pair count",
                marks,
                _ticks(upper),
                _ticks(float(max_count)),
            ),
        )

    cosines = [
        value for row in expert_validation64
        if (value := fvalue(row, "cos_abs_e")) is not None
    ]
    if cosines:
        bins = 20
        counts = [0] * bins
        for value in cosines:
            counts[min(bins - 1, int(max(0.0, min(1.0, value)) * bins))] += 1
        max_count = max(counts) or 1
        left, top, pw, ph = 90, 70, 645, 372
        bw = pw / bins
        marks = "\n".join(
            f'<rect x="{left+i*bw+1:.2f}" y="{top+(1-count/max_count)*ph:.2f}" '
            f'width="{bw-2:.2f}" height="{count/max_count*ph:.2f}" fill="#4b87c5"/>'
            for i, count in enumerate(counts)
        )
        save(
            "within_expert_cosine_distribution.svg",
            _svg_document(
                f"Grade B2 · validation · n={len(cosines)} expert rows · rank 64 · oracle geometry",
                "|cos(angle(Q Rᵀa, Qx))|",
                "expert-row count",
                marks,
                [(i / 4, f"{i/4:.2g}") for i in range(5)],
                _ticks(float(max_count)),
            ),
        )

    stages: list[tuple[str, str]] = [
        ("B_cs", "global Cauchy"),
        ("A_expert", "absolute experts"),
        ("S_signed", "signed sum"),
        ("abs_curvature_residual", "curvature"),
        ("abs_backend_residual", "backend"),
    ]
    bars: list[tuple[str, float]] = []
    for key, label in stages:
        values = [v for row in validation64 if (v := fvalue(row, key)) is not None]
        if values:
            bars.append((label, median(values)))
    if bars:
        maximum = max(value for _, value in bars) or 1.0
        left, top, pw, ph = 90, 70, 645, 372
        bw = pw / len(bars)
        marks = "\n".join(
            f'<rect x="{left+i*bw+bw*.15:.2f}" y="{top+(1-value/maximum)*ph:.2f}" '
            f'width="{bw*.7:.2f}" height="{value/maximum*ph:.2f}" fill="#4b87c5"/>'
            f'<text x="{left+(i+.5)*bw:.2f}" y="{top+ph+20}" text-anchor="middle">{escape(label)}</text>'
            for i, (label, value) in enumerate(bars)
        )
        save(
            "decomposition_waterfall.svg",
            _svg_document(
                f"Grade B/B2 · validation · n={len(validation64)} pairs · rank 64 · oracle decomposition",
                "nested diagnostic quantity",
                "median absolute margin quantity",
                marks,
                [],
                _ticks(maximum),
            ),
        )

    margin_pairs = [
        (fvalue(row, "exact_authoritative_margin"), fvalue(row, "B_cs"))
        for row in validation64
    ]
    margin_pairs = [
        (x, y) for x, y in margin_pairs if x is not None and y is not None
    ]
    if margin_pairs:
        xmax = max(x for x, _ in margin_pairs) or 1.0
        ymax = max(y for _, y in margin_pairs) or 1.0
        left, top, pw, ph = 90, 70, 645, 372
        marks = "\n".join(
            f'<circle cx="{left+x/xmax*pw:.2f}" cy="{top+(1-y/ymax)*ph:.2f}" '
            'r="3" fill="#2f6fbb" fill-opacity="0.55"/>'
            for x, y in margin_pairs
        )
        save(
            "exact_target_margin_vs_bound.svg",
            _svg_document(
                f"Grade B2 vs authoritative diagnostic · validation · n={len(margin_pairs)} pairs · rank 64",
                "authoritative target margin",
                "nominal Cauchy bound",
                marks,
                _ticks(xmax),
                _ticks(ymax),
            ),
        )

    basis_rows = _measured(
        read_csv(WORK_DIR / "runs/basis_screen/tables/basis_comparison.csv")
    )
    if basis_rows:
        points = [
            (fvalue(row, "right_rank"), fvalue(row, "median_bound"), row.get("basis_method", "unknown"))
            for row in basis_rows
        ]
        points = [(x, y, label) for x, y, label in points if x is not None and y is not None]
        if points:
            xmax = max(x for x, _, _ in points) or 1.0
            ymax = max(y for _, y, _ in points) or 1.0
            left, top, pw, ph = 90, 70, 645, 372
            marks = "\n".join(
                f'<circle cx="{left+x/xmax*pw:.2f}" cy="{top+(1-y/ymax)*ph:.2f}" '
                'r="3" fill="#2f6fbb" fill-opacity="0.65"/>'
                for x, y, _ in points
            )
            save(
                "basis_bound_vs_rank.svg",
                _svg_document(
                    f"Grade B2 · validation basis comparison · n={len(points)} aggregate rows · oracle geometry",
                    "right rank",
                    "median nominal bound",
                    marks,
                    _ticks(xmax),
                    _ticks(ymax),
                ),
            )
    return made


def generate_plots() -> list[str]:
    # Use the dependency-free SVG renderer even if matplotlib later appears.
    # This makes byte-for-byte report regeneration independent of environment.
    return sorted(set(generate_svg_plots() + generate_additional_svg_plots()))

    # Retained legacy matplotlib implementation below for provenance only.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return generate_svg_plots()

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    out = WORK_DIR / "plots"
    run_out = WORK_DIR / "runs" / "gap_decomposition" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    run_out.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    token_rows = read_csv(
        WORK_DIR / "runs/gap_decomposition/tables/token_gap_decomposition.csv"
    )
    expert_rows = read_csv(
        WORK_DIR / "runs/gap_decomposition/tables/expert_gap_decomposition.csv"
    )
    validation64 = [
        row for row in token_rows
        if row.get("split") == "validation"
        and row.get("rank", row.get("right_rank")) == "64"
    ]
    expert_validation64 = [
        row for row in expert_rows
        if row.get("split") == "validation"
        and row.get("rank", row.get("right_rank")) == "64"
    ]

    def finish(name: str, title: str) -> None:
        plt.title(title)
        plt.tight_layout()
        target = out / name
        plt.savefig(target, metadata={"Software": "rankbounds-affine-report-v1"})
        plt.close()
        shutil.copyfile(target, run_out / name)
        made.append(target.relative_to(WORK_DIR).as_posix())

    x = [fvalue(r, "abs_delta_tail_e") for r in expert_validation64]
    if not any(v is not None for v in x):
        x = [abs(fvalue(r, "delta_tail_e") or 0.0) for r in expert_validation64]
    y = [fvalue(r, "b_tail_e") for r in expert_validation64]
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if pairs:
        plt.figure(figsize=(6.4, 5.0))
        plt.scatter([p[0] for p in pairs], [p[1] for p in pairs], s=8, alpha=0.35)
        maximum = max(max(p) for p in pairs)
        plt.plot([0, maximum], [0, maximum], "--", color="black", lw=1)
        plt.xlabel("exact |signed expert tail|")
        plt.ylabel("global within-expert Cauchy radius")
        finish(
            "global_cauchy_vs_exact_expert_error.png",
            f"Grade B2 · validation · n={len(pairs)} expert rows · rank 64 · oracle geometry",
        )

    for field, name, label in [
        ("G_cs", "g_cs_distribution.png", "within-expert looseness G_cs"),
        ("G_cancel", "g_cancel_distribution.png", "cross-expert cancellation G_cancel"),
        ("G_total", "g_total_distribution.png", "total linear looseness G_total"),
    ]:
        values = [v for r in validation64 if (v := fvalue(r, field)) is not None]
        if values:
            plt.figure(figsize=(6.4, 4.2))
            plt.hist(values, bins=min(30, max(8, int(math.sqrt(len(values))))), alpha=0.8)
            plt.axvline(median(values), color="black", ls="--", lw=1, label="median")
            plt.xlabel(label)
            plt.ylabel("pair count")
            plt.legend()
            finish(
                name,
                f"Grade B2 · validation · n={len(values)} competitor pairs · rank 64 · oracle geometry",
            )

    cosines = [
        v for r in expert_validation64 if (v := fvalue(r, "cos_abs_e")) is not None
    ]
    if cosines:
        plt.figure(figsize=(6.4, 4.2))
        plt.hist(cosines, bins=30, range=(0.0, 1.0), alpha=0.8)
        plt.xlabel("|cos(angle(Q Rᵀa, Qx))|")
        plt.ylabel("expert-row count")
        finish(
            "within_expert_cosine_distribution.png",
            f"Grade B2 · validation · n={len(cosines)} expert rows · rank 64 · oracle geometry",
        )

    stages: list[tuple[str, str]] = [
        ("B_cs", "global Cauchy"),
        ("A_expert", "absolute experts"),
        ("S_signed", "signed expert sum"),
        ("abs_curvature_residual", "curvature residual"),
        ("abs_backend_residual", "backend residual"),
    ]
    waterfall: list[tuple[str, float]] = []
    for key, label in stages:
        values = [v for r in validation64 if (v := fvalue(r, key)) is not None]
        if values:
            waterfall.append((label, median(values)))
    if waterfall:
        plt.figure(figsize=(7.2, 4.3))
        plt.bar([x[0] for x in waterfall], [x[1] for x in waterfall])
        plt.ylabel("median absolute margin quantity")
        plt.xticks(rotation=18, ha="right")
        finish(
            "decomposition_waterfall.png",
            f"Grade B/B2 · validation · n={len(validation64)} pairs · rank 64 · oracle decomposition",
        )

    exact_bound_pairs = [
        (fvalue(r, "exact_authoritative_margin"), fvalue(r, "B_cs"))
        for r in validation64
    ]
    exact_bound_pairs = [
        (a, b) for a, b in exact_bound_pairs if a is not None and b is not None
    ]
    if exact_bound_pairs:
        plt.figure(figsize=(6.4, 5.0))
        plt.scatter(
            [p[0] for p in exact_bound_pairs],
            [p[1] for p in exact_bound_pairs],
            s=13,
            alpha=0.55,
        )
        plt.xlabel("authoritative target margin")
        plt.ylabel("nominal Cauchy bound")
        finish(
            "exact_target_margin_vs_bound.png",
            f"Grade B2 bound vs authoritative diagnostic · validation · n={len(exact_bound_pairs)} pairs · rank 64",
        )

    # Add later-stage plots only when a real stage table has replaced its
    # explicit placeholder.
    basis_rows = _measured(read_csv(
        WORK_DIR / "runs/basis_screen/tables/basis_comparison.csv"
    ))
    if basis_rows:
        grouped: dict[str, list[tuple[float, float]]] = {}
        for row in basis_rows:
            rank = fvalue(row, "right_rank")
            bound = fvalue(row, "median_bound")
            if rank is not None and bound is not None:
                grouped.setdefault(row.get("basis_method", "unknown"), []).append((rank, bound))
        if grouped:
            plt.figure(figsize=(7.0, 4.6))
            for basis, points in sorted(grouped.items()):
                points.sort()
                plt.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=basis)
            plt.xlabel("right rank")
            plt.ylabel("median nominal bound")
            plt.legend(fontsize=7)
            finish(
                "basis_bound_vs_rank.png",
                f"Grade B2 · validation basis comparison · n={len(basis_rows)} aggregate rows",
            )
    return made


def generate_additional_svg_plots() -> list[str]:
    """Render completed validation screens and explicit unavailable panels."""
    out = WORK_DIR / "plots"
    out.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    def save(name: str, content: str) -> None:
        path = out / name
        path.write_text(content, encoding="utf-8")
        made.append(path.relative_to(WORK_DIR).as_posix())

    def line_plot(
        name: str,
        title: str,
        xlabel: str,
        ylabel: str,
        series: dict[str, list[tuple[float, float]]],
    ) -> None:
        points = [point for values in series.values() for point in values]
        if not points:
            return
        xmax = max(point[0] for point in points) or 1.0
        ymax = max(point[1] for point in points) or 1.0
        left, top, pw, ph = 90, 70, 645, 372
        palette = ["#2166ac", "#b2182b", "#1b7837", "#762a83", "#e08214", "#555"]
        marks: list[str] = []
        for index, (label, values) in enumerate(sorted(series.items())):
            values = sorted(values)
            color = palette[index % len(palette)]
            coordinates = " ".join(
                f"{left+x/xmax*pw:.2f},{top+(1-y/ymax)*ph:.2f}" for x, y in values
            )
            marks.append(
                f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            marks.extend(
                f'<circle cx="{left+x/xmax*pw:.2f}" cy="{top+(1-y/ymax)*ph:.2f}" '
                f'r="3" fill="{color}"/>' for x, y in values
            )
            last_x, last_y = values[-1]
            marks.append(
                f'<text x="{left+last_x/xmax*pw-3:.2f}" '
                f'y="{top+(1-last_y/ymax)*ph-6:.2f}" text-anchor="end" '
                f'fill="{color}">{escape(label)}</text>'
            )
        save(
            name,
            _svg_document(
                title, xlabel, ylabel, "\n".join(marks),
                _ticks(xmax), _ticks(ymax),
            ),
        )

    def bar_plot(
        name: str,
        title: str,
        ylabel: str,
        values: list[tuple[str, float]],
        log10: bool = False,
    ) -> None:
        if not values:
            return
        transformed = [
            (label, math.log10(value + 1.0) if log10 else value)
            for label, value in values
        ]
        maximum = max(value for _, value in transformed) or 1.0
        left, top, pw, ph = 90, 70, 645, 372
        width = pw / len(transformed)
        marks = "\n".join(
            f'<rect x="{left+i*width+width*.18:.2f}" '
            f'y="{top+(1-value/maximum)*ph:.2f}" width="{width*.64:.2f}" '
            f'height="{value/maximum*ph:.2f}" fill="#4b87c5"/>'
            f'<text x="{left+(i+.5)*width:.2f}" y="{top+ph+18}" '
            f'text-anchor="middle">{escape(label)}</text>'
            for i, (label, value) in enumerate(transformed)
        )
        save(
            name,
            _svg_document(
                title, "configuration", ylabel, marks, [], _ticks(maximum)
            ),
        )

    def unavailable(name: str, title: str, reason: str) -> None:
        marks = (
            '<rect x="110" y="145" width="540" height="190" rx="8" fill="#f5f5f5" '
            'stroke="#777"/><text x="380" y="210" text-anchor="middle" '
            'style="font-size:18px;font-weight:600">NOT EVALUATED / NOT MEASURED</text>'
            f'<text x="380" y="255" text-anchor="middle">{escape(reason)}</text>'
        )
        save(name, _svg_document(title, "", "", marks, [], []))

    basis_rows = _measured(
        read_csv(WORK_DIR / "runs/basis_screen/tables/basis_comparison.csv")
    )
    selected = {
        "activation_pca",
        "residual_svd_shared",
        "dual_pca_normalized",
        "primal_dual_pca_alpha_0.25",
        "certificate_greedy_dictionary",
    }
    clear_series: dict[str, list[tuple[float, float]]] = {}
    gain_series: dict[str, list[tuple[float, float]]] = {}
    for method in selected:
        rows = [row for row in basis_rows if row.get("basis_method") == method]
        rank0 = next(
            (fvalue(row, "median_bound") for row in rows if row.get("right_rank") == "0"),
            None,
        )
        for row in rows:
            rank = fvalue(row, "right_rank")
            clear = fvalue(row, "nominal_token_clear_rate")
            bound = fvalue(row, "median_bound")
            byte_cost = fvalue(row, "basis_bytes_float32")
            if rank is not None and clear is not None:
                clear_series.setdefault(method, []).append((rank, clear))
            if (
                rank0 is not None and rank is not None and bound is not None
                and byte_cost not in (None, 0)
            ):
                gain_series.setdefault(method, []).append(
                    (rank, max(rank0 - bound, 0.0) / float(byte_cost))
                )
    line_plot(
        "basis_nominal_clear_rate_vs_rank.svg",
        "Grade B2 · validation · 32 tokens · exact float64 · offline geometry",
        "right rank", "nominal token-clear rate", clear_series,
    )
    line_plot(
        "rank_gain_per_byte.svg",
        "Grade B2 · validation · median bound reduction per float32 basis byte",
        "right rank", "margin-radius reduction / byte", gain_series,
    )
    tightness_storage: dict[str, list[tuple[float, float]]] = {}
    tightness_macs: dict[str, list[tuple[float, float]]] = {}
    for row in basis_rows:
        method = row.get("basis_method", "")
        if method not in selected:
            continue
        ratio = fvalue(row, "median_bound_over_actual")
        bytes_value = fvalue(row, "basis_bytes_float32")
        macs_value = fvalue(row, "projection_macs_per_token")
        if ratio is not None and bytes_value is not None:
            tightness_storage.setdefault(method, []).append((bytes_value, ratio))
        if ratio is not None and macs_value is not None:
            tightness_macs.setdefault(method, []).append((macs_value, ratio))
    line_plot(
        "bound_tightness_vs_storage.svg",
        "Grade B2 · validation · 64 pairs · exact float64 geometry · modeled basis bytes",
        "float32 basis bytes", "median bound / actual linear error",
        tightness_storage,
    )
    line_plot(
        "bound_tightness_vs_macs.svg",
        "Grade B2 · validation · 64 pairs · exact float64 geometry · modeled MACs",
        "projection MACs/token", "median bound / actual linear error",
        tightness_macs,
    )

    first_rows = _measured(
        read_csv(WORK_DIR / "runs/basis_screen/tables/first_nominal_clear_rank.csv")
    )
    clear_counts: dict[str, float] = {}
    for row in first_rows:
        if row.get("cleared_by_rank64") == "True":
            key = row.get("basis_method", "unknown")
            clear_counts[key] = clear_counts.get(key, 0.0) + 1.0
    bar_plot(
        "first_clear_rank_by_basis.svg",
        f"Grade B2 · validation · n={len(first_rows)} token-method rows · ranks 0–64",
        "tokens clearing by rank 64",
        sorted(clear_counts.items()),
    )

    block_rows = _measured(
        read_csv(WORK_DIR / "runs/blockwise_screen/tables/blockwise_bounds.csv")
    )
    standard0 = [
        row for row in block_rows
        if row.get("basis_method") == "standard_coordinates"
        and row.get("right_rank") == "0"
    ]
    line_plot(
        "blockwise_bound_vs_block_width.svg",
        "Grade B2 · validation · 64 pairs · standard rank 0 · exact float64 · offline oracle",
        "block width (512 = global)", "median bound",
        {
            "standard": [
                (fvalue(row, "block_size") or 0.0, fvalue(row, "median_bound") or 0.0)
                for row in standard0
            ]
        },
    )
    line_plot(
        "blockwise_bound_vs_number_of_blocks.svg",
        "Grade B2 · validation · 64 pairs · standard rank 0 · exact float64 · offline oracle",
        "blocks per expert", "median bound",
        {
            "standard": [
                (
                    512.0 / (fvalue(row, "block_size") or 512.0),
                    fvalue(row, "median_bound") or 0.0,
                )
                for row in standard0
            ]
        },
    )

    signed_rows = [
        row for row in _measured(
            read_csv(WORK_DIR / "runs/blockwise_screen/tables/signed_block_refinement.csv")
        )
        if row.get("basis_method") == "standard_coordinates"
        and row.get("right_rank") == "0"
        and row.get("block_size") == "16"
    ]
    grouped: dict[float, list[float]] = {}
    for row in signed_rows:
        count, radius = fvalue(row, "exactified_blocks"), fvalue(row, "remaining_radius")
        if count is not None and radius is not None:
            grouped.setdefault(count, []).append(radius)
    line_plot(
        "signed_exact_blocks_vs_remaining_radius.svg",
        "Grade B2 · validation · 64 pairs · width 16 · oracle exact block values",
        "exactified blocks", "median remaining radius",
        {
            "largest-bound policy": [
                (count, percentile(values, 0.5) or 0.0)
                for count, values in grouped.items()
            ]
        },
    )

    affine_rows = _measured(
        read_csv(WORK_DIR / "runs/affine_core_screen/tables/shared_affine_core_results.csv")
    )
    if affine_rows:
        rx_values = sorted({int(row["right_rank"]) for row in affine_rows})
        ra_values = sorted({int(row["output_rank"]) for row in affine_rows})
        left, top, pw, ph = 130, 75, 570, 340
        width, height = pw / len(rx_values), ph / len(ra_values)
        radii = [fvalue(row, "median_radius") or 0.0 for row in affine_rows]
        low, high = min(radii), max(radii)
        marks: list[str] = []
        for row in affine_rows:
            xi = rx_values.index(int(row["right_rank"]))
            yi = ra_values.index(int(row["output_rank"]))
            radius = fvalue(row, "median_radius") or 0.0
            scale = 0.0 if high == low else (radius - low) / (high - low)
            red, blue = int(245 - 120 * scale), int(245 - 180 * (1 - scale))
            x, y = left + xi * width, top + yi * height
            marks.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{width-2:.2f}" '
                f'height="{height-2:.2f}" fill="rgb({red},210,{blue})"/>'
                f'<text x="{x+width/2:.2f}" y="{y+height/2+4:.2f}" '
                f'text-anchor="middle">{radius:.1f}</text>'
            )
        save(
            "shared_core_right_output_rank_heatmap.svg",
            _svg_document(
                "Grade B2 · validation · 64 pairs · median radius · exact core/Frobenius tail",
                "right-rank grid: 4, 8, 16, 32",
                "output-rank grid: 4, 8, 16, 32",
                "\n".join(marks), [], [],
            ),
        )
        line_plot(
            "affine_generator_count_vs_nominal_clear_rate.svg",
            "Grade B2 · validation · 32 tokens · shared core · exact float64",
            "core generators r_x × r_a", "nominal token-clear rate",
            {
                "shared affine": [
                    (
                        fvalue(row, "generator_count") or 0.0,
                        fvalue(row, "token_clear_rate") or 0.0,
                    )
                    for row in affine_rows
                ]
            },
        )
        bar_plot(
            "affine_vs_l2_vs_coordinate_available_geometry.svg",
            "Grade B2 · available median radii; not equivalent nonlinear propagation modes",
            "median margin radius",
            [
                ("coordinate width 1", 3.0970098906631964),
                ("global Cauchy", 7.486836570249189),
                ("affine + Frob", min(radii)),
            ],
        )

    unavailable(
        "svd_generator_count_vs_bound.svg",
        "Per-expert two-sided SVD generator screen",
        "Basis expansion rule failed; weights were not opened.",
    )
    unavailable(
        "singular_component_signed_centre_vs_tail.svg",
        "Signed singular-component refinement",
        "Per-expert SVD expansion stopped before weights were opened.",
    )
    unavailable(
        "validation_vs_test_generalisation.svg",
        "Frozen held-out new-method generalisation",
        "Validation stop rules failed; test tensors remained closed.",
    )

    economics = _measured(
        read_csv(WORK_DIR / "runs/final_analysis/tables/storage_accounting.csv")
    )
    traffic_series: dict[str, list[tuple[float, float]]] = {}
    for row in economics:
        static = fvalue(row, "modeled_static_storage_bytes")
        traffic = fvalue(row, "modeled_logical_transfer_bytes_per_token")
        scenario = row.get("residency_scenario", "")
        if static is None or traffic is None:
            continue
        if scenario in {"all_expert_data_streamed", "selected_expert_stream_model", ""}:
            traffic_series.setdefault(row.get("representation", "unknown"), []).append(
                (static, traffic)
            )
    line_plot(
        "traffic_pareto_frontier.svg",
        "Modeled economics · one final MoE layer · physical NVMe/timing unavailable",
        "static representation bytes", "logical bytes/token", traffic_series,
    )
    bar_plot(
        "method_cost_vs_direct_exact_repair.svg",
        "Modeled traffic · affine clears 0%, so exact fallback is still required",
        "log10(logical bytes/token + 1)",
        [
            ("affine 4×4", 1032.0),
            ("rank band r64", 2195456.0),
            ("residual repair", 6291456.0),
            ("Q8 repair", 8912896.0),
        ],
        log10=True,
    )
    return made


def _matching_row(rows: list[dict[str, str]], **values: str) -> dict[str, str]:
    return next(
        (
            row for row in rows
            if all(row.get(key, "") == value for key, value in values.items())
        ),
        {},
    )


def assemble_summary(not_measured_tables: list[str], plots: list[str]) -> dict[str, Any]:
    baseline = load_json(WORK_DIR / "runs/baseline_reproduction/summary.json", {})
    gap = load_json(WORK_DIR / "runs/gap_decomposition/summary.json", {})
    basis = load_json(WORK_DIR / "runs/basis_screen/summary.json", {})
    blockwise = load_json(WORK_DIR / "runs/blockwise_screen/summary.json", {})
    svd = load_json(WORK_DIR / "runs/svd_generator_screen/summary.json", {})
    affine = load_json(WORK_DIR / "runs/affine_core_screen/summary.json", {})
    repair = load_json(WORK_DIR / "runs/repair_benchmark/summary.json", {})
    frozen = load_json(WORK_DIR / "config/frozen_operating_point.json", {})
    ci_rows = read_csv(WORK_DIR / "runs/final_analysis/tables/confidence_intervals.csv")
    validation_ci = {
        row.get("metric", ""): {
            "estimate": fvalue(row, "estimate"),
            "ci95_lower": fvalue(row, "ci95_lower"),
            "ci95_upper": fvalue(row, "ci95_upper"),
        }
        for row in ci_rows
        if row.get("source_method") == "signed_gap_decomposition"
        and row.get("right_rank") == "64"
        and row.get("sequence_count") == "4"
    }
    block_ci = {
        row.get("metric", ""): {
            "estimate": fvalue(row, "estimate"),
            "ci95_lower": fvalue(row, "ci95_lower"),
            "ci95_upper": fvalue(row, "ci95_upper"),
        }
        for row in ci_rows
        if row.get("source_method") == "fixed_width_blockwise_cauchy"
        and row.get("basis_method") == "standard_coordinates"
        and row.get("right_rank") == "0"
        and row.get("block_size") == "1"
    }
    basis_ci = {
        row.get("metric", ""): {
            "estimate": fvalue(row, "estimate"),
            "ci95_lower": fvalue(row, "ci95_lower"),
            "ci95_upper": fvalue(row, "ci95_upper"),
        }
        for row in ci_rows
        if row.get("source_method") == "right_basis_global_cauchy"
        and row.get("basis_method") == "activation_pca"
        and row.get("right_rank") == "64"
    }
    affine_ci = {
        row.get("metric", ""): {
            "estimate": fvalue(row, "estimate"),
            "ci95_lower": fvalue(row, "ci95_lower"),
            "ci95_upper": fvalue(row, "ci95_upper"),
        }
        for row in ci_rows
        if row.get("source_method") == "shared_two_sided_affine_core"
        and row.get("right_rank") == "4"
        and row.get("output_rank") == "4"
    }
    economics = _matching_row(
        read_csv(WORK_DIR / "runs/final_analysis/tables/storage_accounting.csv"),
        representation="shared_affine_core",
        residency_scenario="all_expert_data_streamed",
        right_rank="4",
        output_rank="4",
    )
    actual_tables = sorted(
        path for path in WORK_DIR.glob("runs/*/tables/*.csv")
        if _measured(read_csv(path))
    )
    hashes = {
        path.relative_to(WORK_DIR).as_posix(): sha256_file(path)
        for path in actual_tables
    }
    return {
        "schema": "rankbounds-affine-report-summary-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "certificate_claim": False,
        "highest_evidence_grade": "nominal_affine_geometry",
        "baseline_status": baseline.get("status", "not_run"),
        "gap_status": gap.get("status", "not_run"),
        "basis_status": basis.get("status", "not_run"),
        "blockwise_status": blockwise.get("status", "not_run"),
        "svd_status": svd.get("status", "not_run"),
        "affine_status": affine.get("status", "not_run"),
        "repair_benchmark_status": repair.get("status", "not_run"),
        "gap_containment_failures": gap.get("containment_failures"),
        "gap_validation_rank64": gap.get("validation_rank64"),
        "basis_selection": basis.get("selection"),
        "blockwise_best": blockwise.get("best_configuration"),
        "affine_best": affine.get("best_configuration"),
        "repair_benchmark": repair,
        "validation_clustered_ci": validation_ci,
        "blockwise_clustered_ci": block_ci,
        "basis_clustered_ci": basis_ci,
        "affine_clustered_ci": affine_ci,
        "selected_affine_economics": economics,
        "test_split_opened_by_new_method_screens": any(
            bool(run.get("test_opened", run.get("test_split_opened", False)))
            for run in (gap, basis, blockwise, svd, affine, repair)
        ),
        "test_authorized": False,
        "test_evaluated": False,
        "stop_rule_outcome": (
            "basis expansion failed; per-expert SVD skipped; shared affine core "
            "failed the 50% validation clearance gate; test remained closed"
        ),
        "not_measured_tables": not_measured_tables,
        "plots": plots,
        "measured_table_sha256": hashes,
        "verdicts": {
            "gap_source": "WITHIN_EXPERT_CAUCHY_DOMINANT",
            "basis_learning": "NO_USEFUL_IMPROVEMENT",
            "signed_affine_method": "INEFFECTIVE",
            "grade_c_investment": "NOT_YET_JUSTIFIED",
            "primary": "ECONOMICALLY INEFFECTIVE",
        },
        "reporting_note": (
            "Missing stages are explicit not_measured rows, never zero-valued results. "
            "Grade B and B2 quantities are not token certificates."
        ),
    }


def render_preliminary_report(summary: dict[str, Any]) -> str:
    rank64 = summary.get("gap_validation_rank64") or {}
    gcs = rank64.get("G_cs") or {}
    gcancel = rank64.get("G_cancel") or {}
    gtotal = rank64.get("G_total") or {}
    curvature = rank64.get("abs_curvature_residual") or {}
    backend = rank64.get("abs_backend_residual") or {}

    def show(block: dict[str, Any], key: str) -> str:
        value = block.get(key)
        return "not measured" if value is None else f"{float(value):.6g}"

    return f"""# Signed affine rank-geometry follow-up: decision report

## Outcome

The experiment found a real geometric opportunity but no economical,
deployable method. At validation rank 64, the median within-expert
Cauchy–Schwarz gap was **{show(gcs, "p50")}×**, versus **{show(gcancel, "p50")}×**
from cross-expert cancellation. Width-one blockwise geometry reduced the
median radius to **3.0970** and nominally cleared **14/32 tokens (43.75%)**, but
it is an offline oracle requiring all coordinate products/norms. Learned
right bases did not pass the expansion rule, and every tested shared affine
core cleared **0/32 tokens**. Consequently no new-method test evaluation was
authorized.

This is Grade A/B/B2 evidence only. There are **no Grade-C certificate rows**,
and no rigorous certification rate is reported as zero.

## Provenance and corpus

- Source commit: `330917c6e998a821d75c1943feef735595e513a5`
- Authoritative model SHA-256:
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- Genuine corpus: 16 independent sequences, 128 teacher-forced positions.
- Whole-sequence split: train 8/64, validation 4/32, test 4/32.
- Approximation scope: `final_selected_expert_down_only`; exact route, routing
  weights, gate/up, materialized SwiGLU input, shared expert, earlier layers,
  and target trajectory were held fixed.
- Baseline reproduction: all 10 required facts passed. Existing source Grade-A
  candidate agreement was 32/32 at every rank on validation and source test.
  Reproduced Grade-B clearance was 3/32 at ranks 0 and 64.
- New method training/selection did not open test tensors. Baseline
  attestation rechecked already-published source test/logit facts only.

## Gap decomposition

Validation rank 64, 64 candidate/competitor rows:

| quantity | p50 | p90 | interpretation |
|---|---:|---:|---|
| `G_cs` | {show(gcs, "p50")} | {show(gcs, "p90")} | within-expert angle loss |
| `G_cancel` | {show(gcancel, "p50")} | {show(gcancel, "p90")} | expert cancellation |
| `G_total` | {show(gtotal, "p50")} | {show(gtotal, "p90")} | combined linear gap |
| absolute curvature residual | {show(curvature, "p50")} | {show(curvature, "p90")} | continuous RMSNorm nonlinearity |
| absolute backend residual | {show(backend, "p50")} | {show(backend, "p90")} | continuous versus authoritative head |

The absolute within-expert cosine at rank 64 had p50 **0.031497**, p90
**0.078351**, p99 **0.119408**, and maximum **0.177731**. Thus the two vectors
were usually nearly orthogonal; angle loss is the principal cause. Median
absolute quantities were approximately `B_cs=6.2354`,
`A_expert=0.1863`, and `S_signed=0.08675`. Curvature and backend residuals
were two orders of magnitude smaller than the bound.

The exact-oracle ladder at rank 64 moved from global Cauchy
**11/64 pairs and 3/32 tokens**, to exact absolute expert scalars
**63/64 and 31/32**, exact signed aggregation **63/64 and 31/32**, continuous
suffix **63/64 and 31/32**, and authoritative margins **64/64 and 32/32**.
The large gain after Oracle 0 is compelling diagnostic evidence, but Oracles
1–4 require exact unavailable information and are not deployable.

The 2,000-replicate whole-sequence bootstrap (seed 20260730; four validation
sequences, screening-level) gave cluster-resampled median estimates:

- median within-expert gap 28.2320, 95% CI [26.5112, 31.0250];
- median cancellation gap 2.20001, [1.99907, 2.74795];
- median total geometry gap 61.6054, [53.5461, 82.0550].

The absolute backend residual uses a cluster-equal mean estimator:
0.01558, [0.01246, 0.01964]. Complete sequence clusters, rather than
individual experts or token/competitor rows, were resampled.

## Basis comparison

The validation-selected point remained activation PCA at rank 64:
**11/64 pair clearance (17.1875%)**, **3/32 token clearance (9.375%)**,
median bound **6.2974**, only **1.1889×** below the rank-0 median. Its
screening pair-clear 95% CI was **[0%, 37.5%]** and token-clear CI was
**[0%, 18.75%]**. It failed the predefined rank≤32 / 2×-reduction expansion
rule.

At each method's best median-bound row:

| basis | rank | pair clear | token clear | median bound |
|---|---:|---:|---:|---:|
| activation PCA | 64 | 17.19% | 9.38% | 6.2974 |
| residual SVD shared | 64 | 14.06% | 9.38% | 6.5987 |
| normalized dual PCA | 64 | 17.19% | 12.50% | 6.5878 |
| primal/dual α=0.25 | 64 | 17.19% | 12.50% | 6.4950 |
| primal/dual α=0.75 | 64 | 20.31% | 9.38% | 6.3864 |
| certificate greedy | 16 | 10.94% | 6.25% | 7.3453 |
| deterministic random | 64 | 14.06% | 9.38% | 6.5907 |

Small count differences did not meet the material-improvement rule. Exact
float64 coefficients were used for geometry. Lower-precision follow-up was
stopped because the exact geometry was not promising.

## Blockwise and signed refinement

Standard-coordinate rank-0 blockwise results:

| width | pair clear | token clear | median bound |
|---:|---:|---:|---:|
| 512 (global) | 10.94% | 9.38% | 7.4868 |
| 64 | 12.50% | 9.38% | 7.1303 |
| 16 | 15.63% | 9.38% | 6.1280 |
| 8 | 20.31% | 9.38% | 5.5611 |
| 4 | 26.56% | 15.63% | 4.8218 |
| 2 | 35.94% | 28.13% | 3.9807 |
| 1 | 51.56% | 43.75% | 3.0970 |

Width one reduced the per-pair median ratio to exact signed error from about
**75.11× to 38.75×**. Its pair-clear sequence-bootstrap CI was wide:
**51.56% [17.19%, 78.13%]**; token clearance was
**43.75% [12.5%, 68.75%]**. Returns did not diminish before width one; every
finer split helped, which is precisely why the method is expensive.

The signed width-16 refinement remained oracle-only. Pair clearance rose from
15.63% at zero exact blocks to 42.19% at 32, 54.69% at 64, 76.56% at 128,
and 98.44% at all 256 blocks. Most benefit therefore required substantial
exact scalar work and selection metadata.

## Signed affine core

No shared core worked. The least-bad selected point was activation-PCA
`r_x=4`, sensitivity-PCA `r_a=4`, 16 core generators:
**0/64 pairs and 0/32 tokens**, median total radius about **282.25**
(pair-table median 279.26), p90 462.77. Its median components were input
3.262, output 1.811, and bilinear cross-tail **272.022**; the unrepresented
bilinear tail dominated. Ranks up to 32×32/1,024 generators still cleared
zero. The sequence-clustered pair/token clearance intervals were both
**0% [0%, 0%]** because every validation sequence failed.

The intended affine-versus-coordinate-versus-global-L2 nonlinear propagation
comparison was not completed as a separate genuine mode. The available shared
affine-plus-Frobenius-tail result is dramatically looser than both the global
Cauchy radius and the offline width-one coordinate bound. Per-expert two-sided
SVD was not run: the learned-basis expansion stop rule failed before weights
were opened. These are unavailable results, not zero-valued measurements.

## Economics and repair

The complete modeled 4×4 shared-core layout (float32 storage model) is:
**69,248 static bytes** = 41,088 shared + 28,160 expert-specific. With shared
data resident and cold expert data streamed it uses **41,088 resident bytes,
1,032 logical bytes/token, and 164,088 MACs/token**. Timing and physical NVMe
traffic were not measured for this representation. Despite the small payload,
its 0% clearance forces exact fallback, so it is economically worse than
direct repair rather than an alternative to it.

Modeled direct repair for eight experts:

- exact six-bit residual scalar repair, two competitors: 6,291,456 logical
  bytes and 8,421,376 MACs;
- exact six-bit final-down projection: 6,291,456 bytes and 8,388,608 MACs;
- authoritative Q8 variants: 8,912,896 bytes with the same respective MAC
  counts.

A validation-only microbenchmark covered 16 frequent expert cases with zero
reproduction failures. Mean time was **49.610 ms/expert**: 48.973 ms source
residual reconstruction, 0.600 ms `R@x`, and 0.0368 ms for two margin dots;
eight experts model to **396.882 ms**. This is explicitly
`low_memory_nvme_experiment_timing` from non-authoritative Python float64 with
an uncontrolled mixed page cache. It is neither production timing nor a
physical-NVMe measurement.

## Direct answers to the 24 decision questions

1. **Within-expert Cauchy loss:** dominant; p50/p90 `G_cs` =
   {show(gcs, "p50")}/{show(gcs, "p90")}.
2. **Cross-expert cancellation:** material but secondary; p50/p90 =
   {show(gcancel, "p50")}/{show(gcancel, "p90")}.
3. **Final RMSNorm nonlinearity:** small; absolute residual p50/p90 =
   {show(curvature, "p50")}/{show(curvature, "p90")}.
4. **Backend difference:** small relative to the radius; p50/p90 =
   {show(backend, "p50")}/{show(backend, "p90")}. It still blocks Grade C.
5. **Cauchy angle:** median absolute cosine 0.03150, p90 0.07835.
6. **Blockwise tightening:** yes, 2.059× median per-pair reduction at width
   one and 43.75% token clearance, but only as an offline oracle.
7. **Granularity:** no early plateau; gains continued through widths 4, 2,
   and 1.
8. **Residual SVD:** no; median 6.5987 versus activation PCA 6.2974.
9. **Dual PCA:** no robust win; 4/32 tokens but a looser median bound.
10. **Primal-dual PCA:** no material win; the best count changes failed the
    stop rule.
11. **Certificate greedy:** no; 2/32 tokens at rank 16, median 7.3453.
12. **Oracle dependence:** very high—31/32 exact-absolute tokens versus 3/32
    global-Cauchy tokens.
13. **Signed cancellation:** present (median 2.20×), but useful signed-block
    clearance required dozens to hundreds of exact blocks.
14. **Two-sided per-expert SVD:** not evaluated by the predeclared stop rule.
15. **Shared affine core:** no; it retained none of the useful oracle
    clearance.
16. **Affine versus intervals/L2:** a full three-mode nonlinear comparison
    was not measured; the implemented affine-plus-Frobenius tail was far
    looser than available L2/blockwise screens.
17. **Generator count:** none was sufficient; 16 through 1,024 all cleared
    0/32.
18. **Remaining uncertainty:** the bilinear perpendicular cross-tail,
    approximately 272 of 279 median radius at 4×4.
19. **Storage:** 69,248 static bytes, 41,088 resident and 1,032 streamed
    bytes/token in the selected streaming scenario; 164,088 MACs/token.
20. **Exact scalar versus affine:** affine metadata is smaller but clears
    nothing and therefore adds cost before exact repair; direct repair wins.
21. **Useful ≤32 point:** no deployable one. Width-one blockwise reaches
    43.75% only by offline full-coordinate geometry and misses the 50% gate.
22. **Frozen test generalization:** not measured; validation failed, so test
    remained closed.
23. **Grade-C investment:** not yet justified.
24. **Next step:** benchmark and engineer a CPU exact-repair relay first;
    collect more independent activations second. Do not build a large
    codebook or authoritative Grade-C suffix until a cheap representation
    preserves the blockwise oracle gain.

## Soundness and verdicts

All completed genuine screens reported **zero containment failures**:
gap decomposition, basis screen, blockwise screen, shared affine core, and the
repair reproduction audit. SVD/test/timing fields that were not measured are
labelled unavailable.

- **Gap source:** `WITHIN_EXPERT_CAUCHY_DOMINANT`
- **Basis learning:** `NO_USEFUL_IMPROVEMENT`
- **Signed affine method:** `INEFFECTIVE`
- **Grade-C investment:** `NOT_YET_JUSTIFIED`
- **Primary verdict:** `ECONOMICALLY INEFFECTIVE`
"""


def render_status(summary: dict[str, Any]) -> str:
    return f"""# Status

- Baseline reproduction: `{summary.get("baseline_status")}`
- Train/validation signed-gap decomposition: `{summary.get("gap_status")}`
- Right-basis validation screen: `{summary.get("basis_status")}`
- Blockwise validation screen: `{summary.get("blockwise_status")}`
- Per-expert SVD generator screen: `{summary.get("svd_status")}`
- Shared affine-core validation screen: `{summary.get("affine_status")}`
- Exact-repair microbenchmark: `{summary.get("repair_benchmark_status")}`
- Gap containment failures: `{summary.get("gap_containment_failures")}`
- Highest current evidence grade: `nominal_affine_geometry` (B2)
- Grade-C certificate rows: unavailable
- Test opened by new-method screens: `{str(summary.get("test_split_opened_by_new_method_screens")).lower()}`
- Test authorized/evaluated: `false / false`
- Stop rule: `{summary.get("stop_rule_outcome")}`
- Reporting policy: missing stages are explicit `not_measured` rows

Verdicts: `WITHIN_EXPERT_CAUCHY_DOMINANT`;
`NO_USEFUL_IMPROVEMENT`; `INEFFECTIVE`; `NOT_YET_JUSTIFIED`;
**`ECONOMICALLY INEFFECTIVE`**.

Repair timing is validation-only non-authoritative Python float64
`low_memory_nvme_experiment_timing`; physical NVMe traffic and production
timing remain unmeasured.
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    args = parser.parse_args()
    if args.work_dir.resolve() != WORK_DIR.resolve():
        raise SystemExit("refusing to generate outside the isolated WORK_DIR")

    not_measured = [
        relative
        for relative in TABLE_LAYOUT
        if not _measured(read_csv(WORK_DIR / relative))
    ]
    plots = generate_plots()
    summary = assemble_summary(not_measured, plots)
    write_json(WORK_DIR / "artifacts/summary.json", summary)
    (WORK_DIR / "REPORT.md").write_text(
        render_preliminary_report(summary), encoding="utf-8"
    )
    (WORK_DIR / "STATUS.md").write_text(render_status(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
