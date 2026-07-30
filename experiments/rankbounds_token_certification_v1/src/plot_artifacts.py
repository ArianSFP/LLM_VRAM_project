"""Dependency-free SVG plots for token-certificate run artifacts.

Missing scientific rows produce an explicitly unavailable panel.  They are
never rendered as a zero-valued observation.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
from html import escape
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class PlotSpec:
    filename: str
    title: str
    table: str
    x: str
    y: str
    x_label: str
    y_label: str


PLOT_SPECS: tuple[PlotSpec, ...] = (
    PlotSpec("target_token_agreement_vs_rank.svg", "Target-token agreement versus rank", "candidate_agreement", "rank", "top_token_agreement", "rank", "agreement"),
    PlotSpec("unconditional_certification_rate_vs_rank.svg", "Unconditional certification rate versus rank", "token_certification_by_rank", "rank", "unconditional_certification_rate", "rank", "rate"),
    PlotSpec("conditional_certification_rate_vs_rank.svg", "Conditional certification rate versus rank", "token_certification_by_rank", "rank", "conditional_certification_rate", "rank", "rate"),
    PlotSpec("false_certificate_count_vs_rank.svg", "False certificate count versus rank", "token_certification_by_rank", "rank", "false_certificate_count", "rank", "count"),
    PlotSpec("first_certification_rank_histogram.svg", "First-certification-rank histogram", "first_certification_rank", "rank_value", "token_count", "first rank", "tokens"),
    PlotSpec("certificate_slack_distribution.svg", "Certificate slack distribution summary", "certificate_slack", "rank", "slack_p50", "rank", "median slack"),
    PlotSpec("exact_margin_vs_certificate_bound.svg", "Exact margin versus certificate bound", "bound_tightness", "exact_margin", "rigorous_bound", "exact margin", "rigorous bound"),
    PlotSpec("bound_tightness_vs_rank.svg", "Bound tightness versus rank", "bound_tightness", "rank", "bound_over_actual_error", "rank", "bound / actual error"),
    PlotSpec("rank_bytes_vs_certification_rate.svg", "Rank bytes versus certification rate", "coefficient_precision", "coefficient_payload_bytes", "unconditional_certification_rate", "coefficient bytes", "rate"),
    PlotSpec("time_to_certificate_vs_rank.svg", "Time to certificate versus rank", "suffix_depth_results", "rank", "mean_time_to_certificate_ms", "rank", "milliseconds"),
    PlotSpec("basis_method_comparison.svg", "Basis-method comparison", "basis_comparison", "basis", "unconditional_certification_rate", "basis", "rate"),
    PlotSpec("nominal_oracle_vs_rigorous_certificate.svg", "Nominal oracle versus rigorous certificate", "nominal_oracle_vs_rigorous", "nominal_oracle_bound", "rigorous_bound", "nominal bound", "rigorous bound"),
    PlotSpec("router_certification_rate_vs_rank.svg", "Router-certification result versus rank", "router_certification", "rank", "route_certified", "rank", "route certified"),
    PlotSpec("certification_by_exact_margin_decile.svg", "Certification by exact-margin decile", "margin_deciles", "decile", "unconditional_certification_rate", "decile", "rate"),
    PlotSpec("certification_by_domain.svg", "Certification by domain", "domain_generalisation", "prompt_domain", "unconditional_certification_rate", "domain", "rate"),
    PlotSpec("certification_by_suffix_depth.svg", "Certification by suffix depth", "suffix_depth_results", "suffix_depth", "unconditional_certification_rate", "suffix depth", "rate"),
    PlotSpec("certification_by_speculative_depth.svg", "Certification by speculative depth", "speculative_depth", "speculative_token_depth", "unconditional_certification_rate", "token depth", "rate"),
    PlotSpec("vocabulary_k_vs_certification_rate.svg", "Vocabulary K versus certification rate", "token_certification_by_rank", "competitor_k", "unconditional_certification_rate", "tight K", "rate"),
    PlotSpec("vocabulary_k_vs_certificate_cost.svg", "Vocabulary K versus certificate metadata cost", "coefficient_precision", "competitor_k", "competitor_metadata_bytes", "tight K", "bytes"),
    PlotSpec("error_budget_stacked.svg", "Error-budget contribution summary", "error_budget", "rank", "total_bound", "rank", "total bound"),
    PlotSpec("hard_layer_heatmap.svg", "Hard-layer ambiguity map", "hard_layers", "layer", "ambiguities_attributed", "layer", "ambiguities"),
    PlotSpec("cpu_verification_time_vs_certificate_time.svg", "CPU verification time versus certificate time", "cpu_repair_relay", "cpu_exact_verification_ms", "time_to_first_certificate_ms", "CPU verification ms", "certificate ms"),
    PlotSpec("fraction_certifying_before_cpu_completion.svg", "Fraction certifying before CPU completion", "cpu_repair_relay", "speculative_block_size", "certificate_before_cpu", "block size", "before CPU"),
    PlotSpec("exact_state_catch_up_latency.svg", "Exact-state catch-up latency", "cpu_repair_relay", "speculative_block_size", "exact_state_catch_up_ms", "block size", "milliseconds"),
    PlotSpec("traffic_pareto_frontier.svg", "Traffic Pareto frontier", "rank_gain_per_byte", "cumulative_bytes", "cumulative_certification_rate", "cumulative bytes", "rate"),
)


_ROW_IDENTITY_GROUP_FIELDS = (
    "split",
    "evidence_grade",
    "candidate_source",
    "suffix_depth",
    "approximation_scope",
    "codec",
    "basis",
    "coefficient_precision",
    "competitor_k",
    "target_dtype",
)


def _select_one_configuration(
    rows: list[dict[str, str]], spec: PlotSpec
) -> tuple[list[dict[str, str]], str | None]:
    """Select one identity group so unrelated configurations are not joined."""

    if not rows:
        return [], None
    candidates = list(rows)
    if spec.table == "candidate_agreement":
        deployable = [
            row
            for row in candidates
            if row.get("candidate_source") != "exact_target_oracle_control"
        ]
        if deployable:
            candidates = deployable
    for preferred_split in ("test", "validation", "training", "train", "smoke"):
        selected = [
            row for row in candidates if row.get("split") == preferred_split
        ]
        if selected:
            candidates = selected
            break
    if spec.table in {
        "token_certification_by_rank",
        "first_certification_rank",
        "certificate_slack",
        "bound_tightness",
        "error_budget",
        "router_certification",
        "suffix_depth_results",
        "coefficient_precision",
        "rank_gain_per_byte",
        "cpu_repair_relay",
        "speculative_depth",
    }:
        for grade in (
            "rigorous_suffix_certificate",
            "empirical_capture_backend_certificate",
            "production_backend_validated",
        ):
            selected = [
                row for row in candidates if row.get("evidence_grade") == grade
            ]
            if selected:
                candidates = selected
                break
    group_fields = tuple(
        field for field in _ROW_IDENTITY_GROUP_FIELDS if field != spec.x
    )
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in candidates:
        key = tuple(row.get(field, "") for field in group_fields)
        groups.setdefault(key, []).append(row)
    selected_key = min(groups, key=lambda key: (-len(groups[key]), key))
    selected_rows = groups[selected_key]
    omitted = len(rows) - len(selected_rows)
    note = (
        None
        if omitted == 0
        else (
            f"single-configuration filter: {len(selected_rows)} rows plotted; "
            f"{omitted} unrelated row(s) omitted"
        )
    )
    return selected_rows, note


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: str) -> float | None:
    text = str(value).strip().lower()
    if text in {"true", "yes"}:
        return 1.0
    if text in {"false", "no"}:
        return 0.0
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def _summary(rows: list[dict[str, str]]) -> list[str]:
    def values(field: str) -> str:
        observed = sorted(
            {str(row.get(field, "")).strip() for row in rows if str(row.get(field, "")).strip()}
        )
        if not observed:
            return "unavailable"
        if len(observed) <= 3:
            return ", ".join(observed)
        return f"mixed ({len(observed)} values)"

    ranks = [_number(row.get("rank", "")) for row in rows]
    finite_ranks = [item for item in ranks if item is not None]
    token_counts = {
        row.get("tokens_evaluated", "").strip()
        for row in rows
        if row.get("tokens_evaluated", "").strip()
    }
    sample = (
        f"tokens/config={','.join(sorted(token_counts))}"
        if token_counts
        else f"reported rows={len(rows)} (not asserted independent samples)"
    )
    rank_range = (
        f"{min(finite_ranks):g}–{max(finite_ranks):g}"
        if finite_ranks
        else "unavailable"
    )
    return [
        f"split: {values('split')} | evidence: {values('evidence_grade')} | {sample}",
        f"candidate: {values('candidate_source')} | suffix depth: {values('suffix_depth')} | basis: {values('basis')}",
        f"rank range: {rank_range} | coefficients: {values('coefficient_precision')} | target dtype: {values('target_dtype')}",
    ]


def _svg_text(x: float, y: float, text: str, *, size: int = 14, weight: int = 400, anchor: str = "start", fill: str = "#16202a") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="{fill}">{escape(text)}</text>'
    )


def _write_svg(path: Path, title: str, metadata: list[str], points: list[tuple[str, float, float]], x_label: str, y_label: str, unavailable_reason: str | None) -> None:
    width, height = 1100, 680
    left, right, top, bottom = 105, 45, 155, 100
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f4ed"/>',
        _svg_text(42, 48, title, size=26, weight=700),
        *[_svg_text(42, 78 + index * 22, line, size=13, fill="#40505f") for index, line in enumerate(metadata)],
    ]
    if unavailable_reason is not None:
        parts.extend(
            [
                '<rect x="105" y="180" width="950" height="360" rx="16" fill="#fffaf0" stroke="#c99b35" stroke-width="2"/>',
                _svg_text(width / 2, 330, "UNAVAILABLE", size=28, weight=700, anchor="middle", fill="#8a5b00"),
                _svg_text(width / 2, 372, unavailable_reason, size=16, anchor="middle", fill="#5f4a20"),
                _svg_text(width / 2, 408, "No missing result has been plotted as zero.", size=14, anchor="middle", fill="#5f4a20"),
            ]
        )
    else:
        xs = [point[1] for point in points]
        ys = [point[2] for point in points]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmin == xmax:
            xmin -= 0.5
            xmax += 0.5
        if ymin == ymax:
            delta = max(abs(ymin) * 0.1, 0.5)
            ymin -= delta
            ymax += delta
        xpad = (xmax - xmin) * 0.04
        ypad = (ymax - ymin) * 0.08
        xmin, xmax = xmin - xpad, xmax + xpad
        ymin, ymax = ymin - ypad, ymax + ypad

        def sx(value: float) -> float:
            return left + (value - xmin) / (xmax - xmin) * plot_w

        def sy(value: float) -> float:
            return top + plot_h - (value - ymin) / (ymax - ymin) * plot_h

        parts.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#ffffff" stroke="#aab5bd"/>')
        for step in range(6):
            fraction = step / 5
            x = left + fraction * plot_w
            y = top + fraction * plot_h
            xv = xmin + fraction * (xmax - xmin)
            yv = ymax - fraction * (ymax - ymin)
            parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#e4e9ed"/>')
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e4e9ed"/>')
            parts.append(_svg_text(x, top + plot_h + 25, f"{xv:.4g}", size=11, anchor="middle", fill="#52616c"))
            parts.append(_svg_text(left - 12, y + 4, f"{yv:.4g}", size=11, anchor="end", fill="#52616c"))
        ordered = sorted(points, key=lambda item: (item[1], item[2], item[0]))
        if len(ordered) > 1:
            polyline = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for _, x, y in ordered)
            parts.append(f'<polyline points="{polyline}" fill="none" stroke="#1d6f8a" stroke-width="2" opacity="0.65"/>')
        for label, xvalue, yvalue in ordered:
            parts.append(f'<circle cx="{sx(xvalue):.2f}" cy="{sy(yvalue):.2f}" r="5" fill="#d75d3c" stroke="#7f2e1c"/>')
            if len(ordered) <= 18:
                parts.append(_svg_text(sx(xvalue) + 7, sy(yvalue) - 7, label, size=10, fill="#33434f"))
        parts.append(_svg_text(left + plot_w / 2, height - 42, x_label, size=15, weight=600, anchor="middle"))
        parts.append(
            f'<text x="28" y="{top + plot_h / 2:.1f}" transform="rotate(-90 28 {top + plot_h / 2:.1f})" '
            'font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="600" text-anchor="middle" fill="#16202a">'
            f"{escape(y_label)}</text>"
        )
    parts.append("</svg>\n")
    path.write_text("\n".join(parts), encoding="utf-8", newline="\n")


def generate_plots(run_dir: str | Path) -> list[Path]:
    run = Path(run_dir).resolve()
    tables = run / "tables"
    output = run / "plots"
    output.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for spec in PLOT_SPECS:
        all_rows = _read_rows(tables / f"{spec.table}.csv")
        rows, selection_note = _select_one_configuration(all_rows, spec)
        metadata = _summary(rows) if rows else [
            "split: unavailable | evidence: unavailable | sample count: 0 measurement rows",
            "candidate: unavailable | suffix depth: unavailable | basis: unavailable",
            "rank range: unavailable | coefficients: unavailable | target dtype: unavailable",
        ]
        if selection_note is not None:
            metadata.append(selection_note)
        category_map: dict[str, float] = {}
        points: list[tuple[str, float, float]] = []
        for index, row in enumerate(rows):
            xvalue = _number(row.get(spec.x, ""))
            if xvalue is None:
                category = row.get(spec.x, "").strip()
                if not category:
                    continue
                if category not in category_map:
                    category_map[category] = float(len(category_map))
                xvalue = category_map[category]
            yvalue = _number(row.get(spec.y, ""))
            if yvalue is None:
                continue
            label = f"r{row.get('rank', '?')}"
            if spec.x in {"basis", "prompt_domain"}:
                label = row.get(spec.x, label)
            points.append((label, xvalue, yvalue))
        reason = None if points else f"{spec.table}.csv has no finite {spec.x}/{spec.y} measurement pair."
        destination = output / spec.filename
        _write_svg(destination, spec.title, metadata, points, spec.x_label, spec.y_label, reason)
        generated.append(destination)
    return generated


__all__ = ["PLOT_SPECS", "PlotSpec", "generate_plots"]
