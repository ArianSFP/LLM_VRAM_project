from __future__ import annotations

import numpy as np
import pytest

from reporting import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    PlotMetadata,
    PlotSeries,
    clustered_sequence_bootstrap,
    render_svg_plot,
    write_svg,
)


def _metadata() -> PlotMetadata:
    return PlotMetadata(
        split="validation",
        evidence_grade="GRADE B2 screening only",
        sample_count=32,
        candidate_source="shadow rank-0",
        representation="direct D",
        precision="8 bits",
        full_vocabulary_status="complete tree elimination",
        static_storage_assumption="unconstrained NVMe projection",
        test_opened_status="closed",
    )


def test_cluster_bootstrap_is_deterministic_and_resamples_whole_sequences() -> None:
    values = np.array([0.0, 0.0, 1.0, 1.0])
    sequences = ("sequence_a", "sequence_a", "sequence_b", "sequence_b")
    first = clustered_sequence_bootstrap(
        values, sequences, metric="certificate_rate"
    )
    second = clustered_sequence_bootstrap(
        values, sequences, metric="certificate_rate"
    )
    assert first.replicates == DEFAULT_BOOTSTRAP_REPLICATES
    assert first.seed == DEFAULT_BOOTSTRAP_SEED
    assert first.sequence_count == 2
    assert first.observation_count == 4
    assert np.array_equal(first.replicate_estimates, second.replicate_estimates)
    # Sampling two complete constant-valued clusters can only produce these
    # means. Independent token resampling would also produce 0.25 and 0.75.
    assert set(np.unique(first.replicate_estimates)) <= {0.0, 0.5, 1.0}
    assert first.point_estimate == 0.5
    assert first.lower_95 == 0.0
    assert first.upper_95 == 1.0


def test_cluster_bootstrap_custom_statistic_keeps_frozen_metadata() -> None:
    result = clustered_sequence_bootstrap(
        [1.0, 3.0, 2.0, 8.0],
        [0, 0, 1, 1],
        metric="bytes_per_token",
        statistic=lambda values: float(np.max(values)),
        statistic_name="maximum",
        replicates=50,
        seed=17,
    )
    assert result.statistic_name == "maximum"
    assert result.point_estimate == 8.0
    assert result.replicates == 50
    assert result.as_dict()["method"] == "whole_sequence_cluster_bootstrap_percentile"
    assert not result.replicate_estimates.flags.writeable


def test_plot_metadata_rejects_missing_disclosures() -> None:
    with pytest.raises(ValueError, match="candidate_source"):
        PlotMetadata(
            split="validation",
            evidence_grade="GRADE B",
            sample_count=32,
            candidate_source="",
            representation="direct D",
            precision="8 bits",
            full_vocabulary_status="incomplete",
            static_storage_assumption="unconstrained",
            test_opened_status="closed",
        )


def test_svg_is_deterministic_escaped_and_metadata_complete(tmp_path) -> None:
    series = (
        PlotSeries(
            "clearance & rate",
            np.array([4.0, 8.0, 12.0, 16.0]),
            np.array([0.25, 0.5, 0.75, 0.875]),
        ),
    )
    left = render_svg_plot(
        title="Certification <curve>",
        x_label="dual precision",
        y_label="rate",
        series=series,
        metadata=_metadata(),
    )
    right = render_svg_plot(
        title="Certification <curve>",
        x_label="dual precision",
        y_label="rate",
        series=series,
        metadata=_metadata(),
    )
    assert left == right
    assert left.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert left.rstrip().endswith("</svg>")
    assert "Certification &lt;curve&gt;" in left
    assert "clearance &amp; rate" in left
    assert "<polyline" in left and "<circle" in left
    for disclosure in _metadata().visible_lines():
        assert disclosure in left
    destination = write_svg(tmp_path / "plot.svg", left)
    assert destination.read_text(encoding="utf-8") == left


def test_constant_axis_ranges_render_without_division_by_zero() -> None:
    svg = render_svg_plot(
        title="constant",
        x_label="x",
        y_label="y",
        series=(
            PlotSeries("point", np.array([1.0]), np.array([2.0]), mode="points"),
        ),
        metadata=_metadata(),
    )
    assert "<circle" in svg
    assert "nan" not in svg.lower()
