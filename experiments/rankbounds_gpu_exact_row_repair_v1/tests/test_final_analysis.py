from __future__ import annotations

from xml.etree import ElementTree

import pytest

from src.final_analysis import (
    clustered_bootstrap_interval,
    validate_svg,
    write_status_plot,
)


def test_one_sequence_bootstrap_is_explicitly_degenerate_and_deterministic() -> None:
    first = clustered_bootstrap_interval({"sequence-a": 1.25}, replicates=2000, seed=20260802)
    second = clustered_bootstrap_interval({"sequence-a": 1.25}, replicates=2000, seed=20260802)
    assert first == second
    assert first["estimate"] == first["lower_95"] == first["upper_95"] == 1.25
    assert first["cluster_count"] == 1
    assert first["degenerate_one_cluster"] is True
    assert first["replicates"] == 2000


def test_bootstrap_rejects_empty_or_nonfinite_clusters() -> None:
    with pytest.raises(ValueError):
        clustered_bootstrap_interval({})
    with pytest.raises(ValueError):
        clustered_bootstrap_interval({"sequence-a": float("nan")})


def test_status_svg_contains_full_evidence_metadata(tmp_path) -> None:
    path = tmp_path / "status.svg"
    metadata = (
        "Evidence: UNAVAILABLE_NOT_RUN | split=UNAVAILABLE_NOT_OPENED | sequences/tokens=0/0 | layers=all 40 unavailable",
        "block width=UNAVAILABLE | target dtype=UNAVAILABLE | stage=UNAVAILABLE_NOT_RUN | heldout_opened=false",
    )
    write_status_plot(
        path,
        title="All-layer ambiguity",
        status="UNAVAILABLE_NOT_RUN",
        reason="authenticated all-layer trace unavailable",
        metadata=metadata,
    )
    validate_svg(
        path,
        required_fragments=(
            "Evidence: UNAVAILABLE_NOT_RUN",
            "split=UNAVAILABLE_NOT_OPENED",
            "layers=all 40 unavailable",
            "block width=UNAVAILABLE",
            "target dtype=UNAVAILABLE",
            "stage=UNAVAILABLE_NOT_RUN",
            "heldout_opened=false",
        ),
    )
    assert ElementTree.parse(path).getroot().tag.endswith("svg")
