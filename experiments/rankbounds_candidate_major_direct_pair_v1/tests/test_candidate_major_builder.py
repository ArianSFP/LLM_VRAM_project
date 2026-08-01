from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import candidate_major_builder as cmb
from genuine_direct_pair import persist_postprocessing_recovery
from vocabulary_scan import (
    base_margin_interval,
    lowest_id_argmax,
    scan_chunk,
    validate_complete_coverage,
)


def test_genuine_run_table_assembly_has_no_stale_best_symbol() -> None:
    source = (ROOT / "src" / "genuine_direct_pair.py").read_text(encoding="utf-8")
    assert '"bound_family_intersection.csv": [selected]' in source
    assert '"bound_family_intersection.csv": [best]' not in source


def test_postprocessing_recovery_manifest_binds_every_file(tmp_path: Path) -> None:
    widths = (2, 1)
    route_radii = [
        {2: np.ones((3, 2)), 1: np.ones((3, 4))},
        {2: np.full((3, 2), 2.0), 1: np.full((3, 4), 2.0)},
    ]
    manifest = persist_postprocessing_recovery(
        directory=tmp_path,
        stage="validation",
        widths=widths,
        route_radii=route_radii,
        route_centres=(np.ones(3), np.full(3, 2.0)),
        route_errors=(np.zeros(3), np.zeros(3)),
        build_rows=({"row": 1},),
        reference_rows=({"row": 2},),
        soundness_rows=({"row": 3},),
        metadata_value_count=12,
        persistent_bytes=0,
    )
    assert manifest["status"] == "complete_expert_pass"
    assert set(manifest["file_hashes"]) == {
        "route_radius_width_2.npy",
        "route_radius_width_1.npy",
        "route_centres.npy",
        "route_errors.npy",
        "build_rows.json",
        "reference_rows.json",
        "soundness_rows.json",
    }
    for name, expected in manifest["file_hashes"].items():
        assert (tmp_path / name).is_file()
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == expected


def test_direct_pair_identity_and_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmb, "D", 5)
    monkeypatch.setattr(cmb, "W", 4)
    rng = np.random.default_rng(7)
    g = rng.normal(size=(9, 5))
    r = rng.normal(size=(5, 4))
    candidate = 3
    seed = cmb.candidate_seed(g[candidate], r, candidate=candidate, expert=2)
    first = cmb.build_direct_pair_chunk(g[:4], r, seed, start=0)
    second = cmb.build_direct_pair_chunk(g[4:], r, seed, start=4)
    combined = np.vstack([first.centre, second.centre])
    expected = (g[candidate] - g) @ r
    assert np.all(expected >= combined - np.vstack([first.radius, second.radius]))
    assert np.all(expected <= combined + np.vstack([first.radius, second.radius]))
    assert np.allclose(expected, combined, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
def test_every_block_width_contains_dot(width: int) -> None:
    rng = np.random.default_rng(width)
    values = np.abs(rng.normal(size=(5, 512)))
    x = rng.normal(size=512)
    norms = cmb.block_norms_upper(values, (width,))[width]
    xnorm = cmb.block_norms_upper(np.abs(x)[None, :], (width,))[width][0]
    bound = np.sum(norms * xnorm, axis=1)
    exact = np.abs(values @ x)
    assert np.all(bound >= exact)


def test_interval_dot_contains_reinforcement_and_cancellation() -> None:
    c = np.asarray([[1.0, -2.0], [-1.0, 2.0]])
    r = np.full_like(c, 1e-12)
    x = np.asarray([3.0, 4.0])
    centre, radius = cmb.interval_dot_rows(c, r, x)
    exact = c @ x
    assert np.all(exact >= centre - radius)
    assert np.all(exact <= centre + radius)


def test_multi_width_norms_match_independent_reference_bitwise() -> None:
    rng = np.random.default_rng(20260730)
    values = np.abs(rng.normal(size=(7, 512)))
    widths = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
    combined = cmb.block_norms_upper(values, widths)
    for width in widths:
        if width == 1:
            expected = np.nextafter(values, np.inf)
        else:
            expected = cmb.l2_upper_nonnegative(
                values.reshape(values.shape[0], 512 // width, width), axis=2
            )
        assert np.array_equal(combined[width], expected)


@pytest.mark.parametrize(
    "name",
    ["full_hidden", "correction_hidden", "direct_full_hidden", "target_logits", "target_token"],
)
def test_forbidden_deployment_inputs_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        cmb.reject_forbidden_deployment_inputs({name: object()})


def test_full_coverage_and_gap_rejection() -> None:
    validate_complete_coverage([(0, 2), (2, 5)], vocabulary_rows=5)
    with pytest.raises(ValueError):
        validate_complete_coverage([(0, 2), (3, 5)], vocabulary_rows=5)


def test_strict_margin_and_candidate_exclusion_after_tie() -> None:
    scores = np.asarray([2.0, 2.0, 1.0])
    error = np.zeros(3)
    candidate = lowest_id_argmax(scores)
    assert candidate == 0
    centre, radius = base_margin_interval(scores, error, candidate)
    row = scan_chunk(
        candidate=candidate,
        ids=np.arange(3),
        centre_margin=centre,
        base_radius=radius,
        correction_radius=np.zeros(3),
    )
    assert row.survivor_ids.tolist() == [1]


def test_downward_compact_value_would_be_unsafe() -> None:
    exact = np.float64(1.00000005)
    downward = np.float32(exact)
    if np.float64(downward) >= exact:
        downward = np.nextafter(downward, np.float32(-np.inf), dtype=np.float32)
    assert np.float64(downward) < exact
