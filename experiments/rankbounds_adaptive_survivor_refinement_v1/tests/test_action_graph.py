from __future__ import annotations

import sys
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from action_graph import (  # noqa: E402
    all_monotone_norm_paths,
    assert_policy_features,
    oracle_minimum,
    predicted_byte_greedy_path,
    refinement_record_bytes,
)
from progressive_direct_d import StageInterval, replay_direct_d  # noqa: E402


def test_all_oracle_paths_are_monotone_and_include_no_refinement() -> None:
    paths = all_monotone_norm_paths((256, 128, 64))
    assert len(paths) == 8
    assert (512,) in paths
    assert (512, 256, 128, 64) in paths
    assert all(all(a > b for a, b in zip(path, path[1:])) for path in paths)


def test_predicted_byte_policy_uses_static_cost_and_runtime_survivors() -> None:
    survivors = {
        256: (1, 2), 128: (1,), 64: (1,), 32: (1,), 16: (1,), 8: (1,)
    }
    path = predicted_byte_greedy_path((1, 2, 3), survivors)
    assert path == (512, 256, 128, 64, 32, 16, 8)
    assert refinement_record_bytes(1, 8) == 2048
    assert refinement_record_bytes(1, 4) == 4096


def test_deployable_policy_rejects_future_and_target_fields() -> None:
    assert_policy_features({"current_survivor_count": 3, "current_width": 512})
    with pytest.raises(PermissionError):
        assert_policy_features({"current_survivor_count": 3, "oracle_path": "future"})
    with pytest.raises(PermissionError):
        assert_policy_features({"target": 7})


def test_oracle_and_deployable_policy_can_differ() -> None:
    survivors = {
        256: (1,), 128: (1,), 64: (1,), 32: (1,), 16: (1,), 8: (1,)
    }
    observations = {
        (1, "D4"): StageInterval(1, "D4", 1.0, 2.0, 2112, 8, 512, "a" * 64),
        (2, "D4"): StageInterval(2, "D4", 1.0, 2.0, 2112, 8, 512, "b" * 64),
    }
    oracle, _ = oracle_minimum(
        initial=(1, 2), survivors_by_width=survivors,
        observations=observations, replay=replay_direct_d,
    )
    deployable = predicted_byte_greedy_path((1, 2), survivors)
    assert oracle.norm_path == (512, 256)
    assert deployable != oracle.norm_path
