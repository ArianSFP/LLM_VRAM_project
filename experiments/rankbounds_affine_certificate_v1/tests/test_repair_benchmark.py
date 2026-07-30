from __future__ import annotations

import pytest

from repair_benchmark import select_validation_cases


def _metadata() -> dict[str, object]:
    pairs = [
        {"pair_index": 0, "split": "validation", "active_ranks": [0, 2]},
        {"pair_index": 1, "split": "validation", "active_ranks": [0]},
        {"pair_index": 2, "split": "validation", "active_ranks": [2]},
        {"pair_index": 3, "split": "test", "active_ranks": [0]},
    ]
    occurrences = [
        {
            "occurrence_index": 0,
            "pair_index": 0,
            "split": "validation",
            "expert": 7,
            "sequence_id": "v",
            "token_position": 1,
            "slot": 0,
        },
        {
            "occurrence_index": 1,
            "pair_index": 1,
            "split": "validation",
            "expert": 7,
            "sequence_id": "v",
            "token_position": 1,
            "slot": 0,
        },
        {
            "occurrence_index": 2,
            "pair_index": 2,
            "split": "validation",
            "expert": 7,
            "sequence_id": "v",
            "token_position": 1,
            "slot": 0,
        },
        {
            "occurrence_index": 3,
            "pair_index": 3,
            "split": "test",
            "expert": 7,
            "sequence_id": "t",
            "token_position": 1,
            "slot": 0,
        },
    ]
    return {"test_opened": False, "pairs": pairs, "occurrences": occurrences}


def test_select_validation_cases_uses_two_rank_zero_validation_pairs() -> None:
    assert select_validation_cases(_metadata(), expert_limit=1) == [(7, [0, 1])]


def test_select_validation_cases_rejects_cache_marked_test_opened() -> None:
    metadata = _metadata()
    metadata["test_opened"] = True
    with pytest.raises(RuntimeError, match="test stayed closed"):
        select_validation_cases(metadata, expert_limit=1)
