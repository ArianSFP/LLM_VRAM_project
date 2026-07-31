from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from dual_pilot import (
    build_pair_uses,
    load_top129,
)


WORK_DIR = Path(__file__).resolve().parents[1]
TOP129 = WORK_DIR / "runs" / "folded_head" / "tables" / "top129_candidates.csv"


def test_authenticated_top129_table_is_complete_and_label_free() -> None:
    rankings = load_top129(TOP129)
    assert len(rankings) == 192
    assert {
        representation for _, representation in rankings
    } == {"continuous_full", "high2_centered_shadow"}
    assert all(len(rows) == 129 for rows in rankings.values())


def test_validation_labels_never_enter_deployable_dictionary() -> None:
    rankings = load_top129(TOP129)
    key = next(
        key
        for key in sorted(rankings)
        if key[0].startswith("validation/")
        and key[1] == "high2_centered_shadow"
    )
    token_key = key[0]
    shadow = rankings[(token_key, "high2_centered_shadow")]
    split, sequence, position_text = token_key.split("/")
    token = SimpleNamespace(
        split=split,
        sequence_id=sequence,
        token_position=int(position_text),
    )
    uses = build_pair_uses([token], rankings, maximum_k=8)
    deployable = [row for row in uses if not row.oracle_only]
    assert len(deployable) == 8
    assert all(row.dictionary_source == "shadow_topk" for row in deployable)
    assert [row.competitor_id for row in deployable] == [
        row.token_id for row in shadow[1:9]
    ]
    assert all(
        row.dictionary_source != "validation_confusion_oracle"
        for row in deployable
    )


def test_train_continuous_rows_are_explicit_oracle_only() -> None:
    rankings = load_top129(TOP129)
    key = next(
        key
        for key in sorted(rankings)
        if key[0].startswith("train/")
        and key[1] == "high2_centered_shadow"
    )
    token_key = key[0]
    split, sequence, position_text = token_key.split("/")
    token = SimpleNamespace(
        split=split,
        sequence_id=sequence,
        token_position=int(position_text),
    )
    uses = build_pair_uses([token], rankings, maximum_k=2)
    oracle = [
        row
        for row in uses
        if row.dictionary_source == "train_continuous_topk_oracle"
    ]
    assert len(oracle) == 2
    assert all(row.oracle_only for row in oracle)
