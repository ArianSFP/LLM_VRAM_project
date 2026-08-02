from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.operating_point import (
    freeze,
    heldout,
)


def test_freeze_fails_closed_without_gated_multilayer_evidence(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "fresh_heldout_authorization.json").write_text(
        json.dumps({"authorization_state": "NOT_AUTHORIZED"}), encoding="utf-8"
    )
    payload = freeze(tmp_path)
    assert payload["frozen"] is False
    assert payload["authorized"] is False
    assert payload["test_opened"] is False


def test_heldout_rejects_unfrozen_point_before_any_payload_read(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "frozen_operating_point.json").write_text(
        json.dumps({"frozen": False, "authorized": False}), encoding="utf-8"
    )
    (tmp_path / "config" / "fresh_heldout_authorization.json").write_text(
        json.dumps({"authorization_state": "NOT_AUTHORIZED"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="access denied"):
        heldout(tmp_path)
