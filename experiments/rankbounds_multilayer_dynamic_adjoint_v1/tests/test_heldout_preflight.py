"""Controlled tests for the namespace-safe held-out preflight."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parents[1]


def load_preflight():
    path = WORK / "src" / "heldout_preflight.py"
    name = "rbm_multilayer_dynamic_adjoint_v1__heldout_preflight_test"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies(module):
    forbidden = (
        REPO / "experiments" / "rankbounds_token_certification_v1" / "traces",
        WORK / "traces",
    )
    return module.load_dependencies(REPO, WORK, forbidden)


def test_dependencies_have_explicit_unique_names() -> None:
    module = load_preflight()
    loaded = dependencies(module)
    assert len(loaded.manifests) == 4
    assert all(
        row["module_name"].startswith(module.UNIQUE_PREFIX)
        for row in loaded.manifests
    )
    assert all(Path(row["path"]).is_file() for row in loaded.manifests)


def test_synthetic_end_to_end_stage_progression_and_containment() -> None:
    module = load_preflight()
    result = module.synthetic_chain(dependencies(module))
    replay = result["replay"]
    assert replay.initial == (1, 3, 4)
    assert replay.after_d4 == (3, 4)
    assert result["sparse_schedule"] == ()
    assert replay.after_d6 == (4,)
    assert replay.after_exact == ()
    assert replay.certified
    assert result["audit"]["containment_failures"] == 0
    assert result["audit"]["false_certificates"] == 0
    assert np.all(result["decoded_norms"] >= result["reference_norms"])


def test_post_decision_audit_requires_seal() -> None:
    module = load_preflight()
    with pytest.raises(module.HeldoutPreflightError, match="sealed decision"):
        module.attach_post_decision_audit(
            None,
            exact_margins=np.ones(module.V_SYNTHETIC),
            coarse_lower=np.zeros(module.V_SYNTHETIC),
            coarse_upper=np.full(module.V_SYNTHETIC, 2.0),
            observations={},
            replay=type("Replay", (), {"certified": False})(),
        )


def test_forbidden_exact_fields_are_rejected() -> None:
    module = load_preflight()
    builder = dependencies(module).candidate_major_builder
    with pytest.raises(ValueError, match="forbidden deployment inputs"):
        builder.reject_forbidden_deployment_inputs(
            {"candidate": 2, "correction_hidden": np.zeros(4)}
        )


def test_authorization_scaffold_remains_closed() -> None:
    module = load_preflight()
    valid = {
        "authorization_state": "NOT_AUTHORIZED",
        "heldout_payload_materialized": False,
        "heldout_positions_evaluated": 0,
        "test_opened": False,
    }
    module.validate_authorization_state(valid)
    for field, value in (
        ("authorization_state", "AUTHORIZED"),
        ("heldout_payload_materialized", True),
        ("heldout_positions_evaluated", 1),
        ("test_opened", True),
    ):
        invalid = dict(valid)
        invalid[field] = value
        with pytest.raises(module.HeldoutPreflightError):
            module.validate_authorization_state(invalid)
