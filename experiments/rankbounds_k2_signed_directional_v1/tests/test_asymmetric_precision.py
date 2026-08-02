from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asymmetric_precision import (  # noqa: E402
    DOWN_PROOF_CONTRACT,
    MissingAuthenticatedPayloadError,
    PayloadAuthenticationError,
    PayloadContractError,
    evaluate_authenticated_payload,
    load_authenticated_layer39_payload,
    load_combinations,
)


def _write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config() -> dict[str, object]:
    return {
        "schema": "rankbounds-final-moe-asymmetric-config-v1",
        "layer": 39,
        "combinations": [
            ["P2", "P4", "P8"],
            ["exact", "P2", "certified_D4_D6"],
        ],
    }


def _result(shadow: int, top_two: list[int], *, proof_bytes: int | None = None) -> dict[str, object]:
    value: dict[str, object] = {
        "shadow_candidate": shadow,
        "shadow_top_two": top_two,
        "hidden_state_linf_error": 0.125,
        "token_margin_abs_error": 0.25,
        "first_incorrect_output": None,
    }
    if proof_bytes is not None:
        value["down_proof_bytes"] = proof_bytes
        value["down_proof_bytes_contract"] = DOWN_PROOF_CONTRACT
    return value


def _payload() -> dict[str, object]:
    sha_a = "a" * 64
    sha_b = "b" * 64
    return {
        "schema": "rankbounds-layer39-asymmetric-observations-v1",
        "layer": 39,
        "model_sha256": sha_a,
        "trace_sha256": sha_b,
        "vocabulary_rows": 248_320,
        "split": "controlled_test",
        "data_class": "controlled_test_fixture",
        "evidence_grade": "CONTROLLED_TEST_ONLY",
        "complete_vocabulary_status": "controlled_fixture_not_scientific",
        "route_status": "controlled_fixture_exact",
        "traffic_scope": "one_complete_q8_block_per_projection",
        "authentication": {
            "status": "pass",
            "payload_kind": "controlled_test_observations",
            "model_sha256": sha_a,
            "trace_sha256": sha_b,
        },
        "traffic_geometry": {
            projection: {
                "logical_weight_count": 32,
                "q8_block_count": 1,
                "scope": "one_complete_q8_block_per_projection",
            }
            for projection in ("gate", "up", "down")
        },
        "records": [
            {
                "sequence": "fixture_0",
                "token_position": 0,
                "authoritative_candidate": 7,
                "results": {
                    "gate=P2|up=P4|down=P8": _result(7, [7, 8]),
                    "gate=exact|up=P2|down=certified_D4_D6": _result(
                        6, [6, 7], proof_bytes=20
                    ),
                },
            },
            {
                "sequence": "fixture_1",
                "token_position": 3,
                "authoritative_candidate": 5,
                "results": {
                    "gate=P2|up=P4|down=P8": _result(4, [4, 5]),
                    "gate=exact|up=P2|down=certified_D4_D6": _result(
                        5, [5, 2], proof_bytes=28
                    ),
                },
            },
        ],
    }


def test_repository_configuration_enumerates_declared_combinations() -> None:
    combinations = load_combinations(WORK_DIR / "config" / "asymmetric_precision.json")
    assert len(combinations) == 11
    assert combinations[0].key == "gate=P2|up=P2|down=P2"
    assert combinations[-1].key == "gate=exact|up=P4|down=certified_D4_D6"


def test_absent_payload_is_refused_instead_of_becoming_zero(tmp_path: Path) -> None:
    with pytest.raises(MissingAuthenticatedPayloadError, match="payload is absent"):
        load_authenticated_layer39_payload(
            tmp_path / "missing.json", expected_sha256="0" * 64
        )


def test_payload_hash_mismatch_fails_before_evaluation(tmp_path: Path) -> None:
    payload_path = tmp_path / "payload.json"
    _write_json(payload_path, _payload())
    with pytest.raises(PayloadAuthenticationError, match="SHA-256 mismatch"):
        load_authenticated_layer39_payload(
            payload_path, expected_sha256="0" * 64, allow_controlled_test=True
        )


def test_controlled_fixture_requires_explicit_test_authorization(tmp_path: Path) -> None:
    payload_path = tmp_path / "payload.json"
    digest = _write_json(payload_path, _payload())
    with pytest.raises(PayloadContractError, match="allow_controlled_test=True"):
        load_authenticated_layer39_payload(payload_path, expected_sha256=digest)


def test_authenticated_evaluation_accounts_storage_without_calling_compute_free(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    payload_path = tmp_path / "payload.json"
    _write_json(config_path, _config())
    digest = _write_json(payload_path, _payload())

    result = evaluate_authenticated_payload(
        config_path,
        payload_path,
        expected_payload_sha256=digest,
        allow_controlled_test=True,
    )

    assert result["status"] == "complete_from_authenticated_nonempty_payload"
    assert result["records"] == 2
    assert result["data_class"] == "controlled_test_fixture"
    assert "not claimed free" in result["computation_cost_contract"]
    assert len(result["record_rows"]) == 4
    assert all(row["derived_intermediate_bytes_charged"] == 0 for row in result["record_rows"])
    assert all(row["arithmetic_runtime_measured"] is False for row in result["record_rows"])

    summaries = {row["combination"]: row for row in result["combination_summaries"]}
    nested = summaries["gate=P2|up=P4|down=P8"]
    assert nested["candidate_agreement"] == 0.5
    assert nested["top_two_containment"] == 1.0
    assert nested["gate_stored_information_bytes"] == 10
    assert nested["up_stored_information_bytes"] == 18
    assert nested["down_stored_information_bytes_p50"] == 34.0
    assert nested["total_expert_stored_information_bytes_p50"] == 62.0

    certified = summaries["gate=exact|up=P2|down=certified_D4_D6"]
    assert certified["gate_stored_information_bytes"] == 34
    assert certified["up_stored_information_bytes"] == 10
    assert certified["down_stored_information_bytes_p50"] == 24.0
    assert certified["down_stored_information_bytes_p95"] == pytest.approx(27.6)
    assert certified["total_expert_stored_information_bytes_p50"] == 68.0


def test_missing_combination_record_fails_closed(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    payload_path = tmp_path / "payload.json"
    _write_json(config_path, _config())
    payload = _payload()
    del payload["records"][1]["results"]["gate=P2|up=P4|down=P8"]  # type: ignore[index]
    digest = _write_json(payload_path, payload)

    with pytest.raises(MissingAuthenticatedPayloadError, match="gate=P2"):
        evaluate_authenticated_payload(
            config_path,
            payload_path,
            expected_payload_sha256=digest,
            allow_controlled_test=True,
        )


def test_missing_certified_down_bytes_fails_closed(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    payload_path = tmp_path / "payload.json"
    _write_json(config_path, _config())
    payload = _payload()
    result = payload["records"][0]["results"][  # type: ignore[index]
        "gate=exact|up=P2|down=certified_D4_D6"
    ]
    del result["down_proof_bytes"]  # type: ignore[index]
    digest = _write_json(payload_path, payload)

    with pytest.raises(MissingAuthenticatedPayloadError, match="down_proof_bytes"):
        evaluate_authenticated_payload(
            config_path,
            payload_path,
            expected_payload_sha256=digest,
            allow_controlled_test=True,
        )


def test_empty_records_are_not_interpreted_as_zero_agreement(tmp_path: Path) -> None:
    payload_path = tmp_path / "payload.json"
    payload = _payload()
    payload["records"] = []
    digest = _write_json(payload_path, payload)

    with pytest.raises(MissingAuthenticatedPayloadError, match="absent or empty"):
        load_authenticated_layer39_payload(
            payload_path,
            expected_sha256=digest,
            allow_controlled_test=True,
        )
