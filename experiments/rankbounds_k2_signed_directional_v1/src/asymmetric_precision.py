"""Fail-closed configuration and traffic evaluation for final-MoE sweeps.

This module does not run the model and contains no fallback scientific data.
It evaluates candidate agreement and logical stored-information traffic only
after a non-empty layer-39 observation payload has been supplied with an
external expected SHA-256.  Missing records, combinations, proof-byte fields,
or authentication metadata raise errors; they are never represented by zero.

P2/P4/P6/P8 traffic uses :mod:`nested_precision`.  ``exact`` is an operation
quality label whose stored authoritative Q8_0 information equals P8; its
compute cost is not measured.  A certified D4/D6 down path must supply its
measured logical proof bytes per record because those bytes cannot be inferred
from projection geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from nested_precision import NestedPrecisionError, stored_information


CONFIG_SCHEMA = "rankbounds-final-moe-asymmetric-config-v1"
PAYLOAD_SCHEMA = "rankbounds-layer39-asymmetric-observations-v1"
RESULT_SCHEMA = "rankbounds-layer39-asymmetric-evaluation-v1"
GENUINE_DATA_CLASS = "authenticated_genuine_layer39"
CONTROLLED_DATA_CLASS = "controlled_test_fixture"
GENUINE_PAYLOAD_KIND = "layer39_trace_derived_observations"
CONTROLLED_PAYLOAD_KIND = "controlled_test_observations"
EXPECTED_VOCABULARY_ROWS = 248_320
CERTIFIED_DOWN_METHOD = "certified_D4_D6"
NESTED_STAGES = frozenset(("P2", "P4", "P6", "P8"))
GATE_UP_STAGES = frozenset((*NESTED_STAGES, "exact"))
DOWN_STAGES = frozenset((*NESTED_STAGES, "exact", CERTIFIED_DOWN_METHOD))
DOWN_PROOF_CONTRACT = (
    "complete_logical_down_information_including_base_scale_and_refinement"
)


class AsymmetricPrecisionError(RuntimeError):
    """Base class for fail-closed asymmetric evaluation errors."""


class MissingAuthenticatedPayloadError(AsymmetricPrecisionError):
    """Raised when required authenticated observations are absent."""


class PayloadAuthenticationError(AsymmetricPrecisionError):
    """Raised when a payload does not match its external content address."""


class PayloadContractError(AsymmetricPrecisionError):
    """Raised when authenticated bytes do not satisfy the scientific schema."""


@dataclass(frozen=True)
class PrecisionCombination:
    gate: str
    up: str
    down: str

    @property
    def key(self) -> str:
        return f"gate={self.gate}|up={self.up}|down={self.down}"


@dataclass(frozen=True)
class ProjectionGeometry:
    projection: str
    logical_weight_count: int
    q8_block_count: int
    scope: str


@dataclass(frozen=True)
class AuthenticatedLayer39Payload:
    path: Path
    sha256: str
    document: dict[str, Any]
    geometry: dict[str, ProjectionGeometry]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PayloadContractError(message)


def _required(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise MissingAuthenticatedPayloadError(f"missing {context}.{key}")
    return mapping[key]


def _read_json(path: Path, *, kind: str) -> dict[str, Any]:
    if not path.is_file():
        if kind == "payload":
            raise MissingAuthenticatedPayloadError(f"authenticated payload is absent: {path}")
        raise PayloadContractError(f"{kind} JSON is absent: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PayloadContractError(f"cannot read {kind} JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{kind} JSON must be an object")
    return value


def _sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value.lower())


def _nonnegative_integer(value: object, context: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PayloadContractError(f"{context} must be an integer")
    if value < (1 if positive else 0):
        qualifier = "positive" if positive else "nonnegative"
        raise PayloadContractError(f"{context} must be {qualifier}")
    return value


def _finite_nonnegative(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PayloadContractError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise PayloadContractError(f"{context} must be finite and nonnegative")
    return result


def load_combinations(config_path: Path) -> tuple[PrecisionCombination, ...]:
    document = _read_json(Path(config_path), kind="configuration")
    _require(document.get("schema") == CONFIG_SCHEMA, "unexpected asymmetric config schema")
    _require(document.get("layer") == 39, "asymmetric precision is restricted to layer 39")
    raw_combinations = _required(document, "combinations", "configuration")
    _require(isinstance(raw_combinations, list) and raw_combinations, "configuration.combinations must be non-empty")

    combinations: list[PrecisionCombination] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_combinations):
        _require(
            isinstance(raw, list)
            and len(raw) == 3
            and all(isinstance(item, str) for item in raw),
            f"configuration.combinations[{index}] must contain gate/up/down strings",
        )
        combination = PrecisionCombination(*raw)
        _require(combination.gate in GATE_UP_STAGES, f"invalid gate precision {combination.gate!r}")
        _require(combination.up in GATE_UP_STAGES, f"invalid up precision {combination.up!r}")
        _require(combination.down in DOWN_STAGES, f"invalid down precision {combination.down!r}")
        _require(combination.key not in seen, f"duplicate precision combination {combination.key}")
        seen.add(combination.key)
        combinations.append(combination)
    return tuple(combinations)


def _parse_geometry(document: Mapping[str, Any]) -> dict[str, ProjectionGeometry]:
    raw_geometry = _required(document, "traffic_geometry", "payload")
    _require(isinstance(raw_geometry, dict), "payload.traffic_geometry must be an object")
    declared_scope = _required(document, "traffic_scope", "payload")
    _require(isinstance(declared_scope, str) and bool(declared_scope.strip()), "payload.traffic_scope must be non-empty")

    result: dict[str, ProjectionGeometry] = {}
    for projection in ("gate", "up", "down"):
        raw = _required(raw_geometry, projection, "payload.traffic_geometry")
        _require(isinstance(raw, dict), f"payload.traffic_geometry.{projection} must be an object")
        weights = _nonnegative_integer(
            _required(raw, "logical_weight_count", f"payload.traffic_geometry.{projection}"),
            f"payload.traffic_geometry.{projection}.logical_weight_count",
            positive=True,
        )
        blocks = _nonnegative_integer(
            _required(raw, "q8_block_count", f"payload.traffic_geometry.{projection}"),
            f"payload.traffic_geometry.{projection}.q8_block_count",
            positive=True,
        )
        scope = _required(raw, "scope", f"payload.traffic_geometry.{projection}")
        _require(scope == declared_scope, f"{projection} traffic scope differs from payload.traffic_scope")
        try:
            stored_information("P8", weight_count=weights, q8_block_count=blocks)
        except NestedPrecisionError as exc:
            raise PayloadContractError(f"invalid {projection} Q8_0 geometry: {exc}") from exc
        result[projection] = ProjectionGeometry(projection, weights, blocks, scope)
    return result


def load_authenticated_layer39_payload(
    payload_path: Path,
    *,
    expected_sha256: str,
    allow_controlled_test: bool = False,
) -> AuthenticatedLayer39Payload:
    """Load a non-empty payload only after checking an external SHA-256."""

    path = Path(payload_path)
    if not path.is_file():
        raise MissingAuthenticatedPayloadError(f"authenticated payload is absent: {path}")
    if not _valid_sha256(expected_sha256):
        raise PayloadAuthenticationError("expected payload SHA-256 is absent or malformed")
    observed = _sha256_file(path)
    if observed != expected_sha256.lower():
        raise PayloadAuthenticationError(
            f"payload SHA-256 mismatch: {observed} != {expected_sha256.lower()}"
        )

    document = _read_json(path, kind="payload")
    _require(document.get("schema") == PAYLOAD_SCHEMA, "unexpected layer-39 payload schema")
    _require(document.get("layer") == 39, "payload is not for layer 39")
    for field in ("model_sha256", "trace_sha256"):
        value = _required(document, field, "payload")
        _require(_valid_sha256(value), f"payload.{field} is malformed")
    split = _required(document, "split", "payload")
    _require(isinstance(split, str) and bool(split.strip()), "payload.split must be non-empty")
    for field in ("complete_vocabulary_status", "route_status"):
        value = _required(document, field, "payload")
        _require(
            isinstance(value, str) and bool(value.strip()),
            f"payload.{field} must be non-empty",
        )
    vocabulary_rows = _nonnegative_integer(
        _required(document, "vocabulary_rows", "payload"),
        "payload.vocabulary_rows",
        positive=True,
    )
    _require(
        vocabulary_rows == EXPECTED_VOCABULARY_ROWS,
        f"payload.vocabulary_rows must equal {EXPECTED_VOCABULARY_ROWS}",
    )

    data_class = _required(document, "data_class", "payload")
    _require(data_class in {GENUINE_DATA_CLASS, CONTROLLED_DATA_CLASS}, "unknown payload.data_class")
    evidence_grade = _required(document, "evidence_grade", "payload")
    _require(
        isinstance(evidence_grade, str) and bool(evidence_grade.strip()),
        "payload.evidence_grade must be non-empty",
    )
    if data_class == CONTROLLED_DATA_CLASS and not allow_controlled_test:
        raise PayloadContractError(
            "controlled test payloads are refused unless allow_controlled_test=True"
        )
    if data_class == GENUINE_DATA_CLASS:
        _require(
            evidence_grade == "GRADE_A_empirical_shadow_agreement",
            "genuine asymmetric observations must be labelled Grade A",
        )

    authentication = _required(document, "authentication", "payload")
    _require(isinstance(authentication, dict), "payload.authentication must be an object")
    _require(authentication.get("status") == "pass", "payload authentication status is not pass")
    expected_payload_kind = (
        GENUINE_PAYLOAD_KIND
        if data_class == GENUINE_DATA_CLASS
        else CONTROLLED_PAYLOAD_KIND
    )
    _require(
        authentication.get("payload_kind") == expected_payload_kind,
        "payload authentication kind does not match payload.data_class",
    )
    _require(
        authentication.get("model_sha256") == document["model_sha256"],
        "authentication/model SHA mismatch",
    )
    _require(
        authentication.get("trace_sha256") == document["trace_sha256"],
        "authentication/trace SHA mismatch",
    )

    records = _required(document, "records", "payload")
    if not isinstance(records, list) or not records:
        raise MissingAuthenticatedPayloadError(
            "payload.records is absent or empty; unavailable results cannot be replaced by zero"
        )
    geometry = _parse_geometry(document)
    return AuthenticatedLayer39Payload(path.resolve(), observed, document, geometry)


def _accounted_projection_bytes(geometry: ProjectionGeometry, precision: str) -> int:
    accounting_stage = "P8" if precision == "exact" else precision
    _require(accounting_stage in NESTED_STAGES, f"{precision!r} has no nested storage accounting")
    return stored_information(
        accounting_stage,
        weight_count=geometry.logical_weight_count,
        q8_block_count=geometry.q8_block_count,
    ).cumulative_stored_bytes


def _quantile(values: Sequence[int], probability: float) -> float:
    if not values:
        raise MissingAuthenticatedPayloadError("cannot aggregate an empty traffic vector")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] * (1.0 - fraction) + ordered[upper_index] * fraction


def _validate_record_result(
    result: Mapping[str, Any],
    combination: PrecisionCombination,
    context: str,
    vocabulary_rows: int,
) -> tuple[int, tuple[int, int], float, float, str | None]:
    shadow = _nonnegative_integer(
        _required(result, "shadow_candidate", context), f"{context}.shadow_candidate"
    )
    _require(shadow < vocabulary_rows, f"{context}.shadow_candidate is outside the vocabulary")
    raw_top_two = _required(result, "shadow_top_two", context)
    _require(
        isinstance(raw_top_two, list)
        and len(raw_top_two) == 2
        and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in raw_top_two),
        f"{context}.shadow_top_two must contain two nonnegative token IDs",
    )
    _require(len(set(raw_top_two)) == 2, f"{context}.shadow_top_two token IDs must be distinct")
    _require(
        all(value < vocabulary_rows for value in raw_top_two),
        f"{context}.shadow_top_two contains an out-of-vocabulary token",
    )
    hidden_error = _finite_nonnegative(
        _required(result, "hidden_state_linf_error", context),
        f"{context}.hidden_state_linf_error",
    )
    margin_error = _finite_nonnegative(
        _required(result, "token_margin_abs_error", context),
        f"{context}.token_margin_abs_error",
    )
    first_incorrect = _required(result, "first_incorrect_output", context)
    _require(
        first_incorrect is None
        or (isinstance(first_incorrect, str) and bool(first_incorrect.strip())),
        f"{context}.first_incorrect_output must be null or a non-empty string",
    )
    return shadow, (raw_top_two[0], raw_top_two[1]), hidden_error, margin_error, first_incorrect


def evaluate_authenticated_payload(
    config_path: Path,
    payload_path: Path,
    *,
    expected_payload_sha256: str,
    allow_controlled_test: bool = False,
) -> dict[str, Any]:
    """Evaluate all configured combinations without writing any artifacts."""

    combinations = load_combinations(Path(config_path))
    payload = load_authenticated_layer39_payload(
        Path(payload_path),
        expected_sha256=expected_payload_sha256,
        allow_controlled_test=allow_controlled_test,
    )
    document = payload.document
    records = document["records"]
    vocabulary_rows = int(document["vocabulary_rows"])
    per_combination: dict[str, list[dict[str, Any]]] = {
        combination.key: [] for combination in combinations
    }
    record_rows: list[dict[str, Any]] = []

    seen_positions: set[tuple[str, int]] = set()
    for record_index, record in enumerate(records):
        context = f"payload.records[{record_index}]"
        _require(isinstance(record, dict), f"{context} must be an object")
        sequence = _required(record, "sequence", context)
        _require(isinstance(sequence, str) and bool(sequence.strip()), f"{context}.sequence must be non-empty")
        token_position = _nonnegative_integer(
            _required(record, "token_position", context), f"{context}.token_position"
        )
        authoritative = _nonnegative_integer(
            _required(record, "authoritative_candidate", context),
            f"{context}.authoritative_candidate",
        )
        _require(
            authoritative < vocabulary_rows,
            f"{context}.authoritative_candidate is outside the vocabulary",
        )
        record_identity = (sequence, token_position)
        _require(record_identity not in seen_positions, f"duplicate payload record {record_identity}")
        seen_positions.add(record_identity)
        raw_results = _required(record, "results", context)
        _require(isinstance(raw_results, dict), f"{context}.results must be an object")

        for combination in combinations:
            result_context = f"{context}.results[{combination.key}]"
            raw_result = _required(raw_results, combination.key, f"{context}.results")
            _require(isinstance(raw_result, dict), f"{result_context} must be an object")
            shadow, top_two, hidden_error, margin_error, first_incorrect = _validate_record_result(
                raw_result, combination, result_context, vocabulary_rows
            )

            gate_bytes = _accounted_projection_bytes(payload.geometry["gate"], combination.gate)
            up_bytes = _accounted_projection_bytes(payload.geometry["up"], combination.up)
            if combination.down == CERTIFIED_DOWN_METHOD:
                down_bytes = _nonnegative_integer(
                    _required(raw_result, "down_proof_bytes", result_context),
                    f"{result_context}.down_proof_bytes",
                    positive=True,
                )
                contract = _required(raw_result, "down_proof_bytes_contract", result_context)
                _require(
                    contract == DOWN_PROOF_CONTRACT,
                    f"{result_context}.down_proof_bytes_contract is incomplete",
                )
            else:
                down_bytes = _accounted_projection_bytes(payload.geometry["down"], combination.down)

            row = {
                "sequence": sequence,
                "token_position": token_position,
                "combination": combination.key,
                "gate_precision": combination.gate,
                "up_precision": combination.up,
                "down_method": combination.down,
                "authoritative_candidate": authoritative,
                "shadow_candidate": shadow,
                "candidate_match": shadow == authoritative,
                "top_two_contains_authoritative": authoritative in top_two,
                "hidden_state_linf_error": hidden_error,
                "token_margin_abs_error": margin_error,
                "first_incorrect_output": first_incorrect,
                "gate_stored_information_bytes": gate_bytes,
                "up_stored_information_bytes": up_bytes,
                "down_stored_information_bytes": down_bytes,
                "total_expert_stored_information_bytes": gate_bytes + up_bytes + down_bytes,
                "derived_intermediate_bytes_charged": 0,
                "arithmetic_runtime_measured": False,
            }
            per_combination[combination.key].append(row)
            record_rows.append(row)

    summaries: list[dict[str, Any]] = []
    for combination in combinations:
        rows = per_combination[combination.key]
        if len(rows) != len(records):
            raise MissingAuthenticatedPayloadError(
                f"combination {combination.key} is missing one or more records"
            )
        totals = [int(row["total_expert_stored_information_bytes"]) for row in rows]
        downs = [int(row["down_stored_information_bytes"]) for row in rows]
        candidate_matches = sum(bool(row["candidate_match"]) for row in rows)
        top_two_matches = sum(bool(row["top_two_contains_authoritative"]) for row in rows)
        summaries.append(
            {
                "combination": combination.key,
                "gate_precision": combination.gate,
                "up_precision": combination.up,
                "down_method": combination.down,
                "records": len(rows),
                "candidate_matches": candidate_matches,
                "candidate_agreement": candidate_matches / len(rows),
                "top_two_containment_count": top_two_matches,
                "top_two_containment": top_two_matches / len(rows),
                "gate_stored_information_bytes": rows[0]["gate_stored_information_bytes"],
                "up_stored_information_bytes": rows[0]["up_stored_information_bytes"],
                "down_stored_information_bytes_p50": _quantile(downs, 0.5),
                "down_stored_information_bytes_p95": _quantile(downs, 0.95),
                "total_expert_stored_information_bytes_p50": _quantile(totals, 0.5),
                "total_expert_stored_information_bytes_p95": _quantile(totals, 0.95),
                "arithmetic_runtime_measured": False,
            }
        )

    return {
        "schema": RESULT_SCHEMA,
        "status": "complete_from_authenticated_nonempty_payload",
        "payload_path": payload.path.as_posix(),
        "payload_sha256": payload.sha256,
        "model_sha256": document["model_sha256"],
        "trace_sha256": document["trace_sha256"],
        "layer": 39,
        "vocabulary_rows": vocabulary_rows,
        "split": document["split"],
        "data_class": document["data_class"],
        "evidence_grade": document["evidence_grade"],
        "complete_vocabulary_status": document["complete_vocabulary_status"],
        "route_status": document["route_status"],
        "traffic_scope": document["traffic_scope"],
        "records": len(records),
        "stored_information_contract": (
            "nested packed Q8 code streams plus resident binary16 block scales; "
            "certified down uses supplied complete logical proof bytes"
        ),
        "computation_cost_contract": (
            "derived centres and intervals add zero stored bytes; MACs, runtime, "
            "and temporary working memory are unmeasured and not claimed free"
        ),
        "record_rows": record_rows,
        "combination_summaries": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--payload-sha256", required=True)
    arguments = parser.parse_args()
    result = evaluate_authenticated_payload(
        arguments.config,
        arguments.payload,
        expected_payload_sha256=arguments.payload_sha256,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
