"""Genuine validation study of adaptive signed direct-D block refinement.

This executable is deliberately validation-only and label-free in its
competitor construction.  It authenticates the completed ``dual_pilot_k8``
run, loads its checksummed direct-D endpoint records, and starts every
candidate/competitor comparison from a contained four-bit progressive row.
An action replaces one coarse coordinate block by the *two authenticated
binary64 endpoints* for that block.  It never substitutes an unchecked
centre.

All interval products and runtime sums below are evaluated as exact dyadic
``Fraction`` values.  Consequently the only uncertainties left in a state
are the independently represented base-state interval, dual-construction
interval, and progressive-grid interval.  Every replacement is checked for
coefficient containment, nested margin endpoints, and containment of the
genuine continuous diagnostic margin.

The selected dictionary contains only the first two shadow competitors.
Even a successful result is therefore Grade B pair evidence with incomplete
vocabulary coverage, not a token certificate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dual_database import PAGE_BYTES, StoredDualRow, read_dual_row
from dual_pilot import (
    PairUse,
    _folded_row_cache,
    _source_api,
    bilinear_dot_interval,
    build_token_states,
    load_allowed_train_validation,
    load_top129,
    subtract_intervals,
)
from folded_head import MODEL_SHA256, sha256_file
from progressive_dual import encode_progressive
from signed_block_tree import SUPPORTED_BLOCK_WIDTHS


SCHEMA = "rankbounds-genuine-signed-block-refinement-v1"
EVIDENCE_GRADE = "grade_b_contained_shadow_top2_incomplete_vocabulary"
POLICIES = (
    "largest_radius_contribution",
    "deficit_reduction_per_byte",
    "deficit_reduction_per_page",
    "deficit_reduction_per_mac",
    "oracle_lower_gain",
)


class SignedBlockStudyError(RuntimeError):
    """Base class for a fail-closed study refusal."""


class AuthenticationFailure(SignedBlockStudyError):
    """An input artifact did not match the completed K8 pilot."""


class ContainmentFailure(SignedBlockStudyError):
    """A proposed refinement failed mathematical containment."""


def _fraction(value: float) -> Fraction:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("interval value must be finite")
    return Fraction.from_float(value)


def _float_down(value: Fraction) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OverflowError("lower endpoint overflowed binary64")
    if _fraction(result) > value:
        result = float(np.nextafter(np.float64(result), -np.inf))
    return result


def _float_up(value: Fraction) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OverflowError("upper endpoint overflowed binary64")
    if _fraction(result) < value:
        result = float(np.nextafter(np.float64(result), np.inf))
    return result


@dataclass(frozen=True)
class Endpoints:
    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError("interval endpoints are reversed")

    @property
    def width(self) -> Fraction:
        return self.upper - self.lower

    @property
    def radius(self) -> Fraction:
        return self.width / 2

    @property
    def center(self) -> Fraction:
        return (self.lower + self.upper) / 2

    def contains(self, value: Fraction) -> bool:
        return self.lower <= value <= self.upper

    def subset_of(self, other: "Endpoints") -> bool:
        return other.lower <= self.lower and self.upper <= other.upper

    def __add__(self, other: "Endpoints") -> "Endpoints":
        return Endpoints(self.lower + other.lower, self.upper + other.upper)


def interval_from_center_radius(center: float, radius: float) -> Endpoints:
    """Interpret a stored binary64 centre/radius as exact-real endpoints."""

    c = _fraction(center)
    r = _fraction(radius)
    if r < 0:
        raise ValueError("interval radius is negative")
    return Endpoints(c - r, c + r)


def exact_dyadic_dot_endpoints(
    lower: np.ndarray,
    upper: np.ndarray,
    activation: np.ndarray,
) -> Endpoints:
    """Exact interval dot for binary64 coefficient endpoints and activation."""

    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if (
        low.ndim != 1
        or high.shape != low.shape
        or x.shape != low.shape
        or np.any(low > high)
        or not np.all(np.isfinite(low))
        or not np.all(np.isfinite(high))
        or not np.all(np.isfinite(x))
    ):
        raise ValueError("invalid endpoint-dot operands")
    total_lower = Fraction(0, 1)
    total_upper = Fraction(0, 1)
    for lo_raw, hi_raw, x_raw in zip(low, high, x, strict=True):
        lo = _fraction(float(lo_raw))
        hi = _fraction(float(hi_raw))
        value = _fraction(float(x_raw))
        if value >= 0:
            total_lower += lo * value
            total_upper += hi * value
        else:
            total_lower += hi * value
            total_upper += lo * value
    return Endpoints(total_lower, total_upper)


def exact_weighted_interval(interval: Endpoints, weight: float) -> Endpoints:
    """Multiply endpoints by an exact captured binary routing weight."""

    factor = _fraction(weight)
    if factor >= 0:
        return Endpoints(interval.lower * factor, interval.upper * factor)
    return Endpoints(interval.upper * factor, interval.lower * factor)


@dataclass(frozen=True)
class BlockAction:
    action_id: str
    expert_slot: int
    expert_id: int
    block_index: int
    start: int
    stop: int
    coarse: Endpoints
    exact: Endpoints
    logical_bytes: int
    projected_pages_4k: int
    macs: int

    def __post_init__(self) -> None:
        if not self.exact.subset_of(self.coarse):
            raise ContainmentFailure(
                f"exact block is not contained by coarse block: {self.action_id}"
            )
        if self.logical_bytes != 16 * (self.stop - self.start):
            raise ValueError("exact endpoint payload accounting is inconsistent")
        if self.projected_pages_4k < 1 or self.macs != self.stop - self.start:
            raise ValueError("block action cost is inconsistent")

    @property
    def lower_gain(self) -> Fraction:
        return self.exact.lower - self.coarse.lower

    @property
    def upper_reduction(self) -> Fraction:
        return self.coarse.upper - self.exact.upper

    @property
    def radius_reduction(self) -> Fraction:
        return (self.lower_gain + self.upper_reduction) / 2


@dataclass(frozen=True)
class RefinementResult:
    policy: str
    initial: Endpoints
    final: Endpoints
    selected: tuple[BlockAction, ...]
    action_rows: tuple[dict[str, Any], ...]
    regret_rows: tuple[dict[str, Any], ...]
    certified_positive: bool
    certified_nonpositive: bool
    exact_complete: bool
    containment_failures: int


def _policy_score(
    action: BlockAction,
    policy: str,
) -> Fraction:
    if policy == "largest_radius_contribution":
        return action.coarse.radius
    if policy == "deficit_reduction_per_byte":
        return action.lower_gain / action.logical_bytes
    if policy == "deficit_reduction_per_page":
        return action.lower_gain / action.projected_pages_4k
    if policy == "deficit_reduction_per_mac":
        return action.lower_gain / action.macs
    if policy == "oracle_lower_gain":
        return action.lower_gain
    raise ValueError(f"unsupported policy {policy!r}")


def _rank_actions(
    actions: Sequence[BlockAction],
    policy: str,
) -> tuple[BlockAction, ...]:
    if policy not in POLICIES:
        raise ValueError(f"unsupported policy {policy!r}")
    return tuple(
        sorted(
            actions,
            key=lambda action: (
                -_policy_score(action, policy),
                action.logical_bytes,
                action.projected_pages_4k,
                action.macs,
                action.expert_slot,
                action.block_index,
                action.action_id,
            ),
        )
    )


def evaluate_refinement_policy(
    base: Endpoints,
    actions: Sequence[BlockAction],
    *,
    policy: str,
    nominal_margin: float,
) -> RefinementResult:
    """Apply a deterministic policy and recheck the proof after every action."""

    if not actions:
        raise ValueError("a refinement trajectory needs at least one block")
    initial = base
    for action in actions:
        initial = initial + action.coarse
    nominal = _fraction(nominal_margin)
    if not initial.contains(nominal):
        raise ContainmentFailure("initial four-bit interval misses nominal margin")

    ordered = _rank_actions(actions, policy)
    oracle_order = _rank_actions(actions, "oracle_lower_gain")
    current = initial
    selected: list[BlockAction] = []
    action_rows: list[dict[str, Any]] = []
    regret_rows: list[dict[str, Any]] = []
    remaining = {action.action_id for action in actions}
    containment_failures = 0
    oracle_index = 0

    # Scores are state-independent for these additive endpoint replacements.
    # Iterating the sorted policy order is therefore equivalent to rescoring
    # after each action, while avoiding a quadratic scan for width-one exact
    # fallback trajectories.
    for chosen in ordered:
        if current.lower > 0 or not remaining:
            break
        if chosen.action_id not in remaining:
            continue
        while (
            oracle_index < len(oracle_order)
            and oracle_order[oracle_index].action_id not in remaining
        ):
            oracle_index += 1
        if oracle_index >= len(oracle_order):
            raise AssertionError("oracle action order exhausted early")
        oracle = oracle_order[oracle_index]
        previous = current
        current = Endpoints(
            previous.lower + chosen.lower_gain,
            previous.upper - chosen.upper_reduction,
        )
        nested = current.subset_of(previous)
        contained = current.contains(nominal)
        if not nested or not contained:
            containment_failures += 1
            raise ContainmentFailure(
                f"action {chosen.action_id} widened or lost the genuine margin"
            )
        selected.append(chosen)
        remaining.remove(chosen.action_id)
        ordinal = len(selected)
        action_rows.append(
            {
                "action_ordinal": ordinal,
                "action_id": chosen.action_id,
                "action_type": "replace_4bit_block_with_authenticated_endpoints",
                "expert_slot": chosen.expert_slot,
                "expert_id": chosen.expert_id,
                "block_index": chosen.block_index,
                "coordinate_start": chosen.start,
                "coordinate_stop": chosen.stop,
                "coarse_lower": _float_down(chosen.coarse.lower),
                "coarse_upper": _float_up(chosen.coarse.upper),
                "exact_lower": _float_down(chosen.exact.lower),
                "exact_upper": _float_up(chosen.exact.upper),
                "lower_gain": _float_down(chosen.lower_gain),
                "radius_reduction": _float_down(chosen.radius_reduction),
                "previous_lower": _float_down(previous.lower),
                "previous_upper": _float_up(previous.upper),
                "new_lower": _float_down(current.lower),
                "new_upper": _float_up(current.upper),
                "new_radius": _float_up(current.radius),
                "logical_bytes_increment": chosen.logical_bytes,
                "projected_pages_4k_increment": chosen.projected_pages_4k,
                "macs_increment": chosen.macs,
                "nested": nested,
                "nominal_margin_contained": contained,
                "strict_pair_clear": current.lower > 0,
            }
        )
        regret = oracle.lower_gain - chosen.lower_gain
        if regret < 0:
            raise AssertionError("oracle regret became negative")
        regret_rows.append(
            {
                "action_ordinal": ordinal,
                "selected_action_id": chosen.action_id,
                "oracle_action_id": oracle.action_id,
                "selected_lower_gain": _float_down(chosen.lower_gain),
                "oracle_lower_gain": _float_down(oracle.lower_gain),
                "absolute_lower_gain_regret": _float_up(regret),
                "normalized_regret": (
                    0.0
                    if oracle.lower_gain == 0
                    else float(regret / oracle.lower_gain)
                ),
            }
        )

    exact_complete = not remaining
    if exact_complete:
        exact_interval = base
        for action in actions:
            exact_interval = exact_interval + action.exact
        if current != exact_interval:
            raise AssertionError("complete trajectory differs from endpoint fallback")
    return RefinementResult(
        policy=policy,
        initial=initial,
        final=current,
        selected=tuple(selected),
        action_rows=tuple(action_rows),
        regret_rows=tuple(regret_rows),
        certified_positive=current.lower > 0,
        certified_nonpositive=current.upper <= 0,
        exact_complete=exact_complete,
        containment_failures=containment_failures,
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError(f"refusing to write empty table {path.name}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise ValueError(f"inconsistent columns in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise AuthenticationFailure(f"table has no header: {path}")
        return [dict(row) for row in reader]


def _bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise AuthenticationFailure(f"expected canonical Boolean, observed {value!r}")


def _authenticate_pilot(
    work: Path,
    input_run_id: str,
) -> tuple[
    dict[str, Any],
    dict[tuple[int, int, int], tuple[Path, str]],
    dict[tuple[str, int, int, int], dict[str, str]],
]:
    run_dir = work / "runs" / input_run_id
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "resolved_config.json"
    if not summary_path.is_file() or not config_path.is_file():
        raise AuthenticationFailure("signed-dual pilot prerequisite is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("status") != "pass"
        or str(summary.get("model_sha256", "")).lower() != MODEL_SHA256
        or summary.get("new_method_test_opened") is not False
        or summary.get("full_vocabulary_status") != "not_covered"
        or summary.get("grade_b2_certificate_claim") is not False
    ):
        raise AuthenticationFailure("signed-dual pilot contract differs")
    soundness = dict(summary.get("soundness", {}))
    if any(
        int(soundness.get(key, -1)) != 0
        for key in (
            "pair_containment_failures",
            "high_precision_audit_failures",
            "false_certificates",
            "hidden_containment_failures",
        )
    ):
        raise AuthenticationFailure("signed-dual pilot did not pass soundness")
    outputs = dict(summary.get("outputs", {}))
    for relative, expected in outputs.items():
        path = run_dir / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise AuthenticationFailure(f"pilot output hash mismatch: {relative}")

    inventory_path = run_dir / "tables" / "dual_row_inventory.csv"
    pair_path = run_dir / "tables" / "exact_pair_margins.csv"
    inventory: dict[tuple[int, int, int], tuple[Path, str]] = {}
    database_root = (work / "databases" / input_run_id).resolve()
    for row in _read_csv(inventory_path):
        if row.get("kind") != "D":
            continue
        if (
            row.get("model_sha") != MODEL_SHA256
            or row.get("containment_status") != "contained"
            or row.get("representation") != "direct_D_exact_interval"
        ):
            raise AuthenticationFailure("D-row inventory contract differs")
        key = (
            int(row["expert"]),
            int(row["candidate"]),
            int(row["competitor_or_node"]),
        )
        path = Path(row["path"]).resolve()
        if database_root not in path.parents or not path.is_file():
            raise AuthenticationFailure("D-row inventory path escapes database")
        if key in inventory:
            raise AuthenticationFailure("duplicate D-row inventory identity")
        inventory[key] = (path, row["checksum"])

    pair_rows: dict[tuple[str, int, int, int], dict[str, str]] = {}
    for row in _read_csv(pair_path):
        if (
            row.get("split") != "validation"
            or row.get("dictionary_source") != "shadow_topk"
            or int(row.get("competitor_rank", 999)) not in {1, 2}
        ):
            continue
        if (
            row.get("model_sha") != MODEL_SHA256
            or row.get("containment_status") != "contained"
            or not _bool(row["nominal_margin_contained"])
            or _bool(row["oracle_only"])
        ):
            raise AuthenticationFailure("validation pair prerequisite differs")
        key = (
            row["sequence"],
            int(row["token_position"]),
            int(row["candidate"]),
            int(row["competitor_or_node"]),
        )
        if key in pair_rows:
            raise AuthenticationFailure("duplicate validation shadow pair")
        pair_rows[key] = row
    if len(pair_rows) != 64:
        raise AuthenticationFailure(
            f"expected 64 validation shadow-top2 pairs, found {len(pair_rows)}"
        )
    return summary, inventory, pair_rows


def authenticate_direct_row(
    inventory: Mapping[tuple[int, int, int], tuple[Path, str]],
    *,
    expert_id: int,
    candidate: int,
    competitor: int,
) -> StoredDualRow:
    key = (int(expert_id), int(candidate), int(competitor))
    if key not in inventory:
        raise AuthenticationFailure(f"direct-D row is absent: {key}")
    path, inventory_checksum = inventory[key]
    record = read_dual_row(path)
    identity = record.identity
    if (
        identity.kind != "D"
        or identity.expert_id != key[0]
        or identity.candidate_id != key[1]
        or identity.competitor_id != key[2]
        or record.provenance.model_sha256 != MODEL_SHA256
        or record.header["record_checksum_sha256"] != inventory_checksum
        or record.interval.center.shape != (512,)
    ):
        raise AuthenticationFailure(f"direct-D record identity differs: {path}")
    return record


def _block_actions(
    records: Sequence[StoredDualRow],
    *,
    expert_ids: Sequence[int],
    routing_weights: np.ndarray,
    activations: np.ndarray,
    block_width: int,
) -> tuple[BlockAction, ...]:
    if (
        len(records) != 8
        or len(expert_ids) != 8
        or np.asarray(routing_weights).shape != (8,)
        or np.asarray(activations).shape != (8, 512)
    ):
        raise ValueError("captured final route must contain eight ordered slots")
    result: list[BlockAction] = []
    for slot, (record, expert_id) in enumerate(
        zip(records, expert_ids, strict=True)
    ):
        if record.identity.expert_id != int(expert_id):
            raise AuthenticationFailure("D record order differs from captured route")
        reference = record.interval
        encoding = encode_progressive(
            reference,
            block_size=block_width,
            stages=(4,),
            include_exact=False,
        )
        stage = encoding.stage(4)
        if not np.all(stage.contains(reference)):
            raise ContainmentFailure("four-bit row does not contain D reference")
        weight = float(routing_weights[slot])
        x = np.asarray(activations[slot], dtype=np.float64)
        for block_index, start in enumerate(range(0, 512, block_width)):
            stop = start + block_width
            coarse = exact_weighted_interval(
                exact_dyadic_dot_endpoints(
                    stage.lower[start:stop],
                    stage.upper[start:stop],
                    x[start:stop],
                ),
                weight,
            )
            exact = exact_weighted_interval(
                exact_dyadic_dot_endpoints(
                    reference.lower[start:stop],
                    reference.upper[start:stop],
                    x[start:stop],
                ),
                weight,
            )
            payload = 16 * block_width
            result.append(
                BlockAction(
                    action_id=f"slot{slot}_expert{int(expert_id):03d}_block{block_index:03d}",
                    expert_slot=slot,
                    expert_id=int(expert_id),
                    block_index=block_index,
                    start=start,
                    stop=stop,
                    coarse=coarse,
                    exact=exact,
                    logical_bytes=payload,
                    projected_pages_4k=(payload + PAGE_BYTES - 1) // PAGE_BYTES,
                    macs=block_width,
                )
            )
    return tuple(result)


def _common_row(
    *,
    token: Any,
    route_signature: str,
    use: PairUse,
    block_width: int,
    policy: str,
    static_bytes: int,
) -> dict[str, Any]:
    return {
        "run_id": "signed_block_refinement",
        "model_sha": MODEL_SHA256,
        "trace_sha": token.trace_payload_sha256,
        "split": "validation",
        "sequence": token.sequence_id,
        "token_position": token.token_position,
        "route_signature": route_signature,
        "candidate": use.candidate_id,
        "competitor_or_vocabulary_node": use.competitor_id,
        "expert": "ordered_route_of_8",
        "evidence_grade": EVIDENCE_GRADE,
        "representation": "direct_D_4bit_then_authenticated_endpoint_blocks",
        "precision_stage": "4bit_plus_interval_complete_blocks",
        "block_size": block_width,
        "codebook": "",
        "atlas_cell": "",
        "tree_depth": int(math.log2(512 // block_width)),
        "static_database_bytes": static_bytes,
        "runtime_bytes": 0,
        "containment_status": "contained",
        "policy": policy,
    }


def _percentile_higher(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    return float(
        np.percentile(np.asarray(values, dtype=np.float64), q, method="higher")
    )


def run_study(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    input_run_id: str = "dual_pilot_k8",
    run_id: str = "signed_block_refinement",
    block_widths: Sequence[int] = SUPPORTED_BLOCK_WIDTHS,
    policies: Sequence[str] = POLICIES,
) -> dict[str, Any]:
    work = work_dir.resolve()
    source = source_dir.resolve()
    model_file = model_path.resolve()
    if source == work or source in work.parents or work in source.parents:
        raise ValueError("WORK_DIR and TRACE_SOURCE_DIR are not isolated")
    widths = tuple(map(int, block_widths))
    if not widths or any(width not in SUPPORTED_BLOCK_WIDTHS for width in widths):
        raise ValueError("unsupported block-width schedule")
    if tuple(dict.fromkeys(widths)) != widths:
        raise ValueError("block widths are duplicated")
    selected_policies = tuple(map(str, policies))
    if not selected_policies or any(policy not in POLICIES for policy in selected_policies):
        raise ValueError("unsupported policy schedule")
    if not model_file.is_file():
        raise FileNotFoundError(model_file)

    model_verification = json.loads(
        (work / "provenance" / "model_verification.json").read_text(
            encoding="utf-8"
        )
    )
    observed_sha = str(
        model_verification.get("sha256_observed")
        or dict(model_verification.get("model", {})).get("observed_sha256", "")
    ).lower()
    if model_verification.get("status") != "verified" or observed_sha != MODEL_SHA256:
        raise AuthenticationFailure("model verification prerequisite failed")

    pilot_summary, inventory, pilot_pairs = _authenticate_pilot(
        work, input_run_id
    )
    top129_path = work / "runs" / "folded_head" / "tables" / "top129_candidates.csv"
    input_config = json.loads(
        (work / "runs" / input_run_id / "resolved_config.json").read_text(
            encoding="utf-8"
        )
    )
    if sha256_file(top129_path) != input_config.get("top129_sha256"):
        raise AuthenticationFailure("folded candidate table differs from K8 input")
    rankings = load_top129(top129_path)

    loaded_tokens, graph_audits = load_allowed_train_validation(source)
    validation_tokens = tuple(token for token in loaded_tokens if token.split == "validation")
    if (
        len(validation_tokens) != 32
        or any(token.split != "validation" for token in validation_tokens)
        or any("_test_" in token.sequence_id for token in validation_tokens)
    ):
        raise AuthenticationFailure("validation-only token gate failed")
    deployable_uses: list[PairUse] = []
    for token_index, token in enumerate(validation_tokens):
        token_key = (
            f"{token.split}/{token.sequence_id}/{token.token_position:03d}"
        )
        shadow = rankings[(token_key, "high2_centered_shadow")]
        candidate = shadow[0].token_id
        for competitor_rank, competitor in enumerate(shadow[1:3], 1):
            deployable_uses.append(
                PairUse(
                    token_index=token_index,
                    token_key=token_key,
                    split="validation",
                    sequence_id=token.sequence_id,
                    token_position=token.token_position,
                    candidate_id=candidate,
                    competitor_id=competitor.token_id,
                    dictionary_source="shadow_topk",
                    competitor_rank=competitor_rank,
                    oracle_only=False,
                )
            )
    uses = tuple(deployable_uses)
    if (
        len(uses) != 64
        or any(
            use.split != "validation"
            or use.oracle_only
            or use.dictionary_source != "shadow_topk"
            or use.competitor_rank not in {1, 2}
            for use in uses
        )
    ):
        raise AuthenticationFailure("shadow-top2 use construction differs")

    run_dir = work / "runs" / run_id
    tables_dir = run_dir / "tables"
    for child in (
        tables_dir,
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    ):
        child.mkdir(parents=True, exist_ok=True)

    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    tree_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []
    regret_rows: list[dict[str, Any]] = []
    authenticated_cache: dict[Path, StoredDualRow] = {}
    authenticated_files: set[Path] = set()
    endpoint_payload_bytes_observed = 0
    header_bytes_observed = 0

    api = _source_api(source)
    with api["ModelFinalHead"].open(model_file) as model:
        states, state_audits = build_token_states(validation_tokens, model)
        token_ids = {
            identifier
            for use in uses
            for identifier in (use.candidate_id, use.competitor_id)
        }
        folded = _folded_row_cache(model, token_ids)
        for use in uses:
            token = validation_tokens[use.token_index]
            state = states[use.token_index]
            pilot_key = (
                token.sequence_id,
                token.token_position,
                use.candidate_id,
                use.competitor_id,
            )
            if pilot_key not in pilot_pairs:
                raise AuthenticationFailure(f"pair absent from K8 evidence: {pilot_key}")
            pilot_row = pilot_pairs[pilot_key]
            if pilot_row["route_signature"] != state.route_signature:
                raise AuthenticationFailure("route signature differs from K8 pilot")
            if pilot_row["trace_sha"] != token.trace_payload_sha256:
                raise AuthenticationFailure("trace payload hash differs from K8 pair")

            records: list[StoredDualRow] = []
            for expert_id_raw in token.selected_experts:
                key = (int(expert_id_raw), use.candidate_id, use.competitor_id)
                path, _checksum = inventory[key]
                record = authenticated_cache.get(path)
                if record is None:
                    record = authenticate_direct_row(
                        inventory,
                        expert_id=key[0],
                        candidate=key[1],
                        competitor=key[2],
                    )
                    authenticated_cache[path] = record
                    authenticated_files.add(path)
                    endpoint_payload_bytes_observed += int(record.header["center_bytes"])
                    endpoint_payload_bytes_observed += int(record.header["radius_bytes"])
                    header_bytes_observed += PAGE_BYTES
                records.append(record)

            direction = subtract_intervals(
                folded[use.candidate_id],
                folded[use.competitor_id],
                method="signed_block_runtime_folded_direction",
            )
            base_center, base_radius = bilinear_dot_interval(
                direction,
                state.h0,
                method="signed_block_base_margin",
            )
            base = interval_from_center_radius(base_center, base_radius)
            nominal = float(direction.center @ state.direct_full_hidden)
            pilot_nominal = float(pilot_row["nominal_margin"])
            nominal_delta = abs(nominal - pilot_nominal)
            nominal_tolerance = max(
                1e-12,
                16.0 * float(np.spacing(max(abs(nominal), abs(pilot_nominal), 1.0))),
            )
            if nominal_delta > nominal_tolerance:
                raise AuthenticationFailure("reconstructed nominal margin differs from K8")

            for width in widths:
                actions = _block_actions(
                    records,
                    expert_ids=tuple(map(int, token.selected_experts)),
                    routing_weights=np.asarray(token.routing_weights, dtype=np.float64),
                    activations=np.asarray(token.x_down, dtype=np.float64),
                    block_width=width,
                )
                block_count = 512 // width
                initial_row_bytes = 256 + block_count * 2 + block_count * 8
                initial_bytes = 8 * initial_row_bytes
                initial_pages = 8 * ((initial_row_bytes + PAGE_BYTES - 1) // PAGE_BYTES)
                static_bytes = sum(record.path.stat().st_size for record in records)
                for policy in selected_policies:
                    result = evaluate_refinement_policy(
                        base,
                        actions,
                        policy=policy,
                        nominal_margin=nominal,
                    )
                    runtime_bytes = initial_bytes + sum(
                        action.logical_bytes for action in result.selected
                    )
                    runtime_pages = initial_pages + sum(
                        action.projected_pages_4k for action in result.selected
                    )
                    runtime_macs = 8 * 512 + sum(
                        action.macs for action in result.selected
                    )
                    exact_positive = float(pilot_row["exact_margin_lower"]) > 0.0
                    false_certificate = result.certified_positive and not exact_positive
                    if false_certificate:
                        raise ContainmentFailure("signed-block false pair certificate")
                    common = _common_row(
                        token=token,
                        route_signature=state.route_signature,
                        use=use,
                        block_width=width,
                        policy=policy,
                        static_bytes=static_bytes,
                    )
                    tree_rows.append(
                        {
                            **common,
                            "runtime_bytes": runtime_bytes,
                            "candidate_source": "high2_centered_shadow_rank_0_label_free",
                            "competitor_rank": use.competitor_rank,
                            "route_order_preserved": True,
                            "routing_weight_contract": "captured_f32_exact_binary_in_captured_order",
                            "base_lower": _float_down(base.lower),
                            "base_upper": _float_up(base.upper),
                            "initial_lower": _float_down(result.initial.lower),
                            "initial_upper": _float_up(result.initial.upper),
                            "initial_radius": _float_up(result.initial.radius),
                            "final_lower": _float_down(result.final.lower),
                            "final_upper": _float_up(result.final.upper),
                            "final_radius": _float_up(result.final.radius),
                            "nominal_margin": nominal,
                            "pilot_nominal_margin": pilot_nominal,
                            "pilot_exact_margin_lower": float(
                                pilot_row["exact_margin_lower"]
                            ),
                            "pilot_exact_margin_upper": float(
                                pilot_row["exact_margin_upper"]
                            ),
                            "initial_pair_clear": result.initial.lower > 0,
                            "final_pair_clear": result.certified_positive,
                            "certified_nonpositive": result.certified_nonpositive,
                            "blocks_available": len(actions),
                            "coordinate_blocks_refined": len(result.selected),
                            "fraction_blocks_refined": len(result.selected) / len(actions),
                            "exact_complete": result.exact_complete,
                            "exact_D_row_equivalents": len(result.selected) / block_count,
                            "logical_bytes_initial_4bit": initial_bytes,
                            "logical_bytes_exact_slices": runtime_bytes - initial_bytes,
                            "pages_4k": runtime_pages,
                            "macs": runtime_macs,
                            "full_vocabulary_status": "not_covered_shadow_top2_only",
                            "token_certificate_claim": False,
                            "test_opened": False,
                            "false_certificate": false_certificate,
                            "containment_failures": result.containment_failures,
                        }
                    )
                    for action_row, regret_row in zip(
                        result.action_rows, result.regret_rows, strict=True
                    ):
                        policy_rows.append(
                            {
                                **common,
                                "runtime_bytes": (
                                    initial_bytes
                                    + int(action_row["action_ordinal"])
                                    * 16
                                    * width
                                ),
                                "competitor_rank": use.competitor_rank,
                                **action_row,
                                "full_vocabulary_status": "not_covered_shadow_top2_only",
                                "token_certificate_claim": False,
                                "test_opened": False,
                            }
                        )
                        regret_rows.append(
                            {
                                **common,
                                "runtime_bytes": (
                                    initial_bytes
                                    + int(regret_row["action_ordinal"])
                                    * 16
                                    * width
                                ),
                                "competitor_rank": use.competitor_rank,
                                **regret_row,
                                "full_vocabulary_status": "not_covered_shadow_top2_only",
                                "token_certificate_claim": False,
                                "test_opened": False,
                            }
                        )

    if not tree_rows or not policy_rows or not regret_rows:
        raise SignedBlockStudyError("genuine refinement tables are unexpectedly empty")
    containment_failures = sum(int(row["containment_failures"]) for row in tree_rows)
    false_certificates = sum(bool(row["false_certificate"]) for row in tree_rows)
    if containment_failures or false_certificates:
        raise SignedBlockStudyError("signed-block soundness gate failed")

    table_hashes = {
        "tables/signed_block_tree.csv": _write_csv(
            tables_dir / "signed_block_tree.csv", tree_rows
        ),
        "tables/action_policy.csv": _write_csv(
            tables_dir / "action_policy.csv", policy_rows
        ),
        "tables/oracle_action_regret.csv": _write_csv(
            tables_dir / "oracle_action_regret.csv", regret_rows
        ),
    }
    by_operating_point: list[dict[str, Any]] = []
    for width in widths:
        for policy in selected_policies:
            selected_rows = [
                row
                for row in tree_rows
                if row["block_size"] == width and row["policy"] == policy
            ]
            token_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for row in selected_rows:
                token_groups.setdefault(
                    (str(row["sequence"]), int(row["token_position"])), []
                ).append(row)
            token_clear = sum(
                len(rows) == 2 and all(bool(row["final_pair_clear"]) for row in rows)
                for rows in token_groups.values()
            )
            bytes_per_pair = [float(row["runtime_bytes"]) for row in selected_rows]
            by_operating_point.append(
                {
                    "block_width": width,
                    "policy": policy,
                    "pairs": len(selected_rows),
                    "pair_clear": sum(bool(row["final_pair_clear"]) for row in selected_rows),
                    "tokens": len(token_groups),
                    "top2_token_clear": token_clear,
                    "median_bytes_per_pair": float(statistics.median(bytes_per_pair)),
                    "p95_bytes_per_pair": _percentile_higher(bytes_per_pair, 95.0),
                    "median_blocks_refined": float(
                        statistics.median(
                            float(row["coordinate_blocks_refined"])
                            for row in selected_rows
                        )
                    ),
                    "p95_blocks_refined": _percentile_higher(
                        [
                            float(row["coordinate_blocks_refined"])
                            for row in selected_rows
                        ],
                        95.0,
                    ),
                }
            )
    best = min(
        by_operating_point,
        key=lambda row: (
            -int(row["top2_token_clear"]),
            float(row["median_bytes_per_pair"]),
            float(row["p95_bytes_per_pair"]),
            int(row["block_width"]),
            str(row["policy"]),
        ),
    )
    elapsed = time.perf_counter() - started
    resolved_config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "input_run_id": input_run_id,
        "work_dir": str(work),
        "source_dir": str(source),
        "model_path": str(model_file),
        "model_sha256": MODEL_SHA256,
        "split": "validation_only",
        "candidate_source": "high2_centered_shadow_rank_0_label_free",
        "competitor_dictionary": "shadow_top2",
        "block_widths": list(widths),
        "policies": list(selected_policies),
        "initial_precision_bits": 4,
        "refinement_payload": "authenticated_binary64_lower_and_upper_endpoints",
        "arithmetic": "exact_dyadic_fraction_runtime_simulation",
        "test_selectable": False,
        "test_opened": False,
        "full_vocabulary_status": "not_covered",
    }
    config_hash = _write_json(run_dir / "resolved_config.json", resolved_config)
    provenance = {
        "schema": SCHEMA,
        "run_id": run_id,
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "model_verification_sha256": sha256_file(
            work / "provenance" / "model_verification.json"
        ),
        "input_summary_sha256": sha256_file(
            work / "runs" / input_run_id / "summary.json"
        ),
        "input_inventory_sha256": sha256_file(
            work / "runs" / input_run_id / "tables" / "dual_row_inventory.csv"
        ),
        "input_pair_table_sha256": sha256_file(
            work / "runs" / input_run_id / "tables" / "exact_pair_margins.csv"
        ),
        "top129_sha256": sha256_file(top129_path),
        "authenticated_direct_D_files": len(authenticated_files),
        "authenticated_header_bytes_observed": header_bytes_observed,
        "authenticated_endpoint_payload_bytes_observed": endpoint_payload_bytes_observed,
        "graph_audits": list(graph_audits),
        "state_expert_audits": state_audits,
        "source_files": {
            name: sha256_file(work / "src" / name)
            for name in (
                "signed_block_study.py",
                "dual_database.py",
                "dual_pilot.py",
                "progressive_dual.py",
                "pair_difference.py",
                "folded_head.py",
            )
        },
        "outputs": {**table_hashes, "resolved_config.json": config_hash},
        "test_opened": False,
    }
    provenance_hash = _write_json(run_dir / "provenance.json", provenance)
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "claim_scope": (
            "contained validation shadow-top2 pair refinements only; complete "
            "vocabulary is not covered and no token certificate is claimed"
        ),
        "model_sha256": MODEL_SHA256,
        "tokens": 32,
        "pairs": 64,
        "trajectories": len(tree_rows),
        "block_widths": list(widths),
        "policies": list(selected_policies),
        "best_screening_operating_point": best,
        "operating_points": by_operating_point,
        "soundness": {
            "containment_failures": containment_failures,
            "false_certificates": false_certificates,
            "authentication_failures": 0,
        },
        "database_authentication": {
            "input_status": pilot_summary["status"],
            "direct_D_files_read": len(authenticated_files),
            "header_bytes_observed": header_bytes_observed,
            "endpoint_payload_bytes_observed": endpoint_payload_bytes_observed,
        },
        "elapsed_seconds": elapsed,
        "full_vocabulary_status": "not_covered",
        "grade_b2_certificate_claim": False,
        "new_method_test_opened": False,
        "outputs": {
            **table_hashes,
            "resolved_config.json": config_hash,
            "provenance.json": provenance_hash,
        },
    }
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "STATUS.md").write_text(
        "# Status\n\n"
        "PASS — authenticated validation shadow-top2 signed-block refinement "
        "completed with zero containment failures and zero false pair clears. "
        "Full vocabulary remains uncovered, so this is not a token "
        "certificate. New-method test data remained closed.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine signed-block refinement\n\n"
        f"Evaluated {len(tree_rows)} validation pair/policy/block-width "
        "trajectories from contained four-bit direct-D rows. Each action "
        "loaded both authenticated endpoint slices and recomputed exact "
        "dyadic margin endpoints. The best screening point was block width "
        f"{best['block_width']} with `{best['policy']}`: "
        f"{best['top2_token_clear']}/32 shadow-top2 token clears, median "
        f"{best['median_bytes_per_pair']:.0f} logical bytes/pair, and p95 "
        f"{best['p95_bytes_per_pair']:.0f}. These are incomplete-vocabulary "
        "Grade-B pair results, not Grade-B2 certificates.\n",
        encoding="utf-8",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        marker = run_dir / child / "README.md"
        marker.write_text(
            f"# {child.title()}\n\n"
            + (
                "No failures were emitted.\n"
                if child == "failures"
                else "No additional material was emitted in this stage.\n"
            ),
            encoding="utf-8",
        )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run genuine validation signed-block D-row refinement."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-run-id", default="dual_pilot_k8")
    parser.add_argument("--run-id", default="signed_block_refinement")
    parser.add_argument(
        "--block-widths",
        default="64,32,16,8,4,2,1",
    )
    parser.add_argument(
        "--policies",
        default=",".join(POLICIES),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = run_study(
        work_dir=Path(args.work_dir),
        source_dir=Path(args.source_dir),
        model_path=Path(args.model),
        input_run_id=args.input_run_id,
        run_id=args.run_id,
        block_widths=tuple(
            int(value) for value in args.block_widths.split(",") if value
        ),
        policies=tuple(
            value for value in args.policies.split(",") if value
        ),
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "pairs": summary["pairs"],
                "trajectories": summary["trajectories"],
                "best": summary["best_screening_operating_point"],
                "soundness": summary["soundness"],
                "new_method_test_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
