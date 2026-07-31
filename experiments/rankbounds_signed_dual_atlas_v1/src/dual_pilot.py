"""Genuine train/validation signed-dual pilot.

The executable path is deliberately allowlist-driven.  It consumes the
folded-head run's label-independent shadow ranking, constructs continuous
high2-centered base/residual intervals one final-layer expert at a time, and
materializes checksummed T and direct-D records.  New-method test shards have
no selectable code path here.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dual_database import (
    DualRowIdentity,
    DualRowProvenance,
    inventory_database,
    read_dual_row,
    write_dual_row,
)
from dual_reference import (
    IntervalVector,
    audit_direct_coordinates,
)
from folded_head import (
    FINAL_LAYER,
    MODEL_SHA256,
    RESIDUAL_WIDTH,
    VOCABULARY_ROWS,
    _source_api,
    construct_continuous_hidden,
    load_allowed_train_validation,
    sha256_file,
)
from pair_difference import (
    add_intervals,
    bilinear_dot_interval,
    direct_pair_from_folded_intervals,
    dual_from_folded_interval,
    exact_input_matvec_interval,
    folded_binary_product_row_exact,
    routed_pair_margin_interval,
    separate_pair_from_folded_intervals,
    subtract_intervals,
    weighted_route_sum,
)
from progressive_dual import (
    DEFAULT_STAGES,
    difference_of_encoded_t_stages,
    encode_progressive,
    first_clearing_stage,
)


SCHEMA = "rankbounds-signed-dual-pilot-v1"
CODEC = "high2_centered"
EVIDENCE_GRADE = "grade_b_contained_pairs_incomplete_vocabulary"
TOPK_REPRESENTATIONS = frozenset(
    {"continuous_full", "high2_centered_shadow"}
)


@dataclass(frozen=True)
class RankingEntry:
    token_key: str
    split: str
    sequence_id: str
    token_position: int
    representation: str
    rank: int
    token_id: int
    score: float
    trace_manifest_sha256: str
    trace_payload_sha256: str


@dataclass(frozen=True)
class PairUse:
    token_index: int
    token_key: str
    split: str
    sequence_id: str
    token_position: int
    candidate_id: int
    competitor_id: int
    dictionary_source: str
    competitor_rank: int
    oracle_only: bool


@dataclass(frozen=True)
class TokenState:
    h0: IntervalVector
    residual_update: IntervalVector
    full: IntervalVector
    direct_full_hidden: np.ndarray
    direct_shadow_hidden: np.ndarray
    direct_hidden_contained: bool
    route_signature: str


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


def _token_key(split: str, sequence_id: str, token_position: int) -> str:
    return f"{split}/{sequence_id}/{token_position:03d}"


def load_top129(path: Path) -> dict[tuple[str, str], tuple[RankingEntry, ...]]:
    """Authenticate the long-form folded-head ranking table."""

    required = {
        "token_key",
        "split",
        "sequence_id",
        "token_position",
        "representation",
        "candidate_rank",
        "token_id",
        "score",
        "trace_manifest_sha256",
        "trace_payload_sha256",
        "candidate_construction_used_label",
        "test_shard_opened",
    }
    grouped: dict[tuple[str, str], list[RankingEntry]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("top129 table schema differs from contract")
        for row in reader:
            split = row["split"]
            if split not in {"train", "validation"}:
                raise ValueError("top129 contains a non-train/validation row")
            if "_test_" in row["sequence_id"] or row["test_shard_opened"] != "False":
                raise RuntimeError("top129 table indicates test access")
            if row["candidate_construction_used_label"] != "False":
                raise RuntimeError("top129 candidate construction used a label")
            representation = row["representation"]
            if representation not in TOPK_REPRESENTATIONS:
                raise ValueError("unknown top129 representation")
            position = int(row["token_position"])
            expected_key = _token_key(split, row["sequence_id"], position)
            if row["token_key"] != expected_key:
                raise ValueError("top129 token key is inconsistent")
            entry = RankingEntry(
                token_key=expected_key,
                split=split,
                sequence_id=row["sequence_id"],
                token_position=position,
                representation=representation,
                rank=int(row["candidate_rank"]),
                token_id=int(row["token_id"]),
                score=float(row["score"]),
                trace_manifest_sha256=row["trace_manifest_sha256"],
                trace_payload_sha256=row["trace_payload_sha256"],
            )
            if (
                not 1 <= entry.rank <= 129
                or not 0 <= entry.token_id < VOCABULARY_ROWS
                or not math.isfinite(entry.score)
            ):
                raise ValueError("invalid top129 value")
            grouped.setdefault(
                (entry.token_key, representation), []
            ).append(entry)
    if len(grouped) != 192:
        raise ValueError(f"top129 group count {len(grouped)} != 192")
    result: dict[tuple[str, str], tuple[RankingEntry, ...]] = {}
    for key, entries in grouped.items():
        ordered = tuple(sorted(entries, key=lambda row: row.rank))
        if [row.rank for row in ordered] != list(range(1, 130)):
            raise ValueError(f"incomplete top129 ranks for {key}")
        if len({row.token_id for row in ordered}) != 129:
            raise ValueError(f"duplicate top129 token ID for {key}")
        if any(
            (left.score < right.score)
            or (
                left.score == right.score
                and left.token_id > right.token_id
            )
            for left, right in zip(ordered, ordered[1:], strict=False)
        ):
            raise ValueError(f"top129 ordering is invalid for {key}")
        result[key] = ordered
    return result


def build_pair_uses(
    tokens: Sequence[Any],
    rankings: Mapping[tuple[str, str], tuple[RankingEntry, ...]],
    *,
    maximum_k: int,
    include_train_continuous_oracle: bool = True,
) -> tuple[PairUse, ...]:
    """Build deployable shadow pairs and clearly separated train-only oracles."""

    if not 1 <= maximum_k <= 128:
        raise ValueError("maximum K must lie in [1,128]")
    uses: list[PairUse] = []
    for token_index, token in enumerate(tokens):
        key = _token_key(
            token.split, token.sequence_id, token.token_position
        )
        shadow = rankings[(key, "high2_centered_shadow")]
        continuous = rankings[(key, "continuous_full")]
        candidate = shadow[0].token_id
        for rank, competitor in enumerate(
            shadow[1 : maximum_k + 1], 1
        ):
            uses.append(
                PairUse(
                    token_index,
                    key,
                    token.split,
                    token.sequence_id,
                    token.token_position,
                    candidate,
                    competitor.token_id,
                    "shadow_topk",
                    rank,
                    False,
                )
            )
        if include_train_continuous_oracle and token.split == "train":
            oracle_tokens = [
                row for row in continuous if row.token_id != candidate
            ][:maximum_k]
            for rank, competitor in enumerate(oracle_tokens, 1):
                uses.append(
                    PairUse(
                        token_index,
                        key,
                        token.split,
                        token.sequence_id,
                        token.token_position,
                        candidate,
                        competitor.token_id,
                        "train_continuous_topk_oracle",
                        rank,
                        True,
                    )
                )
        # Validation target/confusion information is retained only as an
        # explicitly oracle-only diagnostic, never in the deployable set.
        continuous_target = continuous[0].token_id
        if continuous_target != candidate:
            uses.append(
                PairUse(
                    token_index,
                    key,
                    token.split,
                    token.sequence_id,
                    token.token_position,
                    candidate,
                    continuous_target,
                    (
                        "train_confusion_oracle"
                        if token.split == "train"
                        else "validation_confusion_oracle"
                    ),
                    0,
                    True,
                )
            )
    return tuple(uses)


def _zero_interval(length: int, method: str) -> IntervalVector:
    return IntervalVector(
        np.zeros(length, dtype=np.float64),
        np.zeros(length, dtype=np.float64),
        method,
    )


def _fixed_base_interval(token: Any) -> IntervalVector:
    return add_intervals(
        IntervalVector(
            np.asarray(token.residual_pre_moe, dtype=np.float64),
            np.zeros(RESIDUAL_WIDTH, dtype=np.float64),
            "captured_f32_pre_moe_exact_binary",
        ),
        IntervalVector(
            np.asarray(token.shared_expert_gated, dtype=np.float64),
            np.zeros(RESIDUAL_WIDTH, dtype=np.float64),
            "captured_f32_shared_exact_binary",
        ),
        method="fixed_branches_outward",
    )


def _route_signature(token: Any) -> str:
    payload = {
        "expert_ids_in_captured_order": [
            int(value) for value in token.selected_experts
        ],
        "routing_weights_binary64_widened_from_f32": [
            float(value).hex() for value in token.routing_weights
        ],
        "normalization_contract": "captured_ffn_moe_weights_norm_ordered",
        "trace_manifest_sha256": token.trace_manifest_sha256,
        "trace_payload_sha256": token.trace_payload_sha256,
        "model_sha256": MODEL_SHA256,
    }
    return _sha256_text(_canonical_json(payload))


def build_token_states(
    tokens: Sequence[Any],
    model: Any,
) -> tuple[tuple[TokenState, ...], list[dict[str, Any]]]:
    """Construct contained h0/full intervals one expert at a time."""

    h0 = [_fixed_base_interval(token) for token in tokens]
    residual_updates = [
        _zero_interval(RESIDUAL_WIDTH, "zero_residual_update")
        for _ in tokens
    ]
    direct_shadow = np.stack(
        [
            np.asarray(token.residual_pre_moe, dtype=np.float64)
            + np.asarray(token.shared_expert_gated, dtype=np.float64)
            for token in tokens
        ],
        axis=0,
    )
    direct_residual = np.zeros_like(direct_shadow)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(tokens):
        for slot, expert_id in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_id), []).append(
                (token_index, slot)
            )

    audits: list[dict[str, Any]] = []
    down_tensor = model.experts.routed_tensor(FINAL_LAYER, "down")
    for expert_id in sorted(occurrences):
        started = time.perf_counter()
        base, residual = model.experts.base_and_residual(
            FINAL_LAYER, expert_id, "down", CODEC
        )
        base = np.ascontiguousarray(base, dtype=np.float64)
        residual = np.ascontiguousarray(residual, dtype=np.float64)
        if base.shape != (2048, 512) or residual.shape != (2048, 512):
            raise ValueError("final-down split shape differs from contract")
        with model.experts.expert(down_tensor, expert_id) as view:
            source = np.asarray(
                view.dequantize(dtype=np.float64), dtype=np.float64
            )
        reconstruction_equal = np.array_equal(base + residual, source)
        if not reconstruction_equal:
            raise RuntimeError("base plus residual failed exact reconstruction")
        for token_index, slot in occurrences[expert_id]:
            token = tokens[token_index]
            x = np.asarray(token.x_down[slot], dtype=np.float64)
            weight = float(token.routing_weights[slot])
            base_output = exact_input_matvec_interval(
                base, x, method="W0_matvec_float64_outward"
            )
            residual_output = exact_input_matvec_interval(
                residual, x, method="R_matvec_float64_outward"
            )
            weighted_base = weighted_route_sum(
                [base_output], [weight], method="weighted_W0_outward"
            )
            weighted_residual = weighted_route_sum(
                [residual_output],
                [weight],
                method="weighted_R_outward",
            )
            h0[token_index] = add_intervals(
                h0[token_index],
                weighted_base,
                method="h0_accumulation_outward",
            )
            residual_updates[token_index] = add_intervals(
                residual_updates[token_index],
                weighted_residual,
                method="residual_update_accumulation_outward",
            )
            direct_shadow[token_index] += weight * (base @ x)
            direct_residual[token_index] += weight * (residual @ x)
        audits.append(
            {
                "expert_id": expert_id,
                "occurrences": len(occurrences[expert_id]),
                "source_reconstruction_equal": reconstruction_equal,
                "source_expert_sha256": model.experts.expert_sha256(
                    FINAL_LAYER, expert_id, "down"
                ),
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        del base, residual, source

    states: list[TokenState] = []
    for index, token in enumerate(tokens):
        full = add_intervals(
            h0[index],
            residual_updates[index],
            method="full_continuous_hidden_outward",
        )
        direct_full = direct_shadow[index] + direct_residual[index]
        contained = bool(np.all(full.contains(direct_full)))
        if not contained:
            raise RuntimeError(
                f"hidden containment failed for "
                f"{token.sequence_id}:{token.token_position}"
            )
        states.append(
            TokenState(
                h0=h0[index],
                residual_update=residual_updates[index],
                full=full,
                direct_full_hidden=np.ascontiguousarray(direct_full),
                direct_shadow_hidden=np.ascontiguousarray(
                    direct_shadow[index]
                ),
                direct_hidden_contained=contained,
                route_signature=_route_signature(token),
            )
        )
    return tuple(states), audits


def _usage_trace_digest(
    uses: Iterable[PairUse],
    tokens: Sequence[Any],
) -> str:
    payloads = sorted(
        {
            str(tokens[use.token_index].trace_payload_sha256).lower()
            for use in uses
        }
    )
    if not payloads:
        raise ValueError("dual row has no trace usage")
    return _sha256_text("|".join(payloads))


def _database_path(
    root: Path,
    *,
    expert_id: int,
    kind: str,
    token_id: int | None = None,
    candidate_id: int | None = None,
    competitor_id: int | None = None,
) -> Path:
    directory = root / f"expert_{expert_id:03d}" / kind
    if kind == "T":
        if token_id is None:
            raise ValueError("T path requires token ID")
        return directory / f"token_{token_id:06d}.dual"
    if candidate_id is None or competitor_id is None:
        raise ValueError("D path requires candidate/competitor IDs")
    return directory / (
        f"candidate_{candidate_id:06d}_competitor_{competitor_id:06d}.dual"
    )


def _folded_row_cache(
    model: Any,
    token_ids: Iterable[int],
) -> dict[int, IntervalVector]:
    result: dict[int, IntervalVector] = {}
    gamma = np.asarray(model.output_norm, dtype=np.float64)
    for token_id in sorted(set(map(int, token_ids))):
        row = np.asarray(
            model.unembedding.rows(token_id, token_id + 1)[0],
            dtype=np.float64,
        )
        result[token_id] = folded_binary_product_row_exact(row, gamma)
    return result


def generate_dual_database(
    *,
    database_root: Path,
    tokens: Sequence[Any],
    uses: Sequence[PairUse],
    model: Any,
    audit_row_limit: int = 16,
) -> tuple[
    dict[tuple[int, int, int], Path],
    dict[int, IntervalVector],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Generate T and direct-D rows one expert at a time."""

    pair_uses: dict[tuple[int, int, int], list[PairUse]] = {}
    t_uses: dict[tuple[int, int], list[PairUse]] = {}
    for use in uses:
        token = tokens[use.token_index]
        for expert_id in map(int, token.selected_experts):
            pair_uses.setdefault(
                (expert_id, use.candidate_id, use.competitor_id), []
            ).append(use)
            t_uses.setdefault((expert_id, use.candidate_id), []).append(use)
            t_uses.setdefault((expert_id, use.competitor_id), []).append(use)

    all_token_ids = {
        token_id for _, token_id in t_uses
    }
    folded = _folded_row_cache(model, all_token_ids)
    direct_paths: dict[tuple[int, int, int], Path] = {}
    inventory_rows: list[dict[str, Any]] = []
    reference_audits: list[dict[str, Any]] = []
    audited_rows = 0
    down_tensor = model.experts.routed_tensor(FINAL_LAYER, "down")

    by_expert: dict[int, list[tuple[int, int]]] = {}
    for expert_id, candidate_id, competitor_id in pair_uses:
        by_expert.setdefault(expert_id, []).append(
            (candidate_id, competitor_id)
        )

    for expert_id in sorted(by_expert):
        expert_started = time.perf_counter()
        _base, residual = model.experts.base_and_residual(
            FINAL_LAYER, expert_id, "down", CODEC
        )
        residual = np.ascontiguousarray(residual, dtype=np.float64)
        source_sha = model.experts.expert_sha256(
            FINAL_LAYER, expert_id, "down"
        )
        t_records: dict[int, IntervalVector] = {}
        t_ids = sorted(
            token_id
            for row_expert, token_id in t_uses
            if row_expert == expert_id
        )
        for token_id in t_ids:
            interval = dual_from_folded_interval(
                residual,
                folded[token_id],
                method="T_float64_center_proven_outward",
            )
            row_uses = t_uses[(expert_id, token_id)]
            provenance = DualRowProvenance(
                model_sha256=MODEL_SHA256,
                trace_sha256=_usage_trace_digest(row_uses, tokens),
                source_tensor_sha256=source_sha,
                construction_method="R_transpose_times_exact_folded_g",
                arithmetic_bound=(
                    "binary64 BLAS centre plus gamma_(2*2048+1), "
                    "nonnegative absolute-product upper sums, and "
                    "underflow allowance"
                ),
            )
            path = _database_path(
                database_root,
                expert_id=expert_id,
                kind="T",
                token_id=token_id,
            )
            stored, created = write_dual_row(
                path,
                DualRowIdentity("T", expert_id, token_id, None, None),
                provenance,
                interval,
                extra={
                    "codec": CODEC,
                    "usage_count": len(row_uses),
                    "folded_product_contract": folded[token_id].method,
                },
            )
            t_records[token_id] = stored.interval
            inventory_rows.append(
                {
                    "run_id": "dual_pilot",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": provenance.trace_sha256,
                    "split": "shared",
                    "sequence": "",
                    "token_position": -1,
                    "route_signature": "",
                    "candidate": token_id,
                    "competitor_or_node": "",
                    "expert": expert_id,
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "separate_T_exact_interval",
                    "precision_stage": "binary64_interval",
                    "block_size": 512,
                    "codebook": "",
                    "atlas_cell": "",
                    "tree_depth": -1,
                    "static_database_bytes": path.stat().st_size,
                    "runtime_bytes": 8192,
                    "containment_status": "contained",
                    "kind": "T",
                    "record_created": created,
                    "coordinate_count": interval.center.size,
                    "maximum_radius": float(np.max(interval.radius)),
                    "checksum": stored.header["record_checksum_sha256"],
                    "path": str(path),
                }
            )

        for candidate_id, competitor_id in sorted(
            set(by_expert[expert_id])
        ):
            row_uses = pair_uses[
                (expert_id, candidate_id, competitor_id)
            ]
            direct = direct_pair_from_folded_intervals(
                residual,
                folded[candidate_id],
                folded[competitor_id],
            )
            separate = separate_pair_from_folded_intervals(
                residual,
                folded[candidate_id],
                folded[competitor_id],
            )
            if np.any(direct.lower > separate.upper) or np.any(
                separate.lower > direct.upper
            ):
                raise RuntimeError(
                    "direct-D and separate-T enclosures are disjoint"
                )
            provenance = DualRowProvenance(
                model_sha256=MODEL_SHA256,
                trace_sha256=_usage_trace_digest(row_uses, tokens),
                source_tensor_sha256=source_sha,
                construction_method=(
                    "R_transpose_times_exact_folded_candidate_difference"
                ),
                arithmetic_bound=(
                    "outward folded subtraction, binary64 BLAS centre, "
                    "gamma_(2*2048+1), propagated direction radius, "
                    "and underflow allowance"
                ),
            )
            path = _database_path(
                database_root,
                expert_id=expert_id,
                kind="D",
                candidate_id=candidate_id,
                competitor_id=competitor_id,
            )
            stored, created = write_dual_row(
                path,
                DualRowIdentity(
                    "D",
                    expert_id,
                    None,
                    candidate_id,
                    competitor_id,
                ),
                provenance,
                direct,
                extra={
                    "codec": CODEC,
                    "usage_count": len(row_uses),
                    "direct_generation_preferred": True,
                },
            )
            direct_paths[
                (expert_id, candidate_id, competitor_id)
            ] = path

            progressive_comparison = any(
                not use.oracle_only for use in row_uses
            )
            if progressive_comparison:
                direct_progressive = encode_progressive(
                    direct,
                    block_size=16,
                    stages=(4,),
                    include_exact=False,
                )
                candidate_progressive = encode_progressive(
                    t_records[candidate_id],
                    block_size=16,
                    stages=(4,),
                    include_exact=False,
                )
                competitor_progressive = encode_progressive(
                    t_records[competitor_id],
                    block_size=16,
                    stages=(4,),
                    include_exact=False,
                )
                direct_four = direct_progressive.stage(4)
                separate_four = difference_of_encoded_t_stages(
                    candidate_progressive.stage(4),
                    competitor_progressive.stage(4),
                    16,
                )
                direct_radius_norm: float | str = float(
                    np.linalg.norm(direct_four.coefficient_radius)
                )
                separate_radius_norm: float | str = float(
                    np.linalg.norm(separate_four.coefficient_radius)
                )
                radius_ratio: float | str = (
                    direct_radius_norm / separate_radius_norm
                    if separate_radius_norm > 0.0
                    else 0.0
                )
            else:
                direct_radius_norm = ""
                separate_radius_norm = ""
                radius_ratio = ""
            inventory_rows.append(
                {
                    "run_id": "dual_pilot",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": provenance.trace_sha256,
                    "split": "shared",
                    "sequence": "",
                    "token_position": -1,
                    "route_signature": "",
                    "candidate": candidate_id,
                    "competitor_or_node": competitor_id,
                    "expert": expert_id,
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "direct_D_exact_interval",
                    "precision_stage": "binary64_interval",
                    "block_size": 512,
                    "codebook": "",
                    "atlas_cell": "",
                    "tree_depth": -1,
                    "static_database_bytes": path.stat().st_size,
                    "runtime_bytes": 8192,
                    "containment_status": "contained",
                    "kind": "D",
                    "record_created": created,
                    "coordinate_count": direct.center.size,
                    "maximum_radius": float(np.max(direct.radius)),
                    "checksum": stored.header["record_checksum_sha256"],
                    "path": str(path),
                }
            )
            reference_audits.append(
                {
                    "run_id": "dual_pilot",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": provenance.trace_sha256,
                    "split": "shared",
                    "sequence": "",
                    "token_position": -1,
                    "route_signature": "",
                    "candidate": candidate_id,
                    "competitor_or_node": competitor_id,
                    "expert": expert_id,
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "direct_D_vs_separate_T",
                    "precision_stage": 4,
                    "block_size": 16,
                    "codebook": "",
                    "atlas_cell": "",
                    "tree_depth": -1,
                    "static_database_bytes": path.stat().st_size,
                    "runtime_bytes": 0,
                    "containment_status": "contained",
                    "direct_separate_intervals_overlap": True,
                    "maximum_center_difference": float(
                        np.max(np.abs(direct.center - separate.center))
                    ),
                    "maximum_direct_reference_radius": float(
                        np.max(direct.radius)
                    ),
                    "maximum_separate_reference_radius": float(
                        np.max(separate.radius)
                    ),
                    "direct_4bit_coefficient_radius_l2": (
                        direct_radius_norm
                    ),
                    "separate_T_4bit_coefficient_radius_l2": (
                        separate_radius_norm
                    ),
                    "direct_to_separate_4bit_radius_ratio": (
                        radius_ratio
                    ),
                    "direct_value_range": float(
                        np.max(direct.center) - np.min(direct.center)
                    ),
                    "expert_elapsed_seconds_so_far": (
                        time.perf_counter() - expert_started
                    ),
                }
            )
            if audited_rows < audit_row_limit:
                coordinate_rows = audit_direct_coordinates(
                    residual,
                    folded[candidate_id].center,
                    folded[competitor_id].center,
                    (0, 17, 255, 511),
                )
                for audit in coordinate_rows:
                    audit.update(
                        {
                            "expert_id": expert_id,
                            "candidate_id": candidate_id,
                            "competitor_id": competitor_id,
                            "model_sha256": MODEL_SHA256,
                            "source_expert_sha256": source_sha,
                        }
                    )
                reference_audits.extend(
                    {
                        "run_id": "dual_pilot_high_precision_audit",
                        "model_sha": MODEL_SHA256,
                        "trace_sha": provenance.trace_sha256,
                        "split": "audit",
                        "sequence": "",
                        "token_position": -1,
                        "route_signature": "",
                        "candidate": candidate_id,
                        "competitor_or_node": competitor_id,
                        "expert": expert_id,
                        "evidence_grade": "grade_b_arithmetic_audit",
                        "representation": "integer_superaccumulator_decimal",
                        "precision_stage": "exact_dyadic",
                        "block_size": 1,
                        "codebook": "",
                        "atlas_cell": "",
                        "tree_depth": -1,
                        "static_database_bytes": path.stat().st_size,
                        "runtime_bytes": 0,
                        "containment_status": (
                            "contained"
                            if row["contained"] and row["decimal_agrees"]
                            else "failure"
                        ),
                        "coordinate": row["coordinate"],
                        "center": row["center"],
                        "radius": row["radius"],
                        "lower": row["lower"],
                        "upper": row["upper"],
                        "dyadic_numerator": row["dyadic_numerator"],
                        "dyadic_exponent": row["dyadic_exponent"],
                        "dyadic_float": row["dyadic_float"],
                        "decimal": row["decimal"],
                        "integer_superaccumulator_contained": row[
                            "contained"
                        ],
                        "decimal_agrees": row["decimal_agrees"],
                        "source_expert_sha256": row[
                            "source_expert_sha256"
                        ],
                    }
                    for row in coordinate_rows
                )
                if not all(
                    row["contained"] and row["decimal_agrees"]
                    for row in coordinate_rows
                ):
                    raise RuntimeError("independent high-precision audit failed")
                audited_rows += 1
        del residual, _base
    return direct_paths, folded, inventory_rows, reference_audits


def _stage_logical_bytes(
    encodings: Sequence[Any],
    ordinal: int,
) -> tuple[int, int, int]:
    logical = 0
    pages = 0
    extents = 0
    for encoding in encodings:
        stage = encoding.stages[ordinal]
        block_count = stage.block_l2_radius.size
        row_bytes = (
            stage.cumulative_payload_bytes
            + encoding.scale_bytes
            + block_count * 8 * (ordinal + 1)
        )
        logical += row_bytes
        pages += (row_bytes + 4095) // 4096
        extents += (row_bytes + 65535) // 65536
    return logical, pages, extents


def evaluate_pairs(
    *,
    tokens: Sequence[Any],
    states: Sequence[TokenState],
    uses: Sequence[PairUse],
    direct_paths: Mapping[tuple[int, int, int], Path],
    folded: Mapping[int, IntervalVector],
    block_size: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate contained exact and progressive margins for every pair use."""

    pair_rows: list[dict[str, Any]] = []
    precision_rows: list[dict[str, Any]] = []
    interval_cache: dict[Path, IntervalVector] = {}
    encoding_cache: dict[Path, Any] = {}
    for use in uses:
        token = tokens[use.token_index]
        state = states[use.token_index]
        candidate_folded = folded[use.candidate_id]
        competitor_folded = folded[use.competitor_id]
        direction = subtract_intervals(
            candidate_folded,
            competitor_folded,
            method="runtime_pair_folded_direction",
        )
        base_center, base_radius = bilinear_dot_interval(
            direction,
            state.h0,
            method="runtime_base_margin",
        )
        routed_rows: list[tuple[float, IntervalVector, np.ndarray]] = []
        encodings: list[Any] = []
        need_progressive = not use.oracle_only
        for slot, expert_id_raw in enumerate(token.selected_experts):
            expert_id = int(expert_id_raw)
            path = direct_paths[
                (expert_id, use.candidate_id, use.competitor_id)
            ]
            row = interval_cache.get(path)
            if row is None:
                row = read_dual_row(path).interval
                interval_cache[path] = row
            routed_rows.append(
                (
                    float(token.routing_weights[slot]),
                    row,
                    np.asarray(token.x_down[slot], dtype=np.float64),
                )
            )
            if need_progressive:
                encoding = encoding_cache.get(path)
                if encoding is None:
                    encoding = encode_progressive(
                        row,
                        block_size=block_size,
                        stages=DEFAULT_STAGES,
                    )
                    encoding_cache[path] = encoding
                encodings.append(encoding)

        exact_center, exact_radius = routed_pair_margin_interval(
            state.h0,
            candidate_folded,
            competitor_folded,
            routed_rows,
        )
        exact_lower = float(
            np.nextafter(exact_center - exact_radius, -np.inf)
        )
        exact_upper = float(
            np.nextafter(exact_center + exact_radius, np.inf)
        )
        nominal_margin = float(
            direction.center @ state.direct_full_hidden
        )
        contained = exact_lower <= nominal_margin <= exact_upper
        if not contained:
            raise RuntimeError(
                f"pair-margin containment failed: {use.token_key} "
                f"{use.candidate_id}>{use.competitor_id}"
            )

        progressive_triples = [
            (
                encoding,
                float(token.routing_weights[slot]),
                np.asarray(token.x_down[slot], dtype=np.float64),
            )
            for slot, encoding in enumerate(encodings)
        ]
        lowbit_only = [
            (
                replace(encoding, stages=encoding.stages[:-1]),
                weight,
                activation,
            )
            for encoding, weight, activation in progressive_triples
        ]
        if need_progressive:
            first_label, first_center, first_radius = first_clearing_stage(
                base_center,
                lowbit_only,
                base_radius=base_radius,
            )
        else:
            first_label, first_center, first_radius = (
                None,
                exact_center,
                exact_radius,
            )
        exact_fallback = False
        if first_label is None and exact_lower > 0.0:
            first_label = "exact_D"
            first_center = exact_center
            first_radius = exact_radius
            exact_fallback = True
        expert_fallback = first_label is None

        if isinstance(first_label, int):
            ordinal = list(DEFAULT_STAGES).index(first_label)
            logical_bytes, pages, extents = _stage_logical_bytes(
                encodings, ordinal
            )
        elif first_label == "exact_D":
            logical_bytes = 8192 * len(token.selected_experts)
            pages = 2 * len(token.selected_experts)
            extents = len(token.selected_experts)
        else:
            logical_bytes = 8192 * len(token.selected_experts)
            pages = 2 * len(token.selected_experts)
            extents = len(token.selected_experts)

        common = {
            "run_id": "dual_pilot",
            "model_sha": MODEL_SHA256,
            "trace_sha": token.trace_payload_sha256,
            "split": use.split,
            "sequence": use.sequence_id,
            "token_position": use.token_position,
            "route_signature": state.route_signature,
            "candidate": use.candidate_id,
            "competitor_or_node": use.competitor_id,
            "expert": "all_selected_8",
            "evidence_grade": EVIDENCE_GRADE,
            "block_size": block_size,
            "codebook": "",
            "atlas_cell": "",
            "tree_depth": -1,
            "static_database_bytes": sum(
                direct_paths[
                    (
                        int(expert_id),
                        use.candidate_id,
                        use.competitor_id,
                    )
                ].stat().st_size
                for expert_id in token.selected_experts
            ),
            "containment_status": "contained",
        }
        pair_rows.append(
            {
                **common,
                "representation": "direct_D_cascade",
                "precision_stage": (
                    str(first_label) if first_label is not None else "failed"
                ),
                "runtime_bytes": logical_bytes,
                "dictionary_source": use.dictionary_source,
                "competitor_rank": use.competitor_rank,
                "oracle_only": use.oracle_only,
                "exact_margin_center": exact_center,
                "exact_margin_radius": exact_radius,
                "exact_margin_lower": exact_lower,
                "exact_margin_upper": exact_upper,
                "nominal_margin": nominal_margin,
                "nominal_margin_contained": contained,
                "pair_clear": exact_lower > 0.0,
                "first_successful_stage": (
                    str(first_label) if first_label is not None else ""
                ),
                "first_stage_center": first_center,
                "first_stage_radius": first_radius,
                "exact_D_fallback": exact_fallback,
                "expert_weight_fallback": expert_fallback,
                "pages_4k": pages,
                "extents_64k": extents,
                "macs": 8 * 512,
                "false_certificate": bool(
                    first_label is not None and nominal_margin <= 0.0
                ),
            }
        )
        if pair_rows[-1]["false_certificate"]:
            raise RuntimeError("false pair certificate detected")

        for ordinal, bits in enumerate(DEFAULT_STAGES):
            if not need_progressive:
                break
            single_stage = [
                (
                    replace(
                        encoding,
                        stages=(encoding.stages[ordinal],),
                    ),
                    weight,
                    activation,
                )
                for encoding, weight, activation in progressive_triples
            ]
            stage_label, stage_center, stage_radius = first_clearing_stage(
                base_center,
                single_stage,
                base_radius=base_radius,
            )
            stage_bytes, stage_pages, stage_extents = _stage_logical_bytes(
                encodings, ordinal
            )
            precision_rows.append(
                {
                    **common,
                    "representation": "direct_D_nested_power2",
                    "precision_stage": bits,
                    "runtime_bytes": stage_bytes,
                    "dictionary_source": use.dictionary_source,
                    "competitor_rank": use.competitor_rank,
                    "oracle_only": use.oracle_only,
                    "stage_center": stage_center,
                    "stage_radius": stage_radius,
                    "stage_lower": stage_center - stage_radius,
                    "pair_clear": stage_label is not None,
                    "pages_4k": stage_pages,
                    "extents_64k": stage_extents,
                    "macs": 8 * 512,
                    "exact_margin_lower": exact_lower,
                    "containment_failure": False,
                    "false_certificate": bool(
                        stage_label is not None and nominal_margin <= 0.0
                    ),
                }
            )
            if precision_rows[-1]["false_certificate"]:
                raise RuntimeError("false progressive pair certificate")
    return pair_rows, precision_rows


def summarize_tokens(
    pair_rows: Sequence[Mapping[str, Any]],
    rankings: Mapping[tuple[str, str], tuple[RankingEntry, ...]],
    *,
    k_values: Sequence[int],
) -> list[dict[str, Any]]:
    deployable = [
        row
        for row in pair_rows
        if row["dictionary_source"] == "shadow_topk"
        and not row["oracle_only"]
    ]
    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for row in deployable:
        grouped.setdefault(
            (
                str(row["split"]),
                str(row["sequence"]),
                int(row["token_position"]),
            ),
            [],
        ).append(row)
    result: list[dict[str, Any]] = []
    stage_order = {
        str(bits): ordinal for ordinal, bits in enumerate(DEFAULT_STAGES)
    }
    stage_order["exact_D"] = len(stage_order)
    stage_order[""] = len(stage_order) + 1
    for (split, sequence, position), rows in sorted(grouped.items()):
        key = _token_key(split, sequence, position)
        candidate = int(rows[0]["candidate"])
        continuous_target = rankings[(key, "continuous_full")][0].token_id
        for k in k_values:
            selected = [
                row for row in rows if int(row["competitor_rank"]) <= k
            ]
            if len(selected) != k:
                raise ValueError(f"{key} has {len(selected)} rows for K={k}")
            stages = [str(row["first_successful_stage"]) for row in selected]
            worst_stage = max(stages, key=lambda value: stage_order[value])
            certified = all(bool(row["pair_clear"]) for row in selected)
            progressive_certified = all(value != "" for value in stages)
            result.append(
                {
                    "run_id": "dual_pilot",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": selected[0]["trace_sha"],
                    "split": split,
                    "sequence": sequence,
                    "token_position": position,
                    "route_signature": selected[0]["route_signature"],
                    "candidate": candidate,
                    "competitor_or_node": f"shadow_top_{k}_competitors",
                    "expert": "selected_8",
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "direct_D_progressive_cascade",
                    "precision_stage": worst_stage,
                    "block_size": selected[0]["block_size"],
                    "codebook": "",
                    "atlas_cell": "",
                    "tree_depth": -1,
                    "static_database_bytes": sum(
                        int(row["static_database_bytes"]) for row in selected
                    ),
                    "runtime_bytes": sum(
                        int(row["runtime_bytes"]) for row in selected
                    ),
                    "containment_status": "contained",
                    "k_competitors": k,
                    "candidate_correct_continuous": (
                        candidate == continuous_target
                    ),
                    "topk_pair_clear_exact_D": certified,
                    "topk_progressive_clear": progressive_certified,
                    "full_vocabulary_status": "incomplete",
                    "pages_4k": sum(
                        int(row["pages_4k"]) for row in selected
                    ),
                    "extents_64k": sum(
                        int(row["extents_64k"]) for row in selected
                    ),
                    "exact_D_fallback": any(
                        bool(row["exact_D_fallback"]) for row in selected
                    ),
                    "expert_weight_fallback": any(
                        bool(row["expert_weight_fallback"])
                        for row in selected
                    ),
                    "minimum_certificate_slack": min(
                        float(row["exact_margin_lower"])
                        for row in selected
                    ),
                    "false_certificate": False,
                    "test_opened": False,
                }
            )
    return result


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires data")
    return float(
        np.percentile(
            np.asarray(values, dtype=np.float64),
            percentile,
            method="higher",
        )
    )


def _select_tokens(
    tokens: Sequence[Any],
    *,
    train_limit: int | None,
    validation_limit: int | None,
) -> tuple[Any, ...]:
    selected: list[Any] = []
    for split, limit in (
        ("train", train_limit),
        ("validation", validation_limit),
    ):
        rows = [token for token in tokens if token.split == split]
        if limit is not None:
            if not 0 <= limit <= len(rows):
                raise ValueError(f"{split} token limit is invalid")
            rows = rows[:limit]
        selected.extend(rows)
    if not selected:
        raise ValueError("pilot token selection is empty")
    return tuple(selected)


def run_pilot(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str,
    maximum_k: int,
    k_values: Sequence[int],
    block_size: int = 16,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    audit_row_limit: int = 16,
) -> dict[str, Any]:
    work = work_dir.resolve()
    source = source_dir.resolve()
    model_file = model_path.resolve()
    if source == work or source in work.parents or work in source.parents:
        raise ValueError("WORK_DIR and TRACE_SOURCE_DIR are not isolated")
    if not run_id or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
        for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    ordered_k = tuple(sorted(set(map(int, k_values))))
    if not ordered_k or ordered_k[-1] > maximum_k or ordered_k[0] < 1:
        raise ValueError("invalid K schedule")
    if block_size not in {1, 2, 4, 8, 16, 32, 64}:
        raise ValueError("unsupported block size")

    model_verification_path = work / "provenance" / "model_verification.json"
    model_verification = json.loads(
        model_verification_path.read_text(encoding="utf-8")
    )
    observed_model_sha = str(
        model_verification.get("sha256_observed")
        or dict(model_verification.get("model", {})).get(
            "observed_sha256", ""
        )
    ).lower()
    if (
        model_verification.get("status") != "verified"
        or observed_model_sha != MODEL_SHA256
        or not model_file.is_file()
    ):
        raise ValueError("model verification prerequisite failed")

    top129_path = (
        work
        / "runs"
        / "folded_head"
        / "tables"
        / "top129_candidates.csv"
    )
    rankings = load_top129(top129_path)
    loaded_tokens, graph_audits = load_allowed_train_validation(source)
    tokens = _select_tokens(
        loaded_tokens,
        train_limit=train_limit,
        validation_limit=validation_limit,
    )
    uses = build_pair_uses(
        tokens,
        rankings,
        maximum_k=maximum_k,
        include_train_continuous_oracle=True,
    )
    run_dir = work / "runs" / run_id
    tables_dir = run_dir / "tables"
    database_root = work / "databases" / run_id
    for child in (
        tables_dir,
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
        database_root,
    ):
        child.mkdir(parents=True, exist_ok=True)

    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    api = _source_api(source)
    with api["ModelFinalHead"].open(model_file) as model:
        states, expert_state_audits = build_token_states(tokens, model)
        continuous_reconstruction_error = []
        shadow_reconstruction_error = []
        down_tensor = model.experts.routed_tensor(FINAL_LAYER, "down")
        # The folded-head Stage-1 run already reconstructed all 96 records.
        # Re-audit a deterministic cross-split subset here to catch API or
        # codec drift without rereading 768 expert slices a second time.
        audit_indices = sorted(
            set(
                list(range(min(4, len(tokens))))
                + [
                    index
                    for index, token in enumerate(tokens)
                    if token.split == "validation"
                ][:4]
            )
        )
        for index in audit_indices:
            token = tokens[index]
            state = states[index]
            independently_constructed = construct_continuous_hidden(
                token, model, down_tensor
            )
            continuous_reconstruction_error.append(
                float(
                    np.max(
                        np.abs(
                            state.direct_full_hidden
                            - independently_constructed.hidden
                        )
                    )
                )
            )
            shadow_reconstruction_error.append(
                float(
                    np.max(
                        np.abs(
                            state.direct_shadow_hidden
                            - independently_constructed.high2_centered_shadow_hidden
                        )
                    )
                )
            )
        (
            direct_paths,
            folded,
            inventory_rows,
            combined_reference_audits,
        ) = generate_dual_database(
            database_root=database_root,
            tokens=tokens,
            uses=uses,
            model=model,
            audit_row_limit=audit_row_limit,
        )
        pair_rows, precision_rows = evaluate_pairs(
            tokens=tokens,
            states=states,
            uses=uses,
            direct_paths=direct_paths,
            folded=folded,
            block_size=block_size,
        )

    direct_difference_rows = [
        row
        for row in combined_reference_audits
        if row["representation"] == "direct_D_vs_separate_T"
    ]
    high_precision_rows = [
        row
        for row in combined_reference_audits
        if row["representation"] == "integer_superaccumulator_decimal"
    ]
    if not direct_difference_rows or not high_precision_rows:
        raise RuntimeError("dual-reference audits are incomplete")
    token_rows = summarize_tokens(
        pair_rows, rankings, k_values=ordered_k
    )
    database_inventory = inventory_database(database_root)

    validation_rows = [
        row
        for row in token_rows
        if row["split"] == "validation"
        and int(row["k_competitors"]) == max(ordered_k)
    ]
    train_rows = [
        row
        for row in token_rows
        if row["split"] == "train"
        and int(row["k_competitors"]) == max(ordered_k)
    ]
    all_pair_contained = all(
        bool(row["nominal_margin_contained"]) for row in pair_rows
    )
    false_certificates = sum(
        bool(row["false_certificate"]) for row in pair_rows
    )
    high_precision_failures = sum(
        row["containment_status"] != "contained"
        for row in high_precision_rows
    )
    if not all_pair_contained or false_certificates or high_precision_failures:
        raise RuntimeError("signed-dual soundness gate failed")

    table_hashes = {
        "tables/dual_row_inventory.csv": _write_csv(
            tables_dir / "dual_row_inventory.csv", inventory_rows
        ),
        "tables/dual_row_reference_audit.csv": _write_csv(
            tables_dir / "dual_row_reference_audit.csv",
            high_precision_rows,
        ),
        "tables/direct_difference_audit.csv": _write_csv(
            tables_dir / "direct_difference_audit.csv",
            direct_difference_rows,
        ),
        "tables/exact_pair_margins.csv": _write_csv(
            tables_dir / "exact_pair_margins.csv", pair_rows
        ),
        "tables/progressive_dual_precision.csv": _write_csv(
            tables_dir / "progressive_dual_precision.csv",
            precision_rows,
        ),
        "tables/dual_precision_first_clear.csv": _write_csv(
            tables_dir / "dual_precision_first_clear.csv",
            token_rows,
        ),
    }
    elapsed = time.perf_counter() - started
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "claim_scope": (
            "contained train/validation signed pair bounds over selected "
            f"shadow competitor dictionaries up to K={maximum_k}; "
            "full vocabulary not covered, therefore not a token certificate"
        ),
        "model_sha256": MODEL_SHA256,
        "tokens": {
            "total": len(tokens),
            "train": sum(token.split == "train" for token in tokens),
            "validation": sum(
                token.split == "validation" for token in tokens
            ),
        },
        "pair_uses": len(uses),
        "unique_direct_D_rows": database_inventory["d_rows"],
        "unique_T_rows": database_inventory["t_rows"],
        "database": database_inventory,
        "construction_elapsed_seconds": elapsed,
        "continuous_reconstruction_max_abs": max(
            continuous_reconstruction_error
        ),
        "shadow_real_vs_f32_max_abs": max(shadow_reconstruction_error),
        "soundness": {
            "pair_containment_failures": sum(
                not bool(row["nominal_margin_contained"])
                for row in pair_rows
            ),
            "high_precision_audit_failures": high_precision_failures,
            "false_certificates": false_certificates,
            "hidden_containment_failures": sum(
                not state.direct_hidden_contained for state in states
            ),
        },
        "train_kmax": {
            "tokens": len(train_rows),
            "candidate_agreement": sum(
                bool(row["candidate_correct_continuous"])
                for row in train_rows
            ),
            "exact_D_topk_clear": sum(
                bool(row["topk_pair_clear_exact_D"]) for row in train_rows
            ),
            "progressive_topk_clear": sum(
                bool(row["topk_progressive_clear"]) for row in train_rows
            ),
        },
        "validation_kmax": {
            "tokens": len(validation_rows),
            "candidate_agreement": sum(
                bool(row["candidate_correct_continuous"])
                for row in validation_rows
            ),
            "exact_D_topk_clear": sum(
                bool(row["topk_pair_clear_exact_D"])
                for row in validation_rows
            ),
            "progressive_topk_clear": sum(
                bool(row["topk_progressive_clear"])
                for row in validation_rows
            ),
            "median_logical_bytes": (
                float(
                    np.median(
                        [row["runtime_bytes"] for row in validation_rows]
                    )
                )
                if validation_rows
                else None
            ),
            "p95_logical_bytes": (
                _percentile(
                    [float(row["runtime_bytes"]) for row in validation_rows],
                    95.0,
                )
                if validation_rows
                else None
            ),
            "exact_D_fallback_tokens": sum(
                bool(row["exact_D_fallback"]) for row in validation_rows
            ),
            "expert_weight_fallback_tokens": sum(
                bool(row["expert_weight_fallback"])
                for row in validation_rows
            ),
        },
        "full_vocabulary_status": "not_covered",
        "grade_b2_certificate_claim": False,
        "new_method_test_opened": False,
        "outputs": table_hashes,
    }
    resolved_config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "source_dir": str(source),
        "model_path": str(model_file),
        "model_sha256": MODEL_SHA256,
        "top129_path": str(top129_path),
        "top129_sha256": sha256_file(top129_path),
        "codec": CODEC,
        "maximum_k": maximum_k,
        "k_values": list(ordered_k),
        "block_size": block_size,
        "progressive_stages": list(DEFAULT_STAGES),
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "audit_row_limit": audit_row_limit,
        "test_selectable": False,
        "test_opened": False,
    }
    config_hash = _write_json(
        run_dir / "resolved_config.json", resolved_config
    )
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
            model_verification_path
        ),
        "top129_sha256": sha256_file(top129_path),
        "graph_audits": list(graph_audits),
        "expert_state_audits": expert_state_audits,
        "source_files": {
            name: sha256_file(work / "src" / name)
            for name in (
                "dual_reference.py",
                "pair_difference.py",
                "dual_database.py",
                "progressive_dual.py",
                "dual_pilot.py",
                "folded_head.py",
            )
        },
        "outputs": {**table_hashes, "resolved_config.json": config_hash},
        "test_opened": False,
    }
    provenance_hash = _write_json(run_dir / "provenance.json", provenance)
    summary["outputs"].update(
        {
            "resolved_config.json": config_hash,
            "provenance.json": provenance_hash,
        }
    )
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nPASS — contained train/validation signed-dual "
        "pair pilot completed. Full vocabulary remains uncovered; no "
        "Grade-B2 token certificate is claimed. Test remains closed.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Signed dual pilot\n\n"
        f"Generated {database_inventory['t_rows']} T rows and "
        f"{database_inventory['d_rows']} direct-D rows. All stored "
        "reference and runtime pair enclosures passed. Results cover only "
        f"the selected shadow competitor dictionaries through K={maximum_k}; "
        "they are not full-vocabulary token certificates.\n",
        encoding="utf-8",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        marker = run_dir / child / "README.md"
        if not marker.exists():
            marker.write_text(
                f"# {child.title()}\n\nNo material emitted in this stage.\n",
                encoding="utf-8",
            )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the contained train/validation signed-dual pilot."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default="dual_pilot_k8")
    parser.add_argument("--maximum-k", type=int, default=8)
    parser.add_argument("--k-values", default="2,8")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--audit-row-limit", type=int, default=16)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    k_values = tuple(
        int(value) for value in args.k_values.split(",") if value
    )
    summary = run_pilot(
        work_dir=Path(args.work_dir),
        source_dir=Path(args.source_dir),
        model_path=Path(args.model),
        run_id=args.run_id,
        maximum_k=args.maximum_k,
        k_values=k_values,
        block_size=args.block_size,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
        audit_row_limit=args.audit_row_limit,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "run_id": summary["run_id"],
                "tokens": summary["tokens"],
                "unique_T_rows": summary["unique_T_rows"],
                "unique_direct_D_rows": summary[
                    "unique_direct_D_rows"
                ],
                "soundness": summary["soundness"],
                "new_method_test_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
