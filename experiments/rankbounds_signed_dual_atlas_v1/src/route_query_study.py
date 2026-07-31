"""Genuine train/validation audit of the route-query inner-product identity.

Execution is strictly gated on a completed ``dual_pilot_k8`` summary with
``status == "pass"``, 64 train and 32 validation tokens, zero soundness
failures, and a closed new-method test split.  The audit reuses authenticated
candidate T rows and preserves captured expert order exactly.

This is a continuous Grade-B identity/containment audit.  It does not cover
the vocabulary and does not issue token certificates.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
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

from dual_database import StoredDualRow, read_dual_row
from dual_pilot import (
    _source_api,
    build_token_states,
    load_top129,
)
from dual_reference import IntervalVector, adjacent_rounding_radius
from folded_head import (
    MODEL_SHA256,
    SEQUENCE_ALLOWLIST,
    load_allowed_train_validation,
    sha256_file,
)
from pair_difference import (
    bilinear_dot_interval,
    folded_binary_product_row_exact,
    scalar_interval_sum,
)
from reporting import PlotMetadata, PlotSeries, render_svg_plot


SCHEMA = "rankbounds-signed-dual-route-query-identity-v1"
RUN_ID = "route_query_identity"
DUAL_RUN_ID = "dual_pilot_k8"
EVIDENCE_GRADE = "grade_b_continuous_route_query_identity_audit"
NORMALIZATION_CONTRACT = "captured_ffn_moe_weights_norm_ordered"
FINAL_QUERY_DIMENSION = 2_048 + 8 * 512
EXPECTED_TOKENS = {"train": 64, "validation": 32}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value, dtype="<f8"))
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _scalar_endpoints(center: float, radius: float) -> tuple[float, float]:
    center_value = float(center)
    radius_value = float(radius)
    if (
        not math.isfinite(center_value)
        or not math.isfinite(radius_value)
        or radius_value < 0.0
    ):
        raise ValueError("scalar interval is nonfinite or has negative radius")
    if radius_value == 0.0:
        return center_value, center_value
    return (
        float(np.nextafter(center_value - radius_value, -np.inf)),
        float(np.nextafter(center_value + radius_value, np.inf)),
    )


def _exact_product_interval(
    scalar: float,
    vector: np.ndarray,
    *,
    method: str,
) -> IntervalVector:
    weight = float(scalar)
    values = np.asarray(vector, dtype=np.float64)
    if (
        not math.isfinite(weight)
        or values.ndim != 1
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("route-query product requires finite inputs")
    center = np.asarray(weight * values, dtype=np.float64)
    if not np.all(np.isfinite(center)):
        raise OverflowError("route-query product overflowed")
    radius = adjacent_rounding_radius(center)
    radius = np.where((weight == 0.0) | (values == 0.0), 0.0, radius)
    return IntervalVector(center, radius, method)


@dataclass(frozen=True)
class RouteQueryIdentityResult:
    """Three outward evaluations of the same continuous candidate score."""

    formal_center: float
    formal_radius: float
    blockwise_center: float
    blockwise_radius: float
    direct_center: float
    direct_radius: float
    formal_blockwise_overlap: bool
    formal_direct_overlap: bool
    blockwise_direct_overlap: bool
    identity_contained: bool
    query_center: np.ndarray
    query_radius: np.ndarray
    feature_center: np.ndarray
    feature_radius: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            "formal_center",
            "formal_radius",
            "blockwise_center",
            "blockwise_radius",
            "direct_center",
            "direct_radius",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} is not finite")
            if name.endswith("radius") and value < 0.0:
                raise ValueError(f"{name} is negative")
            object.__setattr__(self, name, value)
        query_center = np.asarray(self.query_center, dtype=np.float64)
        query_radius = np.asarray(self.query_radius, dtype=np.float64)
        feature_center = np.asarray(self.feature_center, dtype=np.float64)
        feature_radius = np.asarray(self.feature_radius, dtype=np.float64)
        if (
            query_center.ndim != 1
            or query_center.shape != query_radius.shape
            or feature_center.shape != query_center.shape
            or feature_radius.shape != query_center.shape
            or not np.all(np.isfinite(query_center))
            or not np.all(np.isfinite(query_radius))
            or not np.all(np.isfinite(feature_center))
            or not np.all(np.isfinite(feature_radius))
            or np.any(query_radius < 0.0)
            or np.any(feature_radius < 0.0)
        ):
            raise ValueError("route-query vectors are invalid")
        expected = bool(
            self.formal_blockwise_overlap
            and self.formal_direct_overlap
            and self.blockwise_direct_overlap
        )
        if bool(self.identity_contained) != expected:
            raise ValueError("identity status disagrees with interval overlaps")
        for name, value in (
            ("query_center", query_center),
            ("query_radius", query_radius),
            ("feature_center", feature_center),
            ("feature_radius", feature_radius),
        ):
            frozen = np.array(value, copy=True, order="C")
            frozen.flags.writeable = False
            object.__setattr__(self, name, frozen)


def route_query_identity_interval(
    *,
    folded_row: IntervalVector,
    h0: IntervalVector,
    full_hidden: IntervalVector,
    routing_weights: Sequence[float],
    activations: np.ndarray,
    t_rows_in_route_order: Sequence[IntervalVector],
) -> RouteQueryIdentityResult:
    """Evaluate ``F_j(S)^T q`` formally, blockwise, and through ``g_j^T h``."""

    weights = tuple(float(value) for value in routing_weights)
    x = np.asarray(activations, dtype=np.float64)
    t_rows = tuple(t_rows_in_route_order)
    if (
        len(weights) == 0
        or x.ndim != 2
        or x.shape[0] != len(weights)
        or len(t_rows) != len(weights)
        or folded_row.center.ndim != 1
        or h0.center.shape != folded_row.center.shape
        or full_hidden.center.shape != folded_row.center.shape
        or x.shape[1] == 0
        or not np.all(np.isfinite(x))
    ):
        raise ValueError("route-query geometry differs from contract")
    for row in t_rows:
        if row.center.shape != (x.shape[1],):
            raise ValueError("T row and activation dimensions differ")

    query_blocks: list[IntervalVector] = [h0]
    feature_blocks: list[IntervalVector] = [folded_row]
    block_centers: list[float] = []
    block_radii: list[float] = []
    base_center, base_radius = bilinear_dot_interval(
        folded_row, h0, method="route_query_base_block"
    )
    block_centers.append(base_center)
    block_radii.append(base_radius)
    for slot, (weight, activation, t_row) in enumerate(
        zip(weights, x, t_rows, strict=True)
    ):
        query_block = _exact_product_interval(
            weight,
            activation,
            method=f"route_query_weighted_activation_slot_{slot}",
        )
        center, radius = bilinear_dot_interval(
            t_row,
            query_block,
            method=f"route_query_T_block_slot_{slot}",
        )
        query_blocks.append(query_block)
        feature_blocks.append(t_row)
        block_centers.append(center)
        block_radii.append(radius)
    blockwise_center, blockwise_radius = scalar_interval_sum(
        block_centers, block_radii
    )

    query = IntervalVector(
        np.concatenate([block.center for block in query_blocks]),
        np.concatenate([block.radius for block in query_blocks]),
        "formal_route_query_q",
    )
    feature = IntervalVector(
        np.concatenate([block.center for block in feature_blocks]),
        np.concatenate([block.radius for block in feature_blocks]),
        "formal_route_feature_F",
    )
    formal_center, formal_radius = bilinear_dot_interval(
        feature, query, method="formal_route_query_inner_product"
    )
    direct_center, direct_radius = bilinear_dot_interval(
        folded_row,
        full_hidden,
        method="direct_folded_candidate_score_from_full_hidden",
    )

    formal_lower, formal_upper = _scalar_endpoints(
        formal_center, formal_radius
    )
    block_lower, block_upper = _scalar_endpoints(
        blockwise_center, blockwise_radius
    )
    direct_lower, direct_upper = _scalar_endpoints(
        direct_center, direct_radius
    )
    formal_block = formal_lower <= block_upper and block_lower <= formal_upper
    formal_direct = formal_lower <= direct_upper and direct_lower <= formal_upper
    block_direct = block_lower <= direct_upper and direct_lower <= block_upper
    return RouteQueryIdentityResult(
        formal_center,
        formal_radius,
        blockwise_center,
        blockwise_radius,
        direct_center,
        direct_radius,
        formal_block,
        formal_direct,
        block_direct,
        formal_block and formal_direct and block_direct,
        query.center,
        query.radius,
        feature.center,
        feature.radius,
    )


def route_signature_payload(token: Any) -> dict[str, Any]:
    experts = [int(value) for value in token.selected_experts]
    weights = [float(value).hex() for value in token.routing_weights]
    if len(experts) != 8 or len(weights) != 8:
        raise ValueError("captured route does not contain exactly eight slots")
    if len(set(range(len(experts)))) != len(experts):
        raise AssertionError("internal route slot indices are not unique")
    return {
        "expert_ids_in_captured_order": experts,
        "routing_weights_binary64_widened_from_f32": weights,
        "normalization_contract": NORMALIZATION_CONTRACT,
        "trace_manifest_sha256": str(token.trace_manifest_sha256).lower(),
        "trace_payload_sha256": str(token.trace_payload_sha256).lower(),
        "model_sha256": MODEL_SHA256,
    }


def route_signature_sha256(token: Any) -> str:
    return _sha256_text(_canonical_json(route_signature_payload(token)))


def require_genuine_dual_pass(work_dir: Path) -> dict[str, Any]:
    """Return authenticated pilot inputs only after the genuine PASS gate."""

    work = Path(work_dir).resolve()
    run_dir = work / "runs" / DUAL_RUN_ID
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError("genuine dual_pilot_k8 summary is absent")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("schema") != "rankbounds-signed-dual-pilot-v1"
        or summary.get("run_id") != DUAL_RUN_ID
        or summary.get("status") != "pass"
        or summary.get("model_sha256") != MODEL_SHA256
        or summary.get("new_method_test_opened") is not False
        or summary.get("grade_b2_certificate_claim") is not False
    ):
        raise RuntimeError("genuine dual pilot PASS contract is not satisfied")
    token_counts = dict(summary.get("tokens", {}))
    if (
        token_counts.get("total") != 96
        or token_counts.get("train") != 64
        or token_counts.get("validation") != 32
    ):
        raise RuntimeError("genuine dual pilot token counts differ from 64/32")
    soundness = dict(summary.get("soundness", {}))
    if not soundness or any(int(value) != 0 for value in soundness.values()):
        raise RuntimeError("genuine dual pilot contains a soundness failure")
    outputs = dict(summary.get("outputs", {}))
    required_outputs = (
        "tables/dual_row_inventory.csv",
        "resolved_config.json",
        "provenance.json",
    )
    for relative in required_outputs:
        path = run_dir / relative
        if not path.is_file() or sha256_file(path) != outputs.get(relative):
            raise RuntimeError(f"dual pilot output authentication failed: {relative}")
    resolved = json.loads(
        (run_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    if (
        resolved.get("maximum_k") != 8
        or resolved.get("train_limit") is not None
        or resolved.get("validation_limit") is not None
        or resolved.get("test_selectable") is not False
        or resolved.get("test_opened") is not False
    ):
        raise RuntimeError("dual pilot resolved config is not the genuine K=8 run")
    return {
        "summary": summary,
        "summary_path": summary_path,
        "summary_sha256": sha256_file(summary_path),
        "resolved": resolved,
        "resolved_sha256": sha256_file(run_dir / "resolved_config.json"),
        "provenance_sha256": sha256_file(run_dir / "provenance.json"),
        "inventory_path": run_dir / "tables" / "dual_row_inventory.csv",
        "inventory_sha256": outputs["tables/dual_row_inventory.csv"],
        "database_root": work / "databases" / DUAL_RUN_ID,
    }


def _load_t_inventory(
    inventory_path: Path,
    database_root: Path,
) -> dict[tuple[int, int], dict[str, str]]:
    root = database_root.resolve()
    result: dict[tuple[int, int], dict[str, str]] = {}
    required = {
        "model_sha",
        "candidate",
        "expert",
        "kind",
        "checksum",
        "path",
        "containment_status",
    }
    with inventory_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("dual-row inventory schema differs from contract")
        for row in reader:
            if row["kind"] != "T":
                continue
            path = Path(row["path"]).resolve()
            if root not in path.parents:
                raise RuntimeError("inventory T path escapes genuine database root")
            if row["model_sha"] != MODEL_SHA256:
                raise RuntimeError("inventory T row model hash differs")
            if row["containment_status"] != "contained":
                raise RuntimeError("inventory T row is not marked contained")
            key = (int(row["expert"]), int(row["candidate"]))
            if key in result:
                raise RuntimeError("inventory contains a duplicate T identity")
            result[key] = dict(row)
    if not result:
        raise RuntimeError("genuine inventory contains no T rows")
    return result


def _authenticate_t_record(
    row: Mapping[str, str],
    *,
    expert_id: int,
    candidate_id: int,
) -> StoredDualRow:
    record = read_dual_row(row["path"])
    if (
        record.identity.kind != "T"
        or record.identity.expert_id != expert_id
        or record.identity.token_id != candidate_id
        or record.provenance.model_sha256 != MODEL_SHA256
        or record.header.get("record_checksum_sha256") != row["checksum"]
        or record.interval.center.shape != (512,)
    ):
        raise RuntimeError("authenticated T record identity/checksum mismatch")
    return record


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
        raise ValueError(f"refusing to write empty table: {path.name}")
    columns = list(materialized[0])
    if any(list(row) != columns for row in materialized):
        raise ValueError(f"inconsistent table columns: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _token_key(token: Any) -> str:
    return f"{token.split}/{token.sequence_id}/{token.token_position:03d}"


def run_route_query_audit(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str = RUN_ID,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    source = Path(source_dir).resolve()
    model_file = Path(model_path).resolve()
    if source == work or source in work.parents or work in source.parents:
        raise ValueError("WORK_DIR and TRACE_SOURCE_DIR are not isolated")
    if run_id != RUN_ID:
        raise ValueError(f"route-query run_id must be {RUN_ID}")
    gate = require_genuine_dual_pass(work)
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
        raise RuntimeError("authoritative model verification prerequisite failed")

    rankings_path = (
        work / "runs" / "folded_head" / "tables" / "top129_candidates.csv"
    )
    rankings_sha = sha256_file(rankings_path)
    if rankings_sha != gate["resolved"]["top129_sha256"]:
        raise RuntimeError("folded candidate table differs from genuine dual pilot")
    rankings = load_top129(rankings_path)
    tokens, graph_audits = load_allowed_train_validation(source)
    if (
        len(tokens) != 96
        or sum(token.split == "train" for token in tokens) != 64
        or sum(token.split == "validation" for token in tokens) != 32
        or any("_test_" in token.sequence_id for token in tokens)
    ):
        raise RuntimeError("allowlisted token load differs from 64/32 contract")

    inventory = _load_t_inventory(
        gate["inventory_path"], gate["database_root"]
    )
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
    api = _source_api(source)
    identity_rows: list[dict[str, Any]] = []
    signature_rows: list[dict[str, Any]] = []
    authenticated_rows: dict[str, dict[str, Any]] = {}
    record_cache: dict[tuple[int, int], StoredDualRow] = {}
    with api["ModelFinalHead"].open(model_file) as model:
        states, expert_state_audits = build_token_states(tokens, model)
        candidate_ids: dict[int, int] = {}
        folded_rows: dict[int, IntervalVector] = {}
        for index, token in enumerate(tokens):
            key = _token_key(token)
            shadow = rankings[(key, "high2_centered_shadow")]
            candidate = int(shadow[0].token_id)
            if (
                shadow[0].trace_manifest_sha256
                != token.trace_manifest_sha256
                or shadow[0].trace_payload_sha256
                != token.trace_payload_sha256
            ):
                raise RuntimeError("candidate table trace hashes differ from token")
            candidate_ids[index] = candidate
            if candidate not in folded_rows:
                output_row = np.asarray(
                    model.unembedding.rows(candidate, candidate + 1)[0],
                    dtype=np.float64,
                )
                folded_rows[candidate] = folded_binary_product_row_exact(
                    output_row,
                    np.asarray(model.output_norm, dtype=np.float64),
                )

        for index, (token, state) in enumerate(zip(tokens, states, strict=True)):
            candidate = candidate_ids[index]
            signature_payload = route_signature_payload(token)
            signature = route_signature_sha256(token)
            if signature != state.route_signature:
                raise RuntimeError("route signature differs from dual-pilot contract")
            expert_ids = tuple(int(value) for value in token.selected_experts)
            weights = tuple(float(value) for value in token.routing_weights)
            route_records: list[StoredDualRow] = []
            for slot, expert_id in enumerate(expert_ids):
                inventory_key = (expert_id, candidate)
                if inventory_key not in inventory:
                    raise RuntimeError(
                        f"candidate T row absent for route slot {slot}: "
                        f"expert={expert_id}, candidate={candidate}"
                    )
                if inventory_key not in record_cache:
                    record_cache[inventory_key] = _authenticate_t_record(
                        inventory[inventory_key],
                        expert_id=expert_id,
                        candidate_id=candidate,
                    )
                record = record_cache[inventory_key]
                route_records.append(record)
                checksum = str(record.header["record_checksum_sha256"])
                authenticated_rows.setdefault(
                    checksum,
                    {
                        "run_id": run_id,
                        "model_sha": MODEL_SHA256,
                        "trace_sha": record.provenance.trace_sha256,
                        "split": "shared",
                        "sequence": "not_applicable",
                        "token_position": -1,
                        "route_signature": "shared_T_row",
                        "candidate": candidate,
                        "competitor_or_vocabulary_node": "not_applicable",
                        "expert": expert_id,
                        "evidence_grade": EVIDENCE_GRADE,
                        "representation": "authenticated_candidate_T_interval",
                        "precision_stage": "binary64_center_radius",
                        "block_size": 512,
                        "codebook": "not_applicable",
                        "atlas_cell": "not_applicable",
                        "tree_depth": -1,
                        "static_database_bytes": int(
                            record.header["total_bytes"]
                        ),
                        "runtime_bytes": int(record.header["center_bytes"])
                        + int(record.header["radius_bytes"]),
                        "containment_status": "contained_authenticated",
                        "status": "pass",
                        "record_checksum_sha256": checksum,
                        "source_tensor_sha256": (
                            record.provenance.source_tensor_sha256
                        ),
                        "construction_method": (
                            record.provenance.construction_method
                        ),
                        "path": str(record.path.resolve()),
                    },
                )

            result = route_query_identity_interval(
                folded_row=folded_rows[candidate],
                h0=state.h0,
                full_hidden=state.full,
                routing_weights=weights,
                activations=np.asarray(token.x_down, dtype=np.float64),
                t_rows_in_route_order=[
                    record.interval for record in route_records
                ],
            )
            if result.query_center.size != FINAL_QUERY_DIMENSION:
                raise RuntimeError(
                    "route-query dimension violates the fixed model contract: "
                    f"expected {FINAL_QUERY_DIMENSION}, observed "
                    f"{result.query_center.size}"
                )
            formal_lower, formal_upper = _scalar_endpoints(
                result.formal_center, result.formal_radius
            )
            block_lower, block_upper = _scalar_endpoints(
                result.blockwise_center, result.blockwise_radius
            )
            direct_lower, direct_upper = _scalar_endpoints(
                result.direct_center, result.direct_radius
            )
            center_difference = abs(
                result.formal_center - result.direct_center
            )
            combined_radius = result.formal_radius + result.direct_radius
            identity_rows.append(
                {
                    "run_id": run_id,
                    "model_sha": MODEL_SHA256,
                    "trace_sha": token.trace_payload_sha256,
                    "split": token.split,
                    "sequence": token.sequence_id,
                    "token_position": token.token_position,
                    "route_signature": signature,
                    "candidate": candidate,
                    "competitor_or_vocabulary_node": "not_applicable",
                    "expert": "ordered_route_of_8",
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "formal_route_query_candidate_score",
                    "precision_stage": "binary64_outward_interval",
                    "block_size": "2048+8x512",
                    "codebook": "not_applicable",
                    "atlas_cell": "not_applicable",
                    "tree_depth": -1,
                    "static_database_bytes": sum(
                        int(record.header["total_bytes"])
                        for record in route_records
                    ),
                    "runtime_bytes": sum(
                        int(record.header["center_bytes"])
                        + int(record.header["radius_bytes"])
                        for record in route_records
                    ),
                    "containment_status": (
                        "contained" if result.identity_contained else "failed"
                    ),
                    "status": "pass" if result.identity_contained else "fail",
                    "token_key": _token_key(token),
                    "candidate_source": "high2_centered_shadow_rank_0_label_free",
                    "validation_target_used": False,
                    "expert_ids_in_captured_order": _canonical_json(
                        list(expert_ids)
                    ),
                    "routing_weights_hex_in_captured_order": _canonical_json(
                        [value.hex() for value in weights]
                    ),
                    "normalization_contract": NORMALIZATION_CONTRACT,
                    "route_order_preserved": True,
                    "route_slots": len(expert_ids),
                    "query_dimension": result.query_center.size,
                    "authenticated_T_rows": len(route_records),
                    "formal_center": result.formal_center,
                    "formal_radius": result.formal_radius,
                    "formal_lower": formal_lower,
                    "formal_upper": formal_upper,
                    "blockwise_center": result.blockwise_center,
                    "blockwise_radius": result.blockwise_radius,
                    "blockwise_lower": block_lower,
                    "blockwise_upper": block_upper,
                    "direct_center": result.direct_center,
                    "direct_radius": result.direct_radius,
                    "direct_lower": direct_lower,
                    "direct_upper": direct_upper,
                    "formal_blockwise_overlap": result.formal_blockwise_overlap,
                    "formal_direct_overlap": result.formal_direct_overlap,
                    "blockwise_direct_overlap": (
                        result.blockwise_direct_overlap
                    ),
                    "center_absolute_difference": center_difference,
                    "formal_direct_combined_radius": combined_radius,
                    "difference_over_combined_radius": (
                        center_difference / combined_radius
                        if combined_radius > 0.0
                        else 0.0
                    ),
                    "query_center_sha256": _sha256_array(
                        result.query_center
                    ),
                    "query_radius_sha256": _sha256_array(
                        result.query_radius
                    ),
                    "feature_center_sha256": _sha256_array(
                        result.feature_center
                    ),
                    "feature_radius_sha256": _sha256_array(
                        result.feature_radius
                    ),
                    "direct_hidden_contained": state.direct_hidden_contained,
                    "test_opened": False,
                    "token_certificate_claim": False,
                    "full_vocabulary_status": "not_evaluated_identity_only",
                }
            )
            signature_rows.append(
                {
                    "run_id": run_id,
                    "model_sha": MODEL_SHA256,
                    "trace_sha": token.trace_payload_sha256,
                    "split": token.split,
                    "sequence": token.sequence_id,
                    "token_position": token.token_position,
                    "route_signature": signature,
                    "candidate": candidate,
                    "competitor_or_vocabulary_node": "not_applicable",
                    "expert": "ordered_route_of_8",
                    "evidence_grade": EVIDENCE_GRADE,
                    "representation": "ordered_route_signature",
                    "precision_stage": "exact_ids_and_binary64_hex_weights",
                    "block_size": 8,
                    "codebook": "not_applicable",
                    "atlas_cell": "not_applicable",
                    "tree_depth": -1,
                    "static_database_bytes": 0,
                    "runtime_bytes": 0,
                    "containment_status": "not_applicable_metadata",
                    "status": "pass",
                    "expert_ids_in_captured_order": _canonical_json(
                        signature_payload["expert_ids_in_captured_order"]
                    ),
                    "routing_weights_binary64_hex_in_order": _canonical_json(
                        signature_payload[
                            "routing_weights_binary64_widened_from_f32"
                        ]
                    ),
                    "normalization_contract": NORMALIZATION_CONTRACT,
                    "trace_manifest_sha256": token.trace_manifest_sha256,
                    "trace_payload_sha256": token.trace_payload_sha256,
                    "model_sha256": MODEL_SHA256,
                    "expert_order_preserved": True,
                    "test_opened": False,
                }
            )

    failures = [row for row in identity_rows if row["status"] != "pass"]
    if failures:
        _write_json(
            run_dir / "failures" / "route_query_containment_failure.json",
            {"schema": SCHEMA, "failures": failures},
        )
        raise RuntimeError("route-query identity containment failed")
    if len(identity_rows) != 96 or len(signature_rows) != 96:
        raise RuntimeError("route-query audit did not produce all 96 tokens")
    if sum(row["split"] == "train" for row in identity_rows) != 64:
        raise RuntimeError("route-query train count differs from 64")
    if sum(row["split"] == "validation" for row in identity_rows) != 32:
        raise RuntimeError("route-query validation count differs from 32")

    table_hashes = {
        "tables/route_query_identity.csv": _write_csv(
            tables_dir / "route_query_identity.csv", identity_rows
        ),
        "tables/route_signatures.csv": _write_csv(
            tables_dir / "route_signatures.csv", signature_rows
        ),
        "tables/authenticated_candidate_T_rows.csv": _write_csv(
            tables_dir / "authenticated_candidate_T_rows.csv",
            sorted(
                authenticated_rows.values(),
                key=lambda row: (
                    int(row["expert"]),
                    int(row["candidate"]),
                ),
            ),
        ),
    }
    plot_svg = render_svg_plot(
        title="Route-query identity centre difference and contained radius",
        x_label="train/validation token index",
        y_label="absolute score units",
        series=(
            PlotSeries(
                "absolute centre difference",
                np.arange(len(identity_rows), dtype=np.float64),
                np.asarray(
                    [
                        row["center_absolute_difference"]
                        for row in identity_rows
                    ],
                    dtype=np.float64,
                ),
            ),
            PlotSeries(
                "formal + direct radius",
                np.arange(len(identity_rows), dtype=np.float64),
                np.asarray(
                    [
                        row["formal_direct_combined_radius"]
                        for row in identity_rows
                    ],
                    dtype=np.float64,
                ),
            ),
        ),
        metadata=PlotMetadata(
            split="64 train + 32 validation",
            evidence_grade=EVIDENCE_GRADE,
            sample_count=96,
            candidate_source="label-free shadow rank-0",
            representation="ordered route-query F_j(S)^T q",
            precision="binary64 centres with proven outward radii",
            full_vocabulary_status="not evaluated; identity only",
            static_storage_assumption="authenticated dual_pilot_k8 T records",
            test_opened_status="closed",
        ),
    )
    plot_path = run_dir / "plots" / "route_query_identity.svg"
    plot_path.write_text(plot_svg, encoding="utf-8", newline="\n")
    table_hashes["plots/route_query_identity.svg"] = sha256_file(plot_path)

    resolved_config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "source_dir": str(source),
        "model_path": str(model_file),
        "model_sha256": MODEL_SHA256,
        "dual_run_id": DUAL_RUN_ID,
        "dual_summary_sha256": gate["summary_sha256"],
        "dual_inventory_sha256": gate["inventory_sha256"],
        "top129_path": str(rankings_path),
        "top129_sha256": rankings_sha,
        "candidate_source": "high2_centered_shadow_rank_0_label_free",
        "normalization_contract": NORMALIZATION_CONTRACT,
        "route_order_contract": "captured_order_no_sorting",
        "expected_query_dimension": FINAL_QUERY_DIMENSION,
        "train_sequence_allowlist": list(SEQUENCE_ALLOWLIST["train"]),
        "validation_sequence_allowlist": list(
            SEQUENCE_ALLOWLIST["validation"]
        ),
        "validation_target_used": False,
        "test_selectable": False,
        "test_opened": False,
        "token_certificate_claim": False,
        "full_vocabulary_status": "not_evaluated_identity_only",
    }
    config_hash = _write_json(run_dir / "resolved_config.json", resolved_config)
    elapsed = time.perf_counter() - started
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "claim_scope": (
            "continuous route-query candidate-score identity and interval "
            "containment only; no competitor or full-vocabulary certificate"
        ),
        "model_sha256": MODEL_SHA256,
        "dual_pilot_summary_sha256": gate["summary_sha256"],
        "tokens": {
            "total": len(identity_rows),
            "train": sum(row["split"] == "train" for row in identity_rows),
            "validation": sum(
                row["split"] == "validation" for row in identity_rows
            ),
        },
        "unique_route_signatures": len(
            {row["route_signature"] for row in signature_rows}
        ),
        "route_order_failures": sum(
            not row["route_order_preserved"] for row in identity_rows
        ),
        "authenticated_T_row_uses": sum(
            int(row["authenticated_T_rows"]) for row in identity_rows
        ),
        "unique_authenticated_T_rows": len(authenticated_rows),
        "identity_containment_failures": len(failures),
        "formal_blockwise_overlap_failures": sum(
            not row["formal_blockwise_overlap"] for row in identity_rows
        ),
        "formal_direct_overlap_failures": sum(
            not row["formal_direct_overlap"] for row in identity_rows
        ),
        "blockwise_direct_overlap_failures": sum(
            not row["blockwise_direct_overlap"] for row in identity_rows
        ),
        "maximum_center_absolute_difference": max(
            float(row["center_absolute_difference"])
            for row in identity_rows
        ),
        "maximum_formal_direct_combined_radius": max(
            float(row["formal_direct_combined_radius"])
            for row in identity_rows
        ),
        "maximum_difference_over_combined_radius": max(
            float(row["difference_over_combined_radius"])
            for row in identity_rows
        ),
        "elapsed_seconds": elapsed,
        "new_method_test_opened": False,
        "validation_target_used": False,
        "full_vocabulary_status": "not_evaluated_identity_only",
        "token_certificate_claim": False,
        "outputs": {**table_hashes, "resolved_config.json": config_hash},
    }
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
        "model_verification_sha256": sha256_file(model_verification_path),
        "dual_summary_sha256": gate["summary_sha256"],
        "dual_resolved_config_sha256": gate["resolved_sha256"],
        "dual_provenance_sha256": gate["provenance_sha256"],
        "dual_inventory_sha256": gate["inventory_sha256"],
        "top129_sha256": rankings_sha,
        "graph_audits": list(graph_audits),
        "expert_state_audits": expert_state_audits,
        "source_files": {
            name: sha256_file(work / "src" / name)
            for name in (
                "route_query_study.py",
                "dual_database.py",
                "dual_pilot.py",
                "dual_reference.py",
                "pair_difference.py",
                "folded_head.py",
            )
        },
        "new_method_test_opened": False,
        "outputs": summary["outputs"],
    }
    provenance_hash = _write_json(run_dir / "provenance.json", provenance)
    summary["outputs"]["provenance.json"] = provenance_hash
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "STATUS.md").write_text(
        "# Status\n\n"
        "PASS — all 64 train and 32 validation route-query candidate-score "
        "identities overlapped under the declared outward continuous "
        "contract. Expert order was preserved. Test remains closed. This "
        "is not a token certificate.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Route-query identity audit\n\n"
        "For every genuine train/validation token, the audit formed "
        "`q = [h0, w1*x1, ..., w8*x8]` in captured expert order and "
        "`F_j(S) = [g_j, T_e1,j, ..., T_e8,j]` from authenticated candidate "
        "T rows. The formal dense inner product, blockwise inner product, "
        "and direct `g_j^T h` intervals overlapped for all 96 tokens.\n\n"
        "This validates the continuous route-query algebra and stored-row "
        "containment for the label-free shadow candidate only. It does not "
        "cover competitors or the full vocabulary and is not Grade B2 or "
        "Grade C.\n",
        encoding="utf-8",
    )
    for child in ("checkpoints", "logs", "failures"):
        marker = run_dir / child / "README.md"
        if not marker.exists():
            marker.write_text(
                f"# {child.title()}\n\nNo material emitted in this audit.\n",
                encoding="utf-8",
            )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    summary = run_route_query_audit(
        work_dir=Path(arguments.work_dir),
        source_dir=Path(arguments.source_dir),
        model_path=Path(arguments.model),
        run_id=arguments.run_id,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
