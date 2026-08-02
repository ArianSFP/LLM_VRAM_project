"""Authenticated signed two-layer down-residual geometry.

This module has two deliberately separate entry points:

``run_pre_gate_a_diagnostic``
    Opens the authenticated one-token capture only after the Gate-A1 contract
    has been hash-frozen.  Its output is always labelled
    ``PRE_GATE_A_DIAGNOSTIC`` and can never authorize scientific use.

``evaluate_authenticated_geometry``
    A pure evaluator used by both the diagnostic and, later, the sealed
    Grade-B1 factory.  It consumes nominal aggregate adjoints, exact captured
    float32 routed-SwiGLU down inputs, exact captured routes/weights, and exact
    Q8 base/residual decompositions.  It never recomputes ``x_down``.

The residual direction for layer ``l``, selected expert ``e``, and competitor
``d`` is ``D[l,e,d,:] = R[l,e].T @ q_aggregate[l,d]``.  The captured route
weight is applied exactly once when the direction is dotted with the captured
``x_down``.  D4/D6/exact rows are nested, outward-rounded nominal intervals;
they are geometry diagnostics, not backend certificates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # Package invocation: python -m src.k2_down_geometry
    from .adaptive_layer_refinement import (
        classify_layer_interactions,
        evaluate_requested_action_sequences,
        minimum_byte_diagnostic_path,
    )
    from .common import (
        CAPTURE_MAP_SHA256,
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_BYTES,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_DIR,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        read_json,
        run_git,
        scaffold_run,
        scientific_row_defaults,
        sha256_file,
        utc_now,
        write_csv,
        write_json,
        write_text,
    )
    from .progressive_directional_rows import (
        DIRECTIONAL_STAGES,
        EXACT_STAGE,
        LayerDirectionalGeometry,
        build_progressive_directional_rows,
        evaluate_layer_directional_rows,
    )
    from .traffic_accounting import (
        STAGE_D4,
        STAGE_D6,
        STAGE_EXACT,
        STAGE_Q8,
        STAGE_SIX_BIT,
        derive_k2_baselines,
        proof_ratios,
    )
except ImportError:  # Direct test/module import with WORK_DIR/src on sys.path.
    from adaptive_layer_refinement import (  # type: ignore
        classify_layer_interactions,
        evaluate_requested_action_sequences,
        minimum_byte_diagnostic_path,
    )
    from common import (  # type: ignore
        CAPTURE_MAP_SHA256,
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_BYTES,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_DIR,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        read_json,
        run_git,
        scaffold_run,
        scientific_row_defaults,
        sha256_file,
        utc_now,
        write_csv,
        write_json,
        write_text,
    )
    from progressive_directional_rows import (  # type: ignore
        DIRECTIONAL_STAGES,
        EXACT_STAGE,
        LayerDirectionalGeometry,
        build_progressive_directional_rows,
        evaluate_layer_directional_rows,
    )
    from traffic_accounting import (  # type: ignore
        STAGE_D4,
        STAGE_D6,
        STAGE_EXACT,
        STAGE_Q8,
        STAGE_SIX_BIT,
        derive_k2_baselines,
        proof_ratios,
    )


EVIDENCE_GRADE = "PRE_GATE_A_DIAGNOSTIC"
CANDIDATE = 11
PINNED_COMPETITOR = 1528
TOKEN_POSITION = 0
SEQUENCE_ID = "k2-smoke-replay-inputs-20260802-01"
SOURCE_CAPTURE_ID = "replay-inputs-20260802-01"
SOURCE_RUN_ID = "genuine-20260802-07"
BASE_CODEC = "high2_centered"
LAYERS = (38, 39)
SELECTED_EXPERTS = 8
DOWN_WIDTH = 512
COMPETITOR_COUNTS = (2, 8, 32)
GATE_A1_FREEZE = WORK_DIR / "provenance" / "gate_a1_freeze.json"
CORRECTED_GATE_A1_FREEZE = (
    WORK_DIR / "provenance" / "gate_a1_freeze_corrected_bookkeeping.json"
)
GATE_A1_DECISION = (
    WORK_DIR
    / "runs"
    / "gate_a1_genuine_corrected_bookkeeping"
    / "summary.json"
)


class GeometryContractError(ContractError):
    """A fail-closed signed-geometry precondition was not satisfied."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GeometryContractError(message)


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _finite_array(
    value: object,
    *,
    name: str,
    dtype: np.dtype[Any] | type | None = None,
    ndim: int | None = None,
) -> np.ndarray:
    raw = np.asarray(value)
    if dtype is not None:
        _require(raw.dtype == np.dtype(dtype), f"{name} dtype {raw.dtype} != {np.dtype(dtype)}")
    array = np.asarray(raw)
    if ndim is not None:
        _require(array.ndim == ndim, f"{name} rank {array.ndim} != {ndim}")
    _require(array.size > 0 and np.all(np.isfinite(array)), f"{name} is empty or nonfinite")
    return array


def _read_freeze() -> tuple[dict[str, Any], Path, str]:
    """Authenticate a freeze created without genuine-decision access."""

    freeze_path = (
        CORRECTED_GATE_A1_FREEZE
        if CORRECTED_GATE_A1_FREEZE.exists()
        else GATE_A1_FREEZE
    )
    _require(freeze_path.is_file(), "Gate-A1 freeze is absent")
    freeze = read_json(freeze_path)
    _require(isinstance(freeze, dict), "Gate-A1 freeze is not an object")
    _require(freeze.get("status") == "frozen", "Gate-A1 contract is not frozen")
    _require(
        freeze.get("genuine_boundary_metric_access_before_freeze") is False,
        "Gate-A1 freeze accessed genuine boundary metrics",
    )
    _require(
        freeze.get("historical_run_07_metrics_used_to_select_or_modify_thresholds")
        is False,
        "historical run-07 was permitted to select or modify thresholds",
    )
    _require(
        freeze.get("model_sha256") == MODEL_SHA256
        and freeze.get(
            "trace_manifest_sha256_identity_only_not_opened_for_threshold_selection"
        )
        == TRACE_MANIFEST_SHA256
        and freeze.get("resolved_source_commit") == RESOLVED_SOURCE_COMMIT,
        "Gate-A1 freeze identity differs",
    )
    threshold_hash = freeze.get("threshold_table_sha256")
    fixture_hash = freeze.get("controlled_fixture_sha256")
    negative_hash = freeze.get("negative_control_sha256")
    for name, value in (
        ("threshold table", threshold_hash),
        ("controlled fixtures", fixture_hash),
        ("negative controls", negative_hash),
    ):
        _require(
            isinstance(value, str) and len(value) == 64,
            f"Gate-A1 {name} hash is missing",
        )
    return freeze, freeze_path, sha256_file(freeze_path)


@dataclass(frozen=True)
class CapturedLayerInputs:
    layer: int
    routes: np.ndarray
    route_weights: np.ndarray
    x_down: np.ndarray
    route_hash: str
    route_weight_hash: str
    x_down_hash: str

    def __post_init__(self) -> None:
        _require(self.layer in LAYERS, "captured input layer is out of scope")
        routes = _finite_array(self.routes, name="routes", dtype=np.int32, ndim=1)
        weights = _finite_array(
            self.route_weights, name="route weights", dtype=np.float32, ndim=1
        )
        x_down = _finite_array(
            self.x_down, name="captured x_down", dtype=np.float32, ndim=2
        )
        _require(routes.shape == (SELECTED_EXPERTS,), "route count differs")
        _require(weights.shape == routes.shape, "route weight count differs")
        _require(x_down.shape == (SELECTED_EXPERTS, DOWN_WIDTH), "x_down shape differs")
        _require(len(set(int(item) for item in routes)) == routes.size, "routes duplicate an expert")
        _require(np.all((routes >= 0) & (routes < 256)), "route ID is out of range")
        _require(np.all(weights >= 0.0) and float(np.sum(weights)) > 0.0, "route weights are invalid")
        _require(self.route_hash == _array_hash(routes), "route hash differs")
        _require(self.route_weight_hash == _array_hash(weights), "route-weight hash differs")
        _require(self.x_down_hash == _array_hash(x_down), "captured x_down hash differs")
        route_copy = np.array(routes, copy=True)
        weight_copy = np.array(weights, copy=True)
        x_copy = np.array(x_down, copy=True)
        route_copy.setflags(write=False)
        weight_copy.setflags(write=False)
        x_copy.setflags(write=False)
        object.__setattr__(self, "routes", route_copy)
        object.__setattr__(self, "route_weights", weight_copy)
        object.__setattr__(self, "x_down", x_copy)


@dataclass(frozen=True)
class LayerResidualBinding:
    layer: int
    routes: tuple[int, ...]
    exact_rows: np.ndarray
    projection_records: tuple[Mapping[str, Any], ...]
    reconstruction_failures: int


@dataclass(frozen=True)
class GeometryEvaluation:
    competitors: tuple[int, ...]
    nominal_margins: np.ndarray
    nominal_linearized_base_margins: np.ndarray
    q_aggregate: Mapping[int, np.ndarray]
    q_selected: Mapping[int, np.ndarray]
    captured_inputs: Mapping[int, CapturedLayerInputs]
    residual_bindings: Mapping[int, LayerResidualBinding]
    layer_geometries: Mapping[int, LayerDirectionalGeometry]
    action_paths: Mapping[str, Any]
    cheapest_path: Any
    interactions: tuple[Any, ...]
    reconstruction_failures: int
    nonfinite_count: int


def make_captured_layer_inputs(
    *, layer: int, routes: np.ndarray, route_weights: np.ndarray, x_down: np.ndarray
) -> CapturedLayerInputs:
    """Seal exact captured arrays without dtype conversion or recomputation."""

    route_copy = np.array(routes, copy=True)
    weight_copy = np.array(route_weights, copy=True)
    x_copy = np.array(x_down, copy=True)
    return CapturedLayerInputs(
        layer=layer,
        routes=route_copy,
        route_weights=weight_copy,
        x_down=x_copy,
        route_hash=_array_hash(route_copy),
        route_weight_hash=_array_hash(weight_copy),
        x_down_hash=_array_hash(x_copy),
    )


def recompute_q_selected_bit_exact(
    q_aggregate: object, route_weights: object
) -> np.ndarray:
    """Return captured-weight-times-aggregate adjoints, applying weight once."""

    q = _finite_array(q_aggregate, name="q aggregate", dtype=np.float64, ndim=2)
    weights_raw = _finite_array(
        route_weights, name="captured route weights", dtype=np.float32, ndim=1
    )
    _require(weights_raw.shape == (SELECTED_EXPERTS,), "route weight count differs")
    weights = weights_raw.astype(np.float64, copy=False)
    selected = q[:, None, :] * weights[None, :, None]
    verification = np.empty_like(selected)
    for competitor in range(q.shape[0]):
        for slot in range(SELECTED_EXPERTS):
            verification[competitor, slot] = (
                np.float64(weights_raw[slot]) * q[competitor]
            )
    _require(
        np.array_equal(selected, verification),
        "q_selected is not bit-exact captured-weight times q_aggregate",
    )
    return selected


def _projection_directional_rows(
    *,
    q_aggregate: np.ndarray,
    captured: CapturedLayerInputs,
    q8_store: Any,
) -> LayerResidualBinding:
    rows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    failures = 0
    for slot, expert_raw in enumerate(captured.routes):
        expert = int(expert_raw)
        metadata = dict(q8_store.tensor_metadata(captured.layer, expert, "down"))
        scale_bits, codes = q8_store.raw_codes_and_scales(
            captured.layer, expert, "down"
        )
        _require(scale_bits.dtype == np.dtype("<u2"), "Q8 scale bits are not uint16 little-endian")
        _require(codes.dtype == np.dtype(np.int8), "Q8 codes are not int8")
        base, residual = q8_store.base_and_residual(
            captured.layer, expert, "down", BASE_CODEC
        )
        dequantized = q8_store.dequantized_matrix(
            captured.layer, expert, "down", dtype=np.float64
        )
        reconstructed = base + residual
        reconstruction_exact = bool(np.array_equal(reconstructed, dequantized))
        if not reconstruction_exact:
            failures += 1
        _require(reconstruction_exact, f"layer {captured.layer} expert {expert} Q8 reconstruction failed")
        _require(
            base.dtype == residual.dtype == dequantized.dtype == np.dtype(np.float64),
            "Q8 base/residual dtype differs from float64",
        )
        _require(
            residual.shape == (q_aggregate.shape[1], DOWN_WIDTH),
            "down residual shape differs from adjoint geometry",
        )
        direction = q_aggregate @ residual
        _require(
            direction.shape == (q_aggregate.shape[0], DOWN_WIDTH)
            and np.all(np.isfinite(direction)),
            "directional residual row is malformed",
        )
        rows.append(direction)
        records.append(
            {
                **metadata,
                "slot": slot,
                "expert": expert,
                "expert_encoded_sha256": q8_store.expert_sha256(
                    captured.layer, expert, "down"
                ),
                "scale_bits_sha256": _array_hash(scale_bits),
                "q8_codes_sha256": _array_hash(codes),
                "base_sha256": _array_hash(base),
                "residual_sha256": _array_hash(residual),
                "dequantized_sha256": _array_hash(dequantized),
                "directional_rows_sha256": _array_hash(direction),
                "base_codec": BASE_CODEC,
                "exact_q8_reconstruction": reconstruction_exact,
            }
        )
    exact_rows = np.stack(rows, axis=1)
    _require(
        exact_rows.shape
        == (q_aggregate.shape[0], SELECTED_EXPERTS, DOWN_WIDTH),
        "stacked directional rows have the wrong geometry",
    )
    return LayerResidualBinding(
        layer=captured.layer,
        routes=tuple(int(item) for item in captured.routes),
        exact_rows=exact_rows,
        projection_records=tuple(records),
        reconstruction_failures=failures,
    )


def evaluate_authenticated_geometry(
    *,
    competitors: Sequence[int],
    nominal_margins: object,
    q_aggregate_by_layer: Mapping[int, object],
    captured_inputs: Mapping[int, CapturedLayerInputs],
    q8_store: Any,
) -> GeometryEvaluation:
    """Evaluate signed K=2 geometry from already authenticated inputs."""

    competitor_ids = tuple(int(item) for item in competitors)
    _require(
        competitor_ids
        and len(set(competitor_ids)) == len(competitor_ids)
        and CANDIDATE not in competitor_ids,
        "competitor inventory is empty, duplicated, or contains the candidate",
    )
    margins = _finite_array(
        nominal_margins, name="nominal margins", dtype=np.float64, ndim=1
    )
    _require(margins.shape == (len(competitor_ids),), "margin count differs")
    _require(set(q_aggregate_by_layer) == set(LAYERS), "q aggregate layers differ")
    _require(set(captured_inputs) == set(LAYERS), "captured input layers differ")

    q_aggregate: dict[int, np.ndarray] = {}
    q_selected: dict[int, np.ndarray] = {}
    residual_bindings: dict[int, LayerResidualBinding] = {}
    geometries: dict[int, LayerDirectionalGeometry] = {}
    for layer in LAYERS:
        q = _finite_array(
            q_aggregate_by_layer[layer],
            name=f"layer {layer} q aggregate",
            dtype=np.float64,
            ndim=2,
        )
        _require(q.shape[0] == len(competitor_ids), "q aggregate competitor count differs")
        _require(q.shape[1] == 2048, "q aggregate hidden width differs")
        captured = captured_inputs[layer]
        _require(captured.layer == layer, "captured layer association differs")
        selected = recompute_q_selected_bit_exact(q, captured.route_weights)
        binding = _projection_directional_rows(
            q_aggregate=q, captured=captured, q8_store=q8_store
        )
        progression = build_progressive_directional_rows(binding.exact_rows)
        geometry = evaluate_layer_directional_rows(
            layer,
            progression,
            captured.x_down,
            captured.route_weights.astype(np.float64, copy=False),
        )
        q_aggregate[layer] = np.array(q, copy=True)
        q_selected[layer] = selected
        residual_bindings[layer] = binding
        geometries[layer] = geometry

    exact_sum = (
        geometries[38].exact.exact_contribution
        + geometries[39].exact.exact_contribution
    )
    base_margins = margins - exact_sum
    reconstructed_margins = base_margins + exact_sum
    reconstruction_error = np.abs(reconstructed_margins - margins)
    reconstruction_limit = 8.0 * np.spacing(np.maximum(np.abs(margins), 1.0))
    _require(
        np.all(reconstruction_error <= reconstruction_limit),
        "nominal base-plus-directional reconstruction exceeds eight float64 ulps",
    )
    action_paths = evaluate_requested_action_sequences(
        base_margins=base_margins,
        layer38=geometries[38],
        layer39=geometries[39],
    )
    cheapest = minimum_byte_diagnostic_path(action_paths)
    interactions = tuple(
        classify_layer_interactions(
            geometries[38].exact.exact_contribution,
            geometries[39].exact.exact_contribution,
        )
    )
    arrays: Iterable[np.ndarray] = (
        margins,
        base_margins,
        *q_aggregate.values(),
        *q_selected.values(),
        *(item.exact_rows for item in residual_bindings.values()),
    )
    nonfinite = sum(int(np.count_nonzero(~np.isfinite(item))) for item in arrays)
    failures = sum(item.reconstruction_failures for item in residual_bindings.values())
    _require(nonfinite == 0, "nonfinite geometry value detected")
    _require(failures == 0, "Q8 reconstruction failure detected")
    return GeometryEvaluation(
        competitors=competitor_ids,
        nominal_margins=np.array(margins, copy=True),
        nominal_linearized_base_margins=np.array(base_margins, copy=True),
        q_aggregate=q_aggregate,
        q_selected=q_selected,
        captured_inputs=dict(captured_inputs),
        residual_bindings=residual_bindings,
        layer_geometries=geometries,
        action_paths=action_paths,
        cheapest_path=cheapest,
        interactions=interactions,
        reconstruction_failures=failures,
        nonfinite_count=nonfinite,
    )


def _source_api() -> Mapping[str, Any]:
    """Load pinned source APIs without shadowing this experiment's ``src``."""

    repository = str(WORK_DIR.parents[1])
    pack = str(WORK_DIR.parents[1] / "rankbounds_codex_pack_real_qwen_v2")
    for path in (repository, pack):
        if path not in sys.path:
            sys.path.insert(0, path)
    from experiments.rankbounds_k2_signed_directional_v1.src import (  # type: ignore
        genuine_suffix_vjp as vjp,
    )
    from experiments.rankbounds_k2_signed_directional_v1.src import (  # type: ignore
        genuine_two_layer_replay as replay,
    )
    from experiments.rankbounds_k2_signed_directional_v1.src.gguf_tensor_reader import (  # type: ignore
        ReadOnlyGGUFTensorReader,
        read_gguf_index,
    )
    from experiments.rankbounds_k2_signed_directional_v1.src.raw_capture_assembler import (  # type: ignore
        assemble_raw_capture,
    )
    from rankbounds.q8_store import Q8Store  # type: ignore

    return {
        "vjp": vjp,
        "replay": replay,
        "reader_class": ReadOnlyGGUFTensorReader,
        "read_index": read_gguf_index,
        "assemble_capture": assemble_raw_capture,
        "q8_store_class": Q8Store,
    }


def _authenticate_and_extract(
    *, competitor_limit: int, new_experiment_head: str
) -> tuple[
    tuple[int, ...],
    np.ndarray,
    Mapping[int, np.ndarray],
    Mapping[int, CapturedLayerInputs],
    Any,
    Mapping[str, Any],
]:
    api = _source_api()
    replay = api["replay"]
    vjp = api["vjp"]
    capture = api["assemble_capture"](
        TRACE_DIR,
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    _require(capture.replay_readiness == "ready", "capture is not replay-input complete")
    raw_logits = np.asarray(
        capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES["final_logits"].ordinal)
    )
    _require(raw_logits.dtype == np.dtype(np.float32), "captured logits are not float32")
    logits = raw_logits.reshape(-1)
    ids = np.arange(logits.size, dtype=np.int64)
    order = np.lexsort((ids, -logits.astype(np.float64, copy=False)))
    _require(int(order[0]) == CANDIDATE, "captured candidate differs")
    competitors = tuple(int(item) for item in order[1 : competitor_limit + 1])
    _require(competitors[0] == PINNED_COMPETITOR, "captured top competitor differs")

    captured_inputs: dict[int, CapturedLayerInputs] = {}
    roles = {
        38: ("l38_route", "l38_route_weights", "l38_routed_swiglu"),
        39: ("l39_route", "l39_route_weights", "l39_routed_swiglu"),
    }
    for layer, (route_role, weight_role, x_role) in roles.items():
        route_raw = replay.ggml_vector(
            capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES[route_role].ordinal),
            role=route_role,
        )
        weight_raw = replay.ggml_vector(
            capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES[weight_role].ordinal),
            role=weight_role,
        )
        x_raw = replay.ggml_ne0_ne1_to_rows(
            capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES[x_role].ordinal),
            role=x_role,
        )
        _require(route_raw.dtype == np.dtype(np.int32), f"layer {layer} routes are not int32")
        _require(weight_raw.dtype == np.dtype(np.float32), f"layer {layer} route weights are not float32")
        _require(x_raw.dtype == np.dtype(np.float32), f"layer {layer} x_down is not captured float32")
        captured_inputs[layer] = make_captured_layer_inputs(
            layer=layer,
            routes=route_raw,
            route_weights=weight_raw,
            x_down=x_raw,
        )

    index = api["read_index"](MODEL_PATH)
    reader = api["reader_class"](index)
    model_binding = replay.authenticate_model_reader(reader)
    harness = vjp.build_genuine_suffix_vjp_harness(
        capture,
        reader,
        model_binding=model_binding,
        expected_capture_manifest_sha256=TRACE_MANIFEST_SHA256,
        token_position=TOKEN_POSITION,
        requested_output_rows=(CANDIDATE, *competitors),
        new_experiment_head=new_experiment_head,
    )
    results: list[Any] = []
    for batch in vjp.reverse_margin_batches(
        harness,
        candidate=CANDIDATE,
        competitors=competitors,
        competitor_batch_size=8,
    ):
        results.extend(batch)
    _require(len(results) == len(competitors), "VJP margin result count differs")
    margins = np.asarray([item.margin for item in results], dtype=np.float64)
    q_aggregate = {
        38: np.stack([item.layer38_moe.q_moe_aggregate for item in results]),
        39: np.stack([item.layer39_moe.q_moe_aggregate for item in results]),
    }
    for layer, values in q_aggregate.items():
        _require(values.dtype == np.dtype(np.float64), f"layer {layer} q aggregate is not float64")
    q8_store = api["q8_store_class"](MODEL_PATH)
    harness_provenance = {
        "factory_kind": harness.factory_kind,
        "binding_sha256": harness.evidence_binding.binding_sha256,
        "implementation_sha256": harness.evidence_binding.implementation_sha256,
        "model_reverified_after_extraction": harness.evidence_binding.model_reverified_after_extraction,
        "post_extraction_model_sha256": harness.evidence_binding.post_extraction_model_sha256,
        "source_vjp_evidence_grade": harness.evidence_grade,
        "source_vjp_scientific_use_authorized": harness.scientific_use_authorized,
        "source_vjp_thresholds_enabled": harness.vjp_validation_thresholds_enabled,
    }
    return competitors, margins, q_aggregate, captured_inputs, q8_store, harness_provenance


def _row_identity(
    *, run_id: str, competitor: int, layer: int | str, expert: int | str,
    route_weight: float | str, precision_stage: str, action_path: str = "not_applicable",
) -> dict[str, Any]:
    row = scientific_row_defaults()
    row.update(
        {
            "run_id": run_id,
            "split_or_diagnostic_status": "one_token_pre_gate_a_diagnostic",
            "sequence_id": SEQUENCE_ID,
            "token_position": TOKEN_POSITION,
            "candidate": CANDIDATE,
            "competitor": competitor,
            "evidence_grade": EVIDENCE_GRADE,
            "layer": layer,
            "expert": expert,
            "route_weight": route_weight,
            "precision_stage": precision_stage,
            "action_path": action_path,
            "complete_vocabulary_status": "incomplete_top_k_diagnostic",
            "gate_a_status": "incomplete_gate_a2_not_authorized",
            "vjp_authorization_status": "not_authorized_thresholds_incomplete",
            "held_out_status": "closed",
        }
    )
    return row


def _interaction_mapping(item: Any) -> Mapping[str, Any]:
    if hasattr(item, "__dataclass_fields__"):
        return asdict(item)
    if isinstance(item, Mapping):
        return item
    raise GeometryContractError("layer interaction record is not serializable")


def _serialize_evaluation(
    evaluation: GeometryEvaluation, *, run_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    diagnostic_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    projection_rows: list[dict[str, Any]] = []
    interaction_by_index = {
        int(_interaction_mapping(item)["competitor_index"]): _interaction_mapping(item)
        for item in evaluation.interactions
    }
    for index, competitor in enumerate(evaluation.competitors):
        for stage in DIRECTIONAL_STAGES:
            layer38 = evaluation.layer_geometries[38].contribution(stage)
            layer39 = evaluation.layer_geometries[39].contribution(stage)
            lower_first = np.nextafter(
                np.float64(evaluation.nominal_linearized_base_margins[index])
                + layer38.lower[index],
                -np.inf,
            )
            lower = float(
                np.nextafter(lower_first + layer39.lower[index], -np.inf)
            )
            upper_first = np.nextafter(
                np.float64(evaluation.nominal_linearized_base_margins[index])
                + layer38.upper[index],
                np.inf,
            )
            upper = float(
                np.nextafter(upper_first + layer39.upper[index], np.inf)
            )
            centre = float(
                evaluation.nominal_linearized_base_margins[index]
                + layer38.centre[index]
                + layer39.centre[index]
            )
            bytes_total = (
                layer38.logical_bytes_per_competitor
                + layer39.logical_bytes_per_competitor
            )
            diagnostic_rows.append(
                {
                    **_row_identity(
                        run_id=run_id,
                        competitor=competitor,
                        layer="joint_38_39",
                        expert="all_selected",
                        route_weight="applied_once_per_expert",
                        precision_stage=stage,
                    ),
                    "competitor_rank": index + 1,
                    "nominal_margin": float(evaluation.nominal_margins[index]),
                    "base_margin_status": "unavailable_no_sound_base_interval",
                    "nominal_linearized_base_margin": float(
                        evaluation.nominal_linearized_base_margins[index]
                    ),
                    "joint_centre": centre,
                    "joint_radius": max(centre - lower, upper - centre),
                    "joint_lower": lower,
                    "joint_upper": upper,
                    "nominal_clear": lower > 0.0,
                    "proof_decision_authorized": False,
                    "proof_bytes": bytes_total,
                    "macs": layer38.macs_per_competitor + layer39.macs_per_competitor,
                }
            )
        interaction = interaction_by_index[index]
        for layer in LAYERS:
            geometry = evaluation.layer_geometries[layer]
            captured = evaluation.captured_inputs[layer]
            for slot, expert_raw in enumerate(captured.routes):
                expert = int(expert_raw)
                for stage in DIRECTIONAL_STAGES:
                    contribution = geometry.contribution(stage)
                    layer_rows.append(
                        {
                            **_row_identity(
                                run_id=run_id,
                                competitor=competitor,
                                layer=layer,
                                expert=expert,
                                route_weight=float(captured.route_weights[slot]),
                                precision_stage=stage,
                            ),
                            "competitor_rank": index + 1,
                            "slot": slot,
                            "q_aggregate_sha256": _array_hash(
                                evaluation.q_aggregate[layer][index]
                            ),
                            "q_selected_sha256": _array_hash(
                                evaluation.q_selected[layer][index, slot]
                            ),
                            "captured_x_down_sha256": _array_hash(
                                captured.x_down[slot]
                            ),
                            "directional_row_sha256": _array_hash(
                                evaluation.residual_bindings[layer].exact_rows[index, slot]
                            ),
                            "layer_centre": float(contribution.centre[index]),
                            "layer_radius": float(contribution.radius[index]),
                            "layer_lower": float(contribution.lower[index]),
                            "layer_upper": float(contribution.upper[index]),
                            "exact_layer_contribution": float(
                                geometry.exact.exact_contribution[index]
                            ),
                            "exact_signed_sum": float(
                                interaction["signed_sum"]
                            ),
                            "absolute_sum_to_signed_sum_ratio": interaction.get(
                                "cancellation_ratio"
                            ),
                            "interaction": interaction.get("interaction"),
                            "route_weight_application_count": 1,
                            "x_down_source": "authenticated_capture_float32_materialized_selected_routed_swiglu",
                            "x_down_recomputed": False,
                        }
                    )
    for name, path in evaluation.action_paths.items():
        for step_index, snapshot in enumerate(path.snapshots):
            for competitor_index, competitor in enumerate(evaluation.competitors):
                action_rows.append(
                    {
                        **_row_identity(
                            run_id=run_id,
                            competitor=competitor,
                            layer=snapshot.layer,
                            expert="all_selected",
                            route_weight="applied_once_per_expert",
                            precision_stage=snapshot.stage,
                            action_path=name,
                        ),
                        "step_index": step_index,
                        "action": snapshot.action,
                        "active_before": competitor_index in snapshot.active_before,
                        "active_after": competitor_index in snapshot.active_after,
                        "newly_cleared": competitor_index in snapshot.newly_cleared,
                        "signed_centre": snapshot.signed_centre[competitor_index],
                        "nominal_margin_lower": snapshot.nominal_margin_lower[competitor_index],
                        "nominal_margin_upper": snapshot.nominal_margin_upper[competitor_index],
                        "remaining_uncertainty": snapshot.remaining_uncertainty[competitor_index],
                        "competitor_clearance": snapshot.competitor_clearance[competitor_index],
                        "incremental_bytes": snapshot.incremental_bytes,
                        "cumulative_bytes": snapshot.cumulative_bytes,
                        "incremental_macs": snapshot.incremental_macs,
                        "cumulative_macs": snapshot.cumulative_macs,
                        "proof_decision_authorized": False,
                    }
                )
    for layer in LAYERS:
        for record in evaluation.residual_bindings[layer].projection_records:
            projection_rows.append(
                {
                    **_row_identity(
                        run_id=run_id,
                        competitor="all",
                        layer=layer,
                        expert=int(record["expert"]),
                        route_weight=float(
                            evaluation.captured_inputs[layer].route_weights[
                                int(record["slot"])
                            ]
                        ),
                        precision_stage="exact_q8_base_residual_binding",
                    ),
                    **record,
                }
            )
    return diagnostic_rows, layer_rows, action_rows, projection_rows


def _fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    return fields


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    _require(bool(rows), f"refusing to write empty table {path.name}")
    write_csv(path, _fieldnames(rows), rows)


def run_pre_gate_a_diagnostic(
    *, run_id: str, competitor_limit: int = 32
) -> Mapping[str, Any]:
    """Run the genuine one-token diagnostic without scientific promotion."""

    _require(competitor_limit >= max(COMPETITOR_COUNTS), "competitor limit is too small")
    freeze, freeze_path, freeze_sha = _read_freeze()
    head = run_git("rev-parse", "HEAD").stdout.strip()
    _require(len(head) == 40, "checked-out implementation commit is missing")
    _require(
        run_git("merge-base", "--is-ancestor", RESOLVED_SOURCE_COMMIT, head, check=False).returncode == 0,
        "checked-out implementation is not a source-commit descendant",
    )
    competitors, margins, q_aggregate, captured, q8_store, harness = (
        _authenticate_and_extract(
            competitor_limit=competitor_limit, new_experiment_head=head
        )
    )
    evaluation = evaluate_authenticated_geometry(
        competitors=competitors,
        nominal_margins=margins,
        q_aggregate_by_layer=q_aggregate,
        captured_inputs=captured,
        q8_store=q8_store,
    )
    diagnostic_rows, layer_rows, action_rows, projection_rows = _serialize_evaluation(
        evaluation, run_id=run_id
    )
    run_dir = WORK_DIR / "runs" / "pre_gate_a_k2_diagnostic" / run_id
    scaffold_run(run_dir)
    for filename, rows in (
        ("pre_gate_a_k2_diagnostic.csv", diagnostic_rows),
        ("pre_gate_a_k2_layer_contributions.csv", layer_rows),
        ("k2_action_paths.csv", action_rows),
        ("projection_bindings.csv", projection_rows),
    ):
        _write_rows(run_dir / "tables" / filename, rows)
    _write_rows(WORK_DIR / "artifacts" / "pre_gate_a_k2_diagnostic.csv", diagnostic_rows)
    _write_rows(
        WORK_DIR / "artifacts" / "pre_gate_a_k2_layer_contributions.csv", layer_rows
    )

    baselines = derive_k2_baselines()
    count_summaries: list[dict[str, Any]] = []
    for count in COMPETITOR_COUNTS:
        subset = diagnostic_rows[: count * len(DIRECTIONAL_STAGES)]
        by_stage = {
            stage: [row for row in subset if row["precision_stage"] == stage]
            for stage in DIRECTIONAL_STAGES
        }
        for stage, rows in by_stage.items():
            nominal_clear = sum(bool(row["nominal_clear"]) for row in rows)
            proof_bytes = sum(int(row["proof_bytes"]) for row in rows)
            ratios = proof_ratios(
                proof_bytes,
                baselines[STAGE_SIX_BIT].logical_bytes,
                baselines[STAGE_Q8].logical_bytes,
            )
            count_summaries.append(
                {
                    "competitor_count": count,
                    "precision_stage": stage,
                    "nominally_clear": nominal_clear,
                    "nominal_clearance_fraction": nominal_clear / count,
                    "proof_bytes": proof_bytes,
                    **ratios,
                }
            )
    _write_rows(
        run_dir / "tables" / "precision_count_summary.csv", count_summaries
    )
    cheapest = evaluation.cheapest_path
    first = 0
    summary = {
        "schema": "rankbounds-k2-pre-gate-a-diagnostic-summary-v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "status": "completed_diagnostic_only",
        "evidence_grade": EVIDENCE_GRADE,
        "scientific_use_authorized": False,
        "certificate_authorized": False,
        "deployable": False,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": head,
        "gate_a1_freeze_path": str(freeze_path),
        "gate_a1_freeze_sha256": freeze_sha,
        "gate_a1_threshold_table_sha256": freeze["threshold_table_sha256"],
        "gate_a1_decision_was_not_used_by_geometry": True,
        "gate_a2_status": "not_authorized",
        "vjp_source_contract": harness,
        "candidate": CANDIDATE,
        "pinned_competitor": PINNED_COMPETITOR,
        "competitor_count": len(evaluation.competitors),
        "complete_vocabulary_status": "incomplete_top_k_diagnostic",
        "nominal_margin_candidate_vs_pinned_competitor": float(
            evaluation.nominal_margins[first]
        ),
        "layer38_exact_contribution": float(
            evaluation.layer_geometries[38].exact.exact_contribution[first]
        ),
        "layer39_exact_contribution": float(
            evaluation.layer_geometries[39].exact.exact_contribution[first]
        ),
        "signed_exact_sum": float(
            evaluation.layer_geometries[38].exact.exact_contribution[first]
            + evaluation.layer_geometries[39].exact.exact_contribution[first]
        ),
        "pinned_competitor_interaction": _interaction_mapping(
            evaluation.interactions[first]
        ),
        "count_summaries": count_summaries,
        "cheapest_diagnostic_action_path": asdict(cheapest),
        "base_only_clearance": "unavailable_no_sound_base_interval",
        "reconstruction_failures": evaluation.reconstruction_failures,
        "authentication_failures": 0,
        "nonfinite_count": evaluation.nonfinite_count,
        "held_out_opened": False,
    }
    provenance = {
        **summary,
        "schema": "rankbounds-k2-pre-gate-a-diagnostic-provenance-v1",
        "model_bytes": MODEL_BYTES,
        "model_stat": {
            "size": MODEL_PATH.stat().st_size,
            "mtime_ns": MODEL_PATH.stat().st_mtime_ns,
        },
        "captured_array_hashes": {
            str(layer): {
                "routes": captured[layer].route_hash,
                "route_weights": captured[layer].route_weight_hash,
                "x_down": captured[layer].x_down_hash,
                "q_aggregate": _array_hash(evaluation.q_aggregate[layer]),
                "q_selected": _array_hash(evaluation.q_selected[layer]),
            }
            for layer in LAYERS
        },
        "projection_binding_sha256": canonical_json_sha256(
            projection_rows
        ),
    }
    resolved = {
        "schema": "rankbounds-k2-pre-gate-a-diagnostic-config-v1",
        "run_id": run_id,
        "competitor_limit": competitor_limit,
        "candidate": CANDIDATE,
        "competitor_counts": list(COMPETITOR_COUNTS),
        "layers": list(LAYERS),
        "base_codec": BASE_CODEC,
        "evidence_grade": EVIDENCE_GRADE,
        "gate_a1_freeze_sha256": freeze_sha,
        "held_out": "closed",
    }
    write_json(run_dir / "resolved_config.json", resolved)
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "summary.json", summary)
    report = (
        "# PRE_GATE_A_DIAGNOSTIC K=2 signed geometry\n\n"
        "This run uses authenticated genuine inputs and the continuous F0 suffix "
        "VJP, but Gate A2 is not authorized. It is debugging/early go-no-go "
        "information only. It is not Grade A, B, B1, B2, or C; it is not a "
        "certificate and is not deployable.\n\n"
        f"Candidate {CANDIDATE} versus competitor {PINNED_COMPETITOR} nominal margin: "
        f"{summary['nominal_margin_candidate_vs_pinned_competitor']:.17g}.\n\n"
        f"Layer 38 exact signed contribution: {summary['layer38_exact_contribution']:.17g}.\n\n"
        f"Layer 39 exact signed contribution: {summary['layer39_exact_contribution']:.17g}.\n\n"
        f"Cheapest diagnostic action path: {cheapest.path_name} "
        f"({cheapest.total_bytes} bytes).\n\n"
        "Base-only clearance is unavailable because no sound base interval was constructed.\n"
    )
    write_text(run_dir / "REPORT.md", report)
    write_text(run_dir / "STATUS.md", "# Status\n\nCompleted as PRE_GATE_A_DIAGNOSTIC only. Held-out data remained closed.\n")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--competitor-limit", type=int, default=32)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Source VJP Git subprocesses inherit this process-local safe-directory
    # exception.  No global Git configuration is modified.
    os.environ["GIT_CONFIG_COUNT"] = "1"
    os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
    os.environ["GIT_CONFIG_VALUE_0"] = str(WORK_DIR.parents[1]).replace("\\", "/")
    summary = run_pre_gate_a_diagnostic(
        run_id=args.run_id, competitor_limit=args.competitor_limit
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
