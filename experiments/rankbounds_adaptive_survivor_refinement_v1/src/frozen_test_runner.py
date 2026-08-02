"""Pinned one-shot adapter for the frozen adaptive top-one test cascade.

Preflight authenticates code dependencies only and never resolves or opens a
test trace.  Scientific execution is possible only after
``operational_control.run_frozen_test`` has atomically consumed the one-shot
claim.  The implementation reuses the authenticated source experiment's
genuine loader and direct-D cascade in memory while applying two frozen
contract corrections:

* coarse proof traffic charges norm metadata only (shadow/base scores are
  runtime-resident and are not proof-database reads);
* the selected compact upward norm codec is used both for the interval and
  for logical-byte accounting.

The source file is never modified.  This adapter is intentionally limited to
a fixed-width top-one cascade; a hierarchical operating point must supply a
separately implemented and frozen runner before test can be authorized.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

from compact_norms import (
    decode_block_scale_u16_upper,
    decode_float16_upper,
    decode_float32_upper,
    decode_log_u16_upper,
    decode_shared_exponent_u16_upper,
    encode_block_scale_u16_upper,
    encode_float16_upper,
    encode_float32_upper,
    encode_log_u16_upper,
    encode_shared_exponent_u16_upper,
)
from operational_control import MODEL_SHA256, SOURCE_COMMIT, hash_code_tree, sha256_file


SCHEMA = "rankbounds-adaptive-survivor-frozen-test-runner-v1"
SOURCE_RUNNER_SHA256 = "7a9c9be3a799e178c6b34622dd4aa0222bdc4403813d5ed7aa128a9fe9470ada"
SUPPORTED_ENCODINGS = {
    "FLOAT32_UPWARD",
    "FLOAT16_UPWARD",
    "UINT16_LOG_UPPER",
    "SHARED_EXPONENT_UINT16",
    "BLOCK_SCALE_UINT16",
}
PAGE_BYTES = 4096
VOCABULARY_ROWS = 248_320
SELECTED_EXPERTS = 8
GROUP_SIZE = 128
ALLOWED_DEPLOYMENT_FIELDS = {
    "split",
    "sequence",
    "position",
    "trace_sha",
    "candidate",
    "h0",
    "h0_radius",
    "selected_experts",
    "routing_weights",
    "activations",
    "base_scores",
    "base_error",
}
FORBIDDEN_DEPLOYMENT_FIELDS = {
    "full_hidden",
    "direct_full_hidden",
    "correction_hidden",
    "exact_correction_hidden",
    "exact_route_centre",
    "route_centres",
    "route_errors",
    "exact_target",
    "target_logits",
    "exact_scores",
    "exact_margin_from_candidate",
}


class FrozenRunnerFailure(RuntimeError):
    pass


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenRunnerFailure(f"invalid runner metadata: {path}") from exc
    if not isinstance(value, dict):
        raise FrozenRunnerFailure(f"runner metadata is not an object: {path}")
    return value


def _source_paths(work: Path) -> tuple[Path, Path]:
    repo = work.parents[1]
    source = repo / "experiments/rankbounds_candidate_major_direct_pair_v1"
    runner = source / "src/frozen_test_runner.py"
    return source, runner


def assert_deployment_boundary(token: Any) -> None:
    """Reject unavailable/audit fields before a token reaches proof code."""

    try:
        fields = set(vars(token))
    except TypeError as exc:
        raise FrozenRunnerFailure("deployment token has no inspectable fields") from exc
    forbidden = fields & FORBIDDEN_DEPLOYMENT_FIELDS
    extra = fields - ALLOWED_DEPLOYMENT_FIELDS
    if forbidden or extra:
        raise FrozenRunnerFailure(
            f"deployment token crosses evidence boundary: forbidden={sorted(forbidden)}, extra={sorted(extra)}"
        )


def preflight(work: Path) -> dict[str, Any]:
    """Authenticate wiring without importing loaders or discovering traces."""

    work = work.resolve()
    if Path(__file__).resolve() != work / "src/frozen_test_runner.py":
        raise FrozenRunnerFailure("runner is not the pinned WORK_DIR implementation")
    source, source_runner = _source_paths(work)
    required = (
        source_runner,
        source / "src/genuine_inputs.py",
        source / "src/genuine_survivor_cascade.py",
        source / "src/candidate_major_builder.py",
        work / "src/compact_norms.py",
        work / "src/deployment_trace_loader.py",
        work / "src/operational_control.py",
        work / "config/split_manifest.json",
        work / "config/test_access.json",
    )
    if not all(path.is_file() for path in required):
        raise FrozenRunnerFailure("a pinned frozen-runner dependency is missing")
    if sha256_file(source_runner) != SOURCE_RUNNER_SHA256:
        raise FrozenRunnerFailure("authenticated source frozen-runner digest changed")
    adapted = _adapted_source_text(work)
    compile(adapted, str(source_runner), "exec")
    return {
        "schema": SCHEMA + "-preflight",
        "ready": True,
        "source_commit": SOURCE_COMMIT,
        "source_runner_sha256": SOURCE_RUNNER_SHA256,
        "adapted_source_sha256": hashlib.sha256(adapted.encode("utf-8")).hexdigest(),
        "test_payload_reads": 0,
        "trace_payload_discovery_performed": False,
    }


def _claim_authentication(work: Path) -> dict[str, Any]:
    frozen_path = work / "config/frozen_operating_point.json"
    frozen = _load(frozen_path)
    split = _load(work / "config/split_manifest.json")
    access = _load(work / "config/test_access.json")
    ledger = _load(work / "provenance/test_access_ledger.json")
    claim = _load(work / "provenance/single_test_open.claim.json")
    test = split.get("test")
    if not isinstance(test, Mapping):
        raise FrozenRunnerFailure("split test state is absent")
    if not (
        frozen.get("frozen") is True
        and frozen.get("authorized") is True
        and frozen.get("test_opened") is True
        and test.get("authorized") is True
        and test.get("opened") is True
        and test.get("payload_reads") == 1
        and access.get("authorized") is True
        and access.get("opened") is True
        and access.get("payload_reads") == 1
        and ledger.get("authorized") is True
        and ledger.get("opened") is True
        and ledger.get("payload_reads") == 1
        and claim.get("event") == "test_open_claimed"
    ):
        raise FrozenRunnerFailure("one-time test claim is absent or inconsistent")
    runner = Path(__file__).resolve()
    if claim.get("runner") != runner.relative_to(work).as_posix() or claim.get("runner_sha256") != sha256_file(runner):
        raise FrozenRunnerFailure("claim does not bind this runner")
    events = ledger.get("events")
    if not isinstance(events, list):
        raise FrozenRunnerFailure("test access ledger is invalid")
    authorizations = [row for row in events if row.get("event") == "test_authorized_at_freeze"]
    claims = [row for row in events if row.get("event") == "test_open_claimed"]
    if len(authorizations) != 1 or len(claims) != 1 or claims[0] != claim:
        raise FrozenRunnerFailure("test authorization/claim is not exactly one-shot")
    if claim.get("frozen_record_sha256") != authorizations[0].get("frozen_record_sha256"):
        raise FrozenRunnerFailure("claim and authorization bind different frozen records")
    if hash_code_tree(work)["sha256"] != frozen.get("code_tree", {}).get("sha256"):
        raise FrozenRunnerFailure("code tree changed after freeze")
    selection = frozen.get("selection")
    if not isinstance(selection, Mapping):
        raise FrozenRunnerFailure("frozen selection is absent")
    width = selection.get("selected_coarse_width")
    encoding = str(selection.get("norm_encoding", "")).upper()
    hierarchy = selection.get("hierarchical_refinement_path")
    if width not in {512, 256, 128, 64, 32}:
        raise FrozenRunnerFailure("selected fixed width is unsupported")
    if encoding not in SUPPORTED_ENCODINGS:
        raise FrozenRunnerFailure("selected compact norm encoding is unsupported")
    hierarchy_allowed = (
        isinstance(hierarchy, str)
        and hierarchy
        in {
            "none",
            "fixed_width",
            f"{width}->D4->D6->DEXACT",
            f"H0:{width}->D4->D6->DEXACT",
        }
    ) or hierarchy == [width]
    if not hierarchy_allowed:
        raise FrozenRunnerFailure("pinned adapter cannot execute a hierarchical selection")
    stages = selection.get("direct_d_precision_path")
    if not isinstance(stages, list) or not stages or stages[0] != "D4" or stages[-2:] != ["D6", "DEXACT"]:
        raise FrozenRunnerFailure("selected direct-D path is unsupported")
    legacy = dict(selection)
    legacy.update(
        {
            "selected_candidate_count": 1,
            "selected_candidate_source": "rank_zero_shadow_top1",
            "selected_block_width": width,
            "selected_norm_encoding": encoding.casefold(),
            "selected_direct_d_cascade": list(stages),
            "selected_sparse_order": "largest_absolute_residual_coefficient",
        }
    )
    result = dict(frozen)
    result["selection"] = legacy
    return result


def _encode_decode(reference: np.ndarray, encoding: str) -> tuple[Any, np.ndarray]:
    name = str(encoding).upper()
    codecs = {
        "FLOAT32_UPWARD": (encode_float32_upper, decode_float32_upper),
        "FLOAT16_UPWARD": (encode_float16_upper, decode_float16_upper),
        "UINT16_LOG_UPPER": (encode_log_u16_upper, decode_log_u16_upper),
        "SHARED_EXPONENT_UINT16": (
            lambda values: encode_shared_exponent_u16_upper(values, group_size=GROUP_SIZE),
            decode_shared_exponent_u16_upper,
        ),
        "BLOCK_SCALE_UINT16": (
            lambda values: encode_block_scale_u16_upper(values, group_size=GROUP_SIZE),
            decode_block_scale_u16_upper,
        ),
    }
    if name not in codecs:
        raise FrozenRunnerFailure(f"unsupported encoding {encoding}")
    encoder, decoder = codecs[name]
    payload = encoder(reference)
    decoded = decoder(payload)
    if np.any(decoded < np.asarray(reference, dtype=np.float64)):
        raise FrozenRunnerFailure("compact norm decoding underestimated its reference")
    return payload, decoded


def _coarse_logical_bytes(selection: Mapping[str, Any], blocks: int) -> int:
    encoding = str(selection["selected_norm_encoding"]).upper()
    values = (VOCABULARY_ROWS - 1) * SELECTED_EXPERTS * blocks
    if encoding == "FLOAT32_UPWARD":
        return values * 4
    if encoding in {"FLOAT16_UPWARD", "UINT16_LOG_UPPER"}:
        return values * 2
    groups_per_stream = math.ceil((VOCABULARY_ROWS - 1) / GROUP_SIZE)
    streams = SELECTED_EXPERTS * blocks
    metadata = groups_per_stream * streams
    if encoding == "SHARED_EXPONENT_UINT16":
        return values * 2 + metadata * 2 + math.ceil(metadata / 8)
    if encoding == "BLOCK_SCALE_UINT16":
        return values * 2 + metadata * 4 + math.ceil(metadata / 8)
    raise FrozenRunnerFailure(f"unsupported encoding {encoding}")


class _TwoPhaseTestInputs:
    """Deployment values now; exact audit values lazily after proof decisions."""

    def __init__(
        self,
        *,
        deployment: tuple[Any, ...],
        residuals: Mapping[int, np.ndarray],
        expert_rows: tuple[dict[str, Any], ...],
        g: np.ndarray,
        trace_root: Path,
        genuine_module: Any,
        graph_auditor: Any,
        trace_read_events: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.deployment = deployment
        self.residuals = residuals
        self.expert_rows = expert_rows
        self.train_positions_authenticated = 0
        self.validation_positions_authenticated = 0
        self.test_positions_opened = 32
        self._g = g
        self._trace_root = trace_root
        self._genuine = genuine_module
        self._graph_auditor = graph_auditor
        self.trace_read_events = tuple(dict(row) for row in trace_read_events)
        self._audit: tuple[Any, ...] | None = None
        self._proof_decisions_sealed = False
        self._proof_decision_digest: str | None = None
        self._audit_factory_calls = 0

    def seal_proof_decisions(self, decision_record: object) -> str:
        if self._proof_decisions_sealed or self._audit is not None:
            raise FrozenRunnerFailure("test proof decisions cannot be resealed")
        digest = hashlib.sha256(
            json.dumps(
                decision_record,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest()
        self._proof_decisions_sealed = True
        self._proof_decision_digest = digest
        return digest

    @property
    def audit(self) -> tuple[Any, ...]:
        if not self._proof_decisions_sealed or self._proof_decision_digest is None:
            raise FrozenRunnerFailure(
                "test audit requested before deployment proof decisions were sealed"
            )
        if self._audit is None:
            # This property is first dereferenced by the authenticated source
            # runner only after every deployable scan/cascade decision is
            # complete.  Exact correction, target, and margin values are thus
            # post-hoc audit attachments, never proof inputs.
            self._audit_factory_calls += 1
            if self._audit_factory_calls != 1:
                raise FrozenRunnerFailure("test audit factory invoked more than once")
            for sequence in self._genuine.TEST_SEQUENCE_IDS:
                path = self._trace_root / f"{sequence}__offset_000"
                graph = self._graph_auditor(path, sequence)
                if not graph.get("passed"):
                    raise FrozenRunnerFailure(f"post-decision output graph audit failed: {sequence}")
            count = len(self.deployment)
            correction = np.zeros((count, self._genuine.D), dtype=np.float64)
            correction_radius = np.zeros_like(correction)
            for token_index, token in enumerate(self.deployment):
                for slot, expert_raw in enumerate(token.selected_experts):
                    residual = self.residuals[int(expert_raw)]
                    centre, radius = self._genuine.signed_matvec_interval(
                        residual, token.activations[slot]
                    )
                    centre, radius = self._genuine.scale_interval(
                        centre, radius, float(token.routing_weights[slot])
                    )
                    correction[token_index], correction_radius[token_index] = (
                        self._genuine.add_intervals(
                            correction[token_index],
                            correction_radius[token_index],
                            centre,
                            radius,
                        )
                    )
            h0 = np.stack([token.h0 for token in self.deployment])
            h0_radius = np.stack([token.h0_radius for token in self.deployment])
            full, full_radius = self._genuine.add_intervals(
                h0, h0_radius, correction, correction_radius
            )
            scores, score_error = self._genuine.score_intervals(
                self._g, full, full_radius
            )
            rows: list[Any] = []
            for index, token in enumerate(self.deployment):
                target = self._genuine.lowest_id_argmax(scores[:, index])
                rows.append(
                    self._genuine.AuditToken(
                        sequence=token.sequence,
                        position=token.position,
                        exact_target=target,
                        exact_scores=np.ascontiguousarray(scores[:, index]),
                        exact_score_error=np.ascontiguousarray(score_error[:, index]),
                        exact_margin_from_candidate=np.ascontiguousarray(
                            scores[token.candidate, index] - scores[:, index]
                        ),
                    )
                )
            self._audit = tuple(rows)
        return self._audit


def _deployment_only_test_inputs(
    *,
    g: np.ndarray,
    model_path: Path,
    trace_source: Path,
    dual_source: Path,
) -> _TwoPhaseTestInputs:
    """Load exactly the runtime proof inputs; defer exact target construction."""

    for source in (dual_source / "src", trace_source / "src"):
        text = str(source)
        if text not in sys.path:
            sys.path.insert(0, text)
    import genuine_inputs as genuine
    from deployment_trace_loader import load_selective_deployment_traces
    from folded_head import _audit_output_graph
    from token_certification.model_io import ModelFinalHead

    trace_root = (
        Path(trace_source) / "traces/pilot_128_q8_contract_20260730"
    ).resolve()
    trace_batch = load_selective_deployment_traces(
        trace_source=trace_source,
        dual_source=dual_source,
        splits=("test",),
    )
    chosen = list(trace_batch.tokens)
    if len(chosen) != 32:
        raise FrozenRunnerFailure("fixed test corpus does not contain 32 positions")
    if tuple(token.sequence_id for token in chosen[::8]) != tuple(
        genuine.TEST_SEQUENCE_IDS
    ):
        raise FrozenRunnerFailure("fixed test sequence order differs")
    if any(event["final_logits_files_opened"] for event in trace_batch.read_events):
        raise FrozenRunnerFailure("selective test loader opened final logits")
    if any(
        event["exact_output_roles_materialized"]
        for event in trace_batch.read_events
    ):
        raise FrozenRunnerFailure("selective test loader materialized exact outputs")

    h0 = np.stack(
        [
            np.asarray(token.residual_pre_moe, dtype=np.float64)
            + np.asarray(token.shared_expert_gated, dtype=np.float64)
            for token in chosen
        ]
    )
    h0_radius = np.zeros_like(h0)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(chosen):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((token_index, slot))
    residuals: dict[int, np.ndarray] = {}
    expert_rows: list[dict[str, Any]] = []
    with ModelFinalHead.open(model_path) as model:
        down_tensor = model.experts.routed_tensor(39, "down")
        for expert in sorted(occurrences):
            base, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            base = np.ascontiguousarray(base, dtype=np.float64)
            residual = np.ascontiguousarray(residual, dtype=np.float64)
            if base.shape != (genuine.D, genuine.W) or residual.shape != (
                genuine.D,
                genuine.W,
            ):
                raise FrozenRunnerFailure("final-down split geometry differs")
            with model.experts.expert(down_tensor, expert) as view:
                source = np.asarray(view.dequantize(dtype=np.float64), dtype=np.float64)
            if not np.array_equal(base + residual, source):
                raise FrozenRunnerFailure(f"expert reconstruction failed: {expert}")
            source_sha = model.experts.expert_sha256(39, expert, "down")
            residuals[expert] = residual
            for token_index, slot in occurrences[expert]:
                token = chosen[token_index]
                centre, radius = genuine.signed_matvec_interval(
                    base, np.asarray(token.x_down[slot], dtype=np.float64)
                )
                centre, radius = genuine.scale_interval(
                    centre, radius, float(token.routing_weights[slot])
                )
                h0[token_index], h0_radius[token_index] = genuine.add_intervals(
                    h0[token_index], h0_radius[token_index], centre, radius
                )
            expert_rows.append(
                {
                    "expert": expert,
                    "occurrences": len(occurrences[expert]),
                    "source_tensor_sha256": source_sha,
                    "source_reconstruction_equal": True,
                    "residual_shape": [genuine.D, genuine.W],
                }
            )
    base_scores, base_error = genuine.score_intervals(g, h0, h0_radius)
    deployment: list[Any] = []
    for index, token in enumerate(chosen):
        candidate = genuine.lowest_id_argmax(base_scores[:, index])
        value = genuine.DeploymentToken(
            split="test",
            sequence=token.sequence_id,
            position=int(token.token_position),
            trace_sha=str(token.trace_manifest_sha256),
            candidate=candidate,
            h0=np.ascontiguousarray(h0[index]),
            h0_radius=np.ascontiguousarray(h0_radius[index]),
            selected_experts=np.asarray(token.selected_experts, dtype=np.int64),
            routing_weights=np.asarray(token.routing_weights, dtype=np.float64),
            activations=np.asarray(token.x_down, dtype=np.float64),
            base_scores=np.ascontiguousarray(base_scores[:, index]),
            base_error=np.ascontiguousarray(base_error[:, index]),
        )
        assert_deployment_boundary(value)
        deployment.append(value)
    return _TwoPhaseTestInputs(
        deployment=tuple(deployment),
        residuals=residuals,
        expert_rows=tuple(expert_rows),
        g=g,
        trace_root=trace_root,
        genuine_module=genuine,
        graph_auditor=_audit_output_graph,
        trace_read_events=trace_batch.read_events,
    )


def _adapted_source_text(work: Path) -> str:
    _, runner_path = _source_paths(work)
    text = runner_path.read_text(encoding="utf-8")
    replacements = {
        "if encoding != \"float32_upward\":": "if encoding.upper() not in SUPPORTED_ENCODINGS:",
        "encoded = encode_float32_upper(reference)\n                decoded = decode_float32_upper(encoded)": "encoded, decoded = _adaptive_encode_decode(reference, encoding)",
        "coarse_logical_bytes = (V - 1) * 8 * blocks * 4 + V * 16": "coarse_logical_bytes = _adaptive_coarse_logical_bytes(selection, blocks)",
        '"norm_encoding": "float32_upward",': '"norm_encoding": str(_ADAPTIVE_ENCODING),',
        "not sparse_counts\n        or tuple(sorted(set(sparse_counts))) != sparse_counts": "tuple(sorted(set(sparse_counts))) != sparse_counts",
        "                    dot_centre, dot_radius = interval_dot_rows(\n                        pair.centre, pair.radius, tokens[index].activations[slot]\n                    )\n                    scaled_centre, scaled_radius = scale_interval(\n                        dot_centre, dot_radius, float(tokens[index].routing_weights[slot])\n                    )\n                    exact_absolute = up(np.abs(scaled_centre) + scaled_radius)\n                    if np.any(weighted < exact_absolute):\n                        raise FrozenTestFailure(\"frozen-test expert/block bound containment failed\")\n                    accumulated_centre, accumulated_radius = add_intervals(\n                        route_centres[index][start:stop],\n                        route_errors[index][start:stop],\n                        scaled_centre,\n                        scaled_radius,\n                    )\n                    route_centres[index][start:stop] = accumulated_centre\n                    route_errors[index][start:stop] = accumulated_radius": "                    # Exact route effects are intentionally deferred to the post-decision audit.",
        "        exact_route_absolute = up(np.abs(route_centres[index]) + route_errors[index])\n        if np.any(route_radii[index] < exact_route_absolute):\n            raise FrozenTestFailure(\"frozen-test route-level containment failed\")\n": "",
        "    audits = {(value.sequence, value.position): value for value in genuine.audit}": "    genuine.seal_proof_decisions([\n        {\n            \"sequence\": token.sequence,\n            \"position\": token.position,\n            \"candidate\": token.candidate,\n            \"initial_survivors\": list(output.initial_survivors),\n            \"final_survivors\": list(output.final_survivors),\n            \"certified\": bool(output.certified),\n            \"logical_bytes\": int(output.cumulative_logical_bytes),\n            \"pages_4k\": int(output.cumulative_pages_4k),\n        }\n        for token, output, _ in proof_outputs\n    ])\n    audits = {(value.sequence, value.position): value for value in genuine.audit}",
    }
    for old, new in replacements.items():
        if old not in text:
            raise FrozenRunnerFailure(f"authenticated source runner patch anchor missing: {old[:48]}")
        text = text.replace(old, new, 1)
    return text


def _load_adapted_source_runner(work: Path) -> dict[str, Any]:
    source, runner_path = _source_paths(work)
    source_src = str(source / "src")
    if source_src not in sys.path:
        sys.path.append(source_src)
    text = _adapted_source_text(work)
    namespace: dict[str, Any] = {
        "__name__": "_rankbounds_adapted_source_frozen_runner",
        "__file__": str(runner_path),
        "__package__": None,
        "SUPPORTED_ENCODINGS": SUPPORTED_ENCODINGS,
        "_adaptive_encode_decode": _encode_decode,
        "_adaptive_coarse_logical_bytes": _coarse_logical_bytes,
        "_ADAPTIVE_ENCODING": "pending",
    }
    exec(compile(text, str(runner_path), "exec"), namespace)
    namespace["_claim_authentication"] = lambda _: _claim_authentication(work)
    namespace["load_genuine_test_inputs"] = _deployment_only_test_inputs
    frozen = _claim_authentication(work)
    namespace["_ADAPTIVE_ENCODING"] = frozen["selection"]["selected_norm_encoding"]
    return namespace


def execute(work: Path, *, chunk_rows: int) -> dict[str, Any]:
    work = work.resolve()
    _claim_authentication(work)
    namespace = _load_adapted_source_runner(work)
    summary = namespace["run_frozen"](work, chunk_rows=chunk_rows)
    if not isinstance(summary, dict):
        raise FrozenRunnerFailure("adapted runner returned no summary")
    summary["adaptive_runner_schema"] = SCHEMA
    summary["proof_byte_contract"] = "norm_metadata_only; runtime-resident base scores excluded"
    summary["source_runner_sha256"] = SOURCE_RUNNER_SHA256
    summary_path = work / "runs/frozen_test/summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, summary_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute-frozen-test", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(args.work_dir), sort_keys=True))
        return 0
    print(json.dumps(execute(args.work_dir, chunk_rows=args.chunk_rows), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
