"""Read-only authentication and trace adapters for the exact-row experiment.

The source trace is never hydrated, normalized, or rewritten in place.  Every
payload is authenticated against the externally recorded manifest before an
array is returned.  CPU array operations in this module are Grade-A/offline
diagnostics only; they are not part of the proposed deployment call graph.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common import (
    EXPECTED_MODEL_BYTES,
    EXPECTED_MODEL_SHA256,
    REPO_ROOT,
    SOURCE_COMMIT,
    WORK_DIR,
    make_run_directory,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_text,
)


SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_k2_signed_directional_v1"
TRACE_ROOT = (
    SOURCE_DIR
    / "traces"
    / "k2_smoke"
    / "replay-inputs-20260802-01"
    / "enabled"
)
TRACE_MANIFEST = TRACE_ROOT / "manifest.json"
EXPECTED_TRACE_MANIFEST_SHA256 = (
    "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
)
EXPECTED_GRAPH_SHA256 = (
    "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
)
EXPECTED_CAPTURE_MAP_SHA256 = (
    "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
)
EXPECTED_LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
REPLAY_RUN07 = SOURCE_DIR / "runs" / "k2_replay" / "genuine-20260802-07"
INSTRUMENTATION_RUN = (
    SOURCE_DIR / "runs" / "k2_smoke" / "replay-inputs-20260802-01"
)
LEGACY_CAPABILITY_MATRIX = SOURCE_DIR / "artifacts" / "trace_capability_matrix.csv"
LEGACY_CAPABILITY_AUDIT = SOURCE_DIR / "artifacts" / "trace_capability_audit.json"


class AuthenticationError(RuntimeError):
    """A declared immutable input failed a fail-closed authentication check."""


@dataclass(frozen=True)
class AuthenticatedTrace:
    root: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    tensor_records: tuple[Mapping[str, Any], ...]
    replay_input_records: tuple[Mapping[str, Any], ...]
    retained_records: tuple[Mapping[str, Any], ...]
    final_logit_records: tuple[Mapping[str, Any], ...]
    raw_files: Mapping[str, Mapping[str, Any]]
    authentication: Mapping[str, Any]

    def _record(self, records: Sequence[Mapping[str, Any]], key: str, value: Any) -> Mapping[str, Any]:
        matches = [record for record in records if record.get(key) == value]
        if len(matches) != 1:
            raise AuthenticationError(
                f"expected exactly one {key}={value!r} record, found {len(matches)}"
            )
        return matches[0]

    def tensor_record(self, ordinal: int) -> Mapping[str, Any]:
        return self._record(self.tensor_records, "callback_ask_ordinal", int(ordinal))

    def replay_input_record(self, semantic_role: str) -> Mapping[str, Any]:
        return self._record(self.replay_input_records, "semantic_role", semantic_role)

    def retained_record(self, semantic_role: str) -> Mapping[str, Any]:
        return self._record(self.retained_records, "semantic_role", semantic_role)

    def record_bytes(self, record: Mapping[str, Any]) -> bytes:
        relative = _safe_relative(record.get("payload_file"), what="payload file")
        if any(record is item for item in self.retained_records):
            relative = Path("retained_reference") / relative
        path = _regular_under(self.root / relative, self.root)
        offset = _nonnegative_int(record.get("payload_offset"), "payload offset")
        length = _nonnegative_int(record.get("payload_length"), "payload length")
        with path.open("rb", buffering=0) as handle:
            handle.seek(offset)
            payload = handle.read(length)
        if len(payload) != length:
            raise AuthenticationError(f"truncated payload span in {relative}")
        expected = _hex_sha256(record.get("payload_sha256"), "payload SHA-256")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise AuthenticationError(f"payload SHA-256 mismatch in {relative}")
        return payload

    def load_tensor(self, ordinal: int) -> np.ndarray:
        return _decode_record_array(self.tensor_record(ordinal), self.record_bytes(self.tensor_record(ordinal)))

    def load_replay_input(self, semantic_role: str) -> np.ndarray:
        record = self.replay_input_record(semantic_role)
        return _decode_record_array(record, self.record_bytes(record), source_fields=True)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuthenticationError(message)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AuthenticationError(f"{name} must be a nonnegative integer")
    return value


def _hex_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise AuthenticationError(f"{name} is not a SHA-256 hex string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise AuthenticationError(f"{name} is not hexadecimal") from exc
    return value.lower()


def _safe_relative(value: Any, *, what: str) -> Path:
    if not isinstance(value, str) or not value:
        raise AuthenticationError(f"{what} must be a nonempty relative path")
    candidate = Path(value.replace("\\", "/"))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise AuthenticationError(f"{what} escapes the immutable root: {value!r}")
    return candidate


def _is_reparse_point(path: Path) -> bool:
    stat = path.lstat()
    attributes = getattr(stat, "st_file_attributes", 0)
    reparse_flag = getattr(os, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _regular_under(path: Path, root: Path) -> Path:
    root_resolved = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise AuthenticationError(f"path escapes immutable root: {resolved}") from exc
    if not resolved.is_file() or path.is_symlink() or _is_reparse_point(path):
        raise AuthenticationError(f"expected non-reparse regular file: {path}")
    return resolved


def _read_json(path: Path, root: Path) -> dict[str, Any]:
    resolved = _regular_under(path, root)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuthenticationError(f"invalid UTF-8 JSON: {resolved}") from exc
    if not isinstance(value, dict):
        raise AuthenticationError(f"expected JSON object: {resolved}")
    return value


def _read_jsonl(path: Path, root: Path) -> tuple[Mapping[str, Any], ...]:
    resolved = _regular_under(path, root)
    records: list[Mapping[str, Any]] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise AuthenticationError(f"blank JSONL record at {resolved}:{line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuthenticationError(f"invalid JSONL at {resolved}:{line_number}") from exc
            if not isinstance(value, dict):
                raise AuthenticationError(f"non-object JSONL record at {resolved}:{line_number}")
            records.append(value)
    return tuple(records)


def _verify_manifest_files(root: Path, raw_files: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(raw_files, list) or not raw_files:
        raise AuthenticationError("manifest raw_files is empty")
    result: dict[str, Mapping[str, Any]] = {}
    identities: set[tuple[int, int]] = set()
    for entry in raw_files:
        if not isinstance(entry, dict):
            raise AuthenticationError("raw_files entry is not an object")
        relative = _safe_relative(entry.get("path"), what="raw_files path").as_posix()
        if relative in result:
            raise AuthenticationError(f"duplicate raw_files path: {relative}")
        path = _regular_under(root / relative, root)
        stat = path.stat()
        identity = (int(stat.st_dev), int(stat.st_ino))
        if identity in identities:
            raise AuthenticationError(f"raw_files aliases an earlier file: {relative}")
        identities.add(identity)
        expected_bytes = _nonnegative_int(entry.get("bytes"), f"raw_files bytes for {relative}")
        expected_sha = _hex_sha256(entry.get("sha256"), f"raw_files SHA-256 for {relative}")
        _require(stat.st_size == expected_bytes, f"raw file byte count mismatch: {relative}")
        _require(sha256_file(path) == expected_sha, f"raw file SHA-256 mismatch: {relative}")
        result[relative] = dict(entry)
    return result


def _verify_record_spans(
    root: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    expected_file: str,
    record_payload_file: str | None = None,
    exact_coverage: bool,
) -> dict[str, int]:
    payload_path = _regular_under(root / expected_file, root)
    spans: list[tuple[int, int]] = []
    total = 0
    with payload_path.open("rb", buffering=0) as handle:
        for record in records:
            declared_file = expected_file if record_payload_file is None else record_payload_file
            _require(record.get("payload_file") == declared_file, f"unexpected payload file in {expected_file} metadata")
            offset = _nonnegative_int(record.get("payload_offset"), "payload offset")
            length = _nonnegative_int(record.get("payload_length"), "payload length")
            end = offset + length
            _require(end <= payload_path.stat().st_size, f"out-of-bounds span in {expected_file}")
            handle.seek(offset)
            payload = handle.read(length)
            expected = _hex_sha256(record.get("payload_sha256"), "record payload SHA-256")
            _require(hashlib.sha256(payload).hexdigest() == expected, f"record payload SHA-256 mismatch in {expected_file}")
            spans.append((offset, end))
            total += length
    ordered = sorted(spans)
    for left, right in zip(ordered, ordered[1:]):
        _require(left[1] <= right[0], f"overlapping payload spans in {expected_file}")
    if exact_coverage:
        _require(bool(ordered), f"no payload spans in {expected_file}")
        _require(ordered[0][0] == 0, f"leading uncovered bytes in {expected_file}")
        _require(ordered[-1][1] == payload_path.stat().st_size, f"trailing uncovered bytes in {expected_file}")
        _require(all(a[1] == b[0] for a, b in zip(ordered, ordered[1:])), f"interior uncovered bytes in {expected_file}")
    return {"record_count": len(records), "payload_bytes": total}


_DTYPES: dict[str, np.dtype[Any]] = {
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
}


def _decode_record_array(
    record: Mapping[str, Any], payload: bytes, *, source_fields: bool = False
) -> np.ndarray:
    prefix = "source_" if source_fields else ""
    dtype_name = record.get(f"{prefix}dtype")
    if dtype_name not in _DTYPES:
        raise AuthenticationError(f"unsupported trace dtype: {dtype_name!r}")
    dtype = _DTYPES[str(dtype_name)]
    shape_value = record.get(f"{prefix}shape")
    strides_value = record.get(f"{prefix}byte_strides")
    if not isinstance(shape_value, list) or not shape_value:
        raise AuthenticationError("trace shape is absent")
    if not isinstance(strides_value, list) or len(strides_value) != len(shape_value):
        raise AuthenticationError("trace byte strides are absent or malformed")
    shape = tuple(_nonnegative_int(item, "shape extent") for item in shape_value)
    strides = tuple(_nonnegative_int(item, "byte stride") for item in strides_value)
    _require(all(item > 0 for item in shape), "zero-sized trace tensor is unsupported")
    maximum = dtype.itemsize + sum((extent - 1) * stride for extent, stride in zip(shape, strides))
    _require(maximum <= len(payload), "trace strides exceed authenticated payload span")
    # NumPy's last axis is GGML ne0, so both shape and strides are reversed.
    result = np.ndarray(
        shape=tuple(reversed(shape)),
        dtype=dtype,
        buffer=payload,
        strides=tuple(reversed(strides)),
    )
    return np.array(result, copy=True, order="C")


def authenticate_trace(trace_root: Path = TRACE_ROOT) -> AuthenticatedTrace:
    root = trace_root.resolve(strict=True)
    manifest_path = _regular_under(root / "manifest.json", root)
    manifest_sha = sha256_file(manifest_path)
    _require(manifest_sha == EXPECTED_TRACE_MANIFEST_SHA256, "capture manifest SHA-256 mismatch")
    manifest = _read_json(manifest_path, root)
    _require(manifest.get("format") == "llama-ranktrace-raw-v1", "capture format differs")
    _require(manifest.get("run_status") == "complete", "capture is incomplete")
    _require(manifest.get("callback_enabled") is True, "capture callback is not enabled")
    _require(manifest.get("model_sha256_verified_by_tool") is True, "model hash was not verified by capture tool")
    _require(manifest.get("observed_model_sha256") == EXPECTED_MODEL_SHA256, "capture model SHA-256 differs")
    _require(manifest.get("llama_cpp_commit") == EXPECTED_LLAMA_CPP_COMMIT, "llama.cpp commit differs")
    selection = manifest.get("capture_selection")
    _require(isinstance(selection, dict), "capture selection metadata is missing")
    _require(selection.get("graph_sha256") == EXPECTED_GRAPH_SHA256, "graph SHA-256 differs")
    _require(selection.get("capture_map_sha256") == EXPECTED_CAPTURE_MAP_SHA256, "capture-map SHA-256 differs")
    _require(selection.get("policy") == "ordinal_name_op_dtype_shape_strides_sources", "capture selection is not full-identity/ordinal qualified")
    _require(selection.get("name_only_selection") is False, "name-only tensor selection is forbidden")
    raw_files = _verify_manifest_files(root, manifest.get("raw_files"))
    tensors = _read_jsonl(root / "tensors.jsonl", root)
    replay_inputs = _read_jsonl(root / "replay_inputs.jsonl", root)
    retained = _read_jsonl(root / "retained_reference" / "tensors.jsonl", root)
    final_logits = _read_jsonl(root / "final_logits.jsonl", root)
    tensor_span = _verify_record_spans(root, tensors, expected_file="tensors.bin", exact_coverage=True)
    replay_span = _verify_record_spans(root, replay_inputs, expected_file="replay_inputs.bin", exact_coverage=True)
    retained_span = _verify_record_spans(
        root,
        retained,
        expected_file="retained_reference/tensors.bin",
        record_payload_file="tensors.bin",
        exact_coverage=True,
    )
    final_span = _verify_record_spans(root, final_logits, expected_file="final_logits.f32", exact_coverage=True)
    _require(tensor_span == {"record_count": 174, "payload_bytes": 21_111_260}, "callback tensor count/bytes differ")
    _require(replay_span == {"record_count": 5, "payload_bytes": 5_152}, "replay input count/bytes differ")
    _require(manifest.get("records_written") == 174, "manifest callback record count differs")
    _require(manifest.get("payload_bytes_written") == 21_111_260, "manifest callback payload bytes differ")
    replay_capture = manifest.get("replay_input_capture")
    _require(isinstance(replay_capture, dict), "replay-input capture metadata is missing")
    _require(replay_capture.get("record_count") == 5 and replay_capture.get("total_payload_bytes") == 5_152, "manifest replay-input count/bytes differ")
    expected_roles = {
        "rope_position_input",
        "k_cache_write_indices",
        "v_cache_write_indices",
        "attention_kq_mask",
        "context_length",
    }
    _require({str(item.get("semantic_role")) for item in replay_inputs} == expected_roles, "replay-input role set differs")
    ordinals = [item.get("callback_ask_ordinal") for item in tensors]
    _require(len(set(ordinals)) == len(ordinals), "callback ordinals are duplicated")
    queue = manifest.get("queue")
    retained_output = manifest.get("retained_output")
    _require(isinstance(queue, dict) and queue.get("dropped_record_count") == 0, "callback writer dropped records")
    _require(isinstance(retained_output, dict), "retained-output metadata is absent")
    retained_queue = retained_output.get("queue")
    _require(isinstance(retained_queue, dict) and retained_queue.get("dropped_record_count") == 0, "retained writer dropped records")
    arithmetic = manifest.get("q8_avx2_arithmetic_contract")
    _require(isinstance(arithmetic, dict), "Q8 arithmetic contract is absent")
    _require(arithmetic.get("status") == "enforced_and_verified", "Q8 arithmetic contract was not enforced")
    _require(arithmetic.get("dot_kernel") == "ggml_vec_dot_q8_0_q8_0 AVX2/FMA", "Q8 dot-kernel contract differs")
    floating = arithmetic.get("floating_point_environment")
    _require(isinstance(floating, dict), "floating-point environment is absent")
    _require(floating.get("rounding_mode") == "round_to_nearest_ties_to_even", "rounding mode differs")
    _require(floating.get("flush_to_zero") is False and floating.get("denormals_are_zero") is False, "FTZ/DAZ differs")
    authentication = {
        "schema": "rankbounds-gpu-exact-row-trace-authentication-v1",
        "status": "pass",
        "authenticated_utc": utc_now(),
        "trace_root": str(root),
        "manifest_sha256": manifest_sha,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "graph_sha256": EXPECTED_GRAPH_SHA256,
        "capture_map_sha256": EXPECTED_CAPTURE_MAP_SHA256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        "callback_tensor_records": tensor_span["record_count"],
        "callback_payload_bytes": tensor_span["payload_bytes"],
        "replay_input_records": replay_span["record_count"],
        "replay_input_payload_bytes": replay_span["payload_bytes"],
        "retained_records": retained_span["record_count"],
        "retained_payload_bytes": retained_span["payload_bytes"],
        "final_logit_records": final_span["record_count"],
        "final_logit_payload_bytes": final_span["payload_bytes"],
        "raw_files": {name: dict(value) for name, value in raw_files.items()},
        "dropped_records": 0,
        "scientific_payload_opened": True,
        "evidence_grade": "GRADE A — empirical_backend_diagnostic",
    }
    return AuthenticatedTrace(
        root=root,
        manifest=manifest,
        manifest_sha256=manifest_sha,
        tensor_records=tensors,
        replay_input_records=replay_inputs,
        retained_records=retained,
        final_logit_records=final_logits,
        raw_files=raw_files,
        authentication=authentication,
    )


def _raw_record_bytes(trace: AuthenticatedTrace, record: Mapping[str, Any]) -> bytes:
    return trace.record_bytes(record)


def verify_instrumentation_equivalence(trace: AuthenticatedTrace) -> dict[str, Any]:
    artifact_path = INSTRUMENTATION_RUN / "retained_equivalence" / "retained_output_equivalence.json"
    artifact = _read_json(artifact_path, SOURCE_DIR)
    _require(artifact.get("schema") == "rankbounds-retained-output-equivalence-v1", "instrumentation artifact schema differs")
    _require(artifact.get("status") == "pass" and artifact.get("comparison_count") == 15, "instrumentation comparison count/status differs")
    comparisons = artifact.get("comparisons")
    _require(isinstance(comparisons, list) and len(comparisons) == 15, "instrumentation comparisons are absent")
    for item in comparisons:
        _require(isinstance(item, dict), "instrumentation comparison is malformed")
        _require(item.get("exact_pass") is True and item.get("exact_match_fraction") == 1.0, "instrumentation comparison is not exact")
        _require(item.get("absolute_error_max") == 0.0, "instrumentation absolute error is nonzero")
        _require(item.get("relative_error_max") == 0.0, "instrumentation relative error is nonzero")
        _require(item.get("ulp_max") == 0, "instrumentation ULP error is nonzero")
    # Independently recompute every enabled retained-vs-callback comparison
    # directly from authenticated payload bytes (six boundaries).
    raw_recomputed: list[dict[str, Any]] = []
    for retained in trace.retained_records:
        role = str(retained.get("semantic_role"))
        matches = [item for item in trace.tensor_records if item.get("semantic_role") == role]
        _require(len(matches) == 1, f"retained role {role!r} does not have one callback copy")
        exact = _raw_record_bytes(trace, retained) == _raw_record_bytes(trace, matches[0])
        _require(exact, f"enabled retained/callback payload differs for {role}")
        raw_recomputed.append({"comparison": "enabled_retained_vs_enabled_callback", "semantic_role": role, "exact": True})
    final_direct = _raw_record_bytes(trace, trace.final_logit_records[0])
    retained_final = _raw_record_bytes(trace, trace.retained_record("final_logits"))
    _require(final_direct == retained_final, "enabled direct logits differ from retained logits")
    raw_recomputed.append({"comparison": "enabled_direct_vs_enabled_retained", "semantic_role": "final_logits", "exact": True})
    summary = _read_json(SOURCE_DIR / "runs" / "k2_smoke" / "retained-20260802-01" / "summary.json", SOURCE_DIR)
    status_text = _regular_under(SOURCE_DIR / "runs" / "k2_smoke" / "retained-20260802-01" / "STATUS.md", SOURCE_DIR).read_text(encoding="utf-8")
    _require(summary.get("exact_comparisons") == 15 and summary.get("required_comparisons") == 15, "paired instrumentation summary count differs")
    _require(summary.get("maximum_absolute_error") == 0.0 and summary.get("maximum_relative_error") == 0.0 and summary.get("maximum_ulp_error") == 0, "paired instrumentation summary errors are nonzero")
    _require(summary.get("dropped_records") == 0, "paired instrumentation summary reports drops")
    for marker in (
        "callback_disabled_root_dropped_records: 0",
        "callback_disabled_retained_dropped_records: 0",
        "callback_enabled_root_dropped_records: 0",
        "callback_enabled_retained_dropped_records: 0",
    ):
        _require(marker in status_text, f"missing paired writer-queue marker: {marker}")
    return {
        "schema": "rankbounds-gpu-exact-row-instrumentation-verification-v1",
        "status": "pass",
        "artifact_sha256": sha256_file(artifact_path),
        "comparison_count": 15,
        "exact_comparison_count": 15,
        "maximum_absolute_error": 0.0,
        "maximum_relative_error": 0.0,
        "maximum_ulp": 0,
        "dropped_records": 0,
        "raw_payload_comparisons_recomputed": len(raw_recomputed),
        "raw_payload_recomputed": raw_recomputed,
        "disabled_arm_raw_payloads_locally_available": False,
        "disabled_arm_verification": "authenticated source-run artifact and four queue records; raw disabled payloads are not present in this checkout",
        "evidence_boundary": "instrumentation equivalence only; not replay agreement",
    }


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> bool:
    a = np.ascontiguousarray(left)
    b = np.ascontiguousarray(right)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order="C") == b.tobytes(order="C")


def audit_backend_orders(trace: AuthenticatedTrace) -> dict[str, Any]:
    """Recompute captured FP32 elementwise/reduction nodes as a Grade-A audit."""

    layer_specs = {
        38: {
            "ids": 3656, "weights": 3661, "down": 3667, "weighted": 3668,
            "views": tuple(range(3669, 3677)), "adds": tuple(range(3677, 3684)),
            "shared": 3690, "moe": 3691, "residual": 3649, "hidden": 3692,
        },
        39: {
            "ids": 3736, "weights": 3741, "down": 3747, "weighted": 3748,
            "views": tuple(range(3749, 3757)), "adds": tuple(range(3757, 3764)),
            "shared": 3770, "moe": 3771, "residual": 3729, "hidden": 3772,
        },
    }
    rows: list[dict[str, Any]] = []
    all_pass = True
    for layer, spec in layer_specs.items():
        ids = trace.load_tensor(spec["ids"]).reshape(-1)
        weights = trace.load_tensor(spec["weights"]).reshape(-1)
        down = trace.load_tensor(spec["down"]).reshape(8, 2048)
        weighted = trace.load_tensor(spec["weighted"]).reshape(8, 2048)
        _require(ids.size == weights.size == 8 and down.shape == weighted.shape == (8, 2048), f"layer {layer} routed geometry differs")
        recomputed_weighted = np.multiply(down, weights[:, None], dtype=np.float32)
        multiply_exact = _bitwise_equal(recomputed_weighted, weighted)
        views = [trace.load_tensor(ordinal).reshape(-1) for ordinal in spec["views"]]
        views_exact = all(_bitwise_equal(view, weighted[slot]) for slot, view in enumerate(views))
        accumulator = np.add(views[0], views[1], dtype=np.float32)
        add_exact: list[bool] = [_bitwise_equal(accumulator, trace.load_tensor(spec["adds"][0]).reshape(-1))]
        for slot, ordinal in enumerate(spec["adds"][1:], start=2):
            accumulator = np.add(accumulator, views[slot], dtype=np.float32)
            add_exact.append(_bitwise_equal(accumulator, trace.load_tensor(ordinal).reshape(-1)))
        routed = trace.load_tensor(spec["adds"][-1]).reshape(-1)
        shared = trace.load_tensor(spec["shared"]).reshape(-1)
        moe = trace.load_tensor(spec["moe"]).reshape(-1)
        residual = trace.load_tensor(spec["residual"]).reshape(-1)
        hidden = trace.load_tensor(spec["hidden"]).reshape(-1)
        shared_add_exact = _bitwise_equal(np.add(routed, shared, dtype=np.float32), moe)
        residual_add_exact = _bitwise_equal(np.add(moe, residual, dtype=np.float32), hidden)
        layer_pass = multiply_exact and views_exact and all(add_exact) and shared_add_exact and residual_add_exact
        all_pass &= layer_pass
        rows.append({
            "layer": layer,
            "status": "pass" if layer_pass else "fail",
            "selected_expert_ids": [int(item) for item in ids],
            "routing_weights": [float(item) for item in weights],
            "route_multiply_exact": multiply_exact,
            "slot_views_exact": views_exact,
            "route_add_nodes_exact": int(sum(add_exact)),
            "route_add_nodes_required": 7,
            "route_reduction_exact": all(add_exact),
            "route_reduction_order": "left_fold_selected_slots_0_through_7",
            "shared_add_exact": shared_add_exact,
            "shared_add_order": "float32(routed_aggregate + shared_gated)",
            "residual_add_exact": residual_add_exact,
            "residual_add_order": "float32(moe_output + pre_moe_residual)",
            "target_stored_dtype": str(hidden.dtype),
            "hidden_coordinates": int(hidden.size),
            "evidence_grade": "GRADE A — empirical_backend_diagnostic",
            "cpu_reference_only": True,
        })
    return {
        "schema": "rankbounds-gpu-exact-row-backend-order-audit-v1",
        "status": "pass" if all_pass else "fail",
        "rows": rows,
        "no_cpu_runtime_claim": True,
        "evidence_boundary": "offline CPU reproduction of captured elementwise FP32 nodes only",
    }


_ROW_CAPABILITIES: tuple[tuple[str, str], ...] = (
    ("pre_down_residual_branch_z", "ordered components attn_residual and ffn_shexp_gated"),
    ("exact_down_input", "materialized ffn_moe_swiglu"),
    ("selected_expert_ids_and_order", "ffn_moe_topk"),
    ("routing_weights", "ffn_moe_weights_norm"),
    ("lowbit_base_output", "not present; W2/base is constructed by this experiment"),
    ("authoritative_q8_expert_down_output", "ffn_moe_down MUL_MAT_ID"),
    ("routed_down_aggregate", "ffn_moe_out"),
    ("post_residual_add_hidden_output", "l_out"),
    ("target_stored_dtype", "captured boundary dtype"),
    ("route_reduction_order", "seven authenticated FP32 ADD nodes"),
    ("residual_add_order", "routed+shared then pre-MoE residual"),
)


def build_trace_capability_matrix(trace: AuthenticatedTrace, order_audit: Mapping[str, Any], *, run_id: str) -> list[dict[str, Any]]:
    order_by_layer = {int(row["layer"]): row for row in order_audit.get("rows", [])}
    rows: list[dict[str, Any]] = []
    ordinals = {
        38: {"z": "3649;3690", "x": "3666", "ids": "3656", "weights": "3661", "down": "3667", "aggregate": "3683", "hidden": "3692"},
        39: {"z": "3729;3770", "x": "3746", "ids": "3736", "weights": "3741", "down": "3747", "aggregate": "3763", "hidden": "3772"},
    }
    for layer in (38, 39):
        order = order_by_layer[layer]
        expert_order = ";".join(str(item) for item in order["selected_expert_ids"])
        for capability, description in _ROW_CAPABILITIES:
            absent = capability == "lowbit_base_output"
            record_ordinals = {
                "pre_down_residual_branch_z": ordinals[layer]["z"],
                "exact_down_input": ordinals[layer]["x"],
                "selected_expert_ids_and_order": ordinals[layer]["ids"],
                "routing_weights": ordinals[layer]["weights"],
                "authoritative_q8_expert_down_output": ordinals[layer]["down"],
                "routed_down_aggregate": ordinals[layer]["aggregate"],
                "post_residual_add_hidden_output": ordinals[layer]["hidden"],
            }.get(capability, "")
            status = "absent" if absent else "present_authenticated"
            if capability in {"route_reduction_order", "residual_add_order"}:
                status = "present_exactly_reproduced" if order["status"] == "pass" else "present_but_order_audit_failed"
            rows.append({
                "schema": "rankbounds-gpu-exact-row-trace-capability-v1",
                "run_id": run_id,
                "source_commit": SOURCE_COMMIT,
                "model_sha": EXPECTED_MODEL_SHA256,
                "trace_sha": trace.manifest_sha256,
                "split": "smoke",
                "sequence": str(trace.manifest.get("sequence_id")),
                "token": 0,
                "layer": layer,
                "row": "",
                "selected_expert_set_order": expert_order,
                "evidence_grade": "GRADE A — empirical_backend_diagnostic",
                "sealing_location": "not_applicable",
                "block_width": "not_applicable",
                "norm_encoding": "not_applicable",
                "refinement_stage": "trace_inventory",
                "target_dtype": "float32",
                "ambiguity_status": "not_evaluated",
                "containment_status": "not_evaluated",
                "heldout_opened_status": "false",
                "trace_id": "replay-inputs-20260802-01",
                "capability": capability,
                "status": status,
                "authentication": "manifest_and_per_payload_sha256",
                "record_ordinals": record_ordinals,
                "description": description,
                "scientific_payload_opened": "true",
                "usable_for_local_down_smoke": "false" if absent else "true",
            })
    # Preserve the inherited 128-position capability inventory as a separate,
    # metadata-only corpus.  Its held-out/test metadata and all payloads remain
    # unopened here; no old source result is promoted.
    legacy_audit = _read_json(LEGACY_CAPABILITY_AUDIT, SOURCE_DIR)
    _require(legacy_audit.get("status") == "pass", "legacy capability audit is not authenticated/pass")
    with _regular_under(LEGACY_CAPABILITY_MATRIX, SOURCE_DIR).open("r", encoding="utf-8", newline="") as handle:
        legacy_rows = list(csv.DictReader(handle))
    for item in legacy_rows:
        layer = int(item["layer"])
        rows.append({
            "schema": "rankbounds-gpu-exact-row-trace-capability-v1",
            "run_id": run_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": EXPECTED_MODEL_SHA256,
            "trace_sha": str(legacy_audit.get("capture_set_sha256", "unavailable")),
            "split": "train+validation_metadata_only",
            "sequence": "legacy_16_sequence_128_position_corpus",
            "token": "aggregate",
            "layer": layer,
            "row": "",
            "selected_expert_set_order": "unavailable_not_opened",
            "evidence_grade": "metadata_inventory_only",
            "sealing_location": "not_applicable",
            "block_width": "not_applicable",
            "norm_encoding": "not_applicable",
            "refinement_stage": "trace_inventory",
            "target_dtype": "float32_metadata_declaration",
            "ambiguity_status": "not_evaluated",
            "containment_status": "not_evaluated",
            "heldout_opened_status": "false",
            "trace_id": "pilot_128_q8_contract_20260730",
            "capability": f"legacy_{item['capability']}",
            "status": item["status"],
            "authentication": "reused_source_metadata_audit_not_promoted",
            "record_ordinals": item.get("captured_tensor_names", ""),
            "description": item.get("reason", ""),
            "scientific_payload_opened": "false",
            "usable_for_local_down_smoke": "false",
        })
    return rows


CAPABILITY_FIELDS = [
    "schema", "run_id", "source_commit", "model_sha", "trace_sha", "split",
    "sequence", "token", "layer", "row", "selected_expert_set_order",
    "evidence_grade", "sealing_location", "block_width", "norm_encoding",
    "refinement_stage", "target_dtype", "ambiguity_status", "containment_status",
    "heldout_opened_status", "trace_id", "capability", "status", "authentication",
    "record_ordinals", "description", "scientific_payload_opened",
    "usable_for_local_down_smoke",
]


def write_trace_capability_run(run_id: str = "trace-capability-20260802-01") -> dict[str, Any]:
    trace = authenticate_trace()
    instrumentation = verify_instrumentation_equivalence(trace)
    order = audit_backend_orders(trace)
    run_dir = make_run_directory("trace_capability", run_id)
    rows = build_trace_capability_matrix(trace, order, run_id=run_id)
    write_csv(run_dir / "tables" / "trace_capability_matrix.csv", CAPABILITY_FIELDS, rows)
    write_csv(WORK_DIR / "artifacts" / "trace_capability_matrix.csv", CAPABILITY_FIELDS, rows)
    write_json(run_dir / "tables" / "trace_authentication.json", trace.authentication)
    write_json(run_dir / "tables" / "instrumentation_verification.json", instrumentation)
    write_json(run_dir / "tables" / "backend_order_audit.json", order)
    resolved = {
        "schema": "rankbounds-gpu-exact-row-trace-capability-config-v1",
        "run_id": run_id,
        "trace_root": str(TRACE_ROOT),
        "trace_manifest_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
        "open_legacy_payloads": False,
        "open_heldout": False,
    }
    summary = {
        "schema": "rankbounds-gpu-exact-row-trace-capability-summary-v1",
        "run_id": run_id,
        "status": "pass" if order["status"] == instrumentation["status"] == "pass" else "fail",
        "trace_manifest_sha256": trace.manifest_sha256,
        "callback_tensor_records": 174,
        "callback_payload_bytes": 21_111_260,
        "replay_input_records": 5,
        "replay_input_payload_bytes": 5_152,
        "instrumentation_comparisons": 15,
        "backend_order_audit": order["status"],
        "smoke_layers_with_local_down_inputs": [38, 39],
        "legacy_corpus_policy": "metadata_only_not_promoted",
        "heldout_opened": False,
        "matrix_rows": len(rows),
    }
    write_json(run_dir / "resolved_config.json", resolved)
    write_json(run_dir / "provenance.json", {
        "schema": "rankbounds-gpu-exact-row-trace-capability-provenance-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": trace.manifest_sha256,
        "trace_authentication_sha256": hashlib.sha256(json.dumps(trace.authentication, sort_keys=True).encode()).hexdigest(),
        "heldout_opened": False,
    })
    write_json(run_dir / "summary.json", summary)
    write_text(run_dir / "STATUS.md", f"# Status\n\nTrace capability audit: **{summary['status'].upper()}**.\n\nHeld-out opened: false.\n")
    write_text(run_dir / "REPORT.md", (
        "# Trace capability audit\n\n"
        "The authenticated smoke trace contains complete local routed-DOWN boundaries for layers 38 and 39. "
        "Its resident low-bit/base output is absent because that representation belongs to this experiment. "
        "The inherited 128-position corpus is inventoried from authenticated metadata only and is not promoted.\n"
    ))
    write_json(run_dir / "checkpoints" / "complete.json", {"status": summary["status"], "completed_utc": utc_now()})
    return summary


def verify_model(model_path: Path) -> dict[str, Any]:
    path = model_path.resolve(strict=True)
    if not path.is_file() or path.is_symlink() or _is_reparse_point(model_path):
        raise AuthenticationError("model must be a regular non-reparse file")
    size = path.stat().st_size
    digest = sha256_file(path)
    _require(size == EXPECTED_MODEL_BYTES, f"model byte count differs: {size}")
    _require(digest == EXPECTED_MODEL_SHA256, f"model SHA-256 differs: {digest}")
    return {
        "schema": "rankbounds-gpu-exact-row-model-verification-v1",
        "status": "pass",
        "path": str(path),
        "bytes": size,
        "sha256": digest,
        "opened_read_only": True,
        "verified_utc": utc_now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify-trace", "audit-orders", "audit-capability", "verify-model"))
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf")
    parser.add_argument("--run-id", default="trace-capability-20260802-01")
    parser.add_argument(
        "--verification-phase",
        choices=("initial", "after"),
        default="initial",
        help="write the immutable-input verification to the initial or final provenance filename",
    )
    arguments = parser.parse_args()
    verification_suffix = "_after" if arguments.verification_phase == "after" else ""
    if arguments.action == "verify-model":
        result = verify_model(arguments.model)
        write_json(WORK_DIR / "provenance" / f"model_verification{verification_suffix}.json", result)
    elif arguments.action == "audit-capability":
        result = write_trace_capability_run(arguments.run_id)
    else:
        trace = authenticate_trace()
        if arguments.action == "audit-orders":
            result = audit_backend_orders(trace)
        else:
            result = dict(trace.authentication)
            result["instrumentation"] = verify_instrumentation_equivalence(trace)
        write_json(WORK_DIR / "provenance" / f"trace_verification{verification_suffix}.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
