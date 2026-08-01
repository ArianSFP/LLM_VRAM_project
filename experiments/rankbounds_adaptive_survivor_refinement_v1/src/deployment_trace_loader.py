"""Selective authenticated trace loading for deployable proof inputs.

The source trace reader also opens ``final_logits`` and materializes exact
down/aggregate/final-hidden tensors.  Those values are legitimate post-hoc
audit evidence but are not deployment inputs.  This module authenticates the
same raw capture while decoding only the five fields needed by the proof:

* selected expert IDs;
* routing weights;
* materialized down inputs ``x_e``;
* final pre-MoE residual;
* shared-expert gated residual.

In particular, it never opens ``final_logits.f32`` or
``final_logits.jsonl``.  It also does not call the source all-record raw
loader: that helper eagerly reads every payload in ``tensors.bin``.  Instead
this module authenticates the manifest and complete metadata index, then
seeks, reads, and verifies only explicitly allowed payload byte ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np


DEPLOYMENT_ROLES = frozenset(
    {
        "x_down",
        "selected_experts",
        "routing_weights",
        "final_residual_pre_moe",
        "shared_expert_gated",
    }
)
FORBIDDEN_AUDIT_ROLES = frozenset(
    {
        "down_reference",
        "aggregate_reference",
        "final_ffn_output",
        "final_residual_exact",
        "final_normalized_exact",
        "router_logits",
        "final_logits",
    }
)


class SelectiveTraceError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeploymentTrace:
    split: str
    sequence_id: str
    token_position: int
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    x_down: np.ndarray
    residual_pre_moe: np.ndarray
    shared_expert_gated: np.ndarray
    trace_manifest_sha256: str
    trace_payload_sha256: str


@dataclass(frozen=True)
class SelectiveTraceBatch:
    tokens: tuple[DeploymentTrace, ...]
    read_events: tuple[dict[str, Any], ...]


def _source_imports(trace_source: Path, dual_source: Path) -> dict[str, Any]:
    for source in (Path(dual_source) / "src", Path(trace_source) / "src"):
        text = str(source.resolve())
        if text not in sys.path:
            sys.path.insert(0, text)
    from folded_head import (  # type: ignore
        SEQUENCE_ALLOWLIST,
        TRACE_CORPUS_NAME,
        allowed_trace_paths,
    )
    from rankbounds_nvme.raw_capture import (  # type: ignore
        PINNED_LLAMA_COMMIT,
        RAW_FORMAT,
        RawTensorRecord,
        semantic_array,
    )
    from rankbounds_nvme.trace_v2 import (  # type: ignore
        AUTHORITATIVE_MODEL_SHA256,
        QWEN_GEOMETRY,
    )
    from token_certification.traces import (  # type: ignore
        _canonical_role,
        _vector_from_record,
    )
    return {
        "SEQUENCE_ALLOWLIST": SEQUENCE_ALLOWLIST,
        "TRACE_CORPUS_NAME": TRACE_CORPUS_NAME,
        "allowed_trace_paths": allowed_trace_paths,
        "PINNED_LLAMA_COMMIT": PINNED_LLAMA_COMMIT,
        "RAW_FORMAT": RAW_FORMAT,
        "RawTensorRecord": RawTensorRecord,
        "semantic_array": semantic_array,
        "AUTHORITATIVE_MODEL_SHA256": AUTHORITATIVE_MODEL_SHA256,
        "QWEN_GEOMETRY": QWEN_GEOMETRY,
        "canonical_role": _canonical_role,
        "vector_from_record": _vector_from_record,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _declared_output(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    outputs = manifest.get("output_files")
    entry: object | None = None
    if isinstance(outputs, dict):
        entry = outputs.get(name)
    if entry is None:
        raw_files = manifest.get("raw_files")
        matches = [
            value
            for value in raw_files or ()
            if isinstance(value, dict) and value.get("path") == name
        ]
        if len(matches) == 1:
            entry = matches[0]
    if not isinstance(entry, dict):
        raise SelectiveTraceError(f"manifest lacks output declaration {name}")
    return dict(entry)


def _selective_raw_records(
    path: Path, api: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Authenticate the index, then read/hash allowed tensor intervals only."""

    manifest_path = path / "manifest.json"
    metadata_path = path / "tensors.jsonl"
    payload_path = path / "tensors.bin"
    for value in (manifest_path, metadata_path, payload_path):
        if not value.is_file():
            raise FileNotFoundError(value)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise SelectiveTraceError("raw manifest root is not an object")
    if manifest.get("format") != api["RAW_FORMAT"] or manifest.get("mode") != "capture":
        raise SelectiveTraceError("raw capture format/mode differs")
    if manifest.get("scientific_trace_format") is not False:
        raise SelectiveTraceError("raw intermediate claims scientific status")
    if str(manifest.get("llama_cpp_commit")) != api["PINNED_LLAMA_COMMIT"]:
        raise SelectiveTraceError("raw capture llama.cpp commit differs")
    expected_model = str(api["AUTHORITATIVE_MODEL_SHA256"]).lower()
    if str(manifest.get("expected_model_sha256", "")).lower() != expected_model:
        raise SelectiveTraceError("raw capture expected model differs")
    if str(manifest.get("observed_model_sha256", "")).lower() != expected_model:
        raise SelectiveTraceError("raw capture observed model differs")
    if manifest.get("model_sha256_verified_by_tool") is not True:
        raise SelectiveTraceError("capture tool did not verify model SHA")
    if manifest.get("model_open_policy") != {
        "read_only": True,
        "mmap": True,
        "mlock": False,
    }:
        raise SelectiveTraceError("raw capture model-open policy differs")
    execution = manifest.get("execution")
    if not isinstance(execution, dict) or not (
        execution.get("teacher_forced") is True
        and execution.get("free_generation") is False
        and execution.get("warmup") is False
        and int(execution.get("n_batch", 0)) == 1
        and int(execution.get("n_ubatch", 0)) == 1
    ):
        raise SelectiveTraceError("raw capture execution policy differs")
    queue = manifest.get("queue")
    if not isinstance(queue, dict) or int(queue.get("dropped_record_count", -1)) != 0:
        raise SelectiveTraceError("raw capture dropped records")

    metadata_decl = _declared_output(manifest, "tensors.jsonl")
    payload_decl = _declared_output(manifest, "tensors.bin")
    metadata_size = metadata_path.stat().st_size
    payload_size = payload_path.stat().st_size
    metadata_sha = _sha256_file(metadata_path)
    if (
        int(metadata_decl.get("bytes", -1)) != metadata_size
        or str(metadata_decl.get("sha256", "")).lower() != metadata_sha
    ):
        raise SelectiveTraceError("raw tensor metadata declaration differs")
    # Deliberately validate only the declared byte size for tensors.bin here.
    # Hashing the whole file would read forbidden exact-output payload ranges.
    if int(payload_decl.get("bytes", -1)) != payload_size:
        raise SelectiveTraceError("raw tensor payload byte size differs")

    entries: list[dict[str, Any]] = []
    intervals: set[tuple[int, int]] = set()
    total_declared_payload = 0
    with metadata_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SelectiveTraceError(
                    f"invalid tensor metadata line {line_number}"
                ) from exc
            if not isinstance(entry, dict):
                raise SelectiveTraceError("tensor metadata entry is not an object")
            offset = int(entry.get("payload_offset", -1))
            length = int(entry.get("payload_length", -1))
            if offset < 0 or length < 0 or offset + length > payload_size:
                raise SelectiveTraceError("tensor payload bounds differ")
            interval = (offset, length)
            if interval in intervals:
                raise SelectiveTraceError("duplicate tensor payload interval")
            intervals.add(interval)
            total_declared_payload += length
            entries.append(entry)
    if len(entries) != int(manifest.get("records_written", -1)):
        raise SelectiveTraceError("tensor metadata record count differs")
    if total_declared_payload != int(manifest.get("payload_bytes_written", -1)):
        raise SelectiveTraceError("tensor metadata payload-byte total differs")

    selected_entries: list[tuple[dict[str, Any], str]] = []
    audit_roles_present: set[str] = set()
    empty_payload = b""
    for entry in entries:
        shell = api["RawTensorRecord"](entry, empty_payload)
        role = str(api["canonical_role"](shell))
        layer = shell.layer
        if layer is not None and int(layer) != 39:
            continue
        if role in FORBIDDEN_AUDIT_ROLES:
            audit_roles_present.add(role)
            continue
        if role in DEPLOYMENT_ROLES:
            selected_entries.append((entry, role))

    records: list[Any] = []
    read_ranges: list[dict[str, Any]] = []
    with payload_path.open("rb", buffering=0) as binary:
        for entry, role in selected_entries:
            offset = int(entry["payload_offset"])
            length = int(entry["payload_length"])
            binary.seek(offset)
            payload = binary.read(length)
            if len(payload) != length:
                raise SelectiveTraceError("short selective tensor payload read")
            observed = hashlib.sha256(payload).hexdigest()
            declared = str(entry.get("payload_sha256", "")).lower()
            if observed != declared:
                raise SelectiveTraceError("selected tensor payload hash differs")
            records.append(api["RawTensorRecord"](entry, payload))
            read_ranges.append(
                {
                    "offset": offset,
                    "length": length,
                    "sha256": observed,
                    "role": role,
                    "token_position": int(entry["token_position"]),
                }
            )
    selected_bytes = sum(int(row["length"]) for row in read_ranges)
    state = {
        "manifest": manifest,
        "manifest_sha256": _sha256_file(manifest_path),
        "metadata_sha256": metadata_sha,
        "payload_sha256_declared_not_observed": str(payload_decl.get("sha256", "")).lower(),
        "payload_size_bytes": payload_size,
        "selected_payload_bytes_read": selected_bytes,
        "unselected_payload_bytes_not_read": payload_size - selected_bytes,
        "selected_payload_ranges": tuple(read_ranges),
        "audit_roles_present_but_not_read": tuple(sorted(audit_roles_present)),
        "final_logits_files_opened": False,
    }
    return tuple(records), state


def _load_directory(
    *,
    path: Path,
    split: str,
    expected_sequence: str,
    api: dict[str, Any],
) -> tuple[tuple[DeploymentTrace, ...], dict[str, Any]]:
    raw_records, raw_state = _selective_raw_records(path, api)
    grouped: dict[int, dict[str, Any]] = {}
    decoded_roles: list[str] = []
    for record in raw_records:
        role = str(api["canonical_role"](record))
        layer = record.layer
        if layer is not None and int(layer) != 39:
            continue
        if role in FORBIDDEN_AUDIT_ROLES:
            raise SelectiveTraceError("forbidden audit payload reached selective decoder")
        if role not in DEPLOYMENT_ROLES:
            continue
        bucket = grouped.setdefault(int(record.token_position), {})
        if role in bucket:
            raise SelectiveTraceError(
                f"duplicate deployment role {role} for {expected_sequence}:{record.token_position}"
            )
        bucket[role] = record

    if sorted(grouped) != list(range(8)):
        raise SelectiveTraceError(
            f"deployment token positions differ for {expected_sequence}: {sorted(grouped)}"
        )
    tokens: list[DeploymentTrace] = []
    for position in range(8):
        roles = grouped[position]
        missing = DEPLOYMENT_ROLES - roles.keys()
        if missing:
            raise SelectiveTraceError(
                f"deployment roles missing for {expected_sequence}:{position}: {sorted(missing)}"
            )
        exemplar = roles["x_down"].metadata
        if str(exemplar.get("sequence_id")) != expected_sequence:
            raise SelectiveTraceError("trace sequence identity differs")
        x_down = np.asarray(
            api["semantic_array"](
                roles["x_down"], geometry=api["QWEN_GEOMETRY"]
            ),
            dtype=np.float64,
        )
        selected = np.asarray(
            api["semantic_array"](
                roles["selected_experts"], geometry=api["QWEN_GEOMETRY"]
            ),
            dtype=np.int64,
        )
        routing = np.asarray(
            api["semantic_array"](
                roles["routing_weights"], geometry=api["QWEN_GEOMETRY"]
            ),
            dtype=np.float64,
        )
        residual = np.asarray(
            api["vector_from_record"](roles["final_residual_pre_moe"], 2048),
            dtype=np.float64,
        )
        shared = np.asarray(
            api["vector_from_record"](roles["shared_expert_gated"], 2048),
            dtype=np.float64,
        )
        decoded_roles.extend(sorted(DEPLOYMENT_ROLES))
        if (
            x_down.shape != (8, 512)
            or selected.shape != (8,)
            or routing.shape != (8,)
            or residual.shape != (2048,)
            or shared.shape != (2048,)
        ):
            raise SelectiveTraceError("deployment trace geometry differs")
        if (
            not np.all(np.isfinite(x_down))
            or not np.all(np.isfinite(routing))
            or not np.all(np.isfinite(residual))
            or not np.all(np.isfinite(shared))
            or np.any(selected < 0)
            or np.any(selected >= 256)
            or np.unique(selected).size != 8
            or np.any(routing < 0.0)
            or float(np.sum(routing, dtype=np.float64)) <= 0.0
        ):
            raise SelectiveTraceError("deployment trace values violate contract")
        tokens.append(
            DeploymentTrace(
                split=split,
                sequence_id=expected_sequence,
                token_position=position,
                selected_experts=np.ascontiguousarray(selected),
                routing_weights=np.ascontiguousarray(routing),
                x_down=np.ascontiguousarray(x_down),
                residual_pre_moe=np.ascontiguousarray(residual),
                shared_expert_gated=np.ascontiguousarray(shared),
                trace_manifest_sha256=str(raw_state["manifest_sha256"]),
                trace_payload_sha256=str(
                    raw_state["payload_sha256_declared_not_observed"]
                ),
            )
        )

    decoded_set = set(decoded_roles)
    if decoded_set != set(DEPLOYMENT_ROLES) or decoded_set & FORBIDDEN_AUDIT_ROLES:
        raise SelectiveTraceError("selective trace decoder crossed evidence boundary")
    logits_paths = (path / "final_logits.f32", path / "final_logits.jsonl")
    event = {
        "split": split,
        "sequence": expected_sequence,
        "trace_directory": str(path.resolve()),
        "raw_container_files_opened": "manifest.json;tensors.jsonl;tensors.bin(selective ranges only)",
        "selected_payload_bytes_read": raw_state["selected_payload_bytes_read"],
        "unselected_payload_bytes_not_read": raw_state[
            "unselected_payload_bytes_not_read"
        ],
        "selected_payload_range_count": len(raw_state["selected_payload_ranges"]),
        "selected_payload_ranges_sha256": hashlib.sha256(
            json.dumps(
                raw_state["selected_payload_ranges"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest(),
        "decoded_roles": ";".join(sorted(decoded_set)),
        "audit_roles_present_but_not_decoded": ";".join(
            raw_state["audit_roles_present_but_not_read"]
        ),
        "final_logits_files_exist": any(value.exists() for value in logits_paths),
        "final_logits_files_opened": raw_state["final_logits_files_opened"],
        "exact_output_roles_materialized": False,
        "target_constructed": False,
        "test_payload": split == "test",
        "containment_status": "evidence_boundary_preserved",
    }
    return tuple(tokens), event


def load_selective_deployment_traces(
    *,
    trace_source: Path,
    dual_source: Path,
    splits: Iterable[str],
) -> SelectiveTraceBatch:
    api = _source_imports(Path(trace_source), Path(dual_source))
    requested = tuple(str(value) for value in splits)
    if not requested or len(set(requested)) != len(requested):
        raise SelectiveTraceError("deployment split request is empty or duplicated")
    if any(split not in {"train", "validation", "test"} for split in requested):
        raise SelectiveTraceError("unsupported deployment split")
    trace_root = (
        Path(trace_source) / "traces" / str(api["TRACE_CORPUS_NAME"])
    ).resolve()
    tokens: list[DeploymentTrace] = []
    events: list[dict[str, Any]] = []
    for split in requested:
        if split == "test":
            # Test access must be explicitly requested by the frozen runner;
            # never enumerate it and never route through the train/validation
            # helper whose contract excludes test.
            expected_sequences = (
                "code_test_01",
                "technical_test_01",
                "dialogue_test_01",
                "long_context_test_01",
            )
            paths = tuple(
                (trace_root / f"{sequence}__offset_000").resolve()
                for sequence in expected_sequences
            )
            if any(path.parent != trace_root or not path.is_dir() for path in paths):
                raise SelectiveTraceError("fixed test trace path differs")
        else:
            expected_sequences = tuple(api["SEQUENCE_ALLOWLIST"][split])
            paths = tuple(api["allowed_trace_paths"](trace_root, split))
        for expected_sequence, path in zip(expected_sequences, paths, strict=True):
            loaded, event = _load_directory(
                path=path,
                split=split,
                expected_sequence=str(expected_sequence),
                api=api,
            )
            tokens.extend(loaded)
            events.append(event)
    return SelectiveTraceBatch(tokens=tuple(tokens), read_events=tuple(events))
