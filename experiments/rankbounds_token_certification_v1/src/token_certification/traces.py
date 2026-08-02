"""Authenticated, lossless readers for genuine callback calibration traces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from rankbounds_nvme.raw_capture import (
    RawCapture,
    RawTensorRecord,
    _raw_array,
    load_raw_capture,
    semantic_array,
)
from rankbounds_nvme.trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceDataset,
    sha256_file,
)

from .intervals import greedy_argmax


@dataclass(frozen=True)
class FinalLayerTraceRecord:
    sequence_id: str
    sample_id: str
    prompt_domain: str
    token_position: int
    context_length: int
    input_or_committed_token_id: int
    x_down: np.ndarray
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    exact_down_outputs: np.ndarray | None
    exact_routed_aggregate: np.ndarray | None
    final_residual_pre_moe: np.ndarray | None
    shared_expert_gated: np.ndarray | None
    final_residual_exact: np.ndarray | None
    final_normalized_exact: np.ndarray | None
    exact_logits: np.ndarray | None
    router_logits: np.ndarray | None
    trace_manifest_sha256: str
    trace_payload_sha256: str

    @property
    def exact_target_token(self) -> int | None:
        return (
            None
            if self.exact_logits is None
            else greedy_argmax(self.exact_logits)
        )

    @property
    def final_residual_base(self) -> np.ndarray | None:
        """Exact graph inputs excluding the routed aggregate."""

        if (
            self.final_residual_pre_moe is None
            or self.shared_expert_gated is None
        ):
            return None
        return np.asarray(
            self.final_residual_pre_moe, dtype=np.float64
        ) + np.asarray(
            self.shared_expert_gated, dtype=np.float64
        )

    @property
    def level2_available(self) -> bool:
        return (
            self.exact_down_outputs is not None
            and self.exact_routed_aggregate is not None
        )

    @property
    def level3_available(self) -> bool:
        return (
            self.level2_available
            and self.final_residual_pre_moe is not None
            and self.shared_expert_gated is not None
            and self.final_residual_exact is not None
            and self.final_normalized_exact is not None
            and self.exact_logits is not None
        )

    def coverage(self) -> dict[str, bool]:
        return {
            "x_down": True,
            "selected_experts": True,
            "routing_weights": True,
            "exact_down_outputs": self.exact_down_outputs is not None,
            "exact_routed_aggregate": self.exact_routed_aggregate is not None,
            "final_residual_pre_moe": self.final_residual_pre_moe is not None,
            "shared_expert_gated": self.shared_expert_gated is not None,
            "final_residual_exact": self.final_residual_exact is not None,
            "final_normalized_exact": self.final_normalized_exact is not None,
            "exact_full_logits": self.exact_logits is not None,
            "router_logits": self.router_logits is not None,
        }


_ROLE_BY_NAME = {
    "attn_residual-39": "final_residual_pre_moe",
    "ffn_moe_out-39": "aggregate_reference",
    "ffn_out-39": "final_ffn_output",
    "ffn_shexp_gated-39": "shared_expert_gated",
    "l_out-39": "final_residual_exact",
    "post_moe-39": "final_residual_exact",
    "h_nextn": "final_normalized_exact",
    "result_norm": "final_normalized_exact",
    "ffn_moe_logits-39": "router_logits",
    "ffn_moe_topk-39": "selected_experts",
    "ffn_moe_weights_norm-39": "routing_weights",
    "ffn_moe_swiglu-39": "x_down",
    "ffn_moe_down-39": "down_reference",
}


def _canonical_role(record: RawTensorRecord) -> str:
    name = str(record.metadata.get("name", ""))
    if name in _ROLE_BY_NAME:
        return _ROLE_BY_NAME[name]
    role = str(record.metadata.get("semantic_role", ""))
    aliases = {
        "final_residual_output": "final_residual_exact",
        "post_moe": "final_residual_exact",
        "l_out": "final_residual_exact",
        "final_normalized": "final_normalized_exact",
        "result_norm": "final_normalized_exact",
        "h_nextn": "final_normalized_exact",
        "routed_aggregate": "aggregate_reference",
        "shared_expert_gated": "shared_expert_gated",
        "router_logits": "router_logits",
    }
    return aliases.get(role, role)


def _vector_from_record(record: RawTensorRecord, length: int) -> np.ndarray:
    value = _raw_array(record)
    if value.shape != (length,):
        raise ValueError(
            f"{record.metadata.get('name')} shape {value.shape}, expected {(length,)}"
        )
    if value.dtype != np.dtype("<f4"):
        raise ValueError(
            f"{record.metadata.get('name')} must preserve captured little-endian F32"
        )
    return np.ascontiguousarray(value)


def _router_vector(record: RawTensorRecord) -> np.ndarray:
    value = _raw_array(record)
    if value.shape != (QWEN_GEOMETRY["experts"],):
        raise ValueError(
            f"router logits shape {value.shape}, expected "
            f"{(QWEN_GEOMETRY['experts'],)}"
        )
    if value.dtype != np.dtype("<f4"):
        raise ValueError("router logits must preserve captured F32")
    return np.ascontiguousarray(value)


def _declared_output(manifest: Mapping[str, object], name: str) -> Mapping[str, object]:
    outputs = manifest.get("output_files")
    if isinstance(outputs, Mapping) and isinstance(outputs.get(name), Mapping):
        return outputs[name]  # type: ignore[return-value]
    raw_files = manifest.get("raw_files")
    if isinstance(raw_files, list):
        matches = [
            item
            for item in raw_files
            if isinstance(item, Mapping) and item.get("path") == name
        ]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"raw manifest has no unique declaration for {name}")


def _validate_declared_file(
    root: Path, manifest: Mapping[str, object], name: str
) -> Path:
    path = root / name
    declaration = _declared_output(manifest, name)
    if not path.is_file():
        raise FileNotFoundError(path)
    if int(declaration.get("bytes", -1)) != path.stat().st_size:
        raise ValueError(f"{name} byte count differs from raw manifest")
    if str(declaration.get("sha256", "")).lower() != sha256_file(path):
        raise ValueError(f"{name} checksum differs from raw manifest")
    return path


def _load_final_logits(raw: RawCapture) -> dict[int, np.ndarray]:
    if raw.manifest.get("final_logits_written") is not True:
        return {}
    metadata_path = _validate_declared_file(
        raw.directory, raw.manifest, "final_logits.jsonl"
    )
    payload_path = _validate_declared_file(
        raw.directory, raw.manifest, "final_logits.f32"
    )
    payload_size = payload_path.stat().st_size
    result: dict[int, np.ndarray] = {}
    with payload_path.open("rb") as payload, metadata_path.open(
        "r", encoding="utf-8"
    ) as metadata:
        for line_number, line in enumerate(metadata, 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if str(entry.get("dtype", "")).lower() != "f32":
                raise ValueError("final logits must be raw F32")
            shape = tuple(int(value) for value in entry.get("shape", ()))
            if shape != (248320,):
                raise ValueError(f"unexpected final-logit shape {shape}")
            offset = int(entry.get("payload_offset", -1))
            length = int(entry.get("payload_length", -1))
            if offset < 0 or length != shape[0] * 4 or offset + length > payload_size:
                raise ValueError(
                    f"invalid final-logit payload bounds on line {line_number}"
                )
            payload.seek(offset)
            data = payload.read(length)
            if hashlib.sha256(data).hexdigest() != str(
                entry.get("payload_sha256", "")
            ).lower():
                raise ValueError(
                    f"final-logit payload checksum mismatch on line {line_number}"
                )
            position = int(entry["token_position"])
            if position in result:
                raise ValueError(f"duplicate final logits for token {position}")
            result[position] = np.frombuffer(data, dtype="<f4").copy()
    return result


def load_raw_final_layer(
    directory: str | Path,
    *,
    require_tool_hash_verification: bool = True,
) -> tuple[FinalLayerTraceRecord, ...]:
    """Authenticate one raw callback capture and expose final-layer records."""

    raw = load_raw_capture(
        directory,
        require_tool_hash_verification=require_tool_hash_verification,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
    )
    logits = _load_final_logits(raw)
    grouped: dict[int, dict[str, RawTensorRecord]] = {}
    for record in raw.records:
        role = _canonical_role(record)
        layer = record.layer
        # Final graph outputs have no layer suffix/association.  Layer-local
        # tensors are retained only for transformer layer 39.
        if layer is not None and layer != 39:
            continue
        if role not in {
            "x_down",
            "selected_experts",
            "routing_weights",
            "down_reference",
            "aggregate_reference",
            "final_residual_pre_moe",
            "shared_expert_gated",
            "final_ffn_output",
            "final_residual_exact",
            "final_normalized_exact",
            "router_logits",
        }:
            continue
        token = record.token_position
        roles = grouped.setdefault(token, {})
        if role in roles:
            left = str(roles[role].metadata.get("name"))
            right = str(record.metadata.get("name"))
            # h_nextn and result_norm are expected aliases of the same final
            # tensor. Prefer result_norm and later verify equality if both are
            # captured.
            if role == "final_normalized_exact" and {left, right} == {
                "h_nextn",
                "result_norm",
            }:
                old = _vector_from_record(roles[role], 2048)
                new = _vector_from_record(record, 2048)
                if not np.array_equal(old.view("<u4"), new.view("<u4")):
                    raise ValueError("h_nextn/result_norm captured values differ")
                if right == "result_norm":
                    roles[role] = record
                continue
            raise ValueError(
                f"duplicate final-layer role {role} for token {token}: "
                f"{left}, {right}"
            )
        roles[role] = record

    records: list[FinalLayerTraceRecord] = []
    mandatory = {"x_down", "selected_experts", "routing_weights"}
    for token in sorted(grouped):
        roles = grouped[token]
        missing = mandatory - set(roles)
        if missing:
            raise ValueError(
                f"raw token {token} misses final-layer roles {sorted(missing)}"
            )
        exemplar = roles["x_down"].metadata
        arrays: dict[str, np.ndarray] = {}
        for role in mandatory | {"down_reference", "aggregate_reference"}:
            if role in roles:
                arrays[role] = semantic_array(
                    roles[role], geometry=QWEN_GEOMETRY
                )
        final_residual = (
            _vector_from_record(roles["final_residual_exact"], 2048)
            if "final_residual_exact" in roles
            else None
        )
        final_normalized = (
            _vector_from_record(roles["final_normalized_exact"], 2048)
            if "final_normalized_exact" in roles
            else None
        )
        residual_pre_moe = (
            _vector_from_record(roles["final_residual_pre_moe"], 2048)
            if "final_residual_pre_moe" in roles
            else None
        )
        shared_gated = (
            _vector_from_record(roles["shared_expert_gated"], 2048)
            if "shared_expert_gated" in roles
            else None
        )
        router = (
            _router_vector(roles["router_logits"])
            if "router_logits" in roles
            else None
        )
        exact_logits = logits.get(token)
        token_id = int(exemplar.get("token_id", -1))
        # token_id is the teacher-forced input/committed token evaluated at
        # this position. The full-logit argmax is the *next* greedy target and
        # is intentionally derived independently; equality is not expected.
        records.append(
            FinalLayerTraceRecord(
                sequence_id=str(exemplar["sequence_id"]),
                sample_id=str(exemplar["sample_id"]),
                prompt_domain=str(exemplar.get("prompt_domain", "")),
                token_position=token,
                context_length=int(exemplar["context_length"]),
                input_or_committed_token_id=token_id,
                x_down=arrays["x_down"],
                selected_experts=arrays["selected_experts"],
                routing_weights=arrays["routing_weights"],
                exact_down_outputs=arrays.get("down_reference"),
                exact_routed_aggregate=arrays.get("aggregate_reference"),
                final_residual_pre_moe=residual_pre_moe,
                shared_expert_gated=shared_gated,
                final_residual_exact=final_residual,
                final_normalized_exact=final_normalized,
                exact_logits=exact_logits,
                router_logits=router,
                trace_manifest_sha256=raw.manifest_sha256,
                trace_payload_sha256=raw.payload_sha256,
            )
        )
    if set(logits) - set(grouped):
        raise ValueError("final logits contain token positions with no layer-39 trace")
    return tuple(records)


def load_v2_final_layer(
    manifest_path: str | Path,
) -> tuple[FinalLayerTraceRecord, ...]:
    """Load an authenticated legacy/v2 trace for local-down analysis.

    V2 currently lacks final residual/result_norm arrays, so these records are
    intentionally marked Level-3 unavailable.
    """

    dataset = TraceDataset.open(
        manifest_path,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        expected_geometry=QWEN_GEOMETRY,
    )
    dataset.validate(
        require_complete_layers=True, require_callback_equivalence=True
    )
    manifest_sha = sha256_file(manifest_path)
    result: list[FinalLayerTraceRecord] = []
    for shard_spec, arrays in zip(
        dataset.manifest.shards, dataset.iter_shards(), strict=True
    ):
        for row in np.flatnonzero(np.asarray(arrays["layer"]) == 39):
            result.append(
                FinalLayerTraceRecord(
                    sequence_id=str(arrays["sequence_id"][row]),
                    sample_id=str(arrays["sample_id"][row]),
                    prompt_domain=str(arrays["prompt_domain"][row]),
                    token_position=int(arrays["token_position"][row]),
                    context_length=int(arrays["context_length"][row]),
                    input_or_committed_token_id=-1,
                    x_down=np.ascontiguousarray(arrays["x_down"][row]),
                    selected_experts=np.ascontiguousarray(
                        arrays["selected_experts"][row]
                    ),
                    routing_weights=np.ascontiguousarray(
                        arrays["routing_weights"][row]
                    ),
                    exact_down_outputs=(
                        np.ascontiguousarray(arrays["down_reference"][row])
                        if "down_reference" in arrays
                        else None
                    ),
                    exact_routed_aggregate=(
                        np.ascontiguousarray(arrays["aggregate_reference"][row])
                        if "aggregate_reference" in arrays
                        else None
                    ),
                    final_residual_pre_moe=None,
                    shared_expert_gated=None,
                    final_residual_exact=None,
                    final_normalized_exact=None,
                    exact_logits=(
                        np.ascontiguousarray(arrays["final_logits"][row])
                        if "final_logits" in arrays
                        else None
                    ),
                    router_logits=None,
                    trace_manifest_sha256=manifest_sha,
                    trace_payload_sha256=shard_spec.sha256,
                )
            )
    return tuple(result)
