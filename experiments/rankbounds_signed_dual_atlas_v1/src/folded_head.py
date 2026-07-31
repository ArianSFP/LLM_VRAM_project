"""Stage-1 audit of continuous RMSNorm denominator cancellation.

This module is deliberately fail-closed about the corpus split.  It opens only
the twelve explicitly named train/validation shards and never enumerates trace
directories to discover inputs.  The source experiment supplies the
authenticated trace reader and the read-only GGUF model adapter.

Evidence scope
--------------
The genuine audit is a nominal Grade-B continuous, dequantized-full-Q8
calculation in binary64.  It is neither a contained full-vocabulary interval
proof (Grade B2 is reserved for that) nor a claim about llama.cpp reduction
order or a Grade-C backend-bit-exact certificate.  Captured fixed branches are
widened exactly from F32, selected Q8_0 down matrices are dequantized from
their source binary16 scales and int8 codes, and the full vocabulary head is
evaluated from the same source Q8_0 values.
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
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_CORPUS_NAME = "pilot_128_q8_contract_20260730"
FINAL_LAYER = 39
RESIDUAL_WIDTH = 2048
EXPERT_WIDTH = 512
SELECTED_EXPERTS = 8
VOCABULARY_ROWS = 248_320
TOKENS_PER_SEQUENCE = 8
TOP_K = 129
RUN_SCHEMA = "rankbounds-signed-dual-folded-head-audit-v1"
EVIDENCE_GRADE = "grade_b_nominal_continuous_dequantized_full_q8"
ALGEBRAIC_CONTRACT_STATUS = "VALID"
CONTAINED_PROOF_DATABASE_STATUS = (
    "not_evaluated_grade_b2_reserved_for_contained_full_vocab_db_proof"
)
TIE_CONVENTION = (
    "strict greater-than scan in ascending vocabulary/token-ID order; "
    "exact ties select the lowest token ID"
)

TRAIN_SEQUENCE_IDS = (
    "code_train_01",
    "dialogue_train_01",
    "instruction_train_01",
    "long_context_train_01",
    "math_train_01",
    "prose_train_01",
    "structured_train_01",
    "technical_train_01",
)
VALIDATION_SEQUENCE_IDS = (
    "instruction_val_01",
    "math_val_01",
    "prose_val_01",
    "structured_val_01",
)
SEQUENCE_ALLOWLIST = {
    "train": TRAIN_SEQUENCE_IDS,
    "validation": VALIDATION_SEQUENCE_IDS,
}

_OUTPUT_BIAS_NAMES = frozenset(
    {
        "output.bias",
        "lm_head.bias",
        "output_bias",
    }
)


@dataclass(frozen=True)
class TokenInput:
    split: str
    sequence_id: str
    sample_id: str
    prompt_domain: str
    token_position: int
    context_length: int
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    x_down: np.ndarray
    exact_down_outputs: np.ndarray
    exact_routed_aggregate: np.ndarray
    residual_pre_moe: np.ndarray
    shared_expert_gated: np.ndarray
    final_residual_exact: np.ndarray
    authoritative_target: int
    trace_manifest_sha256: str
    trace_payload_sha256: str


@dataclass(frozen=True)
class ConstructedHidden:
    hidden: np.ndarray
    routed_aggregate: np.ndarray
    high2_centered_shadow_hidden: np.ndarray
    max_abs_down_vs_capture: float
    max_abs_aggregate_vs_capture: float
    max_abs_hidden_vs_capture: float


@dataclass(frozen=True)
class HeadAudit:
    full_argmax: np.ndarray
    folded_argmax: np.ndarray
    full_top_score: np.ndarray
    folded_top_score: np.ndarray
    full_top_tie_count: np.ndarray
    folded_top_tie_count: np.ndarray
    max_abs_identity_error: np.ndarray
    max_abs_full_score: np.ndarray
    continuous_top_ids: np.ndarray
    continuous_top_scores: np.ndarray
    high2_shadow_top_ids: np.ndarray
    high2_shadow_top_scores: np.ndarray


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError(f"refusing to write empty audit table {path.name}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise ValueError(f"inconsistent columns for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _require_finite_vector(
    value: np.ndarray,
    *,
    name: str,
    length: int | None = None,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if length is not None and array.shape != (length,):
        raise ValueError(f"{name} shape {array.shape} != {(length,)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(array)


def rmsnorm_denominator(hidden: np.ndarray, epsilon: float) -> float:
    """Return the finite, strictly positive continuous RMSNorm denominator."""

    h = _require_finite_vector(hidden, name="hidden")
    if h.size == 0:
        raise ValueError("hidden must be nonempty")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("RMSNorm epsilon must be finite and positive")
    mean_square = float(np.dot(h, h)) / h.size
    if not math.isfinite(mean_square) or mean_square < 0.0:
        raise ValueError("RMSNorm mean square must be finite and nonnegative")
    denominator = math.sqrt(mean_square + float(epsilon))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("RMSNorm denominator is not finite and positive")
    return denominator


def rmsnorm_continuous(
    hidden: np.ndarray,
    gamma: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    h = _require_finite_vector(hidden, name="hidden")
    g = _require_finite_vector(gamma, name="gamma", length=h.size)
    return np.ascontiguousarray(g * h / rmsnorm_denominator(h, epsilon))


def lowest_id_argmax(values: np.ndarray) -> int:
    """Stable argmax matching the pinned lowest-token-ID tie convention."""

    scores = _require_finite_vector(values, name="scores")
    if scores.size == 0:
        raise ValueError("scores must be nonempty")
    return int(np.argmax(scores))


def dense_folded_head_comparison(
    head: np.ndarray,
    hidden: np.ndarray,
    gamma: np.ndarray,
    epsilon: float,
) -> dict[str, Any]:
    """Small deterministic reference used by unit tests."""

    matrix = np.asarray(head, dtype=np.float64)
    h = _require_finite_vector(hidden, name="hidden")
    g = _require_finite_vector(gamma, name="gamma", length=h.size)
    if matrix.ndim != 2 or matrix.shape[1] != h.size:
        raise ValueError("head/hidden dimensions differ")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("head must be finite")
    denominator = rmsnorm_denominator(h, epsilon)
    full = np.asarray(matrix @ (g * h / denominator), dtype=np.float64)
    folded = np.asarray((matrix * g[np.newaxis, :]) @ h, dtype=np.float64)
    return {
        "denominator": denominator,
        "full_scores": full,
        "folded_scores": folded,
        "full_argmax": lowest_id_argmax(full),
        "folded_argmax": lowest_id_argmax(folded),
    }


def output_bias_tensor_names(tensor_names: Iterable[str]) -> tuple[str, ...]:
    """Return recognized output-head bias tensor names."""

    return tuple(
        sorted(
            {
                str(name)
                for name in tensor_names
                if str(name).casefold() in _OUTPUT_BIAS_NAMES
            }
        )
    )


def allowed_trace_paths(trace_root: Path, split: str) -> tuple[Path, ...]:
    """Resolve an explicit split allowlist without enumerating the corpus."""

    if split not in SEQUENCE_ALLOWLIST:
        raise ValueError("only explicit train/validation trace access is allowed")
    root = Path(trace_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths: list[Path] = []
    for sequence_id in SEQUENCE_ALLOWLIST[split]:
        if "_test_" in sequence_id:
            raise RuntimeError("internal allowlist contains a forbidden test sequence")
        path = (root / f"{sequence_id}__offset_000").resolve()
        if path.parent != root:
            raise RuntimeError(f"trace path escapes corpus root: {path}")
        if "_test_" in path.name:
            raise RuntimeError(f"test trace access is forbidden: {path}")
        if not path.is_dir():
            raise FileNotFoundError(path)
        paths.append(path)
    return tuple(paths)


def _require_work_path(work_dir: Path, path: Path) -> Path:
    work = work_dir.resolve()
    resolved = path.resolve()
    if resolved != work and work not in resolved.parents:
        raise ValueError(f"output path escapes WORK_DIR: {resolved}")
    return resolved


def _source_api(source_dir: Path) -> dict[str, Any]:
    source_python = (source_dir / "src").resolve()
    if not source_python.is_dir():
        raise FileNotFoundError(source_python)
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))
    from token_certification.model_io import ModelFinalHead  # type: ignore
    from token_certification.traces import load_raw_final_layer  # type: ignore

    return {
        "ModelFinalHead": ModelFinalHead,
        "load_raw_final_layer": load_raw_final_layer,
    }


def load_allowed_train_validation(
    source_dir: Path,
    trace_root: Path | None = None,
) -> tuple[tuple[TokenInput, ...], tuple[dict[str, Any], ...]]:
    """Authenticate and load exactly the frozen 8/4 train/validation shards.

    The function never enumerates the corpus and has no parameter capable of
    selecting a test split.  Returned token records omit the large captured
    logit vectors after deriving their lowest-ID authoritative target.
    """

    source = Path(source_dir).resolve()
    root = (
        source / "traces" / TRACE_CORPUS_NAME
        if trace_root is None
        else Path(trace_root).resolve()
    )
    expected_root = (source / "traces" / TRACE_CORPUS_NAME).resolve()
    if root != expected_root:
        raise ValueError(
            f"trace_root {root} differs from frozen primary corpus "
            f"{expected_root}"
        )
    api = _source_api(source)
    tokens, graph_audits = _load_allowed_tokens(
        api["load_raw_final_layer"],
        root,
    )
    return tuple(tokens), tuple(graph_audits)


def _validate_model_verification(
    work_dir: Path,
    model_path: Path,
) -> dict[str, Any]:
    report_path = work_dir / "provenance" / "model_verification.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "verified":
        raise ValueError("model verification status is not verified")
    observed = str(
        report.get("sha256_observed")
        or dict(report.get("model", {})).get("observed_sha256", "")
    ).lower()
    if observed != MODEL_SHA256:
        raise ValueError("verified model SHA-256 differs from Stage-1 contract")
    declared_path = Path(
        str(
            report.get("path")
            or dict(report.get("model", {})).get("absolute_path", "")
        )
    ).resolve()
    model = model_path.resolve()
    if declared_path != model:
        raise ValueError("verified model path differs from requested model")
    declared_size = int(
        report.get("size_bytes")
        or dict(report.get("model", {})).get("file_size_bytes", -1)
    )
    if not model.is_file() or model.stat().st_size != declared_size:
        raise ValueError("verified model size/path changed")
    return {
        "path": str(report_path.resolve()),
        "sha256": sha256_file(report_path),
        "model_sha256": observed,
        "model_size_bytes": declared_size,
    }


def _manifest_raw_file(manifest: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    entries = manifest.get("raw_files")
    if not isinstance(entries, list):
        raise ValueError("trace manifest raw_files is not a list")
    matches = [
        row
        for row in entries
        if isinstance(row, Mapping) and row.get("path") == name
    ]
    if len(matches) != 1:
        raise ValueError(f"trace manifest lacks unique declaration for {name}")
    return matches[0]


def _audit_output_graph(
    trace_dir: Path,
    expected_sequence_id: str,
) -> dict[str, Any]:
    """Audit direct output-head graph records after authenticated trace load."""

    manifest_path = trace_dir / "manifest.json"
    metadata_path = trace_dir / "tensors.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declaration = _manifest_raw_file(manifest, "tensors.jsonl")
    metadata_hash = sha256_file(metadata_path)
    if int(declaration.get("bytes", -1)) != metadata_path.stat().st_size:
        raise ValueError("tensors.jsonl size differs from trace manifest")
    if str(declaration.get("sha256", "")).lower() != metadata_hash:
        raise ValueError("tensors.jsonl SHA-256 differs from trace manifest")

    output_records = 0
    operations: set[str] = set()
    bias_sources: set[str] = set()
    direct_source_failures = 0
    for line_number, line in enumerate(
        metadata_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("name") != "result_output":
            continue
        output_records += 1
        if entry.get("sequence_id") != expected_sequence_id:
            raise ValueError(
                f"result_output sequence mismatch on line {line_number}"
            )
        operation = str(entry.get("operation", ""))
        operations.add(operation)
        sources = entry.get("source_tensors")
        if not isinstance(sources, list):
            raise ValueError("result_output source_tensors is not a list")
        source_names = [str(row.get("name", "")) for row in sources]
        bias_sources.update(
            name for name in source_names if "bias" in name.casefold()
        )
        if (
            operation != "MUL_MAT"
            or str(entry.get("semantic_role", "")) != "final_logits"
            or source_names != ["output.weight", "result_norm"]
        ):
            direct_source_failures += 1
    if output_records != TOKENS_PER_SEQUENCE:
        raise ValueError(
            f"{expected_sequence_id} result_output count "
            f"{output_records} != {TOKENS_PER_SEQUENCE}"
        )
    return {
        "sequence_id": expected_sequence_id,
        "manifest_sha256": sha256_file(manifest_path),
        "tensors_jsonl_sha256": metadata_hash,
        "output_records": output_records,
        "operations": tuple(sorted(operations)),
        "bias_sources": tuple(sorted(bias_sources)),
        "direct_source_failures": direct_source_failures,
        "passed": (
            operations == {"MUL_MAT"}
            and not bias_sources
            and direct_source_failures == 0
        ),
    }


def _token_from_trace(split: str, expected_sequence: str, trace: Any) -> TokenInput:
    if str(trace.sequence_id) != expected_sequence:
        raise ValueError(
            f"trace sequence {trace.sequence_id!r} != {expected_sequence!r}"
        )
    if not trace.level3_available:
        raise ValueError(
            f"Level-3 trace data unavailable for "
            f"{expected_sequence}:{trace.token_position}"
        )
    selected = np.asarray(trace.selected_experts)
    if selected.shape != (SELECTED_EXPERTS,) or selected.dtype.kind not in "iu":
        raise ValueError("selected_experts is not integer[8]")
    selected = np.ascontiguousarray(selected, dtype=np.int64)
    if np.any(selected < 0) or np.any(selected >= 256):
        raise ValueError("selected expert ID outside [0, 256)")
    if np.unique(selected).size != SELECTED_EXPERTS:
        raise ValueError("selected expert IDs are not unique")

    routing = _require_finite_vector(
        trace.routing_weights,
        name="routing_weights",
        length=SELECTED_EXPERTS,
    )
    if np.any(routing < 0.0) or float(np.sum(routing, dtype=np.float64)) <= 0.0:
        raise ValueError("routing weights must be nonnegative with positive sum")
    x_down = np.asarray(trace.x_down, dtype=np.float64)
    if x_down.shape != (SELECTED_EXPERTS, EXPERT_WIDTH):
        raise ValueError(f"x_down shape {x_down.shape} is invalid")
    if not np.all(np.isfinite(x_down)):
        raise ValueError("x_down must be finite")
    exact_down = np.asarray(trace.exact_down_outputs, dtype=np.float64)
    if exact_down.shape != (SELECTED_EXPERTS, RESIDUAL_WIDTH):
        raise ValueError("exact_down_outputs shape is invalid")

    logits = _require_finite_vector(
        trace.exact_logits,
        name="exact_logits",
        length=VOCABULARY_ROWS,
    )
    return TokenInput(
        split=split,
        sequence_id=expected_sequence,
        sample_id=str(trace.sample_id),
        prompt_domain=str(trace.prompt_domain),
        token_position=int(trace.token_position),
        context_length=int(trace.context_length),
        selected_experts=selected,
        routing_weights=routing,
        x_down=np.ascontiguousarray(x_down),
        exact_down_outputs=np.ascontiguousarray(exact_down),
        exact_routed_aggregate=_require_finite_vector(
            trace.exact_routed_aggregate,
            name="exact_routed_aggregate",
            length=RESIDUAL_WIDTH,
        ),
        residual_pre_moe=_require_finite_vector(
            trace.final_residual_pre_moe,
            name="final_residual_pre_moe",
            length=RESIDUAL_WIDTH,
        ),
        shared_expert_gated=_require_finite_vector(
            trace.shared_expert_gated,
            name="shared_expert_gated",
            length=RESIDUAL_WIDTH,
        ),
        final_residual_exact=_require_finite_vector(
            trace.final_residual_exact,
            name="final_residual_exact",
            length=RESIDUAL_WIDTH,
        ),
        authoritative_target=lowest_id_argmax(logits),
        trace_manifest_sha256=str(trace.trace_manifest_sha256),
        trace_payload_sha256=str(trace.trace_payload_sha256),
    )


def _load_allowed_tokens(
    loader: Any,
    trace_root: Path,
) -> tuple[list[TokenInput], list[dict[str, Any]]]:
    tokens: list[TokenInput] = []
    graph_audits: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for split in ("train", "validation"):
        expected_sequences = SEQUENCE_ALLOWLIST[split]
        paths = allowed_trace_paths(trace_root, split)
        for expected_sequence, path in zip(
            expected_sequences, paths, strict=True
        ):
            if "_test_" in path.name:
                raise RuntimeError(f"test trace access is forbidden: {path}")
            records = tuple(loader(path))
            if len(records) != TOKENS_PER_SEQUENCE:
                raise ValueError(
                    f"{expected_sequence} has {len(records)} positions, "
                    f"expected {TOKENS_PER_SEQUENCE}"
                )
            positions = sorted(int(record.token_position) for record in records)
            if positions != list(range(TOKENS_PER_SEQUENCE)):
                raise ValueError(
                    f"{expected_sequence} token positions are not 0..7"
                )
            manifest_hashes = {
                str(record.trace_manifest_sha256) for record in records
            }
            if manifest_hashes != {sha256_file(path / "manifest.json")}:
                raise ValueError("reader manifest hash differs from source file")
            for record in records:
                token = _token_from_trace(split, expected_sequence, record)
                key = (token.sequence_id, token.token_position)
                if key in seen:
                    raise ValueError(f"duplicate trace token {key}")
                seen.add(key)
                tokens.append(token)
            graph = _audit_output_graph(path, expected_sequence)
            graph["split"] = split
            payload_hashes = {
                str(record.trace_payload_sha256) for record in records
            }
            if len(payload_hashes) != 1:
                raise ValueError(
                    f"{expected_sequence} has inconsistent payload hashes"
                )
            graph["trace_payload_sha256"] = next(iter(payload_hashes))
            graph_audits.append(graph)
            del records
    if len(tokens) != 96:
        raise ValueError(f"train/validation token count {len(tokens)} != 96")
    if sum(token.split == "train" for token in tokens) != 64:
        raise ValueError("train token count is not 64")
    if sum(token.split == "validation" for token in tokens) != 32:
        raise ValueError("validation token count is not 32")
    return tokens, graph_audits


def dequantized_final_down_expert(
    model: Any,
    expert_id: int,
    down_tensor: Any | None = None,
) -> np.ndarray:
    """Copy one final-layer source-Q8_0 down matrix as exact-real float64."""

    if not 0 <= int(expert_id) < 256:
        raise IndexError("expert_id outside [0, 256)")
    descriptor = (
        model.experts.routed_tensor(FINAL_LAYER, "down")
        if down_tensor is None
        else down_tensor
    )
    with model.experts.expert(descriptor, int(expert_id)) as expert:
        matrix = np.asarray(
            expert.dequantize(dtype=np.float64),
            dtype=np.float64,
        )
    if matrix.shape != (RESIDUAL_WIDTH, EXPERT_WIDTH):
        raise ValueError("dequantized final-down expert shape is invalid")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("dequantized final-down expert is not finite")
    return np.ascontiguousarray(matrix)


def folded_output_rows(model: Any, start: int, stop: int) -> np.ndarray:
    """Return ``output.weight[start:stop] * output_norm.weight`` read-only.

    The common RMSNorm denominator is intentionally absent.  This helper
    rejects recognized output-head bias tensors before returning any row.
    """

    if not 0 <= start <= stop <= VOCABULARY_ROWS:
        raise IndexError("folded output row range is invalid")
    biases = output_bias_tensor_names(
        tensor.name for tensor in model.gguf.tensors
    )
    if biases:
        raise RuntimeError(f"output-head bias tensor(s) present: {biases}")
    gamma = _require_finite_vector(
        model.output_norm,
        name="output_norm.weight",
        length=RESIDUAL_WIDTH,
    )
    rows = np.asarray(model.unembedding.rows(start, stop), dtype=np.float64)
    if rows.shape != (stop - start, RESIDUAL_WIDTH):
        raise ValueError("output-head row shape differs from contract")
    return np.ascontiguousarray(rows * gamma[np.newaxis, :])


def construct_continuous_hidden(
    token: TokenInput,
    model: Any,
    down_tensor: Any | None = None,
) -> ConstructedHidden:
    """Build continuous full-Q8 ``h`` and label-independent rank-0 ``h0``."""

    descriptor = (
        model.experts.routed_tensor(FINAL_LAYER, "down")
        if down_tensor is None
        else down_tensor
    )
    continuous_down = np.empty(
        (SELECTED_EXPERTS, RESIDUAL_WIDTH),
        dtype=np.float64,
    )
    high2_base_down = np.empty_like(continuous_down)
    for slot, expert_id in enumerate(token.selected_experts):
        base, residual = model.experts.base_and_residual(
            FINAL_LAYER,
            int(expert_id),
            "down",
            "high2_centered",
        )
        matrix = np.asarray(base + residual, dtype=np.float64)
        if matrix.shape != (RESIDUAL_WIDTH, EXPERT_WIDTH):
            raise ValueError("Q8 base/residual expert shape is invalid")
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(base)):
            raise ValueError("Q8 base/residual expert is not finite")
        continuous_down[slot] = np.asarray(
            matrix @ token.x_down[slot],
            dtype=np.float64,
        )
        high2_base_down[slot] = np.asarray(
            base @ token.x_down[slot],
            dtype=np.float64,
        )
    weighted = token.routing_weights[:, None] * continuous_down
    routed = np.sum(weighted, axis=0, dtype=np.float64)
    hidden = (
        token.residual_pre_moe
        + token.shared_expert_gated
        + routed
    )
    if not np.all(np.isfinite(hidden)):
        raise ValueError("constructed continuous hidden state is not finite")

    # Rank-0 shadow follows the documented graph centre: F32 route multiply,
    # sequential selected-slot adds, then shared and residual additions.
    weighted_shadow = [
        np.multiply(
            high2_base_down[slot].astype(np.float32),
            np.float32(token.routing_weights[slot]),
            dtype=np.float32,
        )
        for slot in range(SELECTED_EXPERTS)
    ]
    shadow_routed_f32 = weighted_shadow[0]
    for next_value in weighted_shadow[1:]:
        shadow_routed_f32 = np.add(
            shadow_routed_f32,
            next_value,
            dtype=np.float32,
        )
    shadow_ffn_f32 = np.add(
        shadow_routed_f32,
        token.shared_expert_gated.astype(np.float32),
        dtype=np.float32,
    )
    shadow_hidden = np.add(
        token.residual_pre_moe.astype(np.float32),
        shadow_ffn_f32,
        dtype=np.float32,
    ).astype(np.float64)
    if not np.all(np.isfinite(shadow_hidden)):
        raise ValueError("high2_centered rank-0 shadow hidden is not finite")
    return ConstructedHidden(
        hidden=np.ascontiguousarray(hidden),
        routed_aggregate=np.ascontiguousarray(routed),
        high2_centered_shadow_hidden=np.ascontiguousarray(shadow_hidden),
        max_abs_down_vs_capture=float(
            np.max(np.abs(continuous_down - token.exact_down_outputs))
        ),
        max_abs_aggregate_vs_capture=float(
            np.max(np.abs(routed - token.exact_routed_aggregate))
        ),
        max_abs_hidden_vs_capture=float(
            np.max(np.abs(hidden - token.final_residual_exact))
        ),
    )


def _merge_stream_topk(
    current_ids: np.ndarray,
    current_scores: np.ndarray,
    chunk_scores: np.ndarray,
    start_id: int,
) -> None:
    """Merge one ascending vocabulary chunk with stable score/ID ordering."""

    if current_ids.shape != current_scores.shape:
        raise ValueError("top-k state shapes differ")
    if (
        chunk_scores.ndim != 2
        or current_ids.shape[0] != chunk_scores.shape[1]
    ):
        raise ValueError("top-k chunk/state shapes differ")
    token_ids = np.arange(
        start_id,
        start_id + chunk_scores.shape[0],
        dtype=np.int64,
    )
    for column in range(chunk_scores.shape[1]):
        valid = current_ids[column] >= 0
        ids = np.concatenate(
            (current_ids[column, valid], token_ids)
        )
        scores = np.concatenate(
            (current_scores[column, valid], chunk_scores[:, column])
        )
        order = np.lexsort((ids, -scores))[: current_ids.shape[1]]
        selected_ids = ids[order]
        selected_scores = scores[order]
        current_ids[column].fill(-1)
        current_scores[column].fill(-np.inf)
        current_ids[column, : selected_ids.size] = selected_ids
        current_scores[column, : selected_scores.size] = selected_scores


def _stream_full_head_audit(
    unembedding: Any,
    normalized_inputs: np.ndarray,
    hidden_inputs: np.ndarray,
    high2_shadow_normalized_inputs: np.ndarray,
    gamma: np.ndarray,
    denominators: np.ndarray,
    *,
    chunk_rows: int,
) -> HeadAudit:
    full_inputs = np.asarray(normalized_inputs, dtype=np.float64)
    hidden = np.asarray(hidden_inputs, dtype=np.float64)
    high2_shadow_inputs = np.asarray(
        high2_shadow_normalized_inputs,
        dtype=np.float64,
    )
    norm_weight = _require_finite_vector(
        gamma,
        name="output_norm.weight",
        length=RESIDUAL_WIDTH,
    )
    denominator = np.asarray(denominators, dtype=np.float64)
    if (
        full_inputs.ndim != 2
        or hidden.shape != full_inputs.shape
        or high2_shadow_inputs.shape != full_inputs.shape
        or denominator.shape != (full_inputs.shape[0],)
    ):
        raise ValueError("head audit input shapes differ")
    if (
        full_inputs.shape[1] != RESIDUAL_WIDTH
        or tuple(unembedding.shape) != (VOCABULARY_ROWS, RESIDUAL_WIDTH)
    ):
        raise ValueError("full-head geometry differs from contract")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if np.any(denominator <= 0.0) or not np.all(np.isfinite(denominator)):
        raise ValueError("head audit denominators must be finite and positive")

    token_count = full_inputs.shape[0]
    full_rhs = np.ascontiguousarray(full_inputs.T)
    hidden_rhs = np.ascontiguousarray(hidden.T)
    high2_shadow_rhs = np.ascontiguousarray(high2_shadow_inputs.T)
    best_values = np.full(2 * token_count, -np.inf, dtype=np.float64)
    best_ids = np.full(2 * token_count, -1, dtype=np.int64)
    tie_counts = np.zeros(2 * token_count, dtype=np.int64)
    max_error = np.zeros(token_count, dtype=np.float64)
    max_full = np.zeros(token_count, dtype=np.float64)
    continuous_top_ids = np.full(
        (token_count, TOP_K), -1, dtype=np.int64
    )
    continuous_top_scores = np.full(
        (token_count, TOP_K), -np.inf, dtype=np.float64
    )
    high2_shadow_top_ids = np.full_like(continuous_top_ids, -1)
    high2_shadow_top_scores = np.full_like(
        continuous_top_scores, -np.inf
    )
    columns = np.arange(2 * token_count)

    for start in range(0, VOCABULARY_ROWS, chunk_rows):
        stop = min(start + chunk_rows, VOCABULARY_ROWS)
        weights = np.asarray(unembedding.rows(start, stop), dtype=np.float64)
        full_scores = np.asarray(weights @ full_rhs, dtype=np.float64)
        folded_scores = np.asarray(
            (weights * norm_weight[np.newaxis, :]) @ hidden_rhs,
            dtype=np.float64,
        )
        high2_shadow_scores = np.asarray(
            weights @ high2_shadow_rhs,
            dtype=np.float64,
        )
        scores = np.concatenate((full_scores, folded_scores), axis=1)
        if (
            not np.all(np.isfinite(scores))
            or not np.all(np.isfinite(high2_shadow_scores))
        ):
            raise ValueError(f"nonfinite head score in rows [{start}, {stop})")

        local_indices = np.argmax(scores, axis=0)
        local_values = scores[local_indices, columns]
        local_ids = local_indices.astype(np.int64) + start
        local_ties = np.sum(
            scores == local_values[np.newaxis, :],
            axis=0,
            dtype=np.int64,
        )
        greater = local_values > best_values
        equal = local_values == best_values
        best_values[greater] = local_values[greater]
        best_ids[greater] = local_ids[greater]
        tie_counts[greater] = local_ties[greater]
        tie_counts[equal] += local_ties[equal]

        scaled_folded = (
            folded_scores / denominator[np.newaxis, :]
        )
        max_error = np.maximum(
            max_error,
            np.max(np.abs(full_scores - scaled_folded), axis=0),
        )
        max_full = np.maximum(
            max_full,
            np.max(np.abs(full_scores), axis=0),
        )
        _merge_stream_topk(
            continuous_top_ids,
            continuous_top_scores,
            full_scores,
            start,
        )
        _merge_stream_topk(
            high2_shadow_top_ids,
            high2_shadow_top_scores,
            high2_shadow_scores,
            start,
        )

    if np.any(best_ids < 0):
        raise RuntimeError("full vocabulary scan did not produce an argmax")
    return HeadAudit(
        full_argmax=best_ids[:token_count],
        folded_argmax=best_ids[token_count:],
        full_top_score=best_values[:token_count],
        folded_top_score=best_values[token_count:],
        full_top_tie_count=tie_counts[:token_count],
        folded_top_tie_count=tie_counts[token_count:],
        max_abs_identity_error=max_error,
        max_abs_full_score=max_full,
        continuous_top_ids=continuous_top_ids,
        continuous_top_scores=continuous_top_scores,
        high2_shadow_top_ids=high2_shadow_top_ids,
        high2_shadow_top_scores=high2_shadow_top_scores,
    )


def _run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("run_id contains unsupported characters")
    return value


def run_audit(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str = "folded_head",
    head_chunk_rows: int = 2048,
) -> dict[str, Any]:
    work = work_dir.resolve()
    source = source_dir.resolve()
    model_file = model_path.resolve()
    if work == source or work in source.parents or source in work.parents:
        raise ValueError("WORK_DIR and TRACE_SOURCE_DIR must be separate")
    run_name = _run_id(run_id)
    run_dir = _require_work_path(work, work / "runs" / run_name)
    tables_dir = _require_work_path(work, run_dir / "tables")
    verification = _validate_model_verification(work, model_file)
    api = _source_api(source)
    trace_root = source / "traces" / TRACE_CORPUS_NAME

    loaded_tokens, loaded_graph_audits = load_allowed_train_validation(
        source,
        trace_root,
    )
    tokens = list(loaded_tokens)
    graph_audits = list(loaded_graph_audits)
    if not all(row["passed"] for row in graph_audits):
        raise RuntimeError("direct output graph/bias audit failed")

    model_bias_names: tuple[str, ...]
    output_descriptor: Any
    hidden_rows: list[ConstructedHidden] = []
    started_utc = datetime.now(timezone.utc)
    with api["ModelFinalHead"].open(model_file) as opened:
        tensor_names = tuple(tensor.name for tensor in opened.gguf.tensors)
        model_bias_names = output_bias_tensor_names(tensor_names)
        verification_report = json.loads(
            (work / "provenance" / "model_verification.json").read_text(
                encoding="utf-8"
            )
        )
        if verification_report.get("output_bias_tensor_present") is not False:
            raise ValueError(
                "model verification did not affirm output-bias absence"
            )
        if model_bias_names:
            raise RuntimeError(
                f"output-head bias tensor(s) present: {model_bias_names}"
            )
        output_descriptor = opened.gguf.tensor("output.weight")
        if tuple(output_descriptor.dimensions) != (
            RESIDUAL_WIDTH,
            VOCABULARY_ROWS,
        ):
            raise ValueError("output.weight dimensions differ from contract")
        if output_descriptor.type_name != "Q8_0":
            raise ValueError("output.weight is not source Q8_0")
        if opened.epsilon <= 0.0 or not math.isfinite(opened.epsilon):
            raise ValueError("model RMSNorm epsilon is not finite and positive")
        gamma = _require_finite_vector(
            opened.output_norm,
            name="output_norm.weight",
            length=RESIDUAL_WIDTH,
        )
        down_tensor = opened.experts.routed_tensor(FINAL_LAYER, "down")
        for token in tokens:
            hidden_rows.append(
                construct_continuous_hidden(token, opened, down_tensor)
            )
        hidden_matrix = np.ascontiguousarray(
            np.stack([row.hidden for row in hidden_rows], axis=0)
        )
        high2_shadow_hidden_matrix = np.ascontiguousarray(
            np.stack(
                [
                    row.high2_centered_shadow_hidden
                    for row in hidden_rows
                ],
                axis=0,
            )
        )
        denominators = np.asarray(
            [
                rmsnorm_denominator(row, opened.epsilon)
                for row in hidden_matrix
            ],
            dtype=np.float64,
        )
        if np.any(denominators <= 0.0):
            raise RuntimeError("positive-denominator precondition failed")
        folded_inputs = np.ascontiguousarray(hidden_matrix * gamma)
        normalized_inputs = np.ascontiguousarray(
            folded_inputs / denominators[:, None]
        )
        high2_shadow_denominators = np.asarray(
            [
                rmsnorm_denominator(row, opened.epsilon)
                for row in high2_shadow_hidden_matrix
            ],
            dtype=np.float64,
        )
        high2_shadow_normalized_inputs = np.ascontiguousarray(
            high2_shadow_hidden_matrix
            * gamma
            / high2_shadow_denominators[:, None]
        )
        head = _stream_full_head_audit(
            opened.unembedding,
            normalized_inputs,
            hidden_matrix,
            high2_shadow_normalized_inputs,
            gamma,
            denominators,
            chunk_rows=head_chunk_rows,
        )
        epsilon = float(opened.epsilon)
        model_metadata = {
            "gguf_version": int(opened.gguf.version),
            "tensor_count": int(opened.gguf.tensor_count),
            "output_weight_type": output_descriptor.type_name,
            "output_weight_gguf_dimensions": list(
                map(int, output_descriptor.dimensions)
            ),
            "output_weight_logical_shape": [
                VOCABULARY_ROWS,
                RESIDUAL_WIDTH,
            ],
            "output_norm_type": opened.gguf.tensor(
                "output_norm.weight"
            ).type_name,
            "rmsnorm_epsilon": epsilon,
        }

    audit_rows: list[dict[str, Any]] = []
    for index, (token, constructed) in enumerate(
        zip(tokens, hidden_rows, strict=True)
    ):
        identity_scale = max(1.0, float(head.max_abs_full_score[index]))
        audit_rows.append(
            {
                "schema": RUN_SCHEMA,
                "run_id": run_name,
                "evidence_grade": EVIDENCE_GRADE,
                "algebraic_contract_status": ALGEBRAIC_CONTRACT_STATUS,
                "contained_proof_database_status": (
                    CONTAINED_PROOF_DATABASE_STATUS
                ),
                "split": token.split,
                "sequence_id": token.sequence_id,
                "sample_id": token.sample_id,
                "prompt_domain": token.prompt_domain,
                "token_position": token.token_position,
                "context_length": token.context_length,
                "model_sha256": MODEL_SHA256,
                "trace_manifest_sha256": token.trace_manifest_sha256,
                "trace_payload_sha256": token.trace_payload_sha256,
                "selected_experts": ";".join(
                    map(str, token.selected_experts.tolist())
                ),
                "routing_weight_sum": float(
                    np.sum(token.routing_weights, dtype=np.float64)
                ),
                "rmsnorm_epsilon": epsilon,
                "rmsnorm_denominator": float(denominators[index]),
                "denominator_finite_positive": bool(
                    math.isfinite(float(denominators[index]))
                    and denominators[index] > 0.0
                ),
                "full_rmsnorm_head_argmax": int(head.full_argmax[index]),
                "folded_head_argmax": int(head.folded_argmax[index]),
                "high2_centered_shadow_argmax": int(
                    head.high2_shadow_top_ids[index, 0]
                ),
                "argmax_match": bool(
                    head.full_argmax[index] == head.folded_argmax[index]
                ),
                "authoritative_backend_argmax": token.authoritative_target,
                "continuous_full_vs_authoritative_match": bool(
                    head.full_argmax[index] == token.authoritative_target
                ),
                "high2_shadow_vs_authoritative_match": bool(
                    head.high2_shadow_top_ids[index, 0]
                    == token.authoritative_target
                ),
                "full_top_score": float(head.full_top_score[index]),
                "folded_top_score": float(head.folded_top_score[index]),
                "full_top_tie_count": int(
                    head.full_top_tie_count[index]
                ),
                "folded_top_tie_count": int(
                    head.folded_top_tie_count[index]
                ),
                "max_abs_full_vs_folded_over_denominator": float(
                    head.max_abs_identity_error[index]
                ),
                "max_scaled_identity_error": float(
                    head.max_abs_identity_error[index] / identity_scale
                ),
                "max_abs_continuous_down_vs_backend_capture": (
                    constructed.max_abs_down_vs_capture
                ),
                "max_abs_continuous_aggregate_vs_backend_capture": (
                    constructed.max_abs_aggregate_vs_capture
                ),
                "max_abs_continuous_hidden_vs_backend_capture": (
                    constructed.max_abs_hidden_vs_capture
                ),
                "tie_convention": TIE_CONVENTION,
                "test_shard_opened": False,
                "passed": bool(
                    denominators[index] > 0.0
                    and head.full_argmax[index] == head.folded_argmax[index]
                ),
            }
        )

    topk_rows: list[dict[str, Any]] = []
    for token_index, token in enumerate(tokens):
        token_key = (
            f"{token.split}/{token.sequence_id}/"
            f"{token.token_position:03d}"
        )
        representations = (
            (
                "continuous_full",
                head.continuous_top_ids[token_index],
                head.continuous_top_scores[token_index],
            ),
            (
                "high2_centered_shadow",
                head.high2_shadow_top_ids[token_index],
                head.high2_shadow_top_scores[token_index],
            ),
        )
        for representation, top_ids, top_scores in representations:
            for top_rank in range(TOP_K):
                topk_rows.append(
                    {
                        "schema": RUN_SCHEMA,
                        "run_id": run_name,
                        "evidence_grade": EVIDENCE_GRADE,
                        "algebraic_contract_status": (
                            ALGEBRAIC_CONTRACT_STATUS
                        ),
                        "contained_proof_database_status": (
                            CONTAINED_PROOF_DATABASE_STATUS
                        ),
                        "token_key": token_key,
                        "split": token.split,
                        "sequence_id": token.sequence_id,
                        "sample_id": token.sample_id,
                        "prompt_domain": token.prompt_domain,
                        "token_position": token.token_position,
                        "representation": representation,
                        "candidate_rank": top_rank + 1,
                        "token_id": int(top_ids[top_rank]),
                        "score": float(top_scores[top_rank]),
                        "model_sha256": MODEL_SHA256,
                        "trace_manifest_sha256": (
                            token.trace_manifest_sha256
                        ),
                        "trace_payload_sha256": (
                            token.trace_payload_sha256
                        ),
                        "candidate_construction_used_label": False,
                        "tie_convention": TIE_CONVENTION,
                        "test_shard_opened": False,
                    }
                )

    bias_rows: list[dict[str, Any]] = []
    for graph in graph_audits:
        bias_rows.append(
            {
                "schema": RUN_SCHEMA,
                "run_id": run_name,
                "evidence_grade": EVIDENCE_GRADE,
                "algebraic_contract_status": ALGEBRAIC_CONTRACT_STATUS,
                "contained_proof_database_status": (
                    CONTAINED_PROOF_DATABASE_STATUS
                ),
                "split": graph["split"],
                "sequence_id": graph["sequence_id"],
                "model_sha256": MODEL_SHA256,
                "trace_manifest_sha256": graph["manifest_sha256"],
                "tensors_jsonl_sha256": graph["tensors_jsonl_sha256"],
                "trace_payload_sha256": graph["trace_payload_sha256"],
                "output_weight_tensor": "output.weight",
                "output_weight_type": model_metadata["output_weight_type"],
                "output_weight_gguf_dimensions": "2048x248320",
                "recognized_output_bias_tensor_names": ";".join(
                    model_bias_names
                ),
                "output_bias_tensor_present": bool(model_bias_names),
                "graph_output_records_checked": graph["output_records"],
                "graph_output_operations": ";".join(graph["operations"]),
                "graph_bias_source_names": ";".join(
                    graph["bias_sources"]
                ),
                "graph_direct_source_failures": graph[
                    "direct_source_failures"
                ],
                "graph_direct_mul_mat_without_bias": bool(graph["passed"]),
                "test_shard_opened": False,
                "passed": bool(not model_bias_names and graph["passed"]),
            }
        )

    if not all(row["passed"] for row in audit_rows):
        raise RuntimeError("folded/full RMSNorm argmax identity failed")
    if not all(row["passed"] for row in bias_rows):
        raise RuntimeError("output-head bias audit failed")

    finished_utc = datetime.now(timezone.utc)
    resolved_config = {
        "schema": RUN_SCHEMA,
        "run_id": run_name,
        "evidence_grade": EVIDENCE_GRADE,
        "algebraic_contract_status": ALGEBRAIC_CONTRACT_STATUS,
        "contained_proof_database_status": (
            CONTAINED_PROOF_DATABASE_STATUS
        ),
        "claim_scope": (
            "nominal continuous dequantized-full-Q8 RMSNorm/head scan; "
            "not contained Grade B2 and not backend-bit-exact Grade C"
        ),
        "work_dir": str(work),
        "source_dir": str(source),
        "trace_root": str(trace_root.resolve()),
        "model_path": str(model_file),
        "model_sha256": MODEL_SHA256,
        "final_layer": FINAL_LAYER,
        "head_chunk_rows": head_chunk_rows,
        "train_sequence_allowlist": list(TRAIN_SEQUENCE_IDS),
        "validation_sequence_allowlist": list(
            VALIDATION_SEQUENCE_IDS
        ),
        "new_method_test_opened": False,
        "tie_convention": TIE_CONVENTION,
        "continuous_hidden_contract": (
            "captured final_residual_pre_moe + captured "
            "shared_expert_gated + sum_slot(captured routing_weight * "
            "(source-Q8_0 dequantized final-down matrix @ captured x_down))"
        ),
        "high2_centered_shadow_contract": (
            "source Q8_0 high2_centered base @ captured x_down; "
            "F32 route multiply; sequential selected-slot F32 adds; "
            "F32 shared-expert add; F32 residual add; RMSNorm/head "
            "candidate scores constructed without labels"
        ),
        "top_k": TOP_K,
        "top_k_table_layout": "long_form_one_representation_per_row",
        "top_k_representations": [
            "continuous_full",
            "high2_centered_shadow",
        ],
        "top_k_token_key_format": (
            "<split>/<sequence_id>/<token_position:03d>"
        ),
        "validation_labels_used_in_candidate_construction": False,
        "folded_contract": (
            "full: output.weight @ "
            "(output_norm.weight * h / positive_rms_denominator); "
            "folded: (output.weight * output_norm.weight) @ h"
        ),
    }
    provenance = {
        "schema": RUN_SCHEMA,
        "run_id": run_name,
        "started_utc": started_utc.isoformat(),
        "finished_utc": finished_utc.isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "python_env_dont_write_bytecode": os.environ.get(
            "PYTHONDONTWRITEBYTECODE"
        ),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "model_verification": verification,
        "implementation_files": [
            {
                "path": str((work / relative).resolve()),
                "sha256": sha256_file(work / relative),
            }
            for relative in (
                Path("src") / "folded_head.py",
                Path("scripts") / "run_folded_head_audit.ps1",
                Path("tests") / "test_folded_head.py",
            )
        ],
        "source_reader_files": [
            {
                "path": str(
                    (source / "src" / relative).resolve()
                ),
                "sha256": sha256_file(source / "src" / relative),
            }
            for relative in (
                Path("token_certification") / "traces.py",
                Path("token_certification") / "model_io.py",
                Path("rankbounds_nvme") / "raw_capture.py",
                Path("rankbounds_nvme") / "gguf.py",
                Path("rankbounds_nvme") / "q8_store.py",
                Path("rankbounds_nvme") / "codecs.py",
            )
        ],
        "trace_inputs": graph_audits,
        "new_method_test_opened": False,
    }
    summary = {
        "schema": RUN_SCHEMA,
        "run_id": run_name,
        "status": "pass",
        "evidence_grade": EVIDENCE_GRADE,
        "algebraic_contract": {
            "status": ALGEBRAIC_CONTRACT_STATUS,
            "statement": (
                "With a finite positive token-wise RMSNorm denominator and "
                "no output bias, division by that common positive scalar "
                "does not change the lowest-ID-tie argmax of "
                "(output.weight * output_norm.weight) @ h."
            ),
            "numerical_validation_scope": (
                "nominal Grade-B float64 full-vocabulary scan"
            ),
        },
        "contained_proof_database": {
            "status": CONTAINED_PROOF_DATABASE_STATUS,
            "evidence_grade": "not_claimed",
        },
        "model": model_metadata,
        "tokens": {
            "total": len(audit_rows),
            "train": sum(row["split"] == "train" for row in audit_rows),
            "validation": sum(
                row["split"] == "validation" for row in audit_rows
            ),
            "folded_full_argmax_matches": sum(
                bool(row["argmax_match"]) for row in audit_rows
            ),
            "continuous_full_backend_argmax_matches": sum(
                bool(row["continuous_full_vs_authoritative_match"])
                for row in audit_rows
            ),
            "high2_shadow_backend_argmax_matches": sum(
                bool(row["high2_shadow_vs_authoritative_match"])
                for row in audit_rows
            ),
        },
        "denominator": {
            "all_finite_positive": all(
                bool(row["denominator_finite_positive"])
                for row in audit_rows
            ),
            "minimum": min(
                float(row["rmsnorm_denominator"])
                for row in audit_rows
            ),
            "maximum": max(
                float(row["rmsnorm_denominator"])
                for row in audit_rows
            ),
        },
        "identity_error": {
            "maximum_absolute": max(
                float(
                    row[
                        "max_abs_full_vs_folded_over_denominator"
                    ]
                )
                for row in audit_rows
            ),
            "maximum_scaled": max(
                float(row["max_scaled_identity_error"])
                for row in audit_rows
            ),
        },
        "bias_audit": {
            "model_output_bias_present": bool(model_bias_names),
            "graph_sequences_checked": len(bias_rows),
            "graph_records_checked": sum(
                int(row["graph_output_records_checked"])
                for row in bias_rows
            ),
            "all_passed": all(bool(row["passed"]) for row in bias_rows),
        },
        "new_method_test_opened": False,
        "candidate_top_k": {
            "k": TOP_K,
            "rows": len(topk_rows),
            "rows_per_representation": len(topk_rows) // 2,
            "representations": [
                "continuous_full",
                "high2_centered_shadow",
            ],
            "token_key_format": (
                "<split>/<sequence_id>/<token_position:03d>"
            ),
            "continuous_full_label_free": True,
            "high2_centered_shadow_label_free": True,
        },
        "tie_convention": TIE_CONVENTION,
    }

    table_hashes = {
        "tables/rmsnorm_cancellation_audit.csv": _write_csv(
            tables_dir / "rmsnorm_cancellation_audit.csv",
            audit_rows,
        ),
        "tables/output_bias_audit.csv": _write_csv(
            tables_dir / "output_bias_audit.csv",
            bias_rows,
        ),
        "tables/top129_candidates.csv": _write_csv(
            tables_dir / "top129_candidates.csv",
            topk_rows,
        ),
    }
    config_hash = _write_json(
        run_dir / "resolved_config.json",
        resolved_config,
    )
    provenance["outputs"] = {
        **table_hashes,
        "resolved_config.json": config_hash,
    }
    provenance_hash = _write_json(
        run_dir / "provenance.json",
        provenance,
    )
    summary["outputs"] = {
        **table_hashes,
        "resolved_config.json": config_hash,
        "provenance.json": provenance_hash,
    }
    _write_json(run_dir / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit continuous full-Q8 RMSNorm folded-head identity."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default="folded_head")
    parser.add_argument("--head-chunk-rows", type=int, default=2048)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = run_audit(
        work_dir=Path(args.work_dir),
        source_dir=Path(args.source_dir),
        model_path=Path(args.model),
        run_id=args.run_id,
        head_chunk_rows=args.head_chunk_rows,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "run_id": summary["run_id"],
                "tokens": summary["tokens"],
                "bias_audit": summary["bias_audit"],
                "new_method_test_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
