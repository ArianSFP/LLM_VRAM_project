"""Build the trace/model-bound empirical-f16 versus unrounded-current artifact.

This is an offline Grade-A comparison.  It intentionally executes the source
continuous suffix tape on the CPU as a scientific reference.  It is not part
of the proposed GPU-only row-repair runtime and does not authorize a VJP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common import REPO_ROOT, SOURCE_COMMIT, WORK_DIR, make_run_directory, run_git, sha256_file, utc_now, write_csv, write_json, write_text
from source_adapter import (
    EXPECTED_CAPTURE_MAP_SHA256,
    EXPECTED_GRAPH_SHA256,
    EXPECTED_LLAMA_CPP_COMMIT,
    EXPECTED_MODEL_SHA256,
    EXPECTED_TRACE_MANIFEST_SHA256,
    SOURCE_DIR,
    TRACE_ROOT,
    AuthenticationError,
    authenticate_trace,
)


SCHEMA = "rankbounds-vjp-empirical-cache-forward-alignment-v1"
CONTRACT_PATH = WORK_DIR / "artifacts" / "gate_a_contract_frozen.json"
ARTIFACT_PATH = WORK_DIR / "artifacts" / "cache_forward_alignment.json"
MODEL_PATH = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"


class AlignmentError(RuntimeError):
    """The alignment artifact cannot be built without guessing."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AlignmentError(message)


def _archive_superseded_blocked_attempt(run_dir: Path) -> None:
    """Keep preflight diagnostics without leaving a contradictory fail marker.

    A failed preflight may be followed by a successful, fully authenticated
    rebuild under the same deterministic run id.  Preserve that history under
    ``logs`` and remove only the two machine-readable *current decision*
    markers which the successful run supersedes.
    """

    candidates = {
        "run_failure": run_dir / "failures" / "failure.json",
        "global_blocked_marker": WORK_DIR / "artifacts" / "cache_forward_alignment.blocked.json",
    }
    archived: dict[str, Any] = {}
    for label, path in candidates.items():
        if path.is_file() and not path.is_symlink():
            try:
                archived[label] = json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                archived[label] = {"unparsed_text": path.read_text(encoding="utf-8", errors="replace")}
    if not archived:
        return
    write_json(
        run_dir / "logs" / "superseded_blocked_attempt.json",
        {
            "schema": "rankbounds-superseded-preflight-attempt-v1",
            "superseded_by": "successful_authenticated_cache_alignment",
            "archived_utc": utc_now(),
            "attempts": archived,
        },
    )
    for path in candidates.values():
        path.unlink(missing_ok=True)


def _load_contract(path: Path = CONTRACT_PATH) -> tuple[dict[str, Any], str]:
    if not path.is_file() or path.is_symlink():
        raise AlignmentError("frozen Gate-A contract is absent; freeze it before alignment")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AlignmentError("frozen Gate-A contract is not valid UTF-8 JSON") from exc
    _require(isinstance(value, dict), "frozen Gate-A contract is not an object")
    _require(value.get("schema") == "rankbounds-gpu-exact-row-gate-a-frozen-v1", "frozen Gate-A schema differs")
    contract = value.get("contract")
    _require(isinstance(contract, dict), "frozen Gate-A contract payload is absent")
    _require(contract.get("threshold_selection", {}).get("observed_run_used_to_select_thresholds") is False, "contract admits observed-run tuning")
    return contract, hashlib.sha256(raw).hexdigest()


def _source_api() -> Mapping[str, Any]:
    # Source lineage checks invoke Git in a subprocess.  Scope the Windows
    # safe-directory declaration to this process; do not mutate global config.
    os.environ["GIT_CONFIG_COUNT"] = "1"
    os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
    os.environ["GIT_CONFIG_VALUE_0"] = REPO_ROOT.as_posix()
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    from src import genuine_suffix_vjp as vjp  # type: ignore[import-not-found]
    from src import genuine_two_layer_replay as replay  # type: ignore[import-not-found]
    from src.gguf_tensor_reader import ReadOnlyGGUFTensorReader, read_gguf_index  # type: ignore[import-not-found]
    from src.raw_capture_assembler import assemble_raw_capture  # type: ignore[import-not-found]

    return {
        "vjp": vjp,
        "replay": replay,
        "reader_class": ReadOnlyGGUFTensorReader,
        "read_index": read_gguf_index,
        "assemble": assemble_raw_capture,
    }


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    for row_index, row in enumerate(np.asarray(logits, dtype=np.float64)):
        finite = row[np.isfinite(row)]
        if finite.size == 0:
            raise AlignmentError("attention row has no finite value")
        exponential = np.exp(row - np.max(finite))
        denominator = float(np.sum(exponential, dtype=np.float64))
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise AlignmentError("attention softmax denominator is invalid")
        result[row_index] = exponential / denominator
    return result


def _attention_forward(
    query: np.ndarray,
    key_cache: np.ndarray,
    value_cache: np.ndarray,
    *,
    mask: np.ndarray,
    scale: float,
    gate_sigmoid: np.ndarray,
    output_weight: np.ndarray,
) -> dict[str, np.ndarray]:
    q = np.asarray(query, dtype=np.float64)
    keys = np.asarray(key_cache, dtype=np.float64)
    values = np.asarray(value_cache, dtype=np.float64)
    heads, active, width = q.shape[0], keys.shape[1], q.shape[1]
    _require(keys.shape == values.shape and keys.shape[2] == width, "cache/query geometry differs")
    _require(heads % keys.shape[0] == 0, "query/KV head ratio is not integral")
    additive = np.asarray(mask, dtype=np.float64)
    _require(additive.shape == (heads, active), "active attention-mask geometry differs")
    logits = np.empty((heads, active), dtype=np.float64)
    group = heads // keys.shape[0]
    for query_head in range(heads):
        kv_head = query_head // group
        logits[query_head] = keys[kv_head] @ q[query_head] * float(scale) + additive[query_head]
    probabilities = _stable_softmax(logits)
    pregate = np.empty((heads, width), dtype=np.float64)
    for query_head in range(heads):
        kv_head = query_head // group
        pregate[query_head] = probabilities[query_head] @ values[kv_head]
    gated = pregate * np.asarray(gate_sigmoid, dtype=np.float64)
    output = np.asarray(output_weight, dtype=np.float64) @ gated.reshape(-1)
    for name, value in (
        ("attention_logits", logits),
        ("attention_probabilities", probabilities),
        ("attention_pregate", pregate),
        ("attention_gated", gated),
        ("attention_output", output),
    ):
        if not np.all(np.isfinite(value)):
            raise AlignmentError(f"{name} contains nonfinite values")
    return {
        "attention_logits": logits,
        "attention_probabilities": probabilities,
        "attention_pregate": pregate,
        "attention_gated": gated,
        "attention_output": output,
    }


def comparison_metrics(reference: np.ndarray, proposal: np.ndarray) -> dict[str, Any]:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(proposal, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("comparison shapes differ")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("comparison contains nonfinite values")
    difference = right - left
    count = int(left.size)
    error_l2 = float(np.linalg.norm(difference.reshape(-1)))
    reference_l2 = float(np.linalg.norm(left.reshape(-1)))
    error_rms = error_l2 / math.sqrt(count)
    reference_rms = reference_l2 / math.sqrt(count)
    absolute_max = float(np.max(np.abs(difference))) if count else 0.0
    reference_max = float(np.max(np.abs(left))) if count else 0.0
    relative_l2 = error_l2 / reference_l2 if reference_l2 else (0.0 if error_l2 == 0.0 else math.inf)
    return {
        "element_count": count,
        "shape": list(left.shape),
        "reference_l2": reference_l2,
        "proposal_l2": float(np.linalg.norm(right.reshape(-1))),
        "error_l2": error_l2,
        "error_rms": error_rms,
        "absolute_error_max": absolute_max,
        "normalized_rms": error_rms / max(1.0, reference_rms),
        "relative_l2": relative_l2,
        "scaled_max": absolute_max / max(1.0, reference_max),
        "exact_match_fraction": float(np.count_nonzero(left == right)) / count if count else 1.0,
    }


def _logical_cache(trace: Any, ordinal: int, kind: str) -> np.ndarray:
    raw = np.squeeze(trace.load_tensor(ordinal))
    _require(raw.shape == (256, 2, 256), f"{kind} cache physical geometry differs")
    if kind == "key":
        # Decoded Python axes are [token, head, width].
        return np.ascontiguousarray(raw.transpose(1, 0, 2))
    if kind == "value":
        # Decoded Python axes are [width, head, token].
        return np.ascontiguousarray(raw.transpose(1, 2, 0))
    raise ValueError(kind)


def _source_dependency_hashes() -> dict[str, str]:
    names = (
        "src/genuine_suffix_vjp.py",
        "src/genuine_two_layer_replay.py",
        "src/gguf_tensor_reader.py",
        "src/raw_capture_assembler.py",
        "src/two_layer_replay.py",
    )
    return {name: sha256_file(SOURCE_DIR / name) for name in names}


def build_alignment(
    *,
    model_path: Path = MODEL_PATH,
    contract_path: Path = CONTRACT_PATH,
    run_id: str = "cache-alignment-20260802-01",
) -> dict[str, Any]:
    contract, contract_sha = _load_contract(contract_path)
    trace = authenticate_trace()
    # Directly authenticate the actual backend SET_ROWS conversion before the
    # continuous source tape is opened.
    write_index = int(trace.load_replay_input("k_cache_write_indices").reshape(-1)[0])
    context_length = int(trace.load_replay_input("context_length").reshape(-1)[0])
    _require(write_index == 22 and context_length == 23, "authenticated cache context differs")
    captured_key_current = trace.load_tensor(3706).reshape(2, 256)
    captured_value_current = trace.load_tensor(3701).reshape(2, 256)
    key_cache = _logical_cache(trace, 3715, "key")
    value_cache = _logical_cache(trace, 3713, "value")
    key_store_exact = (
        np.ascontiguousarray(captured_key_current.astype(np.float16)).tobytes()
        == np.ascontiguousarray(key_cache[:, write_index, :]).tobytes()
    )
    value_store_exact = (
        np.ascontiguousarray(captured_value_current.astype(np.float16)).tobytes()
        == np.ascontiguousarray(value_cache[:, write_index, :]).tobytes()
    )
    _require(key_store_exact and value_store_exact, "captured current row does not match binary16 RNE cache store")

    api = _source_api()
    capture = api["assemble"](
        TRACE_ROOT,
        expected_manifest_sha256=EXPECTED_TRACE_MANIFEST_SHA256,
        expected_model_sha256=EXPECTED_MODEL_SHA256,
        expected_llama_cpp_commit=EXPECTED_LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=EXPECTED_CAPTURE_MAP_SHA256,
        expected_graph_sha256=EXPECTED_GRAPH_SHA256,
    )
    index = api["read_index"](model_path)
    reader = api["reader_class"](index)
    model_binding = api["replay"].authenticate_model_reader(reader)
    harness = api["vjp"].build_genuine_suffix_vjp_harness(
        capture,
        reader,
        model_binding=model_binding,
        expected_capture_manifest_sha256=EXPECTED_TRACE_MANIFEST_SHA256,
        token_position=0,
        requested_output_rows=(11, 1528),
        new_experiment_head=run_git("rev-parse", "HEAD"),
    )
    tape = harness.suffix_tape.attention
    static = tape.static
    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    active_write = int(tape.active_write_index)
    _require(int(active[active_write]) == write_index, "source tape write index differs")
    empirical_keys = np.asarray(static.captured_key_cache_after, dtype=np.float64)[:, active, :]
    empirical_values = np.asarray(static.captured_value_cache_after, dtype=np.float64)[:, active, :]
    unrounded_keys = np.asarray(tape.active_key_cache, dtype=np.float64)
    unrounded_values = np.asarray(tape.active_value_cache, dtype=np.float64)
    # Prior cache rows must be byte-derived identical constants; only the
    # current row may differ between the two forwards.
    prior = np.ones(active.size, dtype=bool)
    prior[active_write] = False
    _require(np.array_equal(empirical_keys[:, prior, :], unrounded_keys[:, prior, :]), "prior key-cache rows differ")
    _require(np.array_equal(empirical_values[:, prior, :], unrounded_values[:, prior, :]), "prior value-cache rows differ")
    raw_mask = np.asarray(static.additive_mask, dtype=np.float64)
    active_mask = (
        np.broadcast_to(raw_mask[active], (static.query_heads, active.size))
        if raw_mask.ndim == 1
        else raw_mask[:, active]
    )
    empirical_forward = _attention_forward(
        tape.query_post_rope,
        empirical_keys,
        empirical_values,
        mask=active_mask,
        scale=static.scale,
        gate_sigmoid=tape.gate_sigmoid,
        output_weight=tape.weights.output,
    )
    unrounded_forward = _attention_forward(
        tape.query_post_rope,
        unrounded_keys,
        unrounded_values,
        mask=active_mask,
        scale=static.scale,
        gate_sigmoid=tape.gate_sigmoid,
        output_weight=tape.weights.output,
    )
    _require(np.allclose(unrounded_forward["attention_probabilities"], tape.probabilities, rtol=0.0, atol=2e-15), "independent unrounded probability forward differs from source tape")
    _require(np.allclose(unrounded_forward["attention_pregate"], tape.pregate_heads, rtol=0.0, atol=2e-15), "independent unrounded pregate forward differs from source tape")
    _require(np.allclose(unrounded_forward["attention_output"], tape.output, rtol=0.0, atol=2e-13), "independent unrounded output forward differs from source tape")

    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "current_key": (empirical_keys[:, active_write, :], unrounded_keys[:, active_write, :]),
        "current_value": (empirical_values[:, active_write, :], unrounded_values[:, active_write, :]),
        **{
            name: (empirical_forward[name], unrounded_forward[name])
            for name in (
                "attention_logits",
                "attention_probabilities",
                "attention_pregate",
                "attention_gated",
                "attention_output",
            )
        },
    }
    thresholds = contract.get("cache_forward_alignment_thresholds")
    _require(isinstance(thresholds, dict), "cache-forward thresholds are absent")
    records: list[dict[str, Any]] = []
    all_pass = True
    for boundary, (empirical, unrounded) in pairs.items():
        threshold = thresholds.get(boundary)
        _require(isinstance(threshold, dict), f"cache-forward threshold is absent for {boundary}")
        metrics = comparison_metrics(empirical, unrounded)
        passed = all(
            math.isfinite(float(metrics[name]))
            and float(metrics[name]) <= float(threshold[name])
            for name in ("normalized_rms", "relative_l2", "scaled_max")
        )
        all_pass &= passed
        records.append({
            "schema": "rankbounds-cache-forward-alignment-boundary-v1",
            "boundary": boundary,
            "status": "pass" if passed else "fail",
            "empirical_contract": "authenticated_float16_cache_after_including_current_kv_row;continuous_float64_attention_math",
            "unrounded_contract": "authenticated_prior_float16_rows_constant;current_kv_row_unrounded_continuous_float64;continuous_float64_attention_math",
            **metrics,
            "threshold_normalized_rms": threshold["normalized_rms"],
            "threshold_relative_l2": threshold["relative_l2"],
            "threshold_scaled_max": threshold["scaled_max"],
            "threshold_selected_from_observation": False,
        })
    evidence_binding = harness.evidence_binding.payload()
    status = "pass" if all_pass else "fail"
    artifact = {
        "schema": SCHEMA,
        "status": status,
        "decision": status.upper(),
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "source_dependency_sha256": _source_dependency_hashes(),
        "gate_a_frozen_contract_sha256": contract_sha,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "model_reverified_after_extraction": evidence_binding.get("model_reverified_after_extraction"),
        "capture_manifest_sha256": trace.manifest_sha256,
        "graph_sha256": EXPECTED_GRAPH_SHA256,
        "capture_map_sha256": EXPECTED_CAPTURE_MAP_SHA256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        "token_position": 0,
        "layer": 39,
        "active_cache_rows": int(active.size),
        "write_index": write_index,
        "cache_dtype": "float16",
        "unrounded_current_dtype": "float64",
        "cache_store_rounding": "round_to_nearest_ties_to_even",
        "cache_store_key_exact": key_store_exact,
        "cache_store_value_exact": value_store_exact,
        "prior_cache_rows_identical_constants": True,
        "empirical_cache_forward_contract": "authenticated_float16_cache_after_including_current_kv_row;continuous_float64_attention_math",
        "vjp_cache_forward_contract": api["vjp"].CACHE_EDGE_CONTRACT,
        "records": records,
        "thresholds_selected_from_genuine_20260802_07": False,
        "evidence_grade": "GRADE A — empirical_backend_diagnostic",
        "scientific_use_authorized": status == "pass",
        "authorization_scope": "cache-forward alignment prerequisite only",
        "vjp_correctness_authorized": False,
        "heldout_opened": False,
        "cpu_reference_only": True,
    }
    write_json(ARTIFACT_PATH, artifact)
    artifact_sha = sha256_file(ARTIFACT_PATH)
    write_json(WORK_DIR / "artifacts" / "cache_forward_alignment.sha256.json", {
        "schema": "rankbounds-cache-forward-alignment-digest-v1",
        "path": str(ARTIFACT_PATH),
        "sha256": artifact_sha,
        "status": status,
    })
    run_dir = make_run_directory("gate_a", run_id)
    fields = list(records[0].keys())
    write_csv(run_dir / "tables" / "cache_forward_alignment.csv", fields, records)
    write_csv(WORK_DIR / "artifacts" / "cache_forward_alignment.csv", fields, records)
    write_json(run_dir / "resolved_config.json", {
        "schema": "rankbounds-cache-forward-alignment-config-v1",
        "run_id": run_id,
        "model": str(model_path),
        "trace_root": str(TRACE_ROOT),
        "frozen_contract": str(contract_path),
        "requested_output_rows_for_tape_factory": [11, 1528],
        "heldout_opened": False,
    })
    write_json(run_dir / "provenance.json", {
        "schema": "rankbounds-cache-forward-alignment-provenance-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": trace.manifest_sha256,
        "frozen_contract_sha256": contract_sha,
        "artifact_sha256": artifact_sha,
        "heldout_opened": False,
    })
    summary = {
        "schema": "rankbounds-cache-forward-alignment-summary-v1",
        "run_id": run_id,
        "status": status,
        "decision": status.upper(),
        "artifact_sha256": artifact_sha,
        "boundaries": len(records),
        "passing_boundaries": sum(item["status"] == "pass" for item in records),
        "cache_store_key_exact": key_store_exact,
        "cache_store_value_exact": value_store_exact,
        "heldout_opened": False,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "checkpoints" / "complete.json", {"status": status, "artifact_sha256": artifact_sha, "completed_utc": utc_now()})
    write_text(run_dir / "STATUS.md", f"# Status\n\nCache-forward alignment: **{status.upper()}**.\n")
    write_text(run_dir / "REPORT.md", (
        "# Cache-forward alignment\n\n"
        f"Decision: **{status.upper()}**. The authenticated float16-cache forward was compared with the source continuous tape in which only the current K/V row is unrounded. "
        "This is an offline Grade-A prerequisite and does not authorize the VJP.\n"
    ))
    _archive_superseded_blocked_attempt(run_dir)
    return summary


def write_blocked(error: BaseException, *, run_id: str) -> dict[str, Any]:
    run_dir = make_run_directory("gate_a", run_id)
    reason = f"{type(error).__name__}: {error}"
    summary = {
        "schema": "rankbounds-cache-forward-alignment-summary-v1",
        "run_id": run_id,
        "status": "blocked",
        "decision": "BLOCKED",
        "reason": reason,
        "heldout_opened": False,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "failures" / "failure.json", {
        **summary,
        "traceback": traceback.format_exc(),
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
        "reproduction_command": "scripts/build_cache_alignment.ps1",
    })
    write_text(run_dir / "STATUS.md", f"# Status\n\nCache-forward alignment: **BLOCKED**.\n\n{reason}\n")
    write_text(run_dir / "REPORT.md", f"# Cache-forward alignment\n\nDecision: **BLOCKED**. {reason}\n")
    write_json(WORK_DIR / "artifacts" / "cache_forward_alignment.blocked.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--run-id", default="cache-alignment-20260802-01")
    arguments = parser.parse_args()
    try:
        result = build_alignment(model_path=arguments.model, contract_path=arguments.contract, run_id=arguments.run_id)
    except Exception as exc:  # fail closed while preserving a reproduction bundle
        result = write_blocked(exc, run_id=arguments.run_id)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
