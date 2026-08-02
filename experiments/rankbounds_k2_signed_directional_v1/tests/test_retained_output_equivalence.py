from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retained_output_equivalence import (  # noqa: E402
    RETAINED_ROLES,
    RetainedEquivalenceError,
    VOCABULARY_ROWS,
    load_run,
    run_audit,
)


EMPTY_SOURCE_SHA = hashlib.sha256(b"ranktrace-source-identity-v1\n").hexdigest()
GRAPH_COUNT = 100
TOKEN_IDS = [17, 18]


def _values(role: str, token_index: int) -> np.ndarray:
    if role == "final_logits":
        result = np.linspace(-4.0, 4.0, VOCABULARY_ROWS, dtype="<f4")
        result[100 + token_index] = np.float32(20.0)
        return result.reshape(VOCABULARY_ROWS, 1, 1, 1)
    base = float(RETAINED_ROLES.index(role) + token_index)
    return np.array([base, base + 1, -base - 2, 0.0], dtype="<f4").reshape(
        4, 1, 1, 1
    )


def _strides(shape: tuple[int, int, int, int]) -> list[int]:
    result = [4]
    for extent in shape[:-1]:
        result.append(result[-1] * extent)
    return result


def _file_entry(root: Path, path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _specs(mode: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for ordinal, role in enumerate((*RETAINED_ROLES, "raw_tensor"), 10):
        shape = (
            (VOCABULARY_ROWS, 1, 1, 1)
            if role == "final_logits"
            else (4, 1, 1, 1)
        )
        retained = role in RETAINED_ROLES
        result.append(
            {
                "local_graph_ordinal": ordinal,
                "tensor_name": f"tensor-{role}",
                "operation": "CONTROLLED_TEST",
                "dtype": "F32",
                "shape": list(shape),
                "byte_strides": _strides(shape),
                "sources_identity_sha256": EMPTY_SOURCE_SHA,
                "semantic_role": role,
                "expected_per_token": 1,
                "expected_name_multiplicity": 1,
                "matched_count": len(TOKEN_IDS) if mode == "capture" else 0,
                "retained_postgraph_count": len(TOKEN_IDS) if retained else 0,
                "retained_copy_count": len(TOKEN_IDS) if retained else 0,
            }
        )
    return result


def _write_tensor_stream(
    root: Path,
    directory: Path,
    specs: list[dict[str, Any]],
    *,
    retained_only: bool,
    perturb: tuple[str, int] | None = None,
) -> tuple[Path, Path, int]:
    directory.mkdir(parents=True, exist_ok=True)
    binary = bytearray()
    records: list[dict[str, Any]] = []
    selected_specs = [
        spec
        for spec in specs
        if not retained_only or spec["semantic_role"] in RETAINED_ROLES
    ]
    for token_index, token_id in enumerate(TOKEN_IDS):
        for spec in selected_specs:
            role = spec["semantic_role"]
            values = (
                _values(role, token_index)
                if role in RETAINED_ROLES
                else np.arange(4, dtype="<f4").reshape(4, 1, 1, 1)
            ).copy()
            if perturb == (role, token_index):
                values.reshape(-1)[0] += np.float32(0.25)
            payload = values.tobytes(order="C")
            offset = len(binary)
            binary.extend(payload)
            records.append(
                {
                    "sample_id": "controlled-sample",
                    "sequence_id": "controlled-sequence",
                    "prompt_domain": "controlled",
                    "token_position": token_index,
                    "absolute_position": 2 + token_index,
                    "context_length": 3 + token_index,
                    "token_id": token_id,
                    "semantic_role": role,
                    "callback_ask_ordinal": token_index * GRAPH_COUNT
                    + spec["local_graph_ordinal"],
                    "name": spec["tensor_name"],
                    "operation": spec["operation"],
                    "operation_description": "controlled",
                    "dtype": spec["dtype"],
                    "shape": spec["shape"],
                    "byte_strides": spec["byte_strides"],
                    "byte_count": len(payload),
                    "flags": 0,
                    "layer": None,
                    "layer_association": "none",
                    "contiguous": True,
                    "contiguous_rows": True,
                    "is_view": False,
                    "fusion": {},
                    "source_tensors": [],
                    "payload_file": "tensors.bin",
                    "payload_offset": offset,
                    "payload_length": len(payload),
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    index_path = directory / "tensors.jsonl"
    binary_path = directory / "tensors.bin"
    index_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in records),
        encoding="utf-8",
    )
    binary_path.write_bytes(binary)
    return index_path, binary_path, len(binary)


def _write_run(
    root: Path,
    mode: str,
    *,
    retained_perturb: tuple[str, int] | None = None,
    callback_perturb: tuple[str, int] | None = None,
) -> Path:
    root.mkdir(parents=True)
    specs = _specs(mode)
    retained_index, retained_binary, retained_bytes = _write_tensor_stream(
        root,
        root / "retained_reference",
        specs,
        retained_only=True,
        perturb=retained_perturb,
    )
    raw_files = [
        _file_entry(root, retained_index),
        _file_entry(root, retained_binary),
    ]
    records_written = 0
    if mode == "capture":
        callback_index, callback_binary, _ = _write_tensor_stream(
            root,
            root,
            specs,
            retained_only=False,
            perturb=callback_perturb,
        )
        raw_files.extend(
            (_file_entry(root, callback_index), _file_entry(root, callback_binary))
        )
        records_written = len(specs) * len(TOKEN_IDS)

    direct_binary = bytearray()
    direct_records: list[dict[str, Any]] = []
    direct_hashes: list[str] = []
    for token_index, token_id in enumerate(TOKEN_IDS):
        payload = _values("final_logits", token_index).reshape(-1).tobytes()
        offset = len(direct_binary)
        direct_binary.extend(payload)
        payload_sha = hashlib.sha256(payload).hexdigest()
        direct_hashes.append(payload_sha)
        direct_records.append(
            {
                "sample_id": "controlled-sample",
                "sequence_id": "controlled-sequence",
                "token_position": token_index,
                "absolute_position": 2 + token_index,
                "token_id": token_id,
                "dtype": "F32",
                "shape": [VOCABULARY_ROWS],
                "byte_strides": [4],
                "payload_file": "final_logits.f32",
                "payload_offset": offset,
                "payload_length": len(payload),
                "payload_sha256": payload_sha,
            }
        )
    final_index = root / "final_logits.jsonl"
    final_binary = root / "final_logits.f32"
    final_index.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in direct_records),
        encoding="utf-8",
    )
    final_binary.write_bytes(direct_binary)
    raw_files.extend((_file_entry(root, final_index), _file_entry(root, final_binary)))

    callback_enabled = mode == "capture"
    manifest: dict[str, Any] = {
        "format": "llama-ranktrace-raw-v1",
        "scientific_trace_format": False,
        "mode": mode,
        "run_status": "complete",
        "data_class": "controlled_test_fixture",
        "used_for_timing": False,
        "llama_cpp_commit": "b" * 40,
        "llama_build_info": "controlled-build",
        "llama_system_info": "controlled-system",
        "callback_enabled": callback_enabled,
        "cb_eval_null": not callback_enabled,
        "independent_internal_reference": True,
        "internal_reference_mechanism": "retained_graph_output_v1",
        "capture_selection": {
            "policy": "ordinal_name_op_dtype_shape_strides_sources",
            "name_only_selection": False,
            "capture_map_path": "/controlled/map.tsv",
            "capture_map_sha256": "c" * 64,
            "graph_sha256": "d" * 64,
            "graph_node_count": GRAPH_COUNT,
        },
        "model_path": "/workspace/models/controlled.gguf",
        "expected_model_sha256": "a" * 64,
        "observed_model_sha256": "a" * 64,
        "model_sha256_verified_by_tool": True,
        "backend": {
            "cpu_only": True,
            "cpu_name": "controlled-cpu",
            "cpu_description": "controlled",
            "gpu_backend": None,
            "n_gpu_layers": 0,
            "offload_kqv": False,
            "op_offload": False,
            "flash_attention": "disabled",
        },
        "q8_avx2_arithmetic_contract": {
            "contract_id": "controlled-f32",
            "status": "enforced_and_verified",
            "source_commit": "b" * 40,
            "single_thread_execution": True,
            "cpu_repack_disabled_at_build": True,
            "weight_type": "Q8_0",
            "dynamic_activation_type": "Q8_0",
            "dot_kernel": "controlled",
        },
        "execution": {
            "teacher_forced": True,
            "free_generation": False,
            "warmup": False,
            "n_batch": 1,
            "n_ubatch": 1,
            "n_ctx": 512,
            "threads": 1,
        },
        "sample_id": "controlled-sample",
        "sequence_id": "controlled-sequence",
        "prompt_domain": "controlled",
        "prompt_token_ids": [1, 2],
        "resume_replay_token_ids": [],
        "capture_token_offset": 0,
        "planned_committed_token_ids": TOKEN_IDS,
        "committed_token_ids": TOKEN_IDS,
        "committed_token_count": len(TOKEN_IDS),
        "final_logits_written": True,
        "final_logits_raw_f32_sha256": direct_hashes,
        "capture_specs": specs,
        "retained_output": {
            "enabled": True,
            "retention_applied_in_both_equivalence_arms": True,
            "semantic_roles": list(RETAINED_ROLES),
            "view_root_marking": True,
            "post_graph_full_scheduler_sync": True,
            "scheduler_segmentation": False,
            "copy_owned_after_graph_completion": True,
            "records_written": len(RETAINED_ROLES) * len(TOKEN_IDS),
            "payload_bytes_written": retained_bytes,
            "queue": {"dropped_record_count": 0},
        },
        "queue": {"dropped_record_count": 0},
        "records_written": records_written,
        "payload_bytes_written": 0,
        "partial_files_after_commit": 0,
        "raw_files": raw_files,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root


def _pair(tmp_path: Path, **enabled: object) -> tuple[Path, Path]:
    return (
        _write_run(tmp_path / "disabled", "disabled"),
        _write_run(tmp_path / "enabled", "capture", **enabled),
    )


def test_three_way_exact_audit_passes_but_fixture_is_not_scientific(
    tmp_path: Path,
) -> None:
    disabled, enabled = _pair(tmp_path)
    result = run_audit(
        disabled,
        enabled,
        tmp_path / "audit",
        allow_controlled_test=True,
    )
    assert result["status"] == "pass"
    assert result["scientific_use_authorized"] is False
    assert result["comparison_count"] == 15
    assert all(item["exact_pass"] for item in result["comparisons"])
    assert result["callback_disabled_greedy_token_ids"] == [100, 101]
    assert (tmp_path / "audit" / "retained_output_equivalence.json").is_file()
    assert (tmp_path / "audit" / "retained_output_equivalence.csv").is_file()
    assert (tmp_path / "audit" / "RETAINED_OUTPUT_EQUIVALENCE.md").is_file()


def test_enabled_cb_eval_difference_is_measured_and_blocks(tmp_path: Path) -> None:
    disabled, enabled = _pair(
        tmp_path, callback_perturb=("layer39_routed_aggregate", 1)
    )
    result = run_audit(
        disabled,
        enabled,
        tmp_path / "audit",
        allow_controlled_test=True,
    )
    assert result["status"] == "failed"
    assert result["scientific_use_authorized"] is False
    failed = [item for item in result["comparisons"] if not item["exact_pass"]]
    assert len(failed) == 1
    assert failed[0]["comparison"] == "enabled_retained_vs_enabled_cb_eval"
    assert failed[0]["semantic_role"] == "layer39_routed_aggregate"
    assert failed[0]["absolute_error_max"] == pytest.approx(0.25)


def test_callback_null_contract_is_fail_closed(tmp_path: Path) -> None:
    disabled, _enabled = _pair(tmp_path)
    manifest_path = disabled / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cb_eval_null"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RetainedEquivalenceError, match="cb_eval_null"):
        load_run(disabled, "disabled")


def test_raw_hash_and_partial_files_are_fail_closed(tmp_path: Path) -> None:
    disabled, _enabled = _pair(tmp_path)
    (disabled / "retained_reference" / "tensors.bin").write_bytes(b"corrupt")
    with pytest.raises(RetainedEquivalenceError, match="size differs"):
        load_run(disabled, "disabled")

    second = _write_run(tmp_path / "second", "disabled")
    (second / "dangling.partial").write_bytes(b"x")
    with pytest.raises(RetainedEquivalenceError, match="partial"):
        load_run(second, "disabled")


def test_map_model_build_input_identity_must_match(tmp_path: Path) -> None:
    disabled, enabled = _pair(tmp_path)
    manifest_path = enabled / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["llama_build_info"] = "different-build"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RetainedEquivalenceError, match="identity differs"):
        run_audit(
            disabled,
            enabled,
            tmp_path / "audit",
            allow_controlled_test=True,
        )
