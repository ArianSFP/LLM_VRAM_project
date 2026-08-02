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

from instrumentation_equivalence import (  # noqa: E402
    AmbiguousBoundaryError,
    CaptureContractError,
    InputIdentityMismatch,
    MissingBoundaryError,
    VOCABULARY_ROWS,
    compare_capture_directories,
    compute_input_identity_sha256,
    load_capture_directory,
    write_instrumentation_equivalence,
)


ROLE_LAYOUT = (
    ("layer38_recurrent_state_before", 38, (4, 1, 1, 1)),
    ("layer38_recurrent_state_after", 38, (4, 1, 1, 1)),
    ("layer38_routed_aggregate", 38, (4, 1, 1, 1)),
    ("layer39_routed_aggregate", 39, (4, 1, 1, 1)),
    ("final_hidden_state", 39, (4, 1, 1, 1)),
    ("final_logits", None, (VOCABULARY_ROWS, 1, 1, 1)),
)


def _default_values(role: str) -> np.ndarray:
    if role == "final_logits":
        return np.linspace(-3.0, 3.0, VOCABULARY_ROWS, dtype=np.float32).reshape(
            VOCABULARY_ROWS, 1, 1, 1
        )
    offset = float([item[0] for item in ROLE_LAYOUT].index(role))
    return np.array([1.0 + offset, -2.0 - offset, 0.0, 4.0], dtype=np.float32).reshape(
        4, 1, 1, 1
    )


def _file_entry(path: Path) -> dict[str, object]:
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _write_capture(
    root: Path,
    *,
    mode: str,
    token_id: int = 17,
    values_override: dict[str, np.ndarray] | None = None,
    identity_override: dict[str, object] | None = None,
    omit_role: str | None = None,
    duplicate_role: str | None = None,
    name_override: dict[str, str] | None = None,
    dropped_records: int = 0,
    corrupt_identity_sha: bool = False,
) -> Path:
    root.mkdir(parents=True)
    values_override = values_override or {}
    name_override = name_override or {}
    binary_path = root / "tensors.bin"
    index_path = root / "tensors.jsonl"
    records: list[dict[str, Any]] = []
    payload = bytearray()

    def append_record(
        role: str,
        layer: int | None,
        shape: tuple[int, int, int, int],
        ordinal: int,
    ) -> None:
        values = np.ascontiguousarray(values_override.get(role, _default_values(role)))
        raw = values.astype("<f4", copy=False).tobytes(order="C")
        offset = len(payload)
        payload.extend(raw)
        stride = max(len(raw), 4)
        records.append(
            {
                "sequence_id": "controlled-sequence",
                "token_position": 0,
                "callback_ask_ordinal": ordinal,
                "semantic_role": role,
                "name": name_override.get(role, f"tensor-{role}"),
                "operation": "CONTROLLED_TEST",
                "dtype": "F32",
                "shape": list(values.shape),
                "byte_strides": [4, stride, stride, stride],
                "byte_count": len(raw),
                "layer": layer,
                "source_tensors": [],
                "payload_file": "tensors.bin",
                "payload_offset": offset,
                "payload_length": len(raw),
                "payload_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )

    for index, (role, layer, shape) in enumerate(ROLE_LAYOUT):
        if role != omit_role:
            append_record(role, layer, shape, 10 + index)
        if role == duplicate_role:
            append_record(role, layer, shape, 100 + index)

    binary_path.write_bytes(payload)
    index_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )

    identity: dict[str, object] = {
        "observed_model_sha256": "a" * 64,
        "llama_cpp_commit": "b" * 40,
        "build_flags": ["GGML_NATIVE=OFF", "GGML_CUDA=ON"],
        "prompt_token_ids": [1, 2, 3],
        "planned_committed_token_ids": [42],
        "sequence_id": "controlled-sequence",
        "teacher_forced": True,
        "operation_graph_sha256": "c" * 64,
        "graph_node_count": 1000,
        "backend_arithmetic_contract": "controlled_f32_fixture",
        "batch_size": 1,
        "ubatch_size": 1,
    }
    if identity_override:
        identity.update(identity_override)
    identity_sha = compute_input_identity_sha256(identity)
    if corrupt_identity_sha:
        identity_sha = "0" * 64
    manifest = {
        "format": "llama-ranktrace-k2-equivalence-v1",
        "mode": mode,
        "callback_enabled": mode != "disabled",
        "run_status": "complete",
        "data_class": "controlled_test_fixture",
        "model_sha256_verified_by_tool": True,
        "used_for_timing": False,
        "input_identity": identity,
        "input_identity_sha256": identity_sha,
        "committed_token_positions": [0],
        "committed_token_ids": [token_id],
        "queue": {
            "stall_count": 0,
            "dropped_record_count": dropped_records,
        },
        "raw_files": [_file_entry(index_path), _file_entry(binary_path)],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root


def _write_raw_capture(
    root: Path,
    *,
    mode: str,
    token_id: int = 17,
    values_override: dict[str, np.ndarray] | None = None,
    identity_override: dict[str, object] | None = None,
    omit_role: str | None = None,
    duplicate_role: str | None = None,
    name_override: dict[str, str] | None = None,
    dropped_records: int = 0,
    fabricate_disabled_tensors: bool = False,
) -> Path:
    """Write the shape emitted by the real backend, not a fictional peer trace."""

    root.mkdir(parents=True)
    values_override = values_override or {}
    identity_override = identity_override or {}
    name_override = name_override or {}
    raw_files: list[dict[str, object]] = []
    records: list[dict[str, Any]] = []
    tensor_payload = bytearray()
    should_write_tensors = mode == "capture" or fabricate_disabled_tensors
    if should_write_tensors:
        for index, (role, layer, _shape) in enumerate(ROLE_LAYOUT[:-1]):
            if role == omit_role:
                continue
            repeats = 2 if role == duplicate_role else 1
            for repeat in range(repeats):
                values = np.ascontiguousarray(
                    values_override.get(role, _default_values(role)), dtype="<f4"
                )
                payload = values.tobytes(order="C")
                offset = len(tensor_payload)
                tensor_payload.extend(payload)
                stride = max(len(payload), 4)
                records.append(
                    {
                        "sequence_id": "controlled-sequence",
                        "token_position": 0,
                        "callback_ask_ordinal": 10 + index + repeat * 100,
                        "semantic_role": role,
                        "name": name_override.get(role, f"tensor-{role}"),
                        "operation": "CONTROLLED_TEST",
                        "dtype": "F32",
                        "shape": list(values.shape),
                        "byte_strides": [4, stride, stride, stride],
                        "byte_count": len(payload),
                        "layer": layer,
                        "source_tensors": [],
                        "payload_file": "tensors.bin",
                        "payload_offset": offset,
                        "payload_length": len(payload),
                        "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
        tensor_binary = root / "tensors.bin"
        tensor_index = root / "tensors.jsonl"
        tensor_binary.write_bytes(tensor_payload)
        tensor_index.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )
        raw_files.extend((_file_entry(tensor_index), _file_entry(tensor_binary)))

    logits = np.ascontiguousarray(
        values_override.get("final_logits", _default_values("final_logits")),
        dtype="<f4",
    )
    logits_payload = logits.tobytes(order="C")
    logits_sha = hashlib.sha256(logits_payload).hexdigest()
    logits_binary = root / "final_logits.f32"
    logits_index = root / "final_logits.jsonl"
    logits_binary.write_bytes(logits_payload)
    logits_index.write_text(
        json.dumps(
            {
                "sample_id": "controlled-sample",
                "sequence_id": "controlled-sequence",
                "token_position": 0,
                "absolute_position": 3,
                "token_id": token_id,
                "dtype": "F32",
                "shape": [int(logits.size)],
                "byte_strides": [4],
                "payload_file": "final_logits.f32",
                "payload_offset": 0,
                "payload_length": len(logits_payload),
                "payload_sha256": logits_sha,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    raw_files.extend((_file_entry(logits_index), _file_entry(logits_binary)))

    prompt_tokens = identity_override.get("prompt_token_ids", [1, 2, 3])
    planned_tokens = identity_override.get("planned_committed_token_ids", [42])
    manifest = {
        "format": "llama-ranktrace-raw-v1",
        "mode": mode,
        "run_status": "complete",
        "data_class": "controlled_test_fixture",
        "used_for_timing": False,
        "llama_cpp_commit": "b" * 40,
        "llama_build_info": "controlled-build",
        "sample_id": "controlled-sample",
        "sequence_id": "controlled-sequence",
        "prompt_domain": "controlled",
        "prompt_token_ids": prompt_tokens,
        "resume_replay_token_ids": [],
        "capture_token_offset": 0,
        "planned_committed_token_ids": planned_tokens,
        "committed_token_ids": [token_id],
        "committed_token_count": 1,
        "expected_model_sha256": "a" * 64,
        "observed_model_sha256": "a" * 64,
        "model_sha256_verified_by_tool": True,
        "model_open_policy": {"read_only": True, "mmap": True, "mlock": False},
        "backend": {"cpu_only": True, "n_gpu_layers": 0},
        "execution": {
            "teacher_forced": True,
            "n_batch": 1,
            "n_ubatch": 1,
            "n_ctx": 512,
            "threads": 1,
        },
        "q8_avx2_arithmetic_contract": {
            "contract_id": "controlled-f32",
            "source_commit": "b" * 40,
        },
        "capture_selection": {
            "graph_node_count": 1000,
            "graph_sha256": "c" * 64 if mode == "capture" else None,
        },
        "final_logits_written": True,
        "final_logits_raw_f32_sha256": [logits_sha],
        "queue": {
            "stall_count": 0,
            "dropped_record_count": dropped_records,
        },
        "records_written": len(records),
        "raw_files": raw_files,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root


def _pair(tmp_path: Path, **enabled_options: object) -> tuple[Path, Path]:
    disabled = _write_raw_capture(tmp_path / "disabled", mode="disabled")
    enabled = _write_raw_capture(
        tmp_path / "enabled", mode="capture", **enabled_options
    )
    return disabled, enabled


def test_real_disabled_pair_passes_outputs_but_blocks_internal_scientific_use(
    tmp_path: Path,
) -> None:
    disabled, enabled = _pair(tmp_path)
    result, disabled_run, enabled_run = compare_capture_directories(
        disabled, enabled, allow_controlled_test=True
    )

    assert result.status == "blocked"
    assert result.output_equivalence_status == "pass"
    assert result.internal_equivalence_status == "blocked_no_independent_non_cb_eval_reference"
    assert result.scientific_use_authorized is False
    assert result.committed_token_ids_match is True
    assert result.callback_disabled_dropped_records == 0
    assert result.callback_enabled_dropped_records == 0
    assert len(result.comparisons) == 1
    by_boundary = {item.boundary: item for item in result.comparisons}
    assert by_boundary["final_logits"].values == VOCABULARY_ROWS
    assert by_boundary["final_logits"].dtype == "<f4"
    assert by_boundary["final_logits"].exact_match_fraction == 1.0
    assert by_boundary["final_logits"].ulp_max == 0
    assert set(result.missing_independent_boundaries) == {
        role for role, _layer, _shape in ROLE_LAYOUT[:-1]
    }
    assert disabled_run.data_class == "controlled_test_fixture"
    assert enabled_run.data_class == "controlled_test_fixture"


def test_one_ulp_full_logit_difference_is_measured_and_fails_output_gate(tmp_path: Path) -> None:
    changed = _default_values("final_logits").copy()
    changed.reshape(-1)[0] = np.nextafter(
        changed.reshape(-1)[0], np.float32(np.inf), dtype=np.float32
    )
    disabled, enabled = _pair(
        tmp_path, values_override={"final_logits": changed}
    )
    result, _, _ = compare_capture_directories(
        disabled, enabled, allow_controlled_test=True
    )

    assert result.status == "fail"
    logits = result.comparisons[0]
    assert logits.exact_match_fraction == pytest.approx(
        (VOCABULARY_ROWS - 1) / VOCABULARY_ROWS
    )
    assert logits.ulp_max == 1
    assert logits.absolute_error_max > 0.0
    assert logits.relative_error_max > 0.0
    assert logits.status == "fail_difference"


def test_token_id_difference_is_an_observed_failure_not_an_input_substitution(
    tmp_path: Path,
) -> None:
    disabled, enabled = _pair(tmp_path, token_id=18)
    result, _, _ = compare_capture_directories(
        disabled, enabled, allow_controlled_test=True
    )
    assert result.status == "fail"
    assert result.output_equivalence_status == "fail"
    assert result.committed_token_ids_match is False
    assert result.comparisons[0].exact_match_fraction == 1.0


def test_input_identity_mismatch_fails_closed(tmp_path: Path) -> None:
    disabled, enabled = _pair(
        tmp_path, identity_override={"prompt_token_ids": [1, 2, 99]}
    )
    with pytest.raises(InputIdentityMismatch, match="prompt_token_ids"):
        compare_capture_directories(disabled, enabled, allow_controlled_test=True)


def test_missing_semantic_role_fails_closed(tmp_path: Path) -> None:
    disabled, enabled = _pair(
        tmp_path, omit_role="layer38_recurrent_state_after"
    )
    with pytest.raises(MissingBoundaryError, match="recurrent_state_after"):
        compare_capture_directories(disabled, enabled, allow_controlled_test=True)


def test_ambiguous_semantic_role_fails_closed_even_with_distinct_ordinals(
    tmp_path: Path,
) -> None:
    disabled, enabled = _pair(
        tmp_path, duplicate_role="layer38_routed_aggregate"
    )
    with pytest.raises(AmbiguousBoundaryError, match="ordinals"):
        compare_capture_directories(disabled, enabled, allow_controlled_test=True)


def test_callback_only_internal_difference_is_not_fabricated_as_equivalence(tmp_path: Path) -> None:
    changed = _default_values("final_hidden_state").copy()
    changed.reshape(-1)[0] = np.float32(999.0)
    disabled, enabled = _pair(
        tmp_path, values_override={"final_hidden_state": changed}
    )
    result, disabled_run, _enabled_run = compare_capture_directories(
        disabled, enabled, allow_controlled_test=True
    )
    assert result.status == "blocked"
    assert [item.boundary for item in result.comparisons] == ["final_logits"]
    assert (0, "final_hidden_state") not in disabled_run.boundaries


def test_real_disabled_manifest_cannot_fabricate_internal_boundaries(tmp_path: Path) -> None:
    directory = _write_raw_capture(
        tmp_path / "disabled",
        mode="disabled",
        fabricate_disabled_tensors=True,
    )
    with pytest.raises(CaptureContractError, match="cannot contain callback tensor files"):
        load_capture_directory(
            directory,
            expected_modes=("disabled",),
            allow_controlled_test=True,
        )


def test_dropped_callback_record_is_rejected_before_comparison(tmp_path: Path) -> None:
    disabled, enabled = _pair(tmp_path, dropped_records=1)
    with pytest.raises(CaptureContractError, match="dropped callback records"):
        compare_capture_directories(disabled, enabled, allow_controlled_test=True)


def test_final_logits_must_cover_complete_f32_vocabulary(tmp_path: Path) -> None:
    wrong = np.zeros((8, 1, 1, 1), dtype=np.float32)
    directory = _write_capture(
        tmp_path / "capture",
        mode="capture",
        values_override={"final_logits": wrong},
    )
    with pytest.raises(CaptureContractError, match="248320"):
        load_capture_directory(
            directory,
            expected_modes=("capture",),
            allow_controlled_test=True,
        )


def test_raw_file_checksum_corruption_is_rejected(tmp_path: Path) -> None:
    directory = _write_capture(tmp_path / "capture", mode="capture")
    binary_path = directory / "tensors.bin"
    with binary_path.open("r+b") as stream:
        stream.seek(0)
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes((first[0] ^ 1,)))
    with pytest.raises(CaptureContractError, match="raw file SHA-256 differs"):
        load_capture_directory(
            directory,
            expected_modes=("capture",),
            allow_controlled_test=True,
        )


def test_manifest_identity_digest_is_verified(tmp_path: Path) -> None:
    directory = _write_capture(
        tmp_path / "capture", mode="capture", corrupt_identity_sha=True
    )
    with pytest.raises(CaptureContractError, match="input identity SHA-256 differs"):
        load_capture_directory(
            directory,
            expected_modes=("capture",),
            allow_controlled_test=True,
        )


def test_controlled_fixtures_can_never_emit_scientific_artifacts(tmp_path: Path) -> None:
    disabled, enabled = _pair(tmp_path)
    output = tmp_path / "output"
    with pytest.raises(CaptureContractError, match="controlled fixtures"):
        write_instrumentation_equivalence(disabled, enabled, output)
    assert not (output / "instrumentation_equivalence.csv").exists()
    assert not (output / "INSTRUMENTATION_EQUIVALENCE.md").exists()
