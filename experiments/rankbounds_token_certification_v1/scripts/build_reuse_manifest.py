"""Build a fail-closed provenance manifest for every reused code/trace file."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
NVME = REPO_ROOT / "experiments" / "rankbounds_nvme_sealing_v1"
MATH_V2 = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def record(
    source: Path,
    *,
    source_run_id: str,
    evidence_grade: str,
    trace_schema: str,
    sequence_split: str,
    usage: str,
    destination: Path | None = None,
) -> dict[str, object]:
    source = source.resolve(strict=True)
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"reused source is not a regular file: {source}")
    item: dict[str, object] = {
        "source_path": str(source),
        "sha256": sha256_file(source),
        "bytes": source.stat().st_size,
        "source_run_id": source_run_id,
        "evidence_grade": evidence_grade,
        "model_sha256": MODEL_SHA,
        "trace_schema": trace_schema,
        "sequence_split": sequence_split,
        "usage": usage,
        "opened_read_only": True,
    }
    if destination is not None:
        destination = destination.resolve(strict=True)
        destination_hash = sha256_file(destination)
        if destination_hash != item["sha256"]:
            raise RuntimeError(
                f"copied artifact differs from source: {source} -> {destination}"
            )
        item.update(
            {
                "copied_to": str(destination),
                "copied_sha256": destination_hash,
                "copy_is_source_identical": True,
            }
        )
    return item


def derived_record(
    source: Path,
    destination: Path,
    *,
    source_run_id: str,
    evidence_grade: str,
    trace_schema: str,
    sequence_split: str,
    usage: str,
    transformation: str,
) -> dict[str, object]:
    """Record an isolated derivative without pretending it is a byte copy."""

    source = source.resolve(strict=True)
    destination = destination.resolve(strict=True)
    if (
        not source.is_file()
        or source.is_symlink()
        or not destination.is_file()
        or destination.is_symlink()
    ):
        raise ValueError("derived reuse paths must be regular non-link files")
    source_hash = sha256_file(source)
    destination_hash = sha256_file(destination)
    if source_hash == destination_hash:
        raise RuntimeError("derived_record was used for an identical copy")
    return {
        "source_path": str(source),
        "sha256": source_hash,
        "bytes": source.stat().st_size,
        "source_run_id": source_run_id,
        "evidence_grade": evidence_grade,
        "model_sha256": MODEL_SHA,
        "trace_schema": trace_schema,
        "sequence_split": sequence_split,
        "usage": usage,
        "opened_read_only": True,
        "derived_to": str(destination),
        "derived_sha256": destination_hash,
        "derived_bytes": destination.stat().st_size,
        "copy_is_source_identical": False,
        "transformation": transformation,
    }


def code_records() -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    source_dir = NVME / "src" / "rankbounds_nvme"
    destination_dir = WORK_DIR / "src" / "rankbounds_nvme"
    for destination in sorted(destination_dir.glob("*.py")):
        result.append(
            record(
                source_dir / destination.name,
                destination=destination,
                source_run_id="rankbounds_nvme_sealing_v1_source_snapshot",
                evidence_grade="rigorous_suffix_certificate",
                trace_schema="python_source_v1",
                sequence_split="not_applicable",
                usage="correctness_only",
            )
        )
    source_tests = NVME / "tests"
    destination_tests = WORK_DIR / "tests" / "upstream_nvme"
    for destination in sorted(destination_tests.glob("*.py")):
        source = source_tests / destination.name
        if destination.name == "test_pilot.py":
            result.append(
                derived_record(
                    source,
                    destination,
                    source_run_id="rankbounds_nvme_sealing_v1_test_snapshot",
                    evidence_grade="rigorous_suffix_certificate",
                    trace_schema="python_test_source_v1_isolated_derivative",
                    sequence_split="not_applicable",
                    usage="correctness_only",
                    transformation=(
                        "The duplicated test fixture resolves WORK_ROOT to this "
                        "isolated WORK_DIR; production isolation logic is unchanged."
                    ),
                )
            )
        else:
            result.append(
                record(
                    source,
                    destination=destination,
                    source_run_id="rankbounds_nvme_sealing_v1_test_snapshot",
                    evidence_grade="rigorous_suffix_certificate",
                    trace_schema="python_test_source_v1",
                    sequence_split="not_applicable",
                    usage="correctness_only",
                )
            )
    return result


def trace_records() -> list[dict[str, object]]:
    specifications = [
        (
            "traces/stage_a_enumeration_prose_train_01_1tok",
            "stage_a_enumeration_prose_train_01_1tok",
            "empirical_capture_backend_certificate",
            "llama-ranktrace-raw-v1",
            "training",
            "correctness_only",
        ),
        (
            "traces/stage_b_compact_prose_train_01_1tok",
            "stage_b_compact_prose_train_01_1tok",
            "empirical_capture_backend_certificate",
            "llama-ranktrace-raw-v1",
            "training",
            "correctness_only",
        ),
        (
            "traces/stage_b_disabled_prose_train_01_1tok",
            "stage_b_disabled_prose_train_01_1tok",
            "empirical_capture_backend_certificate",
            "llama-ranktrace-raw-v1",
            "training",
            "correctness_only",
        ),
        (
            "traces/stage_c_calibration_prose_train_01_2tok",
            "stage_c_calibration_prose_train_01_2tok",
            "empirical_capture_backend_certificate",
            "llama-ranktrace-raw-v1",
            "training",
            "correctness_only",
        ),
        (
            "traces/stage_c_calibration_structured_val_01_2tok",
            "stage_c_calibration_structured_val_01_2tok",
            "empirical_capture_backend_certificate",
            "llama-ranktrace-raw-v1",
            "validation",
            "correctness_only",
        ),
        (
            "traces/v2_stage_c_calibration_2seq_4tok",
            "v2_stage_c_calibration_2seq_4tok",
            "empirical_capture_backend_certificate",
            "rankbounds-qwen-trace-v2",
            "mixed_training_validation",
            "correctness_only",
        ),
        (
            "traces/v2_stage_d_screening_8seq_16tok",
            "v2_stage_d_screening_8seq_16tok",
            "empirical_shadow_agreement",
            "rankbounds-qwen-trace-v2",
            "whole_sequence_train_validation_test",
            "correctness_only",
        ),
    ]
    result: list[dict[str, object]] = []
    for relative, run_id, grade, schema, split, usage in specifications:
        directory = NVME / relative
        for source in sorted(directory.rglob("*")):
            if source.is_file():
                result.append(
                    record(
                        source,
                        source_run_id=run_id,
                        evidence_grade=grade,
                        trace_schema=schema,
                        sequence_split=split,
                        usage=usage,
                    )
                )
    supporting = [
        ("config/corpus_splits.json", "whole_sequence_train_validation_test"),
        ("corpus/screening_sequences.jsonl", "whole_sequence_train_validation_test"),
        ("config/assembly_contract.json", "not_applicable"),
        ("config/capture_map_calibration_full.json", "not_applicable"),
        ("config/capture_map_compact.json", "not_applicable"),
        ("config/graph_semantic_approval.json", "not_applicable"),
    ]
    for relative, split in supporting:
        result.append(
            record(
                NVME / relative,
                source_run_id="rankbounds_nvme_sealing_v1_supporting_input",
                evidence_grade="empirical_capture_backend_certificate",
                trace_schema="supporting_json_or_jsonl_v1",
                sequence_split=split,
                usage="correctness_only",
            )
        )
    return result


def tool_records() -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    executable_copy = WORK_DIR / "build" / "reused_backend" / "llama-ranktrace.exe"
    executable_source = (
        NVME / "build" / "llama-ranktrace" / "bin" / "llama-ranktrace.exe"
    )
    if executable_copy.is_file():
        result.append(
            record(
                executable_source,
                destination=executable_copy,
                source_run_id="llama_ranktrace_build_0e4a0362239713ea95a6864a17a8de4b0ad90d62",
                evidence_grade="empirical_capture_backend_certificate",
                trace_schema="windows_x64_executable",
                sequence_split="not_applicable",
                usage="correctness_only",
            )
        )
    interpreter = MATH_V2 / ".venv" / "Scripts" / "python.exe"
    result.append(
        record(
            interpreter,
            source_run_id="rankbounds_codex_pack_real_qwen_v2_environment",
            evidence_grade="rigorous_suffix_certificate",
            trace_schema="python_runtime_tool",
            sequence_split="not_applicable",
            usage="correctness_only",
        )
    )
    return result


def main() -> int:
    output = WORK_DIR / "provenance" / "reused_artifacts.json"
    items = code_records() + trace_records() + tool_records()
    seen = set()
    for item in items:
        key = os.path.normcase(str(item["source_path"]))
        if key in seen:
            raise RuntimeError(f"duplicate reused source: {item['source_path']}")
        seen.add(key)
    payload = {
        "schema": "rankbounds_token_certification_reused_artifacts_v1",
        "model_sha256": MODEL_SHA,
        "artifact_count": len(items),
        "items": items,
        "notes": [
            "Evidence grade records intended use; source/test files are not themselves scientific results.",
            "Existing 8-sequence/16-position traces are smoke/preliminary inputs and are not represented as the requested final corpus.",
            "No reused path is writable through a symlink or junction.",
        ],
        "python": sys.version,
    }
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "artifact_count": len(items),
                "manifest_sha256": sha256_file(output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
