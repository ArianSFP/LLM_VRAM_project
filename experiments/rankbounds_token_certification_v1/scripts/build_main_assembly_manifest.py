"""Build the authenticated reporting-input manifest for the main pilot.

This reporting-only tool reads capture-set metadata, part manifests, Level-0
validation JSON, completed stage CSVs, and run metadata.  It deliberately does
not open or decode ``tensors.bin``, ``tensors.jsonl``, ``final_logits.f32``, or
``final_logits.jsonl``.  In particular, test evidence enters only through a
completed, explicitly supplied Grade-A run CSV.

The output is consumed later by ``src/result_assembly.py``.  This tool does not
execute result assembly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence


ASSEMBLY_SCHEMA = "token-certification-result-assembly-input-v1"
CAPTURE_SET_SCHEMA = "rankbounds-token-certification-capture-set-v1"
LEVEL0_SCHEMA = "rankbounds-token-certification-level0-validation-v1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
EXPECTED_SEQUENCES = 16
EXPECTED_POSITIONS = 128
EXPECTED_POSITIONS_PER_SEQUENCE = 8
EXPECTED_SPLIT_COUNTS = {"train": 8, "validation": 4, "test": 4}
MANDATORY_RAW_DECLARATIONS = frozenset(
    ("tensors.jsonl", "tensors.bin", "final_logits.jsonl", "final_logits.f32")
)
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
CORRECTED_NOMINAL_DEFINITION = "matched_shadow_local_delta_v2"

DEFAULT_CAPTURE_SET = "traces/pilot_128_q8_contract_20260730/capture_set.json"
DEFAULT_CALLBACK = (
    "traces/callback_equivalence_q8_contract_prose_train_01_20260730/"
    "backend_equivalence.csv"
)
DEFAULT_BACKEND_EQUIVALENCE = (
    "runs/20260730T144000Z_backend_shared_q8_contract_v2/"
    "tables/backend_equivalence.csv"
)
DEFAULT_OUTPUT = "config/main_result_assembly_inputs.json"


class MainAssemblyManifestError(ValueError):
    """Raised when an input cannot be authenticated without raw-data access."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _reject_pairs(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise MainAssemblyManifestError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                MainAssemblyManifestError(f"Forbidden JSON constant: {value}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MainAssemblyManifestError(f"Cannot read valid JSON from {path}: {exc}") from exc


def _inside(root: Path, value: Path, field: str) -> Path:
    root = root.resolve()
    value = value.resolve()
    try:
        value.relative_to(root)
    except ValueError as exc:
        raise MainAssemblyManifestError(f"{field} escapes WORK_DIR: {value}") from exc
    return value


def _resolve(root: Path, value: str | Path, field: str, *, file: bool = True) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, field)
    if file and not path.is_file():
        raise MainAssemblyManifestError(f"{field} is absent: {path}")
    return path


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _sha(value: Any, field: str) -> str:
    text = str(value).lower()
    if SHA_PATTERN.fullmatch(text) is None:
        raise MainAssemblyManifestError(f"{field} must be a lowercase SHA-256")
    return text


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise MainAssemblyManifestError(f"{field} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise MainAssemblyManifestError(f"{field} must be an integer") from exc
    if isinstance(value, str) and str(result) != value.strip():
        raise MainAssemblyManifestError(f"{field} must be an integer")
    return result


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or len(set(reader.fieldnames)) != len(
                reader.fieldnames
            ):
                raise MainAssemblyManifestError(f"Invalid CSV header: {path}")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise MainAssemblyManifestError(f"Cannot parse CSV {path}: {exc}") from exc
    if not rows or any(None in row for row in rows):
        raise MainAssemblyManifestError(f"CSV is empty or malformed: {path}")
    return list(reader.fieldnames), rows


def _declared_raw_files(manifest: Mapping[str, Any], field: str) -> dict[str, str]:
    raw_files = manifest.get("raw_files")
    if not isinstance(raw_files, list):
        raise MainAssemblyManifestError(f"{field} has no raw_files array")
    result: dict[str, str] = {}
    for index, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise MainAssemblyManifestError(f"{field}.raw_files[{index}] is invalid")
        name = item.get("path")
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or len(Path(name).parts) != 1
            or name in result
        ):
            raise MainAssemblyManifestError(
                f"{field}.raw_files[{index}] has an unsafe/duplicate path"
            )
        _integer(item.get("bytes"), f"{field}.raw_files[{index}].bytes")
        result[name] = _sha(
            item.get("sha256"), f"{field}.raw_files[{index}].sha256"
        )
    missing = sorted(MANDATORY_RAW_DECLARATIONS - set(result))
    if missing:
        raise MainAssemblyManifestError(
            f"{field} does not declare label-bearing files: {', '.join(missing)}"
        )
    return result


def authenticate_capture_set_metadata(
    work_dir: Path,
    capture_set_path: Path,
) -> tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Authenticate metadata links without opening any raw tensor/logit file."""

    capture_set = read_json(capture_set_path)
    if not isinstance(capture_set, dict):
        raise MainAssemblyManifestError("capture_set.json must be an object")
    if (
        capture_set.get("schema") != CAPTURE_SET_SCHEMA
        or capture_set.get("run_status") != "complete"
        or capture_set.get("model_sha256") != MODEL_SHA256
        or capture_set.get("whole_sequence_split_isolation") is not True
        or _integer(capture_set.get("sequence_count_target"), "sequence_count_target")
        != EXPECTED_SEQUENCES
        or _integer(
            capture_set.get("committed_positions_target"),
            "committed_positions_target",
        )
        != EXPECTED_POSITIONS
        or _integer(
            capture_set.get("committed_positions_observed"),
            "committed_positions_observed",
        )
        != EXPECTED_POSITIONS
        or _integer(
            capture_set.get("committed_positions_per_sequence_target"),
            "committed_positions_per_sequence_target",
        )
        != EXPECTED_POSITIONS_PER_SEQUENCE
    ):
        raise MainAssemblyManifestError("Completed capture-set contract mismatch")
    parts = capture_set.get("immutable_parts")
    if (
        not isinstance(parts, list)
        or len(parts) != EXPECTED_SEQUENCES
        or not all(isinstance(item, dict) for item in parts)
    ):
        raise MainAssemblyManifestError("Capture set must contain 16 immutable parts")
    capture_root = capture_set_path.parent.resolve()
    split_counts = {name: 0 for name in EXPECTED_SPLIT_COUNTS}
    sequence_metadata: dict[str, dict[str, Any]] = {}
    authenticated_parts: list[dict[str, Any]] = []
    for index, item in enumerate(parts):
        sequence_id = item.get("sequence_id")
        split = item.get("split")
        if (
            not isinstance(sequence_id, str)
            or not sequence_id
            or sequence_id in sequence_metadata
            or split not in split_counts
            or item.get("run_status") != "complete"
            or _integer(
                item.get("committed_token_count"),
                f"immutable_parts[{index}].committed_token_count",
            )
            != EXPECTED_POSITIONS_PER_SEQUENCE
            or _integer(
                item.get("capture_token_offset"),
                f"immutable_parts[{index}].capture_token_offset",
            )
            != 0
            or _integer(
                item.get("resume_capture_token_offset"),
                f"immutable_parts[{index}].resume_capture_token_offset",
            )
            != EXPECTED_POSITIONS_PER_SEQUENCE
        ):
            raise MainAssemblyManifestError(
                f"Immutable part identity/count mismatch at index {index}"
            )
        part_dir = _resolve(
            work_dir,
            str(item.get("part_directory", "")),
            f"immutable_parts[{index}].part_directory",
            file=False,
        )
        if (
            not part_dir.is_dir()
            or part_dir.parent != capture_root
            or part_dir.name != f"{sequence_id}__offset_000"
        ):
            raise MainAssemblyManifestError(
                f"Immutable part path is not canonical for {sequence_id}"
            )
        manifest_path = part_dir / "manifest.json"
        level0_path = part_dir / "level0_validation.json"
        if not manifest_path.is_file() or not level0_path.is_file():
            raise MainAssemblyManifestError(
                f"Part metadata is absent for {sequence_id}"
            )
        manifest_sha = sha256_file(manifest_path)
        level0_sha = sha256_file(level0_path)
        if (
            manifest_sha
            != _sha(
                item.get("manifest_sha256"),
                f"immutable_parts[{index}].manifest_sha256",
            )
            or level0_sha
            != _sha(
                item.get("level0_validation_sha256"),
                f"immutable_parts[{index}].level0_validation_sha256",
            )
        ):
            raise MainAssemblyManifestError(
                f"Part manifest/Level-0 SHA mismatch for {sequence_id}"
            )
        manifest = read_json(manifest_path)
        level0 = read_json(level0_path)
        if not isinstance(manifest, dict) or not isinstance(level0, dict):
            raise MainAssemblyManifestError(f"Part metadata is invalid for {sequence_id}")
        declarations = _declared_raw_files(manifest, sequence_id)
        if (
            manifest.get("sequence_id") != sequence_id
            or manifest.get("run_status") != "complete"
            or manifest.get("observed_model_sha256") != MODEL_SHA256
            or manifest.get("model_sha256_verified_by_tool") is not True
            or manifest.get("final_logits_written") is not True
            or level0.get("schema") != LEVEL0_SCHEMA
            or level0.get("status") != "pass"
            or level0.get("sequence_id") != sequence_id
            or level0.get("model_sha256") != MODEL_SHA256
            or level0.get("trace_manifest_sha256") != manifest_sha
            or _integer(level0.get("soundness_failures"), "soundness_failures") != 0
            or _integer(level0.get("committed_tokens"), "committed_tokens")
            != EXPECTED_POSITIONS_PER_SEQUENCE
            or _integer(level0.get("full_logits_records"), "full_logits_records")
            != EXPECTED_POSITIONS_PER_SEQUENCE
        ):
            raise MainAssemblyManifestError(
                f"Part manifest/Level-0 semantics mismatch for {sequence_id}"
            )
        verified = level0.get("raw_file_checksums_verified")
        if not isinstance(verified, dict) or any(
            str(verified.get(name, "")).lower() != digest
            for name, digest in declarations.items()
        ):
            raise MainAssemblyManifestError(
                f"Level-0 does not bind every declared raw file for {sequence_id}"
            )
        split_counts[str(split)] += 1
        metadata = {
            "sequence_id": sequence_id,
            "split": split,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha,
            "level0_path": level0_path,
            "level0_sha256": level0_sha,
            "coverage_path": part_dir / "trace_coverage.csv",
            "part_directory": part_dir,
        }
        if not metadata["coverage_path"].is_file():
            raise MainAssemblyManifestError(
                f"Trace coverage CSV is absent for {sequence_id}"
            )
        sequence_metadata[sequence_id] = metadata
        authenticated_parts.append(metadata)
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise MainAssemblyManifestError(
            f"Capture-set split counts differ: {split_counts}"
        )
    return sha256_file(capture_set_path), authenticated_parts, sequence_metadata


def _validate_completed_grade_a(
    work_dir: Path,
    csv_path: Path,
    expected_split: str,
    capture_set_sha256: str,
    dataset_manifest_path: str,
    sequences: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    _, rows = _read_csv(csv_path)
    required = {
        "trace_sha",
        "split",
        "evidence_grade",
        "sequence_id",
        "candidate_source",
    }
    if not required <= set(rows[0]):
        raise MainAssemblyManifestError(f"Grade-A CSV lacks identity fields: {csv_path}")
    expected_sequences = {
        sequence_id
        for sequence_id, metadata in sequences.items()
        if metadata["split"] == expected_split
    }
    observed_sequences: set[str] = set()
    for row_number, row in enumerate(rows, 2):
        sequence_id = row.get("sequence_id", "")
        observed_sequences.add(sequence_id)
        if (
            row.get("split") != expected_split
            or row.get("evidence_grade") != "empirical_shadow_agreement"
            or sequence_id not in expected_sequences
            or row.get("trace_sha")
            != sequences[sequence_id]["manifest_sha256"]
        ):
            raise MainAssemblyManifestError(
                f"Grade-A row identity mismatch in {csv_path} row {row_number}"
            )
    if observed_sequences != expected_sequences:
        raise MainAssemblyManifestError(
            f"Grade-A sequence coverage mismatch for {expected_split}: "
            f"{observed_sequences} != {expected_sequences}"
        )
    run_dir = csv_path.parent
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "resolved_config.json"
    selection_path = run_dir / "frozen_selection_provenance.json"
    for path in (summary_path, config_path, selection_path):
        if not path.is_file():
            raise MainAssemblyManifestError(
                f"Completed Grade-A run metadata is absent: {path}"
            )
    summary = read_json(summary_path)
    config = read_json(config_path)
    selection = read_json(selection_path)
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "complete"
        or summary.get("evidence_grade") != "empirical_shadow_agreement"
        or summary.get("certificate_claim") is not False
        or not isinstance(config, dict)
        or config.get("command") != "empirical"
        or config.get("split") != expected_split
        or not isinstance(selection, dict)
        or selection.get("split") != expected_split
        or selection.get("mode") != "empirical"
        or selection.get("capture_set_manifest_sha256") != capture_set_sha256
        or selection.get("test_configuration_changed") is not False
    ):
        raise MainAssemblyManifestError(
            f"Grade-A run is incomplete or not frozen: {run_dir}"
        )
    trace_manifest_paths = [
        _relative(work_dir, sequences[sequence_id]["manifest_path"])
        for sequence_id in sorted(expected_sequences)
    ]
    return {
        "kind": "grade_a_candidates",
        "path": _relative(work_dir, csv_path),
        "trace_manifest_paths": trace_manifest_paths,
        "dataset_manifest_path": dataset_manifest_path,
        "identity": {
            "trace_sha256": capture_set_sha256,
            "split": expected_split,
        },
    }


def _validate_optional_grade_b(
    work_dir: Path,
    csv_path: Path,
    capture_set_sha256: str,
    dataset_manifest_path: str,
    sequences: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    run_dir = csv_path.parent
    config_path = run_dir / "resolved_config.json"
    summary_path = run_dir / "summary.json"
    if not config_path.is_file() or not summary_path.is_file():
        raise MainAssemblyManifestError("Optional Grade-B run metadata is absent")
    config = read_json(config_path)
    summary = read_json(summary_path)
    if (
        not isinstance(config, dict)
        or not isinstance(summary, dict)
        or config.get("nominal_local_error_definition")
        != CORRECTED_NOMINAL_DEFINITION
        or summary.get("nominal_local_error_definition")
        != CORRECTED_NOMINAL_DEFINITION
        or summary.get("status") != "complete"
        or summary.get("evidence_grade") != "nominal_vjp_oracle"
        or summary.get("certificate_claim") is not False
    ):
        raise MainAssemblyManifestError(
            "Optional Grade-B input lacks the corrected matched-shadow local-"
            "error definition; historical nominal rows are forbidden"
        )
    _, rows = _read_csv(csv_path)
    splits = {row.get("split", "") for row in rows}
    if len(splits) != 1 or not splits <= {"validation", "test"}:
        raise MainAssemblyManifestError("Optional Grade-B CSV split is invalid")
    split = next(iter(splits))
    expected_sequences = {
        sequence_id
        for sequence_id, metadata in sequences.items()
        if metadata["split"] == split
    }
    observed_sequences = {row.get("sequence_id", "") for row in rows}
    if observed_sequences != expected_sequences:
        raise MainAssemblyManifestError("Optional Grade-B row identity mismatch")
    for row_number, row in enumerate(rows, 2):
        sequence_id = row.get("sequence_id", "")
        if (
            row.get("evidence_grade") != "nominal_vjp_oracle"
            or row.get("trace_sha")
            != sequences[sequence_id]["manifest_sha256"]
        ):
            raise MainAssemblyManifestError(
                f"Optional Grade-B row identity mismatch at row {row_number}"
            )
    return {
        "kind": "grade_b_nominal",
        "path": _relative(work_dir, csv_path),
        "trace_manifest_paths": [
            _relative(work_dir, sequences[value]["manifest_path"])
            for value in sorted(expected_sequences)
        ],
        "dataset_manifest_path": dataset_manifest_path,
        "identity": {
            "trace_sha256": capture_set_sha256,
            "split": split,
        },
    }


def build_manifest(
    work_dir: Path | str,
    *,
    capture_set: Path | str,
    callback_equivalence: Path | str,
    backend_equivalence: Path | str,
    grade_a_validation_csvs: Sequence[Path | str],
    grade_a_test_csvs: Sequence[Path | str],
    grade_b_csvs: Sequence[Path | str] = (),
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    capture_path = _resolve(root, capture_set, "capture_set")
    callback_path = _resolve(root, callback_equivalence, "callback_equivalence")
    backend_path = _resolve(root, backend_equivalence, "backend_equivalence")
    capture_sha, parts, sequences = authenticate_capture_set_metadata(
        root, capture_path
    )
    dataset_manifest_path = _relative(root, capture_path)
    if not grade_a_validation_csvs or not grade_a_test_csvs:
        raise MainAssemblyManifestError(
            "At least one completed Grade-A validation and test CSV is required"
        )
    # Validate only the comparison CSVs here. Their deeper arithmetic checks
    # are repeated by result_assembly.py.
    _, callback_rows = _read_csv(callback_path)
    if any(
        row.get("status") != "pass"
        or str(row.get("exact_byte_match", "")).lower() != "true"
        for row in callback_rows
    ):
        raise MainAssemblyManifestError("Q8 callback equivalence did not pass")
    _, backend_rows = _read_csv(backend_path)
    if any(
        row.get("evidence_grade") != "empirical_capture_backend_certificate"
        or _integer(row.get("mismatches"), "backend mismatches") != 0
        or _integer(
            row.get("shared_q8_backend_bound_violations"),
            "shared_q8_backend_bound_violations",
        )
        != 0
        for row in backend_rows
    ):
        raise MainAssemblyManifestError(
            "Corrected shared-Q8 backend equivalence did not pass"
        )

    inputs: list[dict[str, Any]] = []
    for part in sorted(parts, key=lambda value: str(value["sequence_id"])):
        split = "training" if part["split"] == "train" else part["split"]
        # The raw producer used the historical internal label
        # ``backend_capture_intermediate``.  It is preserved in the immutable
        # manifests, but it is not one of the experiment's five evidence
        # grades.  Normalize only at the reporting boundary, explicitly, so
        # both Level-0 coverage and resource rows carry canonical Grade D.
        identity = {
            "split": split,
            "evidence_grade": "empirical_capture_backend_certificate",
        }
        inputs.append(
            {
                "kind": "level0_trace",
                "path": _relative(root, part["level0_path"]),
                "coverage_path": _relative(root, part["coverage_path"]),
                "manifest_path": _relative(root, part["manifest_path"]),
                "identity": identity,
            }
        )
        inputs.append(
            {
                "kind": "resource_manifest",
                "path": _relative(root, part["manifest_path"]),
                "identity": identity,
            }
        )
    inputs.extend(
        (
            {
                "kind": "backend_equivalence",
                "path": _relative(root, callback_path),
                "identity": {"split": "training"},
            },
            {
                "kind": "backend_equivalence",
                "path": _relative(root, backend_path),
            },
        )
    )
    for value in grade_a_validation_csvs:
        inputs.append(
            _validate_completed_grade_a(
                root,
                _resolve(root, value, "grade_a_validation_csv"),
                "validation",
                capture_sha,
                dataset_manifest_path,
                sequences,
            )
        )
    for value in grade_a_test_csvs:
        inputs.append(
            _validate_completed_grade_a(
                root,
                _resolve(root, value, "grade_a_test_csv"),
                "test",
                capture_sha,
                dataset_manifest_path,
                sequences,
            )
        )
    for value in grade_b_csvs:
        inputs.append(
            _validate_optional_grade_b(
                root,
                _resolve(root, value, "grade_b_csv"),
                capture_sha,
                dataset_manifest_path,
                sequences,
            )
        )
    return {"schema": ASSEMBLY_SCHEMA, "inputs": inputs}


def write_manifest(
    work_dir: Path | str,
    output_path: Path | str,
    manifest: Mapping[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    output = _resolve(root, output_path, "output", file=False)
    if output.parent != root / "config" or output.suffix != ".json":
        raise MainAssemblyManifestError("Output must be a JSON file in WORK_DIR/config")
    if output.exists() and not force:
        raise MainAssemblyManifestError(
            "Output already exists; pass --force only for an intentional rebuild"
        )
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    temporary = output.with_suffix(output.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    return {
        "status": "created",
        "output": str(output),
        "sha256": sha256_file(output),
        "input_count": len(manifest["inputs"]),
        "level0_count": sum(
            item["kind"] == "level0_trace" for item in manifest["inputs"]
        ),
        "resource_manifest_count": sum(
            item["kind"] == "resource_manifest" for item in manifest["inputs"]
        ),
        "grade_a_count": sum(
            item["kind"] == "grade_a_candidates" for item in manifest["inputs"]
        ),
        "grade_b_count": sum(
            item["kind"] == "grade_b_nominal" for item in manifest["inputs"]
        ),
        "assembly_executed": False,
        "raw_tensor_or_logit_files_opened": False,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--capture-set", default=DEFAULT_CAPTURE_SET)
    parser.add_argument("--callback-equivalence", default=DEFAULT_CALLBACK)
    parser.add_argument("--backend-equivalence", default=DEFAULT_BACKEND_EQUIVALENCE)
    parser.add_argument("--grade-a-validation-csv", action="append", required=True)
    parser.add_argument("--grade-a-test-csv", action="append", required=True)
    parser.add_argument("--grade-b-csv", action="append", default=[])
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        manifest = build_manifest(
            args.work_dir,
            capture_set=args.capture_set,
            callback_equivalence=args.callback_equivalence,
            backend_equivalence=args.backend_equivalence,
            grade_a_validation_csvs=args.grade_a_validation_csv,
            grade_a_test_csvs=args.grade_a_test_csv,
            grade_b_csvs=args.grade_b_csv,
        )
        result = write_manifest(
            args.work_dir, args.output, manifest, force=args.force
        )
    except (OSError, MainAssemblyManifestError) as exc:
        print(f"build_main_assembly_manifest failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
