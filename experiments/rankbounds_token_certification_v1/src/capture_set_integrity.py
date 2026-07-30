"""Authenticate an immutable genuine-activation capture set without loading tensors.

The capture-set manifest is a checkpoint/index, not itself sufficient evidence
that the directories it names are still the captured artifacts.  This module
closes that gap before a frozen evaluation:

* the capture-set and corpus contracts are checked;
* every part path is confined to the capture-set directory;
* each part's ``manifest.json`` and ``level0_validation.json`` must match the
  SHA-256 recorded in ``capture_set.json``;
* every raw file declared by the authenticated part manifest is checked for
  byte size and SHA-256; and
* label-bearing metadata and full-logit files are mandatory and authenticated.

No tensor or logit values are decoded.  This is an integrity preflight, not
test-split analysis.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence


CAPTURE_SET_SCHEMA = "rankbounds-token-certification-capture-set-v1"
LEVEL0_SCHEMA = "rankbounds-token-certification-level0-validation-v1"
RAW_FORMAT = "llama-ranktrace-raw-v1"
PINNED_LLAMA_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
AUTHORITATIVE_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
Q8_CONTRACT_ID = (
    "llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1"
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
MANDATORY_LABEL_BOUND_FILES = frozenset(
    (
        "tensors.jsonl",
        "tensors.bin",
        "final_logits.jsonl",
        "final_logits.f32",
    )
)


class CaptureSetIntegrityError(ValueError):
    """Raised when a capture-set authentication check fails."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise CaptureSetIntegrityError(f"Cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise CaptureSetIntegrityError(f"JSON contains forbidden constant {value}")


def _reject_duplicate_pairs(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CaptureSetIntegrityError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CaptureSetIntegrityError(f"Cannot read valid JSON from {path}: {exc}") from exc


def _sha(value: Any, field: str) -> str:
    text = str(value).lower()
    if SHA256_PATTERN.fullmatch(text) is None:
        raise CaptureSetIntegrityError(f"{field} must be a lowercase SHA-256")
    return text


def _integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise CaptureSetIntegrityError(f"{field} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise CaptureSetIntegrityError(f"{field} must be an integer") from exc
    if str(result) != str(value).strip() and not isinstance(value, int):
        raise CaptureSetIntegrityError(f"{field} must be an integer")
    if result < minimum:
        raise CaptureSetIntegrityError(f"{field} must be at least {minimum}")
    return result


def _inside(root: Path, candidate: Path, field: str) -> Path:
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise CaptureSetIntegrityError(
            f"{field} escapes the authenticated root: {resolved}"
        ) from exc
    return resolved


def _verify_declared_files(
    part_dir: Path, manifest: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    raw_files = manifest.get("raw_files")
    if not isinstance(raw_files, list) or not raw_files:
        raise CaptureSetIntegrityError(f"{part_dir}: raw_files is missing or empty")
    declarations: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise CaptureSetIntegrityError(
                f"{part_dir}: raw_files[{index}] is not an object"
            )
        name = item.get("path")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or len(Path(name).parts) != 1
            or name in declarations
        ):
            raise CaptureSetIntegrityError(
                f"{part_dir}: invalid or duplicate raw file path {name!r}"
            )
        expected_hash = _sha(item.get("sha256"), f"raw_files[{index}].sha256")
        expected_bytes = _integer(
            item.get("bytes"), f"raw_files[{index}].bytes", minimum=0
        )
        raw_path = _inside(part_dir, part_dir / name, f"raw_files[{index}].path")
        if not raw_path.is_file():
            raise CaptureSetIntegrityError(f"Declared raw file is absent: {raw_path}")
        observed_bytes = raw_path.stat().st_size
        if observed_bytes != expected_bytes:
            raise CaptureSetIntegrityError(
                f"Raw byte count mismatch for {raw_path}: "
                f"{observed_bytes} != {expected_bytes}"
            )
        observed_hash = sha256_file(raw_path)
        if observed_hash != expected_hash:
            raise CaptureSetIntegrityError(
                f"Raw SHA-256 mismatch for {raw_path}: "
                f"{observed_hash} != {expected_hash}"
            )
        declarations[name] = {
            "bytes": expected_bytes,
            "sha256": expected_hash,
        }
    missing = sorted(MANDATORY_LABEL_BOUND_FILES - set(declarations))
    if missing:
        raise CaptureSetIntegrityError(
            f"{part_dir}: authenticated manifest does not bind label/logit files: "
            + ", ".join(missing)
        )
    return declarations


def _validate_corpus(
    work_dir: Path,
    capture_set: Mapping[str, Any],
) -> dict[str, tuple[str, ...]]:
    split_path = _inside(
        work_dir,
        work_dir / "corpus" / "split_manifest.json",
        "corpus split manifest",
    )
    if not split_path.is_file():
        raise CaptureSetIntegrityError(f"Corpus split manifest is absent: {split_path}")
    expected_split_hash = _sha(
        capture_set.get("split_manifest_sha256"), "split_manifest_sha256"
    )
    observed_split_hash = sha256_file(split_path)
    if observed_split_hash != expected_split_hash:
        raise CaptureSetIntegrityError(
            "Corpus split-manifest SHA differs from capture_set.json"
        )
    split_manifest = read_json(split_path)
    if not isinstance(split_manifest, dict):
        raise CaptureSetIntegrityError("Corpus split manifest must be an object")
    if split_manifest.get("schema") != "rankbounds-token-certification-corpus-v1":
        raise CaptureSetIntegrityError("Corpus split manifest has the wrong schema")
    corpus_hash = _sha(split_manifest.get("corpus_sha256"), "corpus_sha256")
    if corpus_hash != _sha(capture_set.get("corpus_sha256"), "capture_set corpus_sha256"):
        raise CaptureSetIntegrityError("Corpus SHA differs between split and capture set")
    corpus_file = split_manifest.get("corpus_file")
    if not isinstance(corpus_file, str) or len(Path(corpus_file).parts) != 1:
        raise CaptureSetIntegrityError("Invalid corpus_file path")
    corpus_path = _inside(split_path.parent, split_path.parent / corpus_file, "corpus_file")
    if sha256_file(corpus_path) != corpus_hash:
        raise CaptureSetIntegrityError("Teacher-forced corpus file SHA mismatch")

    split_sequences: dict[str, tuple[str, ...]] = {}
    splits = split_manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise CaptureSetIntegrityError("Corpus must define train/validation/test splits")
    all_sequences: list[str] = []
    for split in ("train", "validation", "test"):
        item = splits[split]
        if not isinstance(item, dict):
            raise CaptureSetIntegrityError(f"Invalid corpus split {split}")
        sequence_ids = item.get("sequence_ids")
        if (
            not isinstance(sequence_ids, list)
            or not all(isinstance(value, str) and value for value in sequence_ids)
            or len(sequence_ids) != _integer(
                item.get("sequence_count"), f"{split}.sequence_count"
            )
        ):
            raise CaptureSetIntegrityError(f"Invalid sequence IDs for split {split}")
        list_name = item.get("file")
        if not isinstance(list_name, str) or len(Path(list_name).parts) != 1:
            raise CaptureSetIntegrityError(f"Invalid list file for split {split}")
        list_path = _inside(split_path.parent, split_path.parent / list_name, split)
        if sha256_file(list_path) != _sha(item.get("sha256"), f"{split}.sha256"):
            raise CaptureSetIntegrityError(f"Sequence-list SHA mismatch for {split}")
        split_sequences[split] = tuple(sequence_ids)
        all_sequences.extend(sequence_ids)
    if len(all_sequences) != len(set(all_sequences)):
        raise CaptureSetIntegrityError("Sequence ID appears in more than one split")
    if len(all_sequences) != _integer(
        split_manifest.get("sequence_count"), "corpus sequence_count"
    ):
        raise CaptureSetIntegrityError("Corpus sequence count is inconsistent")
    return split_sequences


def _selection_artifact(
    work_dir: Path,
    entry: Mapping[str, Any],
    path_field: str,
    sha_field: str,
) -> Path:
    value = entry.get(path_field)
    if not isinstance(value, str) or not value:
        raise CaptureSetIntegrityError(
            f"Frozen selection evidence lacks {path_field}"
        )
    path = _inside(work_dir, work_dir / value, path_field)
    if not path.is_file():
        raise CaptureSetIntegrityError(
            f"Frozen selection artifact is absent: {path}"
        )
    if sha256_file(path) != _sha(entry.get(sha_field), sha_field):
        raise CaptureSetIntegrityError(
            f"Frozen selection artifact SHA mismatch: {path}"
        )
    return path


def _validate_selection_trace(
    work_dir: Path,
    trace_value: Any,
    *,
    expected_manifest_sha256: Any,
    expected_level0_sha256: Any,
    expected_sequence_ids: set[str],
    label: str,
    expected_model_sha256: str,
) -> dict[str, Any]:
    if not isinstance(trace_value, str) or not trace_value:
        raise CaptureSetIntegrityError(f"Frozen {label} trace path is invalid")
    trace_path = _inside(work_dir, work_dir / trace_value, f"{label}_trace")
    manifest_path = trace_path / "manifest.json" if trace_path.is_dir() else trace_path
    trace_dir = manifest_path.parent
    if manifest_path.name != "manifest.json" or not manifest_path.is_file():
        raise CaptureSetIntegrityError(f"Frozen {label} raw manifest is absent")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != _sha(
        expected_manifest_sha256, f"{label}_trace_manifest_sha256"
    ):
        raise CaptureSetIntegrityError(
            f"Frozen {label} trace-manifest SHA mismatch"
        )
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise CaptureSetIntegrityError(f"Frozen {label} manifest is not an object")
    if (
        manifest.get("format") != RAW_FORMAT
        or manifest.get("mode") != "capture"
        or manifest.get("run_status") != "complete"
        or _sha(manifest.get("observed_model_sha256"), "observed_model_sha256")
        != expected_model_sha256
        or manifest.get("model_sha256_verified_by_tool") is not True
        or manifest.get("sequence_id") not in expected_sequence_ids
        or manifest.get("final_logits_written") is not True
    ):
        raise CaptureSetIntegrityError(
            f"Frozen {label} raw-manifest semantics mismatch"
        )
    declarations = _verify_declared_files(trace_dir, manifest)
    level0_path = trace_dir / "level0_validation.json"
    if not level0_path.is_file() or sha256_file(level0_path) != _sha(
        expected_level0_sha256, f"{label}_level0_validation_sha256"
    ):
        raise CaptureSetIntegrityError(
            f"Frozen {label} Level-0 validation SHA mismatch"
        )
    level0 = read_json(level0_path)
    if not isinstance(level0, dict) or (
        level0.get("schema") != LEVEL0_SCHEMA
        or level0.get("status") != "pass"
        or level0.get("certification_claim")
        != "none_level0_trace_validation_only"
        or _integer(level0.get("soundness_failures"), "soundness_failures") != 0
        or level0.get("sequence_id") != manifest.get("sequence_id")
        or _sha(level0.get("model_sha256"), "level0 model_sha256")
        != expected_model_sha256
        or str(level0.get("trace_manifest_sha256", "")).lower() != manifest_sha
        or level0.get("callback_result_output_matches_exported_logits") is not True
    ):
        raise CaptureSetIntegrityError(
            f"Frozen {label} Level-0 validation semantics mismatch"
        )
    verified = level0.get("raw_file_checksums_verified")
    if not isinstance(verified, dict):
        raise CaptureSetIntegrityError(
            f"Frozen {label} Level-0 raw checksum map is missing"
        )
    for name, declaration in declarations.items():
        if str(verified.get(name, "")).lower() != declaration["sha256"]:
            raise CaptureSetIntegrityError(
                f"Frozen {label} Level-0 does not bind raw file {name}"
            )
    return {
        "sequence_id": manifest["sequence_id"],
        "manifest_sha256": manifest_sha,
        "level0_validation_sha256": sha256_file(level0_path),
        "tensors_payload_sha256": declarations["tensors.bin"]["sha256"],
        "authenticated_raw_file_count": len(declarations),
    }


def _read_selection_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or len(set(reader.fieldnames)) != len(
                reader.fieldnames
            ):
                raise CaptureSetIntegrityError(
                    f"Frozen selection CSV header is invalid: {path}"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise CaptureSetIntegrityError(
            f"Cannot parse frozen selection CSV {path}: {exc}"
        ) from exc
    if not rows or any(None in row for row in rows):
        raise CaptureSetIntegrityError(
            f"Frozen selection CSV is empty or malformed: {path}"
        )
    return rows


def validate_frozen_selection(
    work_dir: Path | str,
    frozen_path: Path | str,
    *,
    expected_frozen_sha256: str,
    expected_model_sha256: str = AUTHORITATIVE_MODEL_SHA256,
) -> dict[str, Any]:
    """Authenticate every artifact used to freeze the operating point."""

    root = Path(work_dir).resolve()
    path = _inside(root, Path(frozen_path), "frozen_operating_point")
    if path.parent != root / "config" or path.name != "frozen_operating_point.json":
        raise CaptureSetIntegrityError(
            "Frozen operating point must be WORK_DIR/config/frozen_operating_point.json"
        )
    observed_frozen_sha = sha256_file(path)
    if observed_frozen_sha != _sha(
        expected_frozen_sha256, "expected_frozen_sha256"
    ):
        raise CaptureSetIntegrityError("Frozen operating-point SHA mismatch")
    frozen = read_json(path)
    if not isinstance(frozen, dict):
        raise CaptureSetIntegrityError("Frozen operating point must be an object")
    if (
        frozen.get("schema")
        != "rankbounds-token-certification-frozen-operating-point-v1"
        or _sha(frozen.get("model_sha256"), "frozen model_sha256")
        != expected_model_sha256
    ):
        raise CaptureSetIntegrityError("Frozen operating-point identity mismatch")
    selection_sequences = frozen.get("selection_sequences")
    if (
        not isinstance(selection_sequences, dict)
        or selection_sequences.get("test") != []
    ):
        raise CaptureSetIntegrityError(
            "Frozen selection must explicitly record zero test sequences"
        )
    evidence = frozen.get("selection_evidence")
    if not isinstance(evidence, list) or not evidence:
        raise CaptureSetIntegrityError("Frozen selection evidence is empty")
    expected_training_sequences = set(selection_sequences.get("training", []))
    expected_validation_sequences = set(selection_sequences.get("validation", []))
    if not expected_training_sequences or not expected_validation_sequences:
        raise CaptureSetIntegrityError(
            "Frozen selection must name training and validation sequences"
        )
    frozen_ranks = frozen.get("rank_schedule")
    if (
        not isinstance(frozen_ranks, list)
        or not frozen_ranks
        or any(not isinstance(value, int) for value in frozen_ranks)
    ):
        raise CaptureSetIntegrityError("Frozen rank schedule is invalid")
    verified: list[dict[str, Any]] = []
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise CaptureSetIntegrityError(
                f"selection_evidence[{index}] is not an object"
            )
        result_path = _selection_artifact(root, item, "path", "sha256")
        config_path = _selection_artifact(
            root, item, "resolved_config_path", "resolved_config_sha256"
        )
        basis_path = _selection_artifact(
            root, item, "basis_training_path", "basis_training_sha256"
        )
        config = read_json(config_path)
        basis = read_json(basis_path)
        if not isinstance(config, dict) or not isinstance(basis, dict):
            raise CaptureSetIntegrityError(
                f"Frozen selection config/basis is invalid at index {index}"
            )
        basis_sha = _sha(item.get("basis_sha256"), "basis_sha256")
        if _sha(basis.get("basis_sha256"), "basis_training basis_sha256") != basis_sha:
            raise CaptureSetIntegrityError(
                f"Frozen basis identity mismatch at selection_evidence[{index}]"
            )
        if (
            item.get("evidence_grade")
            not in ("empirical_shadow_agreement", "nominal_vjp_oracle")
            or item.get("certificate_claim") is not False
        ):
            raise CaptureSetIntegrityError(
                "Frozen selection evidence must be non-certificate grade A/B"
            )
        train_traces = config.get("train_trace")
        eval_traces = config.get("eval_trace")
        if (
            not isinstance(train_traces, list)
            or len(train_traces) != 1
            or not isinstance(eval_traces, list)
            or len(eval_traces) != 1
        ):
            raise CaptureSetIntegrityError(
                "Frozen screening evidence must name one train and one evaluation trace"
            )
        training_trace = _validate_selection_trace(
            root,
            train_traces[0],
            expected_manifest_sha256=item.get(
                "training_trace_manifest_sha256"
            ),
            expected_level0_sha256=item.get(
                "training_level0_validation_sha256"
            ),
            expected_sequence_ids=expected_training_sequences,
            label="training",
            expected_model_sha256=expected_model_sha256,
        )
        evaluation_trace = _validate_selection_trace(
            root,
            eval_traces[0],
            expected_manifest_sha256=item.get(
                "evaluation_trace_manifest_sha256"
            ),
            expected_level0_sha256=item.get(
                "evaluation_level0_validation_sha256"
            ),
            expected_sequence_ids=expected_validation_sequences,
            label="evaluation",
            expected_model_sha256=expected_model_sha256,
        )
        expected_command = {
            "empirical_shadow_agreement": "empirical",
            "nominal_vjp_oracle": "nominal",
        }[str(item["evidence_grade"])]
        config_ranks = config.get("ranks")
        if (
            config.get("command") != expected_command
            or config.get("split") != "validation"
            or config.get("basis_method") != frozen.get("basis_method")
            or config.get("codec") != frozen.get("codec")
            or _integer(
                config.get("coefficient_precision"),
                "selection coefficient_precision",
            )
            != _integer(
                frozen.get("coefficient_precision_bits"),
                "frozen coefficient_precision_bits",
            )
            or not isinstance(config_ranks, list)
            or not config_ranks
            or config_ranks != frozen_ranks[: len(config_ranks)]
        ):
            raise CaptureSetIntegrityError(
                f"Frozen selection resolved_config semantics mismatch at index {index}"
            )
        config_run_id = config.get("run_id")
        if not isinstance(config_run_id, str) or not config_run_id:
            raise CaptureSetIntegrityError("Frozen selection config has no run_id")
        output_value = config.get("output")
        if not isinstance(output_value, str) or not output_value:
            raise CaptureSetIntegrityError("Frozen selection config has no output path")
        configured_output = Path(output_value)
        if not configured_output.is_absolute():
            configured_output = root / configured_output
        if _inside(root, configured_output, "selection output") != result_path.parent:
            raise CaptureSetIntegrityError(
                "Frozen selection result is outside its configured output directory"
            )
        if expected_command == "empirical" and _integer(
            config.get("competitor_k"), "selection competitor_k"
        ) != _integer(frozen.get("competitor_k"), "frozen competitor_k"):
            raise CaptureSetIntegrityError(
                "Empirical selection competitor_k differs from frozen value"
            )
        basis_sequences = basis.get("training_sequences")
        if (
            basis.get("method") != frozen.get("basis_method")
            or not isinstance(basis_sequences, list)
            or set(basis_sequences) != expected_training_sequences
        ):
            raise CaptureSetIntegrityError(
                "Basis training sequence/method differs from frozen selection"
            )

        rows = _read_selection_csv(result_path)
        row_sequences = {str(row.get("sequence_id", "")) for row in rows}
        row_ranks = {
            _integer(row.get("rank"), "selection row rank") for row in rows
        }
        expected_trace_identities = {
            evaluation_trace["manifest_sha256"],
            evaluation_trace["tensors_payload_sha256"],
        }
        required_row_values = {
            "run_id": config_run_id,
            "model_sha": expected_model_sha256,
            "split": "validation",
            "evidence_grade": item["evidence_grade"],
            "candidate_source": frozen.get("candidate_source"),
            "suffix_depth": str(frozen.get("suffix_depth")),
            "approximation_scope": frozen.get("approximation_scope"),
            "codec": frozen.get("codec"),
            "basis": frozen.get("basis_method"),
            "coefficient_precision": str(
                frozen.get("coefficient_precision_bits")
            ),
            "target_dtype": frozen.get("target_dtype"),
        }
        for row_number, row in enumerate(rows, 2):
            for field, expected_value in required_row_values.items():
                if str(row.get(field, "")) != str(expected_value):
                    raise CaptureSetIntegrityError(
                        f"Frozen selection CSV {field} mismatch on row {row_number}"
                    )
            if str(row.get("trace_sha", "")).lower() not in expected_trace_identities:
                raise CaptureSetIntegrityError(
                    "Frozen selection CSV trace identity matches neither the "
                    "authenticated manifest nor disclosed legacy tensors payload"
                )
            if _integer(
                row.get("competitor_K"), "selection row competitor_K"
            ) != _integer(config.get("competitor_k"), "config competitor_k"):
                raise CaptureSetIntegrityError(
                    f"Frozen selection competitor_K mismatch on row {row_number}"
                )
        if row_sequences != expected_validation_sequences or row_ranks != set(
            config_ranks
        ):
            raise CaptureSetIntegrityError(
                "Frozen selection CSV sequence/rank coverage differs from config"
            )
        if any(
            sequence in set(selection_sequences.get("test", []))
            for sequence in row_sequences
        ):
            raise CaptureSetIntegrityError("Frozen selection CSV contains a test row")
        verified.append(
            {
                "result_path": str(result_path),
                "result_sha256": _sha(item.get("sha256"), "sha256"),
                "resolved_config_sha256": _sha(
                    item.get("resolved_config_sha256"),
                    "resolved_config_sha256",
                ),
                "basis_training_sha256": _sha(
                    item.get("basis_training_sha256"),
                    "basis_training_sha256",
                ),
                "basis_sha256": basis_sha,
                "training_trace_manifest_sha256": training_trace[
                    "manifest_sha256"
                ],
                "evaluation_trace_manifest_sha256": evaluation_trace[
                    "manifest_sha256"
                ],
                "training_level0_validation_sha256": training_trace[
                    "level0_validation_sha256"
                ],
                "evaluation_level0_validation_sha256": evaluation_trace[
                    "level0_validation_sha256"
                ],
                "selection_csv_sequence_ids": sorted(row_sequences),
                "selection_csv_ranks": sorted(row_ranks),
                "selection_csv_trace_identity_kind": (
                    "authenticated_manifest"
                    if all(
                        str(row.get("trace_sha", "")).lower()
                        == evaluation_trace["manifest_sha256"]
                        for row in rows
                    )
                    else "legacy_tensors_payload_disclosed_not_label_binding"
                ),
                "evidence_grade": item["evidence_grade"],
            }
        )
    return {
        "status": "pass",
        "frozen_operating_point_sha256": observed_frozen_sha,
        "selection_evidence_count": len(verified),
        "selection_evidence": verified,
        "test_selection_sequence_count": 0,
    }


def _validate_part(
    capture_root: Path,
    capture_set: Mapping[str, Any],
    entry: Mapping[str, Any],
    expected_split_by_sequence: Mapping[str, str],
) -> dict[str, Any]:
    sequence_id = entry.get("sequence_id")
    split = entry.get("split")
    if not isinstance(sequence_id, str) or not sequence_id:
        raise CaptureSetIntegrityError("Capture part has no sequence_id")
    if not isinstance(split, str) or expected_split_by_sequence.get(sequence_id) != split:
        raise CaptureSetIntegrityError(
            f"Capture part split mismatch for sequence {sequence_id!r}"
        )
    offset = _integer(entry.get("capture_token_offset"), "capture_token_offset")
    committed = _integer(
        entry.get("committed_token_count"), "committed_token_count", minimum=1
    )
    resume = _integer(
        entry.get("resume_capture_token_offset"),
        "resume_capture_token_offset",
        minimum=1,
    )
    if resume != offset + committed:
        raise CaptureSetIntegrityError(
            f"Capture resume offset mismatch for {sequence_id}"
        )
    directory_value = entry.get("part_directory")
    if not isinstance(directory_value, str) or not directory_value:
        raise CaptureSetIntegrityError(f"Capture part {sequence_id} has no directory")
    part_dir = _inside(
        capture_root, Path(directory_value), f"{sequence_id}.part_directory"
    )
    expected_name = f"{sequence_id}__offset_{offset:03d}"
    if part_dir.parent != capture_root or part_dir.name != expected_name:
        raise CaptureSetIntegrityError(
            f"Capture part path is not its canonical immutable child: {part_dir}"
        )
    if not part_dir.is_dir():
        raise CaptureSetIntegrityError(f"Capture part directory is absent: {part_dir}")
    manifest_path = part_dir / "manifest.json"
    level0_path = part_dir / "level0_validation.json"
    if not manifest_path.is_file() or not level0_path.is_file():
        raise CaptureSetIntegrityError(
            f"Capture part lacks manifest or Level-0 validation: {part_dir}"
        )
    expected_manifest_sha = _sha(
        entry.get("manifest_sha256"), f"{sequence_id}.manifest_sha256"
    )
    observed_manifest_sha = sha256_file(manifest_path)
    if observed_manifest_sha != expected_manifest_sha:
        raise CaptureSetIntegrityError(
            f"Authenticated raw manifest SHA mismatch for {sequence_id}"
        )
    expected_level0_sha = _sha(
        entry.get("level0_validation_sha256"),
        f"{sequence_id}.level0_validation_sha256",
    )
    if sha256_file(level0_path) != expected_level0_sha:
        raise CaptureSetIntegrityError(
            f"Level-0 validation SHA mismatch for {sequence_id}"
        )

    manifest = read_json(manifest_path)
    level0 = read_json(level0_path)
    if not isinstance(manifest, dict) or not isinstance(level0, dict):
        raise CaptureSetIntegrityError(f"Part metadata is not an object: {part_dir}")
    if (
        manifest.get("format") != RAW_FORMAT
        or manifest.get("mode") != "capture"
        or manifest.get("run_status") != "complete"
        or entry.get("run_status") != "complete"
        or manifest.get("scientific_trace_format") is not False
    ):
        raise CaptureSetIntegrityError(f"Raw capture contract is incomplete: {part_dir}")
    if (
        manifest.get("sequence_id") != sequence_id
        or manifest.get("prompt_domain") != entry.get("prompt_domain")
        or _integer(
            manifest.get("capture_token_offset"), "manifest capture_token_offset"
        )
        != offset
        or _integer(
            manifest.get("committed_token_count"), "manifest committed_token_count"
        )
        != committed
        or _integer(
            manifest.get("resume_capture_token_offset"),
            "manifest resume_capture_token_offset",
        )
        != resume
    ):
        raise CaptureSetIntegrityError(
            f"Raw manifest identity/count mismatch for {sequence_id}"
        )
    model_sha = _sha(capture_set.get("model_sha256"), "capture-set model_sha256")
    if (
        _sha(manifest.get("expected_model_sha256"), "expected_model_sha256")
        != model_sha
        or _sha(manifest.get("observed_model_sha256"), "observed_model_sha256")
        != model_sha
        or manifest.get("model_sha256_verified_by_tool") is not True
        or manifest.get("llama_cpp_commit") != capture_set.get("llama_cpp_commit")
    ):
        raise CaptureSetIntegrityError(f"Model/backend identity mismatch for {sequence_id}")
    if manifest.get("model_open_policy") != {
        "read_only": True,
        "mmap": True,
        "mlock": False,
    }:
        raise CaptureSetIntegrityError(f"Unsafe model-open policy for {sequence_id}")
    execution = manifest.get("execution")
    if (
        not isinstance(execution, dict)
        or execution.get("teacher_forced") is not True
        or execution.get("free_generation") is not False
        or execution.get("warmup") is not False
        or _integer(execution.get("n_batch"), "n_batch") != 1
        or _integer(execution.get("n_ubatch"), "n_ubatch") != 1
        or _integer(execution.get("threads"), "threads") != 1
    ):
        raise CaptureSetIntegrityError(
            f"Execution contract mismatch for {sequence_id}"
        )
    q8 = manifest.get("q8_avx2_arithmetic_contract")
    floating = q8.get("floating_point_environment") if isinstance(q8, dict) else None
    if (
        not isinstance(q8, dict)
        or q8.get("contract_id") != Q8_CONTRACT_ID
        or q8.get("status") != "enforced_and_verified"
        or q8.get("grade_c_projection_arithmetic_ready") is not True
        or q8.get("single_thread_execution") is not True
        or not isinstance(floating, dict)
        or floating.get("rounding_mode") != "round_to_nearest_ties_to_even"
        or floating.get("flush_to_zero") is not False
        or floating.get("denormals_are_zero") is not False
        or floating.get("verified_initially") is not True
        or floating.get("verified_at_completion") is not True
    ):
        raise CaptureSetIntegrityError(
            f"Pinned Q8 arithmetic contract is not authenticated for {sequence_id}"
        )
    queue = manifest.get("queue")
    if not isinstance(queue, dict) or _integer(
        queue.get("dropped_record_count"), "dropped_record_count"
    ) != 0:
        raise CaptureSetIntegrityError(f"Capture records were dropped for {sequence_id}")
    if (
        manifest.get("raw_dtype_preserved") is not True
        or manifest.get("final_logits_written") is not True
    ):
        raise CaptureSetIntegrityError(
            f"Raw dtype or exact-logit output missing for {sequence_id}"
        )
    logit_hashes = manifest.get("final_logits_raw_f32_sha256")
    if (
        not isinstance(logit_hashes, list)
        or len(logit_hashes) != committed
        or any(SHA256_PATTERN.fullmatch(str(value).lower()) is None for value in logit_hashes)
    ):
        raise CaptureSetIntegrityError(
            f"Per-position final-logit hashes are incomplete for {sequence_id}"
        )
    declarations = _verify_declared_files(part_dir, manifest)

    if (
        level0.get("schema") != LEVEL0_SCHEMA
        or level0.get("status") != "pass"
        or level0.get("certification_claim") != "none_level0_trace_validation_only"
        or _integer(level0.get("soundness_failures"), "soundness_failures") != 0
        or level0.get("sequence_id") != sequence_id
        or _sha(level0.get("model_sha256"), "level0 model_sha256") != model_sha
        or _integer(level0.get("committed_tokens"), "level0 committed_tokens")
        != committed
        or _integer(level0.get("full_logits_records"), "full_logits_records")
        != committed
        or level0.get("callback_result_output_matches_exported_logits") is not True
    ):
        raise CaptureSetIntegrityError(
            f"Level-0 validation contract mismatch for {sequence_id}"
        )
    verified = level0.get("raw_file_checksums_verified")
    if not isinstance(verified, dict):
        raise CaptureSetIntegrityError(
            f"Level-0 raw checksum map is missing for {sequence_id}"
        )
    for name in MANDATORY_LABEL_BOUND_FILES:
        if str(verified.get(name, "")).lower() != declarations[name]["sha256"]:
            raise CaptureSetIntegrityError(
                f"Level-0 checksum does not bind {name} for {sequence_id}"
            )
    if str(level0.get("trace_manifest_sha256", "")).lower() != observed_manifest_sha:
        raise CaptureSetIntegrityError(
            f"Level-0 validation does not bind raw manifest for {sequence_id}"
        )
    return {
        "sequence_id": sequence_id,
        "split": split,
        "prompt_domain": entry.get("prompt_domain"),
        "capture_token_offset": offset,
        "committed_token_count": committed,
        "manifest_sha256": observed_manifest_sha,
        "level0_validation_sha256": expected_level0_sha,
        "authenticated_label_files": sorted(MANDATORY_LABEL_BOUND_FILES),
    }


def validate_capture_set(
    work_dir: Path | str,
    capture_set_path: Path | str,
    *,
    expected_status: str = "complete",
    expected_model_sha256: str = AUTHORITATIVE_MODEL_SHA256,
    expected_sequence_count: int | None = None,
    expected_positions: int | None = None,
    frozen_operating_point: Path | str | None = None,
    expected_frozen_sha256: str | None = None,
) -> dict[str, Any]:
    work_root = Path(work_dir).resolve()
    set_path = _inside(work_root, Path(capture_set_path), "capture_set_path")
    trace_root = _inside(work_root, work_root / "traces", "trace root")
    try:
        set_path.relative_to(trace_root)
    except ValueError as exc:
        raise CaptureSetIntegrityError("capture_set.json must be under WORK_DIR/traces") from exc
    if set_path.name != "capture_set.json" or not set_path.is_file():
        raise CaptureSetIntegrityError(f"Invalid capture-set path: {set_path}")
    capture_root = set_path.parent.resolve()
    capture_set_sha = sha256_file(set_path)
    capture_set = read_json(set_path)
    if not isinstance(capture_set, dict):
        raise CaptureSetIntegrityError("capture_set.json must contain an object")
    if (
        capture_set.get("schema") != CAPTURE_SET_SCHEMA
        or capture_set.get("run_status") != expected_status
        or capture_set.get("evidence_grade")
        != "empirical_capture_backend_certificate"
        or capture_set.get("certification_claim")
        != "none_level0_trace_capture_only"
        or capture_set.get("whole_sequence_split_isolation") is not True
        or capture_set.get("llama_cpp_commit") != PINNED_LLAMA_COMMIT
        or _sha(capture_set.get("model_sha256"), "model_sha256")
        != expected_model_sha256
    ):
        raise CaptureSetIntegrityError("Capture-set top-level contract mismatch")
    split_sequences = _validate_corpus(work_root, capture_set)
    expected_split_by_sequence = {
        sequence_id: split
        for split, values in split_sequences.items()
        for sequence_id in values
    }
    parts = capture_set.get("immutable_parts")
    if not isinstance(parts, list) or not parts or not all(
        isinstance(entry, dict) for entry in parts
    ):
        raise CaptureSetIntegrityError("Capture set has no immutable part objects")
    authenticated = [
        _validate_part(
            capture_root, capture_set, entry, expected_split_by_sequence
        )
        for entry in parts
    ]
    part_directories = [str(entry.get("part_directory")) for entry in parts]
    if len(part_directories) != len(set(part_directories)):
        raise CaptureSetIntegrityError("Duplicate immutable part directory")
    coverage: dict[str, list[tuple[int, int]]] = defaultdict(list)
    part_split_by_sequence: dict[str, str] = {}
    for part in authenticated:
        sequence_id = str(part["sequence_id"])
        split = str(part["split"])
        prior = part_split_by_sequence.setdefault(sequence_id, split)
        if prior != split:
            raise CaptureSetIntegrityError(
                f"Sequence {sequence_id} crosses capture-set splits"
            )
        start = int(part["capture_token_offset"])
        stop = start + int(part["committed_token_count"])
        coverage[sequence_id].append((start, stop))
    expected_per_sequence = _integer(
        capture_set.get("committed_positions_per_sequence_target"),
        "committed_positions_per_sequence_target",
        minimum=1,
    )
    if set(coverage) != set(expected_split_by_sequence):
        missing = sorted(set(expected_split_by_sequence) - set(coverage))
        extra = sorted(set(coverage) - set(expected_split_by_sequence))
        raise CaptureSetIntegrityError(
            f"Capture sequence set mismatch; missing={missing}, extra={extra}"
        )
    for sequence_id, intervals in coverage.items():
        cursor = 0
        for start, stop in sorted(intervals):
            if start != cursor or stop <= start:
                raise CaptureSetIntegrityError(
                    f"Capture offsets overlap or leave a gap for {sequence_id}"
                )
            cursor = stop
        if cursor != expected_per_sequence:
            raise CaptureSetIntegrityError(
                f"Capture coverage for {sequence_id} ends at {cursor}, "
                f"expected {expected_per_sequence}"
            )
    sequence_count = len(coverage)
    positions = sum(
        int(part["committed_token_count"]) for part in authenticated
    )
    if (
        sequence_count
        != _integer(capture_set.get("sequence_count_target"), "sequence_count_target")
        or positions
        != _integer(
            capture_set.get("committed_positions_target"),
            "committed_positions_target",
        )
        or positions
        != _integer(
            capture_set.get("committed_positions_observed"),
            "committed_positions_observed",
        )
    ):
        raise CaptureSetIntegrityError("Capture-set aggregate counts are inconsistent")
    if expected_sequence_count is not None and sequence_count != expected_sequence_count:
        raise CaptureSetIntegrityError(
            f"Expected {expected_sequence_count} sequences, found {sequence_count}"
        )
    if expected_positions is not None and positions != expected_positions:
        raise CaptureSetIntegrityError(
            f"Expected {expected_positions} positions, found {positions}"
        )
    split_counts = Counter(part_split_by_sequence.values())
    expected_split_counts = {
        split: len(values) for split, values in split_sequences.items()
    }
    if dict(split_counts) != expected_split_counts:
        raise CaptureSetIntegrityError(
            f"Authenticated split counts differ: {dict(split_counts)} "
            f"!= {expected_split_counts}"
        )
    manifest_chain = hashlib.sha256(
        "\n".join(
            sorted(
                f"{part['sequence_id']}:{part['capture_token_offset']}:"
                f"{part['manifest_sha256']}:{part['level0_validation_sha256']}"
                for part in authenticated
            )
        ).encode("ascii")
    ).hexdigest()
    frozen_selection = None
    if frozen_operating_point is not None:
        if expected_frozen_sha256 is None:
            raise CaptureSetIntegrityError(
                "expected_frozen_sha256 is required with frozen_operating_point"
            )
        frozen_selection = validate_frozen_selection(
            work_root,
            frozen_operating_point,
            expected_frozen_sha256=expected_frozen_sha256,
            expected_model_sha256=expected_model_sha256,
        )
    return {
        "schema": "rankbounds-token-certification-capture-set-integrity-v1",
        "status": "pass",
        "capture_set_path": str(set_path),
        "capture_set_sha256": capture_set_sha,
        "model_sha256": expected_model_sha256,
        "sequence_count": sequence_count,
        "committed_positions": positions,
        "split_sequence_counts": dict(sorted(split_counts.items())),
        "immutable_part_count": len(authenticated),
        "authenticated_manifest_chain_sha256": manifest_chain,
        "authenticated_label_files_per_part": sorted(MANDATORY_LABEL_BOUND_FILES),
        "tensor_values_decoded": False,
        "test_split_analysed": False,
        "frozen_selection_integrity": frozen_selection,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--capture-set", required=True)
    parser.add_argument("--expected-status", default="complete")
    parser.add_argument(
        "--expected-model-sha256", default=AUTHORITATIVE_MODEL_SHA256
    )
    parser.add_argument("--expected-sequence-count", type=int)
    parser.add_argument("--expected-positions", type=int)
    parser.add_argument("--frozen-operating-point")
    parser.add_argument("--expected-frozen-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = validate_capture_set(
            args.work_dir,
            args.capture_set,
            expected_status=args.expected_status,
            expected_model_sha256=args.expected_model_sha256,
            expected_sequence_count=args.expected_sequence_count,
            expected_positions=args.expected_positions,
            frozen_operating_point=args.frozen_operating_point,
            expected_frozen_sha256=args.expected_frozen_sha256,
        )
    except (OSError, CaptureSetIntegrityError) as exc:
        print(f"capture_set_integrity failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
