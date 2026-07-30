"""Fail-closed attestation for a corrected Grade-B nominal VJP run.

This utility reads run metadata/CSV output and decodes only the training-basis
JSON needed to verify its internal hash and identity. It does not open any
trace tensor, test tensor, logit payload, or model file.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_WORK_DIR = SCRIPT_PATH.parents[1]
SRC_DIR = DEFAULT_WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import implementation_freeze


ATTESTATION_SCHEMA = "rankbounds-token-certification-nominal-run-attestation-v1"
PRECOMMIT_SCHEMA = (
    "rankbounds-token-certification-nominal-run-attestation-precommit-v1"
)
EVIDENCE_GRADE = "nominal_vjp_oracle"
VJP_TARGET_CONTRACT = (
    "continuous_float64_rmsnorm_plus_"
    "dequantized_q8_real_unembedding_surrogate"
)
LOCAL_ERROR_DEFINITION = "matched_shadow_local_delta_v2"
AUTHORITATIVE_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
FREEZE_RELATIVE_PATH = "config/evaluation_implementation_freeze.json"
FINAL_DOWN_RELATIVE_PATH = "src/token_certification/final_down.py"
CLI_RELATIVE_PATH = "src/token_certification/cli.py"
CSV_NAME = "nominal_vjp_oracle.csv"
CANDIDATE_SOURCE = (
    "q8fp2_progressive_rank_dequantized_q8_real_head_shadow"
)
APPROXIMATION_SCOPE = "final_selected_expert_down_only"
TARGET_DTYPE = "authoritative_q8_backend_f32_output"
PRECISION_NAMES = {
    64: "float64",
    32: "float32",
    16: "int16_row_scaled",
    8: "int8_row_scaled",
    4: "int4_row_scaled",
}

CURRENT_CSV_SCHEMA = (
    "run_id",
    "model_sha",
    "trace_sha",
    "split",
    "evidence_grade",
    "candidate_source",
    "suffix_depth",
    "approximation_scope",
    "codec",
    "basis",
    "rank",
    "coefficient_precision",
    "competitor_K",
    "target_dtype",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "candidate_token",
    "competitor_token",
    "nominal_bound",
    "nominal_tail_bound",
    "coefficient_contribution",
    "arithmetic_contribution",
    "backend_contribution",
    "actual_linearized_local_error",
    "sum_absolute_expert_local_error",
    "actual_whole_suffix_margin_error",
    "shadow_margin",
    "would_clear_shadow_margin",
    "vjp_target_contract",
)

SOURCE_FRAGMENTS = (
    (
        "signed_expert_aggregation",
        (
            "            signed_actual_linearized += expert_local_error",
            "            sum_absolute_expert_local += abs(expert_local_error)",
        ),
    ),
    (
        "reported_local_error_fields",
        (
            "                actual_linearized_local_error=abs(",
            "                    signed_actual_linearized",
            "                ),",
            "                sum_absolute_expert_local_error=(",
            "                    sum_absolute_expert_local",
            "                ),",
        ),
    ),
)


class NominalAttestationError(ValueError):
    """Raised when a nominal run cannot be attested."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, path: Path, field: str) -> Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise NominalAttestationError(f"{field} escapes WORK_DIR") from exc
    return resolved


def _is_symbolic_or_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    # FILE_ATTRIBUTE_REPARSE_POINT covers Windows junctions and other
    # path-rewriting reparse points that pathlib.is_symlink may not identify.
    return bool(attributes & 0x400)


def _regular_file(path: Path, field: str) -> Path:
    if not path.is_file() or _is_symbolic_or_reparse(path):
        raise NominalAttestationError(f"{field} is absent or symbolic: {path}")
    return path


def _stable_read_bytes(path: Path, field: str) -> bytes:
    _regular_file(path, field)
    before = path.stat()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise NominalAttestationError(f"cannot read {field}: {exc}") from exc
    after = path.stat()
    identity_before = (
        before.st_size,
        before.st_mtime_ns,
        getattr(before, "st_ino", None),
    )
    identity_after = (
        after.st_size,
        after.st_mtime_ns,
        getattr(after, "st_ino", None),
    )
    if identity_before != identity_after or len(data) != after.st_size:
        raise NominalAttestationError(f"{field} changed while being read")
    return data


def _decode_json_bytes(data: bytes, field: str) -> Any:
    def reject_pairs(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise NominalAttestationError(
                    f"{field} contains duplicate JSON key {key!r}"
                )
            result[key] = value
        return result

    try:
        text = data.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=reject_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                NominalAttestationError(
                    f"{field} contains forbidden JSON constant {value}"
                )
            ),
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise NominalAttestationError(f"cannot decode {field}: {exc}") from exc


def _read_json(path: Path, field: str) -> tuple[dict[str, Any], bytes]:
    data = _stable_read_bytes(path, field)
    payload = _decode_json_bytes(data, field)
    if not isinstance(payload, dict):
        raise NominalAttestationError(f"{field} must contain a JSON object")
    return payload, data


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_bytes(path, _json_bytes(payload))


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], bytes]:
    data = _stable_read_bytes(path, CSV_NAME)
    try:
        text = data.decode("utf-8")
    except UnicodeError as exc:
        raise NominalAttestationError(f"{CSV_NAME} is not UTF-8: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fieldnames = list(reader.fieldnames or ())
    if not fieldnames:
        raise NominalAttestationError(f"{CSV_NAME} has no header")
    if len(fieldnames) != len(set(fieldnames)):
        raise NominalAttestationError(f"{CSV_NAME} has duplicate columns")
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise NominalAttestationError(f"cannot parse {CSV_NAME}: {exc}") from exc
    if any(None in row for row in rows):
        raise NominalAttestationError(f"{CSV_NAME} has rows wider than its header")
    return fieldnames, rows, data


def _csv_record_count(path: Path, field: str) -> int:
    if not path.exists():
        return 0
    data = _stable_read_bytes(path, field)
    if not data:
        return 0
    try:
        text = data.decode("utf-8")
        reader = csv.reader(io.StringIO(text, newline=""))
        rows = list(reader)
    except (UnicodeError, csv.Error) as exc:
        raise NominalAttestationError(f"cannot parse {field}: {exc}") from exc
    return max(len(rows) - 1, 0)


def _finite_nonnegative(row: Mapping[str, str], field: str, row_number: int) -> None:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise NominalAttestationError(
            f"{CSV_NAME} row {row_number} has invalid {field}"
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise NominalAttestationError(
            f"{CSV_NAME} row {row_number} has non-finite/negative {field}"
        )


def _has_truthy_certificate_claim(value: Any, path: str = "summary") -> str | None:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if "certif" in key.lower() and child not in (False, None, 0, "", [], {}):
                return child_path
            nested = _has_truthy_certificate_claim(child, child_path)
            if nested:
                return nested
    elif isinstance(value, list):
        for index, child in enumerate(value):
            nested = _has_truthy_certificate_claim(child, f"{path}[{index}]")
            if nested:
                return nested
    return None


def _locate_fragments(source: bytes) -> list[dict[str, Any]]:
    try:
        lines = source.decode("utf-8").splitlines()
    except UnicodeError as exc:
        raise NominalAttestationError(
            f"{FINAL_DOWN_RELATIVE_PATH} is not UTF-8"
        ) from exc
    results: list[dict[str, Any]] = []
    for name, fragment in SOURCE_FRAGMENTS:
        width = len(fragment)
        matches = [
            index
            for index in range(len(lines) - width + 1)
            if tuple(lines[index : index + width]) == fragment
        ]
        if len(matches) != 1:
            raise NominalAttestationError(
                f"corrected source fragment {name!r} occurs {len(matches)} times"
            )
        start = matches[0]
        snippet = "\n".join(fragment) + "\n"
        results.append(
            {
                "name": name,
                "line_start": start + 1,
                "line_end": start + width,
                "lines": list(fragment),
                "snippet_sha256": _sha256_bytes(snippet.encode("utf-8")),
            }
        )
    return results


def _freeze_sources(
    work_dir: Path,
    frozen: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    entries = frozen.get("code_files")
    if not isinstance(entries, list):
        raise NominalAttestationError("freeze code_files is absent")
    by_path: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise NominalAttestationError("freeze contains malformed code entry")
        path = str(entry["path"])
        if path in by_path:
            raise NominalAttestationError(f"freeze repeats code entry {path}")
        by_path[path] = entry

    sources: dict[str, Any] = {}
    fragments: list[dict[str, Any]] = []
    for relative in (FINAL_DOWN_RELATIVE_PATH, CLI_RELATIVE_PATH):
        entry = by_path.get(relative)
        if entry is None:
            raise NominalAttestationError(f"freeze omits {relative}")
        path = _regular_file(work_dir / relative, relative)
        data = _stable_read_bytes(path, relative)
        actual = _sha256_bytes(data)
        if actual != entry.get("sha256") or len(data) != entry.get("bytes"):
            raise NominalAttestationError(f"{relative} does not match freeze")
        sources[relative] = {
            "bytes": len(data),
            "sha256": actual,
            "freeze_sha256": entry["sha256"],
        }
        if relative == FINAL_DOWN_RELATIVE_PATH:
            fragments = _locate_fragments(data)
    return sources, fragments


def _config_path(work_dir: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise NominalAttestationError(f"resolved_config {field} is absent")
    path = Path(value)
    if not path.is_absolute():
        path = work_dir / path
    if _is_symbolic_or_reparse(path):
        raise NominalAttestationError(
            f"resolved_config {field} must not be symbolic"
        )
    return _inside(work_dir, path, f"resolved_config {field}")


def _validate_model_provenance(
    work_dir: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    repository_root = work_dir.parents[1]
    authoritative_model = (
        repository_root / "Qwen3.6-35B-A3B-Q8_0.gguf"
    ).resolve()
    model_value = config.get("model")
    if not isinstance(model_value, str) or Path(model_value).resolve() != authoritative_model:
        raise NominalAttestationError(
            "resolved_config model is not the authoritative GGUF"
        )
    verification_path = _config_path(
        work_dir, config.get("verification"), "verification"
    )
    expected_verification = (
        work_dir / "provenance" / "model_verification.json"
    ).resolve()
    if verification_path != expected_verification:
        raise NominalAttestationError(
            "resolved_config verification is not WORK_DIR model verification"
        )
    verification, verification_bytes = _read_json(
        verification_path, "model_verification.json"
    )
    model = verification.get("model")
    if not isinstance(model, dict):
        raise NominalAttestationError("model verification has no model object")
    if (
        model.get("expected_sha256") != AUTHORITATIVE_MODEL_SHA256
        or model.get("observed_sha256") != AUTHORITATIVE_MODEL_SHA256
        or model.get("sha256_verified") is not True
        or model.get("model_modified") is not False
    ):
        raise NominalAttestationError(
            "authoritative model verification is not a passing hash check"
        )
    return {
        "authoritative_model_path": str(authoritative_model),
        "authoritative_model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "model_verification_path": verification_path.relative_to(
            work_dir
        ).as_posix(),
        "model_verification_sha256": _sha256_bytes(verification_bytes),
    }


def _validate_trace_provenance(
    work_dir: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    split = config.get("split")
    if not isinstance(split, str) or not split:
        raise NominalAttestationError("resolved_config split is absent")
    train_values = config.get("train_trace")
    eval_values = config.get("eval_trace")
    if (
        not isinstance(train_values, list)
        or not train_values
        or not isinstance(eval_values, list)
        or not eval_values
    ):
        raise NominalAttestationError(
            "resolved_config train/eval trace lists are absent"
        )

    role_paths: dict[str, list[Path]] = {}
    for role, values in (("train", train_values), ("eval", eval_values)):
        paths: list[Path] = []
        for index, value in enumerate(values):
            path = _config_path(
                work_dir, value, f"{role}_trace[{index}]"
            )
            if (
                not path.is_dir()
                or _is_symbolic_or_reparse(path)
                or path.parent == path
            ):
                raise NominalAttestationError(
                    f"{role} trace is absent or symbolic: {path}"
                )
            paths.append(path)
        if len(paths) != len(set(paths)):
            raise NominalAttestationError(f"{role} trace list contains duplicates")
        role_paths[role] = paths

    capture_roots = {
        path.parent for paths in role_paths.values() for path in paths
    }
    if len(capture_roots) != 1:
        raise NominalAttestationError(
            "train/eval traces do not share one capture-set directory"
        )
    capture_root = next(iter(capture_roots))
    expected_traces_root = (work_dir / "traces").resolve()
    try:
        capture_root.relative_to(expected_traces_root)
    except ValueError as exc:
        raise NominalAttestationError(
            "capture set is outside WORK_DIR/traces"
        ) from exc
    if _is_symbolic_or_reparse(capture_root):
        raise NominalAttestationError("capture-set directory is symbolic")

    capture_path = _regular_file(
        capture_root / "capture_set.json", "capture_set.json"
    )
    capture, capture_bytes = _read_json(capture_path, "capture_set.json")
    if (
        capture.get("schema")
        != "rankbounds-token-certification-capture-set-v1"
        or capture.get("run_status") != "complete"
        or capture.get("model_sha256") != AUTHORITATIVE_MODEL_SHA256
        or capture.get("whole_sequence_split_isolation") is not True
        or capture.get("committed_positions_observed")
        != capture.get("committed_positions_target")
    ):
        raise NominalAttestationError("capture-set provenance is not complete")
    immutable_parts = capture.get("immutable_parts")
    if (
        not isinstance(immutable_parts, list)
        or not immutable_parts
        or len(immutable_parts) != capture.get("sequence_count_target")
    ):
        raise NominalAttestationError(
            "capture set has no complete immutable-parts index"
        )
    immutable_by_sequence: dict[str, Mapping[str, Any]] = {}
    for part in immutable_parts:
        sequence_id = part.get("sequence_id") if isinstance(part, dict) else None
        if (
            not isinstance(sequence_id, str)
            or not sequence_id
            or sequence_id in immutable_by_sequence
        ):
            raise NominalAttestationError(
                "capture set has malformed/duplicate immutable part"
            )
        immutable_by_sequence[sequence_id] = part

    split_path = _regular_file(
        work_dir / "corpus" / "split_manifest.json", "split_manifest.json"
    )
    split_manifest, split_bytes = _read_json(split_path, "split_manifest.json")
    if (
        _sha256_bytes(split_bytes) != capture.get("split_manifest_sha256")
        or split_manifest.get("corpus_sha256") != capture.get("corpus_sha256")
    ):
        raise NominalAttestationError(
            "capture set and corpus split-manifest hashes disagree"
        )
    split_payload = split_manifest.get("splits")
    if not isinstance(split_payload, dict):
        raise NominalAttestationError("split manifest has no splits")
    sequence_sets: dict[str, set[str]] = {}
    for name in ("train", "validation", "test"):
        entry = split_payload.get(name)
        ids = entry.get("sequence_ids") if isinstance(entry, dict) else None
        if (
            not isinstance(ids, list)
            or not all(isinstance(value, str) and value for value in ids)
            or len(ids) != len(set(ids))
        ):
            raise NominalAttestationError(
                f"split manifest has malformed {name} sequence IDs"
            )
        sequence_sets[name] = set(ids)
    if (
        sequence_sets["train"] & sequence_sets["validation"]
        or sequence_sets["train"] & sequence_sets["test"]
        or sequence_sets["validation"] & sequence_sets["test"]
    ):
        raise NominalAttestationError("whole-sequence splits overlap")
    if split not in sequence_sets:
        raise NominalAttestationError(f"unsupported evaluation split {split!r}")

    trace_records: dict[str, dict[str, Any]] = {}
    trace_artifacts: list[dict[str, Any]] = []
    role_sequence_ids: dict[str, set[str]] = {"train": set(), "eval": set()}
    for role, paths in role_paths.items():
        expected_split = "train" if role == "train" else split
        for path in paths:
            level0_path = _regular_file(
                path / "level0_validation.json",
                f"{role} level0_validation.json",
            )
            level0, level0_bytes = _read_json(
                level0_path, f"{role} level0_validation.json"
            )
            manifest_path = _regular_file(
                path / "manifest.json", f"{role} manifest.json"
            )
            manifest_bytes = _stable_read_bytes(
                manifest_path, f"{role} manifest.json"
            )
            manifest_sha = _sha256_bytes(manifest_bytes)
            sequence_id = level0.get("sequence_id")
            if (
                level0.get("schema")
                != "rankbounds-token-certification-level0-validation-v1"
                or level0.get("status") != "pass"
                or level0.get("soundness_failures") != 0
                or level0.get("model_sha256") != AUTHORITATIVE_MODEL_SHA256
                or level0.get("trace_manifest_sha256") != manifest_sha
                or not isinstance(sequence_id, str)
                or sequence_id not in sequence_sets[expected_split]
                or level0.get("committed_tokens", 0) <= 0
            ):
                raise NominalAttestationError(
                    f"{role} trace metadata is not a passing {expected_split} trace"
                )
            recorded_directory = level0.get("trace_directory")
            if (
                not isinstance(recorded_directory, str)
                or Path(recorded_directory).resolve() != path
            ):
                raise NominalAttestationError(
                    f"{role} trace directory identity mismatch"
                )
            immutable = immutable_by_sequence.get(sequence_id)
            if (
                not isinstance(immutable, dict)
                or immutable.get("split") != expected_split
                or immutable.get("prompt_domain")
                != level0.get("prompt_domain")
                or immutable.get("run_status") != "complete"
                or immutable.get("capture_token_offset") != 0
                or immutable.get("committed_token_count")
                != level0.get("committed_tokens")
                or immutable.get("manifest_sha256") != manifest_sha
                or immutable.get("level0_validation_sha256")
                != _sha256_bytes(level0_bytes)
                or not isinstance(immutable.get("part_directory"), str)
                or Path(str(immutable["part_directory"])).resolve() != path
            ):
                raise NominalAttestationError(
                    f"{role} trace disagrees with immutable capture-set part"
                )
            if sequence_id in role_sequence_ids[role]:
                raise NominalAttestationError(
                    f"{role} sequence appears in multiple trace directories"
                )
            role_sequence_ids[role].add(sequence_id)
            if role == "eval":
                trace_records[sequence_id] = {
                    "manifest_sha256": manifest_sha,
                    "committed_tokens": int(level0["committed_tokens"]),
                    "prompt_domain": level0.get("prompt_domain"),
                }
            trace_artifacts.append(
                {
                    "role": role,
                    "sequence_id": sequence_id,
                    "trace_directory": path.relative_to(work_dir).as_posix(),
                    "level0_validation_sha256": _sha256_bytes(level0_bytes),
                    "manifest_sha256": manifest_sha,
                    "committed_tokens": int(level0["committed_tokens"]),
                }
            )
    if role_sequence_ids["train"] & role_sequence_ids["eval"]:
        raise NominalAttestationError(
            "training and evaluation trace sequences overlap"
        )
    if role_sequence_ids["eval"] != {
        value["sequence_id"]
        for value in trace_artifacts
        if value["role"] == "eval"
    }:
        raise NominalAttestationError("evaluation trace identity mismatch")

    return {
        "capture_set_path": capture_path.relative_to(work_dir).as_posix(),
        "capture_set_sha256": _sha256_bytes(capture_bytes),
        "capture_set": {
            "corpus_sha256": capture["corpus_sha256"],
            "split_manifest_sha256": capture["split_manifest_sha256"],
            "committed_positions_observed": capture[
                "committed_positions_observed"
            ],
        },
        "split_manifest_path": split_path.relative_to(work_dir).as_posix(),
        "split_manifest_sha256": _sha256_bytes(split_bytes),
        "train_sequence_ids": sorted(role_sequence_ids["train"]),
        "eval_sequence_ids": sorted(role_sequence_ids["eval"]),
        "eval_trace_records": trace_records,
        "trace_artifacts": trace_artifacts,
    }


def _validate_basis_training(
    basis_bytes: bytes,
    config: Mapping[str, Any],
    trace_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    payload = _decode_json_bytes(basis_bytes, "basis_training.json")
    if not isinstance(payload, dict):
        raise NominalAttestationError(
            "basis_training.json must contain a JSON object"
        )
    ranks = config.get("ranks")
    maximum_rank = max(ranks) if isinstance(ranks, list) and ranks else None
    train_sequences = trace_provenance.get("train_sequence_ids")
    if (
        payload.get("available") is not True
        or payload.get("reason") != "available"
        or payload.get("method") != config.get("basis_method")
        or payload.get("requested_rank") != maximum_rank
        or not isinstance(payload.get("supported_rank"), int)
        or payload["supported_rank"] < maximum_rank
        or payload.get("training_sequences") != train_sequences
    ):
        raise NominalAttestationError(
            "basis-training identity disagrees with resolved configuration"
        )
    train_positions = sum(
        int(record["committed_tokens"])
        for record in trace_provenance.get("trace_artifacts", ())
        if record.get("role") == "train"
    )
    # The final-down activation PCA sees one materialised down input for each
    # of the authoritative model's eight selected experts per token.
    expected_samples = train_positions * 8
    if payload.get("training_samples") != expected_samples:
        raise NominalAttestationError(
            "basis-training sample count disagrees with training traces"
        )
    try:
        basis = np.asarray(payload.get("basis"), dtype="<f8")
    except (TypeError, ValueError) as exc:
        raise NominalAttestationError("basis array cannot be decoded") from exc
    if (
        basis.shape != (512, maximum_rank)
        or not np.all(np.isfinite(basis))
    ):
        raise NominalAttestationError(
            "basis array has the wrong shape or non-finite entries"
        )
    contiguous = np.ascontiguousarray(basis, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode("ascii"))
    if contiguous.size:
        digest.update(memoryview(contiguous).cast("B"))
    internal_sha = digest.hexdigest()
    if payload.get("basis_sha256") != internal_sha:
        raise NominalAttestationError("basis internal SHA-256 mismatch")
    gram_error = (
        float(
            np.max(
                np.abs(
                    contiguous.T @ contiguous
                    - np.eye(maximum_rank, dtype=np.float64)
                )
            )
        )
        if maximum_rank
        else 0.0
    )
    if not math.isfinite(gram_error) or gram_error > 1e-10:
        raise NominalAttestationError(
            f"basis is not orthonormal within tolerance: {gram_error}"
        )
    return {
        "available": True,
        "method": payload["method"],
        "requested_rank": maximum_rank,
        "supported_rank": payload["supported_rank"],
        "shape": list(contiguous.shape),
        "training_sequences": train_sequences,
        "training_samples": expected_samples,
        "basis_sha256": internal_sha,
        "maximum_orthonormality_error": gram_error,
    }


def _validate_run(
    work_dir: Path,
    run_dir: Path,
) -> dict[str, Any]:
    raw_runs_root = work_dir / "runs"
    if _is_symbolic_or_reparse(raw_runs_root):
        raise NominalAttestationError("WORK_DIR/runs must not be symbolic")
    if _is_symbolic_or_reparse(run_dir):
        raise NominalAttestationError("run directory must not be symbolic")
    runs_root = _inside(work_dir, raw_runs_root, "runs directory")
    resolved_run = _inside(work_dir, run_dir, "run directory")
    if (
        not resolved_run.is_dir()
        or _is_symbolic_or_reparse(resolved_run)
        or resolved_run.parent != runs_root
    ):
        raise NominalAttestationError(
            "run directory must be a non-symbolic direct child of WORK_DIR/runs"
        )
    partials = sorted(
        path.relative_to(resolved_run).as_posix()
        for path in resolved_run.rglob("*.partial")
    )
    if partials:
        raise NominalAttestationError(
            "run is not complete; partial files remain: " + ", ".join(partials)
        )

    config_path = _regular_file(
        resolved_run / "resolved_config.json", "resolved_config.json"
    )
    summary_path = _regular_file(resolved_run / "summary.json", "summary.json")
    csv_path = _regular_file(resolved_run / CSV_NAME, CSV_NAME)
    basis_path = _regular_file(
        resolved_run / "basis_training.json", "basis_training.json"
    )
    basis_bytes = _stable_read_bytes(basis_path, "basis_training.json")
    if not basis_bytes:
        raise NominalAttestationError("basis_training.json is empty")

    config, config_bytes = _read_json(config_path, "resolved_config.json")
    summary, summary_bytes = _read_json(summary_path, "summary.json")
    fieldnames, rows, csv_bytes = _read_csv(csv_path)
    if tuple(fieldnames) != CURRENT_CSV_SCHEMA:
        missing = sorted(set(CURRENT_CSV_SCHEMA) - set(fieldnames))
        extra = sorted(set(fieldnames) - set(CURRENT_CSV_SCHEMA))
        raise NominalAttestationError(
            "nominal CSV is not the corrected current schema; "
            f"missing={missing}, extra={extra}, order_matches=False"
        )
    if not rows:
        raise NominalAttestationError("nominal CSV has no records")

    run_id = resolved_run.name
    if config.get("command") != "nominal":
        raise NominalAttestationError("resolved_config command is not nominal")
    if config.get("run_id") != run_id:
        raise NominalAttestationError("resolved_config run_id does not match directory")
    output = config.get("output")
    if not isinstance(output, str):
        raise NominalAttestationError("resolved_config output does not match run")
    output_path = Path(output)
    if not output_path.is_absolute():
        output_path = work_dir / output_path
    if output_path.resolve() != resolved_run:
        raise NominalAttestationError("resolved_config output does not match run")
    split = config.get("split")
    if not isinstance(split, str) or not split:
        raise NominalAttestationError("resolved_config split is absent")
    model_provenance = _validate_model_provenance(work_dir, config)
    trace_provenance = _validate_trace_provenance(work_dir, config)

    if summary.get("status") != "complete":
        raise NominalAttestationError("summary status is not complete")
    if summary.get("evidence_grade") != EVIDENCE_GRADE:
        raise NominalAttestationError("summary evidence grade is not Grade B")
    if summary.get("certificate_claim") is not False:
        raise NominalAttestationError("summary must set certificate_claim=false")
    truthy_claim = _has_truthy_certificate_claim(summary)
    if truthy_claim:
        raise NominalAttestationError(
            f"summary contains a truthy certificate claim at {truthy_claim}"
        )
    if summary.get("vjp_target_contract") != VJP_TARGET_CONTRACT:
        raise NominalAttestationError("summary VJP target contract mismatch")
    if summary.get("authoritative_backend_vjp") is not False:
        raise NominalAttestationError(
            "summary must set authoritative_backend_vjp=false"
        )
    if summary.get("records") != len(rows):
        raise NominalAttestationError("summary record count does not match CSV")
    blocked_count = _csv_record_count(
        resolved_run / "blocked_records.csv", "blocked_records.csv"
    )
    if summary.get("blocked_tokens") != blocked_count:
        raise NominalAttestationError(
            "summary blocked-token count does not match blocked_records.csv"
        )
    if blocked_count != 0:
        raise NominalAttestationError(
            "corrected nominal attestation requires zero blocked tokens"
        )

    ranks = config.get("ranks")
    if (
        not isinstance(ranks, list)
        or not ranks
        or not all(isinstance(value, int) and value >= 0 for value in ranks)
        or ranks != sorted(set(ranks))
    ):
        raise NominalAttestationError(
            "resolved_config ranks must be unique sorted nonnegative integers"
        )
    competitor_k = config.get("competitor_k")
    if not isinstance(competitor_k, int) or competitor_k <= 0:
        raise NominalAttestationError("resolved_config competitor_k is invalid")
    coefficient_precision = config.get("coefficient_precision")
    if (
        not isinstance(coefficient_precision, int)
        or coefficient_precision not in PRECISION_NAMES
    ):
        raise NominalAttestationError(
            "resolved_config coefficient precision is unsupported"
        )
    expected_precision = PRECISION_NAMES[coefficient_precision]
    basis_method = config.get("basis_method")
    codec = config.get("codec")
    if not isinstance(basis_method, str) or not basis_method:
        raise NominalAttestationError("resolved_config basis method is absent")
    if not isinstance(codec, str) or not codec:
        raise NominalAttestationError("resolved_config codec is absent")
    basis_training = _validate_basis_training(
        basis_bytes, config, trace_provenance
    )

    model_shas: set[str] = set()
    trace_shas: set[str] = set()
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    unique_rows: set[tuple[str, int, int, int]] = set()
    for number, row in enumerate(rows, start=2):
        if row["run_id"] != run_id:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} run_id mismatch"
            )
        if row["split"] != split:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} split mismatch"
            )
        if row["evidence_grade"] != EVIDENCE_GRADE:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} is not Grade B"
            )
        if row["vjp_target_contract"] != VJP_TARGET_CONTRACT:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} VJP target mismatch"
            )
        if row["candidate_source"] != CANDIDATE_SOURCE:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} candidate source mismatch"
            )
        if row["approximation_scope"] != APPROXIMATION_SCOPE:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} approximation scope mismatch"
            )
        if row["target_dtype"] != TARGET_DTYPE:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} target dtype mismatch"
            )
        if row["suffix_depth"] != "1":
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} suffix depth mismatch"
            )
        if row["codec"] != codec or row["basis"] != basis_method:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} basis/codec mismatch"
            )
        if row["coefficient_precision"] != expected_precision:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} coefficient precision mismatch"
            )
        if row["competitor_K"] != str(competitor_k):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} competitor K mismatch"
            )
        for field in (
            "nominal_bound",
            "nominal_tail_bound",
            "coefficient_contribution",
            "arithmetic_contribution",
            "backend_contribution",
            "actual_linearized_local_error",
            "sum_absolute_expert_local_error",
            "actual_whole_suffix_margin_error",
        ):
            _finite_nonnegative(row, field, number)
        try:
            shadow_margin = float(row["shadow_margin"])
        except (TypeError, ValueError) as exc:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} has invalid shadow_margin"
            ) from exc
        if not math.isfinite(shadow_margin):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} has non-finite shadow_margin"
            )
        nominal_bound = float(row["nominal_bound"])
        actual_linearized = float(row["actual_linearized_local_error"])
        sum_absolute = float(row["sum_absolute_expert_local_error"])
        component_sum = math.fsum(
            (
                float(row["nominal_tail_bound"]),
                float(row["coefficient_contribution"]),
                float(row["arithmetic_contribution"]),
                float(row["backend_contribution"]),
            )
        )
        if nominal_bound < component_sum:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} nominal bound is below components"
            )
        if actual_linearized > nominal_bound:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} nominal bound excludes local error"
            )
        if actual_linearized > sum_absolute + 1e-12:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} violates signed-error triangle bound"
            )
        would_clear_text = row["would_clear_shadow_margin"]
        if would_clear_text not in ("True", "False"):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} has invalid would-clear boolean"
            )
        if (would_clear_text == "True") != (shadow_margin - nominal_bound > 0):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} would-clear diagnostic mismatch"
            )
        try:
            rank = int(row["rank"])
            token_position = int(row["token_position"])
            candidate = int(row["candidate_token"])
            competitor = int(row["competitor_token"])
        except ValueError as exc:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} has invalid integer identity"
            ) from exc
        if (
            str(rank) != row["rank"]
            or rank not in ranks
            or token_position < 0
            or candidate < 0
            or competitor < 0
            or candidate == competitor
        ):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} has inconsistent token/rank identity"
            )
        trace_record = trace_provenance["eval_trace_records"].get(
            row["sequence_id"]
        )
        if (
            not isinstance(trace_record, dict)
            or row["trace_sha"] != trace_record["manifest_sha256"]
            or row["prompt_domain"] != trace_record["prompt_domain"]
            or token_position >= trace_record["committed_tokens"]
        ):
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} trace provenance mismatch"
            )
        row_key = (row["sequence_id"], token_position, rank, competitor)
        if row_key in unique_rows:
            raise NominalAttestationError(
                f"{CSV_NAME} row {number} duplicates a competitor record"
            )
        unique_rows.add(row_key)
        groups.setdefault(
            (row["sequence_id"], token_position, rank), []
        ).append(
            {
                "candidate": candidate,
                "competitor": competitor,
            }
        )
        model_shas.add(row["model_sha"])
        trace_shas.add(row["trace_sha"])
    if model_shas != {AUTHORITATIVE_MODEL_SHA256}:
        raise NominalAttestationError(
            "nominal rows do not bind the authoritative model SHA"
        )
    if "" in trace_shas:
        raise NominalAttestationError("nominal rows have an empty trace SHA")
    expected_group_count = sum(
        int(record["committed_tokens"])
        for record in trace_provenance["eval_trace_records"].values()
    ) * len(ranks)
    if len(groups) != expected_group_count:
        raise NominalAttestationError(
            "nominal rows do not cover every eval token/rank group"
        )
    for group, competitors in groups.items():
        candidates = {entry["candidate"] for entry in competitors}
        competitor_ids = {entry["competitor"] for entry in competitors}
        if (
            len(competitors) != competitor_k
            or len(candidates) != 1
            or len(competitor_ids) != competitor_k
        ):
            raise NominalAttestationError(
                f"nominal competitor coverage mismatch for group {group}"
            )
    expected_rows = expected_group_count * competitor_k
    if len(rows) != expected_rows:
        raise NominalAttestationError(
            f"nominal row count {len(rows)} != expected {expected_rows}"
        )

    return {
        "run_dir": resolved_run,
        "run_id": run_id,
        "config_path": config_path,
        "config": config,
        "config_bytes": config_bytes,
        "summary_path": summary_path,
        "summary": summary,
        "summary_bytes": summary_bytes,
        "csv_path": csv_path,
        "csv_bytes": csv_bytes,
        "basis_training_path": basis_path,
        "basis_training_bytes": basis_bytes,
        "basis_training": basis_training,
        "row_count": len(rows),
        "blocked_count": blocked_count,
        "split": split,
        "model_sha256": next(iter(model_shas)),
        "trace_sha256_values": sorted(trace_shas),
        "model_provenance": model_provenance,
        "trace_provenance": trace_provenance,
        "rank_schedule": ranks,
        "competitor_k": competitor_k,
        "basis_method": basis_method,
        "codec": codec,
        "coefficient_precision": expected_precision,
    }


def attest_nominal_run(
    work_dir: Path | str,
    run_dir: Path | str,
    *,
    amend_definition: bool = False,
) -> dict[str, Any]:
    raw_root = Path(work_dir)
    if _is_symbolic_or_reparse(raw_root):
        raise NominalAttestationError("WORK_DIR is absent or symbolic")
    root = raw_root.resolve()
    if not root.is_dir():
        raise NominalAttestationError("WORK_DIR is absent or symbolic")
    run_path = Path(run_dir)
    if not run_path.is_absolute():
        run_path = root / run_path

    # Validate the freeze before reading run output. verify_freeze checks the
    # complete frozen implementation, Python executable, and NumPy tree.
    try:
        preflight = implementation_freeze.verify_freeze(root)
    except (OSError, implementation_freeze.ImplementationFreezeError) as exc:
        raise NominalAttestationError(
            f"implementation freeze preflight failed: {exc}"
        ) from exc
    if preflight.get("status") != "pass":
        raise NominalAttestationError("implementation freeze did not pass")

    freeze_path = _regular_file(root / FREEZE_RELATIVE_PATH, "freeze manifest")
    frozen, freeze_bytes = _read_json(freeze_path, "freeze manifest")
    freeze_sha = _sha256_bytes(freeze_bytes)
    if preflight.get("manifest_sha256") != freeze_sha:
        raise NominalAttestationError(
            "freeze preflight and stable manifest bytes disagree"
        )
    if frozen.get("code_tree_sha256") != preflight.get("code_tree_sha256"):
        raise NominalAttestationError(
            "freeze verification and manifest code-tree hashes disagree"
        )
    sources, fragments = _freeze_sources(root, frozen)
    run = _validate_run(root, run_path)

    config_new = dict(run["config"])
    summary_new = dict(run["summary"])
    for name, payload in (
        ("resolved_config.json", config_new),
        ("summary.json", summary_new),
    ):
        existing = payload.get("nominal_local_error_definition")
        if existing not in (None, LOCAL_ERROR_DEFINITION):
            raise NominalAttestationError(
                f"{name} has conflicting nominal_local_error_definition"
            )
        if amend_definition:
            payload["nominal_local_error_definition"] = LOCAL_ERROR_DEFINITION

    config_new_bytes = (
        _json_bytes(config_new) if amend_definition else run["config_bytes"]
    )
    summary_new_bytes = (
        _json_bytes(summary_new) if amend_definition else run["summary_bytes"]
    )
    mutations = [
        {
            "path": "resolved_config.json",
            "field": "nominal_local_error_definition",
            "value": LOCAL_ERROR_DEFINITION if amend_definition else None,
            "amended": amend_definition,
            "original_sha256": _sha256_bytes(run["config_bytes"]),
            "new_sha256": _sha256_bytes(config_new_bytes),
        },
        {
            "path": "summary.json",
            "field": "nominal_local_error_definition",
            "value": LOCAL_ERROR_DEFINITION if amend_definition else None,
            "amended": amend_definition,
            "original_sha256": _sha256_bytes(run["summary_bytes"]),
            "new_sha256": _sha256_bytes(summary_new_bytes),
        },
    ]
    created = datetime.now(timezone.utc).isoformat()
    common: dict[str, Any] = {
        "created_utc": created,
        "run_id": run["run_id"],
        "run_status": "complete",
        "split": run["split"],
        "evidence_grade": EVIDENCE_GRADE,
        "certificate_claim": False,
        "authoritative_backend_vjp": False,
        "vjp_target_contract": VJP_TARGET_CONTRACT,
        "nominal_local_error_definition": LOCAL_ERROR_DEFINITION,
        "csv_schema": list(CURRENT_CSV_SCHEMA),
        "csv_records": run["row_count"],
        "blocked_records": run["blocked_count"],
        "nominal_csv_sha256": _sha256_bytes(run["csv_bytes"]),
        "basis_training_path": run["basis_training_path"].relative_to(
            root
        ).as_posix(),
        "basis_training_sha256": _sha256_bytes(
            run["basis_training_bytes"]
        ),
        "basis_training_bytes": len(run["basis_training_bytes"]),
        "basis_training_identity": run["basis_training"],
        "model_sha256": run["model_sha256"],
        "trace_sha256_values": run["trace_sha256_values"],
        "rank_schedule": run["rank_schedule"],
        "competitor_k": run["competitor_k"],
        "basis_method": run["basis_method"],
        "codec": run["codec"],
        "coefficient_precision": run["coefficient_precision"],
        "model_provenance": run["model_provenance"],
        "trace_provenance": run["trace_provenance"],
        "freeze_manifest_path": FREEZE_RELATIVE_PATH,
        "freeze_manifest_sha256": freeze_sha,
        "implementation_code_tree_sha256": frozen["code_tree_sha256"],
        "source_files": sources,
        "corrected_source_fragments": fragments,
        "attestor": {
            "path": SCRIPT_PATH.relative_to(root).as_posix(),
            "bytes": SCRIPT_PATH.stat().st_size,
            "sha256": _sha256(SCRIPT_PATH),
        },
        "metadata_mutations": mutations,
        "tensor_payloads_read": False,
        "basis_array_decoded_for_hash_and_shape_only": True,
        "model_file_read": False,
        "attestation_scope": (
            "reporting metadata and nominal CSV only; this is Grade-B "
            "directional-oracle evidence and is not a certificate"
        ),
    }
    precommit_path = run["run_dir"] / "nominal_run_attestation.precommit.json"
    final_path = run["run_dir"] / "nominal_run_attestation.json"
    if final_path.exists():
        raise NominalAttestationError(
            "nominal run already has a final attestation; refusing to "
            "overwrite a prior pass"
        )
    precommit = {
        **common,
        "schema": PRECOMMIT_SCHEMA,
        "status": "validated_before_metadata_amendment",
    }
    _atomic_write_json(precommit_path, precommit)
    precommit_sha = _sha256(precommit_path)

    try:
        if amend_definition:
            _atomic_write_bytes(run["config_path"], config_new_bytes)
            _atomic_write_bytes(run["summary_path"], summary_new_bytes)
        for mutation, path in (
            (mutations[0], run["config_path"]),
            (mutations[1], run["summary_path"]),
        ):
            if _sha256(path) != mutation["new_sha256"]:
                raise NominalAttestationError(
                    f"post-amendment hash mismatch for {mutation['path']}"
                )
        try:
            postflight = implementation_freeze.verify_freeze(root)
        except (
            OSError,
            implementation_freeze.ImplementationFreezeError,
        ) as exc:
            raise NominalAttestationError(
                f"implementation freeze postflight failed: {exc}"
            ) from exc
        if (
            postflight.get("status") != "pass"
            or postflight.get("code_tree_sha256")
            != preflight.get("code_tree_sha256")
            or postflight.get("manifest_sha256") != freeze_sha
        ):
            raise NominalAttestationError(
                "implementation freeze changed during attestation"
            )

        final = {
            **common,
            "schema": ATTESTATION_SCHEMA,
            "status": "pass",
            "precommit_attestation_path": precommit_path.name,
            "precommit_attestation_sha256": precommit_sha,
            "implementation_freeze_preflight": preflight,
            "implementation_freeze_postflight": postflight,
            "metadata_amendment_completed": amend_definition,
            "metadata_atomicity_contract": (
                "each JSON replacement is atomic in its directory; the "
                "precommit journal precedes both; any caught write, hash, "
                "freeze-postflight, or final-attestation failure rolls both "
                "generated metadata files back to their exact original bytes"
            ),
        }
        _atomic_write_json(final_path, final)
    except Exception as exc:
        if amend_definition:
            try:
                _atomic_write_bytes(run["config_path"], run["config_bytes"])
                _atomic_write_bytes(run["summary_path"], run["summary_bytes"])
            except OSError as rollback_exc:
                raise NominalAttestationError(
                    "attestation failed and metadata rollback also failed: "
                    f"{rollback_exc}"
                ) from exc
        raise
    return {
        "status": "pass",
        "run_id": run["run_id"],
        "evidence_grade": EVIDENCE_GRADE,
        "certificate_claim": False,
        "csv_records": run["row_count"],
        "metadata_amendment_completed": amend_definition,
        "attestation_path": str(final_path),
        "attestation_sha256": _sha256(final_path),
        "precommit_attestation_path": str(precommit_path),
        "precommit_attestation_sha256": precommit_sha,
        "implementation_code_tree_sha256": frozen["code_tree_sha256"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Absolute path or path relative to WORK_DIR (normally runs/<run-id>)",
    )
    parser.add_argument(
        "--amend-definition",
        action="store_true",
        help=(
            "Atomically add nominal_local_error_definition="
            "matched_shadow_local_delta_v2 to generated config and summary"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = attest_nominal_run(
            args.work_dir,
            args.run_dir,
            amend_definition=args.amend_definition,
        )
    except (OSError, NominalAttestationError) as exc:
        print(f"nominal attestation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
