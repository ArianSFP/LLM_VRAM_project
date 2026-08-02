"""Build the conservative top-level report from completed reporting products.

This is a reporting-only reader.  It validates the assembled main-run tables,
the frozen validation/test Grade-A CSVs, and their metadata/provenance links.
It never opens model weights, ``tensors.bin``, ``tensors.jsonl``,
``final_logits.f32``, or ``final_logits.jsonl``.

The four outputs are written atomically at WORK_DIR root:

* ``REPORT.md``
* ``STATUS.md``
* ``LIMITATIONS.md``
* ``summary.json``

Missing rigorous, certificate, or CPU-relay evidence is represented as JSON
``null`` plus an explicit ``unavailable`` status.  It is never converted to a
numeric zero.  In particular, no Grade-C rows means the primary verdict is
``SCIENTIFICALLY BLOCKED``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
WORK_TREE = SCRIPT_DIR.parent
for module_directory in (WORK_TREE / "src", SCRIPT_DIR):
    if str(module_directory) not in sys.path:
        sys.path.insert(0, str(module_directory))

from build_main_assembly_manifest import (  # noqa: E402
    ASSEMBLY_SCHEMA,
    CAPTURE_SET_SCHEMA,
    LEVEL0_SCHEMA,
    MANDATORY_RAW_DECLARATIONS,
    MainAssemblyManifestError,
    authenticate_capture_set_metadata,
)
from reporting_fallback import (  # noqa: E402
    CERTIFICATE_TABLES,
    EVIDENCE_GRADES,
    REQUIRED_TABLE_NAMES,
    ReportingContractError,
    _atomic_write_bundle,
    canonical_json,
    load_table_schemas,
    read_all_tables,
    read_json,
    validate_row,
)


REPORT_SCHEMA = "rankbounds-token-certification-final-report-v1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RANKS = (0, 2, 4, 8, 16, 32, 64)
SPLITS = ("validation", "test")
EXPECTED_SPLIT_SEQUENCE_COUNTS = {"train": 8, "validation": 4, "test": 4}
EXPECTED_TOKENS_PER_SEQUENCE = 8
EXPECTED_CAPTURE_TOKENS = 128
EXPECTED_CANDIDATE_SOURCE = (
    "q8fp2_progressive_rank_dequantized_q8_real_head_shadow"
)
EXPECTED_SCOPE = "final_selected_expert_down_only"
EXPECTED_CODEC = "high2_centered"
EXPECTED_BASIS = "activation_pca"
EXPECTED_PRECISION = "int16_row_scaled"
EXPECTED_COMPETITOR_K = 32
EXPECTED_TARGET_DTYPE = "authoritative_q8_backend_f32_output"
CORRECTED_NOMINAL_DEFINITION = "matched_shadow_local_delta_v2"
CONTINUOUS_FLOAT64_VJP_CONTRACT = (
    "continuous_float64_rmsnorm_plus_"
    "dequantized_q8_real_unembedding_surrogate"
)

GRADE_LABELS = {
    "empirical_shadow_agreement": "A. empirical_shadow_agreement",
    "nominal_vjp_oracle": "B. nominal_vjp_oracle",
    "rigorous_suffix_certificate": "C. rigorous_suffix_certificate",
    "empirical_capture_backend_certificate": (
        "D. empirical_capture_backend_certificate"
    ),
    "production_backend_validated": "E. production_backend_validated",
}

DEFAULT_CAPTURE_SET = "traces/pilot_128_q8_contract_20260730/capture_set.json"
DEFAULT_ASSEMBLY_MANIFEST = "config/main_result_assembly_inputs.json"
DEFAULT_FROZEN = "config/frozen_operating_point.json"
DEFAULT_IMPLEMENTATION_FREEZE = "config/evaluation_implementation_freeze.json"
DEFAULT_MODEL_VERIFICATION = "provenance/model_verification.json"
DEFAULT_UPSTREAM_BEFORE = "provenance/upstream_before.json"
DEFAULT_POST_UPGRADE = "POST_UPGRADE_RECERTIFICATION.md"


QUESTION_TEXTS = (
    "At ranks 0, 2, 4, 8, 16, 32, and 64, what is target-token agreement?",
    "At those ranks, what is the unconditional rigorous certification rate?",
    "What is the conditional certification rate given a correct candidate?",
    "Were there any false certificates?",
    "What fraction certifies at rank 0, 8, 16, 32, and 64?",
    "What are the p50, p90, and p99 first-certification ranks?",
    "What are the p10, p50, and p90 certificate slacks?",
    "How tight are the bounds relative to actual margin error?",
    "How much better is the nominal directional oracle than the rigorous bound?",
    "Which error term dominates?",
    (
        "Does token-directed primal-dual basis learning outperform activation "
        "PCA, residual SVD, and the previous joint basis?"
    ),
    "How many tight competitors are normally required?",
    "How often does the vocabulary tail block certification?",
    "How often does router uncertainty block certification?",
    "Which tokens, domains, and layers are hardest?",
    (
        "Does final-down-only approximation certify substantially more easily "
        "than approximating gate/up/down together?"
    ),
    "How quickly does certification degrade as certified suffix depth grows?",
    "How quickly does it degrade with speculative token depth?",
    "How many bytes and CPU operations are consumed before certification?",
    (
        "What fraction certifies before the CPU authoritative verifier "
        "completes?"
    ),
    "Does certification avoid CPU work, or merely hide its latency?",
    "How long until the authoritative state checkpoint is restored?",
    "Does a codebook improve certificate cost after all metadata is counted?",
    "Is the method worth pursuing after the machine upgrade?",
)


class FinalResearchReportError(RuntimeError):
    """Raised when the final report cannot be supported by authenticated data."""


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, path: Path, field: str) -> Path:
    root = root.resolve()
    path = path.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise FinalResearchReportError(f"{field} escapes WORK_DIR: {path}") from exc
    return path


def _resolve(
    root: Path,
    value: str | Path,
    field: str,
    *,
    require_file: bool = True,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, field)
    if require_file and not path.is_file():
        raise FinalResearchReportError(f"{field} is absent: {path}")
    return path


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _read_csv(path: Path, *, allow_header_only: bool = False) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise FinalResearchReportError(f"CSV has no header: {path}")
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise FinalResearchReportError(f"CSV has duplicate columns: {path}")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise FinalResearchReportError(f"Cannot parse CSV {path}: {exc}") from exc
    if any(None in row for row in rows):
        raise FinalResearchReportError(f"CSV has malformed rows: {path}")
    if not rows and not allow_header_only:
        raise FinalResearchReportError(f"CSV has no measurement rows: {path}")
    return rows


def _as_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise FinalResearchReportError(f"{field} must be boolean")


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise FinalResearchReportError(f"{field} must be an integer")
    text = str(value).strip()
    try:
        numeric = float(text)
    except (TypeError, ValueError) as exc:
        raise FinalResearchReportError(f"{field} must be an integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise FinalResearchReportError(f"{field} must be an integer")
    return int(numeric)


def _as_float(value: Any, field: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise FinalResearchReportError(f"{field} must be finite") from exc
    if not math.isfinite(numeric):
        raise FinalResearchReportError(f"{field} must be finite")
    return numeric


def _optional_float(value: Any, field: str) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return _as_float(value, field)


def _normalise_precision(value: Any) -> str:
    text = str(value).strip()
    return {
        "16": "int16_row_scaled",
        "8": "int8_row_scaled",
        "4": "int4_row_scaled",
        "32": "float32",
        "64": "float64",
    }.get(text, text)


def _field(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise FinalResearchReportError("Cannot compute an empty percentile")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _available(
    value: Any,
    *,
    evidence_grade: str | Sequence[str],
    answer: str,
    notes: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "available",
        "value": value,
        "evidence_grade": evidence_grade,
        "answer": answer,
    }
    if notes:
        result["notes"] = notes
    return result


def _partially_available(
    value: Any,
    *,
    evidence_grade: str | Sequence[str],
    answer: str,
    unavailable_components: Sequence[str],
) -> dict[str, Any]:
    return {
        "status": "partially_available",
        "value": value,
        "evidence_grade": evidence_grade,
        "answer": answer,
        "unavailable_components": list(unavailable_components),
    }


def _unavailable(reason: str, *, evidence_grade: str | None = None) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "value": None,
        "evidence_grade": evidence_grade,
        "reason": reason,
        "answer": f"Unavailable: {reason}",
    }


def _validate_model_verification(path: Path) -> dict[str, Any]:
    document = read_json(path)
    if not isinstance(document, dict):
        raise FinalResearchReportError("Model verification must be an object")
    model = document.get("model")
    gguf = document.get("gguf")
    geometry = gguf.get("geometry") if isinstance(gguf, dict) else None
    observed = geometry.get("observed") if isinstance(geometry, dict) else None
    shapes = (
        geometry.get("logical_projection_shapes")
        if isinstance(geometry, dict)
        else None
    )
    if (
        document.get("schema")
        != "rankbounds_token_certification.model_verification.v1"
        or document.get("status") != "verified"
        or not isinstance(model, dict)
        or model.get("observed_sha256") != MODEL_SHA256
        or model.get("expected_sha256") != MODEL_SHA256
        or model.get("sha256_verified") is not True
        or model.get("dequantisation_performed") is not False
        or not isinstance(gguf, dict)
        or gguf.get("access_mode") != "read_only_file_backed_mmap"
        or observed
        != {
            "expert_intermediate_width": 512,
            "experts": 256,
            "layers": 40,
            "residual_width": 2048,
            "selected_experts": 8,
        }
        or not isinstance(shapes, dict)
        or shapes.get("gate") != [512, 2048]
        or shapes.get("up") != [512, 2048]
        or shapes.get("down") != [2048, 512]
    ):
        raise FinalResearchReportError("Authoritative model verification mismatch")
    return {
        "status": "verified",
        "sha256": MODEL_SHA256,
        "access_mode": "read_only_file_backed_mmap",
        "geometry": observed,
        "projection_shapes": shapes,
    }


def _validate_frozen_operating_point(path: Path) -> dict[str, Any]:
    document = read_json(path)
    if not isinstance(document, dict):
        raise FinalResearchReportError("Frozen operating point must be an object")
    if (
        document.get("schema")
        != "rankbounds-token-certification-frozen-operating-point-v1"
        or document.get("model_sha256") != MODEL_SHA256
        or document.get("candidate_source") != EXPECTED_CANDIDATE_SOURCE
        or document.get("approximation_scope") != EXPECTED_SCOPE
        or document.get("codec") != EXPECTED_CODEC
        or document.get("basis_method") != EXPECTED_BASIS
        or tuple(document.get("rank_schedule", ())) != RANKS
        or _as_int(
            document.get("coefficient_precision_bits"),
            "coefficient_precision_bits",
        )
        != 16
        or document.get("coefficient_precision_kind") != EXPECTED_PRECISION
        or _as_int(document.get("competitor_k"), "competitor_k")
        != EXPECTED_COMPETITOR_K
        or document.get("target_dtype") != EXPECTED_TARGET_DTYPE
        or document.get("test_policy")
        != "configuration immutable before any test-result analysis"
    ):
        raise FinalResearchReportError("Frozen operating-point contract mismatch")
    return {
        "sha256": _sha256(path),
        "candidate_source": EXPECTED_CANDIDATE_SOURCE,
        "approximation_scope": EXPECTED_SCOPE,
        "codec": EXPECTED_CODEC,
        "basis": EXPECTED_BASIS,
        "rank_schedule": list(RANKS),
        "coefficient_precision_bits": 16,
        "coefficient_precision_kind": EXPECTED_PRECISION,
        "competitor_k": EXPECTED_COMPETITOR_K,
        "target_dtype": EXPECTED_TARGET_DTYPE,
        "rigorous_whole_token_execution_enabled": document.get(
            "rigorous_whole_token_execution_enabled"
        ),
        "rigorous_blocker": document.get("rigorous_blocker"),
        "stop_rule_decision": document.get("stop_rule_decision"),
    }


def _validate_implementation_freeze(path: Path, root: Path) -> dict[str, Any]:
    document = read_json(path)
    if not isinstance(document, dict):
        raise FinalResearchReportError("Implementation freeze must be an object")
    if (
        document.get("schema")
        != "rankbounds-token-certification-implementation-freeze-v1"
        or Path(str(document.get("work_dir", ""))).resolve() != root.resolve()
        or not isinstance(document.get("code_tree_sha256"), str)
        or not isinstance(document.get("python"), dict)
        or not isinstance(document.get("numpy"), dict)
    ):
        raise FinalResearchReportError("Implementation-freeze contract mismatch")
    return {
        "sha256": _sha256(path),
        "code_tree_sha256": document["code_tree_sha256"],
        "python_executable_sha256": document["python"].get("executable_sha256"),
        "numpy_tree_sha256": document["numpy"].get("tree_sha256"),
        "numpy_version": document["numpy"].get("version"),
    }


def _capture_metadata(
    root: Path, capture_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    capture_sha, parts, authenticated = authenticate_capture_set_metadata(
        root, capture_path
    )
    document = read_json(capture_path)
    if not isinstance(document, dict):
        raise FinalResearchReportError("Capture set must be an object")
    by_sequence: dict[str, dict[str, Any]] = {}
    split_counts = Counter()
    for item in document["immutable_parts"]:
        sequence_id = str(item["sequence_id"])
        split = str(item["split"])
        split_counts[split] += 1
        metadata = authenticated[sequence_id]
        by_sequence[sequence_id] = {
            "split": split,
            "prompt_domain": str(item.get("prompt_domain", "")),
            "tokens": _as_int(
                item.get("committed_token_count"), "committed_token_count"
            ),
            "manifest_sha256": metadata["manifest_sha256"],
            "manifest_path": metadata["manifest_path"],
            "level0_path": metadata["level0_path"],
            "coverage_path": metadata["coverage_path"],
        }
    if dict(split_counts) != EXPECTED_SPLIT_SEQUENCE_COUNTS:
        raise FinalResearchReportError("Capture-set split counts changed")
    return (
        {
            "sha256": capture_sha,
            "sequence_count": len(parts),
            "token_count": sum(value["tokens"] for value in by_sequence.values()),
            "tokens_per_sequence": EXPECTED_TOKENS_PER_SEQUENCE,
            "split_sequence_counts": dict(sorted(split_counts.items())),
            "split_token_counts": {
                split: sum(
                    value["tokens"]
                    for value in by_sequence.values()
                    if value["split"] == split
                )
                for split in EXPECTED_SPLIT_SEQUENCE_COUNTS
            },
            "whole_sequence_split_isolation": True,
        },
        parts,
        by_sequence,
    )


def _validate_selection_provenance(
    root: Path,
    csv_path: Path,
    split: str,
    *,
    capture_sha256: str,
    frozen_sha256: str,
    implementation_sha256: str,
    expected_training_sequences: Sequence[str],
    validation_selection_path: Path | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    run_dir = csv_path.parent
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "resolved_config.json"
    selection_path = run_dir / "frozen_selection_provenance.json"
    basis_path = run_dir / "basis_training.json"
    for path in (summary_path, config_path, selection_path, basis_path):
        if not path.is_file():
            raise FinalResearchReportError(
                f"Frozen {split} run metadata is absent: {path}"
            )
    summary = read_json(summary_path)
    config = read_json(config_path)
    selection = read_json(selection_path)
    basis = read_json(basis_path)
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "complete"
        or summary.get("evidence_grade") != "empirical_shadow_agreement"
        or summary.get("certificate_claim") is not False
        or not isinstance(config, dict)
        or config.get("command") != "empirical"
        or config.get("split") != split
        or tuple(config.get("ranks", ())) != RANKS
        or _as_int(config.get("competitor_k"), "resolved competitor_k")
        != EXPECTED_COMPETITOR_K
        or _as_int(
            config.get("coefficient_precision"), "resolved coefficient_precision"
        )
        != 16
        or config.get("basis_method") != EXPECTED_BASIS
        or config.get("codec") != EXPECTED_CODEC
        or not isinstance(selection, dict)
        or selection.get("schema")
        != "rankbounds-token-certification-frozen-selection-link-v1"
        or selection.get("split") != split
        or selection.get("mode") != "empirical"
        or selection.get("capture_set_manifest_sha256") != capture_sha256
        or selection.get("frozen_operating_point_sha256") != frozen_sha256
        or selection.get("implementation_freeze_sha256")
        != implementation_sha256
        or selection.get("test_configuration_changed") is not False
        or selection.get("integrity_revalidated_after_evaluation") is not True
        or selection.get("implementation_revalidated_after_evaluation")
        is not True
        or _as_int(
            selection.get("training_sequence_count"),
            "training_sequence_count",
        )
        != 8
        or _as_int(
            selection.get("evaluation_sequence_count"),
            "evaluation_sequence_count",
        )
        != 4
        or tuple(selection.get("actual_rank_schedule", ())) != RANKS
        or _as_int(selection.get("actual_competitor_k"), "actual_competitor_k")
        != EXPECTED_COMPETITOR_K
        or selection.get("actual_coefficient_precision_kind")
        != EXPECTED_PRECISION
        or selection.get("actual_basis_method") != EXPECTED_BASIS
        or selection.get("actual_codec") != EXPECTED_CODEC
        or not isinstance(basis, dict)
        or basis.get("method") != EXPECTED_BASIS
        or _as_int(basis.get("training_samples"), "basis training_samples") <= 0
        or sorted(str(value) for value in basis.get("training_sequences", ()))
        != sorted(expected_training_sequences)
        or selection.get("basis_training_file_sha256") != _sha256(basis_path)
        or selection.get("basis_sha256") != basis.get("basis_sha256")
    ):
        raise FinalResearchReportError(
            f"Frozen {split} run/provenance contract mismatch"
        )
    if split == "test":
        records = selection.get("comparable_validation_basis_records")
        if (
            validation_selection_path is None
            or _as_int(
                selection.get("comparable_validation_basis_record_count"),
                "comparable_validation_basis_record_count",
            )
            != 1
            or not isinstance(records, list)
            or len(records) != 1
            or records[0].get("sha256") != _sha256(validation_selection_path)
            or Path(str(records[0].get("path", ""))).resolve()
            != validation_selection_path.resolve()
        ):
            raise FinalResearchReportError(
                "Test run does not bind exactly one frozen validation provenance"
            )
    return (
        {
            "run_id": str(selection.get("run_id", csv_path.parent.name)),
            "split": split,
            "selection_provenance_path": _relative(root, selection_path),
            "selection_provenance_sha256": _sha256(selection_path),
            "basis_training_sha256": _sha256(basis_path),
            "basis_sha256": basis.get("basis_sha256"),
            "basis_training_samples": basis.get("training_samples"),
            "basis_training_sequences": sorted(
                str(value) for value in basis.get("training_sequences", ())
            ),
        },
        [summary_path, config_path, selection_path, basis_path],
    )


def _validate_candidate_csv(
    path: Path,
    split: str,
    sequence_metadata: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = _read_csv(path)
    expected_sequences = {
        sequence_id
        for sequence_id, metadata in sequence_metadata.items()
        if metadata["split"] == split
    }
    required = {
        "split",
        "evidence_grade",
        "candidate_source",
        "suffix_depth",
        "approximation_scope",
        "codec",
        "basis",
        "rank",
        "coefficient_precision",
        "target_dtype",
        "sequence_id",
        "token_position",
        "prompt_domain",
        "exact_target_token",
        "shadow_candidate",
        "candidate_correct",
    }
    if not required <= set(rows[0]):
        raise FinalResearchReportError(
            f"Frozen {split} candidate CSV lacks required fields"
        )
    observations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[int, str, int]] = set()
    exact_margin_by_token: dict[tuple[str, int], float] = {}
    for row_number, row in enumerate(rows, 2):
        sequence_id = str(row.get("sequence_id", ""))
        position = _as_int(row.get("token_position"), "token_position")
        rank = _as_int(row.get("rank"), "rank")
        exact_token = _as_int(row.get("exact_target_token"), "exact_target_token")
        candidate = _as_int(row.get("shadow_candidate"), "shadow_candidate")
        correct = _as_bool(row.get("candidate_correct"), "candidate_correct")
        trace_sha = str(_field(row, "trace_sha", "trace_sha256") or "")
        model_sha = str(_field(row, "model_sha", "model_sha256") or "")
        competitor_k = _as_int(
            _field(row, "competitor_K", "competitor_k"), "competitor_K"
        )
        key = (rank, sequence_id, position)
        if (
            row.get("split") != split
            or row.get("evidence_grade") != "empirical_shadow_agreement"
            or row.get("candidate_source") != EXPECTED_CANDIDATE_SOURCE
            or _as_int(row.get("suffix_depth"), "suffix_depth") != 1
            or row.get("approximation_scope") != EXPECTED_SCOPE
            or row.get("codec") != EXPECTED_CODEC
            or row.get("basis") != EXPECTED_BASIS
            or rank not in RANKS
            or _normalise_precision(row.get("coefficient_precision"))
            != EXPECTED_PRECISION
            or competitor_k != EXPECTED_COMPETITOR_K
            or row.get("target_dtype") != EXPECTED_TARGET_DTYPE
            or model_sha != MODEL_SHA256
            or sequence_id not in expected_sequences
            or position < 0
            or position >= EXPECTED_TOKENS_PER_SEQUENCE
            or trace_sha
            != str(sequence_metadata[sequence_id]["manifest_sha256"])
            or correct != (exact_token == candidate)
            or key in seen
        ):
            raise FinalResearchReportError(
                f"Frozen {split} candidate row identity mismatch at row {row_number}"
            )
        if (
            row.get("projection_backend_bitwise_match_all") not in (None, "")
            and not _as_bool(
                row.get("projection_backend_bitwise_match_all"),
                "projection_backend_bitwise_match_all",
            )
        ):
            raise FinalResearchReportError(
                f"Frozen {split} row reports a projection-backend mismatch"
            )
        seen.add(key)
        exact_margin = _optional_float(
            row.get("exact_top1_top2_margin"), "exact_top1_top2_margin"
        )
        token_key = (sequence_id, position)
        if exact_margin is not None:
            previous = exact_margin_by_token.setdefault(token_key, exact_margin)
            if not math.isclose(previous, exact_margin, rel_tol=0.0, abs_tol=1e-12):
                raise FinalResearchReportError(
                    "Exact target margin changes across candidate ranks"
                )
        observations[rank].append(
            {
                "sequence_id": sequence_id,
                "token_position": position,
                "prompt_domain": row.get("prompt_domain", ""),
                "exact_target_token": exact_token,
                "shadow_candidate": candidate,
                "candidate_correct": correct,
                "exact_margin": exact_margin,
                "shadow_margin": _optional_float(
                    row.get("shadow_top2_margin"), "shadow_top2_margin"
                ),
                "rank_bytes": _optional_float(row.get("rank_bytes"), "rank_bytes"),
                "rank_compute_seconds": _optional_float(
                    row.get("rank_compute_seconds"), "rank_compute_seconds"
                ),
            }
        )
    expected_token_keys = {
        (sequence_id, position)
        for sequence_id in expected_sequences
        for position in range(EXPECTED_TOKENS_PER_SEQUENCE)
    }
    curves: dict[str, dict[str, Any]] = {}
    for rank in RANKS:
        rank_rows = observations.get(rank, [])
        observed_keys = {
            (row["sequence_id"], row["token_position"]) for row in rank_rows
        }
        if observed_keys != expected_token_keys or len(rank_rows) != len(
            expected_token_keys
        ):
            raise FinalResearchReportError(
                f"Frozen {split} candidate rank {rank} lacks complete token coverage"
            )
        correct = sum(bool(row["candidate_correct"]) for row in rank_rows)
        rank_bytes = [
            float(row["rank_bytes"])
            for row in rank_rows
            if row["rank_bytes"] is not None
        ]
        rank_seconds = [
            float(row["rank_compute_seconds"])
            for row in rank_rows
            if row["rank_compute_seconds"] is not None
        ]
        curves[str(rank)] = {
            "tokens_evaluated": len(rank_rows),
            "candidate_correct_count": correct,
            "top_token_agreement": correct / len(rank_rows),
            "mean_rank_bytes": (
                statistics.fmean(rank_bytes)
                if len(rank_bytes) == len(rank_rows)
                else None
            ),
            "mean_rank_compute_seconds": (
                statistics.fmean(rank_seconds)
                if len(rank_seconds) == len(rank_rows)
                else None
            ),
        }
    margins = list(exact_margin_by_token.values())
    rank64 = observations[64]
    domain_totals: dict[str, list[bool]] = defaultdict(list)
    for row in rank64:
        domain_totals[str(row["prompt_domain"])].append(
            bool(row["candidate_correct"])
        )
    domain_rates = {
        domain: {
            "tokens": len(outcomes),
            "correct": sum(outcomes),
            "agreement": sum(outcomes) / len(outcomes),
        }
        for domain, outcomes in sorted(domain_totals.items())
    }
    hard_tokens = [
        {
            "sequence_id": row["sequence_id"],
            "token_position": row["token_position"],
            "prompt_domain": row["prompt_domain"],
            "exact_target_token": row["exact_target_token"],
            "shadow_candidate": row["shadow_candidate"],
        }
        for row in rank64
        if not row["candidate_correct"]
    ]
    return {
        "path": path,
        "sha256": _sha256(path),
        "split": split,
        "rows": len(rows),
        "sequence_count": len(expected_sequences),
        "token_count": len(expected_token_keys),
        "curves": curves,
        "exact_margin_distribution": (
            {
                "count": len(margins),
                "p10": _percentile(margins, 10),
                "p50": _percentile(margins, 50),
                "p90": _percentile(margins, 90),
            }
            if len(margins) == len(expected_token_keys)
            else None
        ),
        "domain_agreement_at_rank64": domain_rates,
        "wrong_candidates_at_rank64": hard_tokens,
    }


def _validate_assembly_manifest(
    root: Path,
    path: Path,
    *,
    capture_path: Path,
    capture_sha256: str,
    validation_csv: Path,
    test_csv: Path,
) -> dict[str, Any]:
    document = read_json(path)
    if (
        not isinstance(document, dict)
        or document.get("schema") != ASSEMBLY_SCHEMA
        or not isinstance(document.get("inputs"), list)
    ):
        raise FinalResearchReportError("Main assembly manifest contract mismatch")
    inputs = document["inputs"]
    counts = Counter(str(item.get("kind")) for item in inputs if isinstance(item, dict))
    if (
        counts["level0_trace"] != 16
        or counts["resource_manifest"] != 16
        or counts["backend_equivalence"] != 2
        or counts["grade_a_candidates"] != 2
    ):
        raise FinalResearchReportError(
            f"Main assembly manifest input coverage mismatch: {dict(counts)}"
        )
    expected_grade_a = {
        validation_csv.resolve(): "validation",
        test_csv.resolve(): "test",
    }
    observed_grade_a: dict[Path, str] = {}
    grade_b_paths: list[Path] = []
    for index, item in enumerate(inputs):
        if not isinstance(item, dict):
            raise FinalResearchReportError(
                f"Assembly manifest input {index} is not an object"
            )
        if item.get("kind") == "grade_a_candidates":
            source = _resolve(root, str(item.get("path", "")), "Grade-A source")
            identity = item.get("identity")
            dataset_path = _resolve(
                root,
                str(item.get("dataset_manifest_path", "")),
                "Grade-A dataset manifest",
            )
            if (
                not isinstance(identity, dict)
                or identity.get("split") not in SPLITS
                or identity.get("trace_sha256") != capture_sha256
                or dataset_path != capture_path.resolve()
            ):
                raise FinalResearchReportError(
                    "Grade-A assembly aggregate identity mismatch"
                )
            observed_grade_a[source] = str(identity["split"])
        elif item.get("kind") == "grade_b_nominal":
            grade_b_paths.append(
                _resolve(root, str(item.get("path", "")), "Grade-B source")
            )
    if observed_grade_a != expected_grade_a:
        raise FinalResearchReportError(
            "Assembly manifest does not bind exactly the frozen validation/test CSVs"
        )
    for source in grade_b_paths:
        summary_path = source.parent / "summary.json"
        config_path = source.parent / "resolved_config.json"
        if not summary_path.is_file() or not config_path.is_file():
            raise FinalResearchReportError(
                "Assembled Grade-B rows lack source-run metadata"
            )
        summary = read_json(summary_path)
        config = read_json(config_path)
        if (
            not isinstance(summary, dict)
            or not isinstance(config, dict)
            or summary.get("nominal_local_error_definition")
            != CORRECTED_NOMINAL_DEFINITION
            or config.get("nominal_local_error_definition")
            != CORRECTED_NOMINAL_DEFINITION
        ):
            raise FinalResearchReportError(
                "Historical nominal rows with the old local-error definition "
                "cannot enter the final report"
            )
    return {
        "sha256": _sha256(path),
        "input_counts": dict(sorted(counts.items())),
        "grade_b_source_paths": [_relative(root, value) for value in grade_b_paths],
    }


def _validate_upstream_snapshots(
    before_path: Path,
    after_path: Path | None,
) -> dict[str, Any]:
    before = read_json(before_path)
    if (
        not isinstance(before, dict)
        or before.get("schema") != "rankbounds_upstream_snapshot_v1"
        or before.get("label") != "before"
        or not isinstance(before.get("trees"), list)
        or len(before["trees"]) != 2
    ):
        raise FinalResearchReportError("Upstream-before snapshot is invalid")
    before_trees = {
        str(item.get("root")): (
            item.get("tree_sha256"),
            item.get("file_count"),
            item.get("total_bytes"),
        )
        for item in before["trees"]
    }
    if after_path is None:
        return {
            "status": "unavailable",
            "unchanged": None,
            "reason": "upstream_after.json was not supplied",
            "before_sha256": _sha256(before_path),
            "after_sha256": None,
        }
    after = read_json(after_path)
    if (
        not isinstance(after, dict)
        or after.get("schema") != "rankbounds_upstream_snapshot_v1"
        or after.get("label") != "after"
        or not isinstance(after.get("trees"), list)
        or len(after["trees"]) != 2
    ):
        raise FinalResearchReportError("Upstream-after snapshot is invalid")
    after_trees = {
        str(item.get("root")): (
            item.get("tree_sha256"),
            item.get("file_count"),
            item.get("total_bytes"),
        )
        for item in after["trees"]
    }
    unchanged = before_trees == after_trees
    if not unchanged:
        raise FinalResearchReportError("Upstream experiment snapshots changed")
    return {
        "status": "verified_unchanged",
        "unchanged": True,
        "reason": None,
        "before_sha256": _sha256(before_path),
        "after_sha256": _sha256(after_path),
        "tree_count": 2,
    }


def _validate_assembled_tables(
    root: Path,
    run_dir: Path,
    run_id: str,
    sequence_metadata: Mapping[str, Mapping[str, Any]],
    candidate_results: Mapping[str, Mapping[str, Any]],
    capture_sha256: str,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    tables = read_all_tables(root, run_dir, run_id)
    coverage = tables["trace_coverage"]
    expected_keys = {
        (sequence_id, position)
        for sequence_id, metadata in sequence_metadata.items()
        for position in range(int(metadata["tokens"]))
    }
    observed_keys: set[tuple[str, int]] = set()
    for row in coverage:
        key = (
            row["sequence_id"],
            _as_int(row["token_position"], "trace token_position"),
        )
        if (
            key in observed_keys
            or key not in expected_keys
            or row["coverage_status"] != "complete"
            or not _as_bool(row["checksum_valid"], "checksum_valid")
            or not _as_bool(row["model_hash_valid"], "model_hash_valid")
            or not _as_bool(row["shape_stride_valid"], "shape_stride_valid")
            or not _as_bool(
                row["routing_semantics_valid"], "routing_semantics_valid"
            )
        ):
            raise FinalResearchReportError("Assembled trace coverage is invalid")
        observed_keys.add(key)
    if observed_keys != expected_keys or len(coverage) != EXPECTED_CAPTURE_TOKENS:
        raise FinalResearchReportError(
            "Assembled trace table does not cover all 128 committed positions"
        )

    aggregate_rows = tables["candidate_agreement"]
    deployable = [
        row
        for row in aggregate_rows
        if row["candidate_source"] == EXPECTED_CANDIDATE_SOURCE
    ]
    unauthorized_grade_a = [
        row
        for row in aggregate_rows
        if row["evidence_grade"] == "empirical_shadow_agreement"
        and row["candidate_source"]
        not in (EXPECTED_CANDIDATE_SOURCE, "exact_target_oracle_control")
    ]
    if unauthorized_grade_a:
        raise FinalResearchReportError(
            "Assembled candidate table contains an unreviewed Grade-A source"
        )
    expected_aggregate_count = len(SPLITS) * len(RANKS)
    if len(deployable) != expected_aggregate_count:
        raise FinalResearchReportError(
            "Assembled candidate table lacks the complete deployable rank curves"
        )
    seen: set[tuple[str, int]] = set()
    for row in deployable:
        split = row["split"]
        rank = _as_int(row["rank"], "assembled candidate rank")
        key = (split, rank)
        expected = candidate_results.get(split, {}).get("curves", {}).get(str(rank))
        if (
            split not in SPLITS
            or rank not in RANKS
            or key in seen
            or expected is None
            or row["evidence_grade"] != "empirical_shadow_agreement"
            or row["model_sha256"] != MODEL_SHA256
            or row["trace_sha256"] != capture_sha256
            or _as_int(row["suffix_depth"], "assembled suffix_depth") != 1
            or row["approximation_scope"] != EXPECTED_SCOPE
            or row["codec"] != EXPECTED_CODEC
            or row["basis"] != EXPECTED_BASIS
            or _normalise_precision(row["coefficient_precision"])
            != EXPECTED_PRECISION
            or _as_int(row["competitor_k"], "assembled competitor_k")
            != EXPECTED_COMPETITOR_K
            or row["target_dtype"] != EXPECTED_TARGET_DTYPE
            or _as_int(row["tokens_evaluated"], "tokens_evaluated")
            != expected["tokens_evaluated"]
            or _as_int(
                row["candidate_correct_count"], "candidate_correct_count"
            )
            != expected["candidate_correct_count"]
            or not math.isclose(
                _as_float(row["top_token_agreement"], "top_token_agreement"),
                expected["top_token_agreement"],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise FinalResearchReportError(
                f"Assembled Grade-A aggregate disagrees with frozen CSV: {key}"
            )
        seen.add(key)
    if seen != {(split, rank) for split in SPLITS for rank in RANKS}:
        raise FinalResearchReportError("Assembled Grade-A rank identity is incomplete")

    evidence_by_table: dict[str, Counter[str]] = {}
    total_evidence = Counter()
    for table_name, rows in tables.items():
        counts = Counter(row["evidence_grade"] for row in rows)
        evidence_by_table[table_name] = counts
        total_evidence.update(counts)
    grade_c_rows = sum(
        1
        for table_name in CERTIFICATE_TABLES
        for row in tables[table_name]
        if row["evidence_grade"] == "rigorous_suffix_certificate"
    )

    def table_status(
        name: str, rows: Sequence[Mapping[str, str]]
    ) -> str:
        if not rows:
            return "unavailable"
        if name == "nominal_oracle_vs_rigorous":
            return (
                "available_nominal_and_rigorous"
                if any(row.get("rigorous_bound") not in (None, "") for row in rows)
                else "available_nominal_only"
            )
        return "available"

    return tables, {
        "table_inventory": {
            name: {
                "row_count": len(rows),
                "status": table_status(name, rows),
                "evidence_grade_row_counts": dict(
                    sorted(evidence_by_table[name].items())
                ),
            }
            for name, rows in sorted(tables.items())
        },
        "evidence_grade_row_counts": dict(sorted(total_evidence.items())),
        "grade_c_certificate_row_count": grade_c_rows,
        "trace_coverage_rows": len(coverage),
        "candidate_aggregate_rows": len(deployable),
    }


def _ensure_no_grade_c_bookkeeping_row(
    root: Path,
    run_dir: Path,
    run_id: str,
    tables: dict[str, list[dict[str, str]]],
    *,
    capture_sha256: str,
) -> bool:
    """Ensure one non-certificate run-scope bookkeeping audit row.

    Zero certificates issued is an execution fact, not evidence that a
    certificate procedure had zero false certificates.  Consequently the
    canonical ``false_certificate_count`` metric remains empty and the notes
    explicitly state that the rate is unavailable.
    """

    grade_c_rows = sum(
        1
        for table_name in CERTIFICATE_TABLES
        for row in tables[table_name]
        if row["evidence_grade"] == "rigorous_suffix_certificate"
    )
    if grade_c_rows:
        return False
    check_name = "no_grade_c_certificates_issued_bookkeeping"
    existing = [
        row
        for row in tables["soundness_audit"]
        if row.get("check_name") == check_name
        and row.get("audit_scope") == "run_scope_reporting_bookkeeping"
    ]
    if len(existing) > 1:
        raise FinalResearchReportError(
            "Duplicate no-Grade-C run-scope bookkeeping rows"
        )
    expected_notes = (
        "Reporting bookkeeping only: certificates_issued=0; false_issued=0 "
        "because no certificate was issued; false_certificate_count and "
        "false_certificate_rate are unavailable, not 0; no Grade-C row exists; "
        "this is not a rigorous success-rate or soundness claim."
    )
    if existing:
        row = existing[0]
        if (
            row.get("evidence_grade")
            != "empirical_capture_backend_certificate"
            or row.get("checks_executed") != "0"
            or row.get("failures") != "0"
            or row.get("false_certificate_count") not in ("", None)
            or row.get("status") != "not_applicable_no_grade_c"
            or row.get("notes") != expected_notes
        ):
            raise FinalResearchReportError(
                "Existing no-Grade-C bookkeeping row is not canonical"
            )
        return False

    schemas = load_table_schemas(root)
    schema = schemas["soundness_audit"]
    row = {column: "" for column in schema}
    row.update(
        {
            "run_id": run_id,
            "model_sha256": MODEL_SHA256,
            "trace_sha256": capture_sha256,
            "split": "all",
            "evidence_grade": "empirical_capture_backend_certificate",
            "candidate_source": "not_applicable_no_certificate_issued",
            "suffix_depth": "0",
            "approximation_scope": "run_scope_no_grade_c_bookkeeping",
            "codec": "not_applicable",
            "basis": "not_applicable",
            "rank": "0",
            "coefficient_precision": "not_applicable",
            "competitor_k": "0",
            "target_dtype": EXPECTED_TARGET_DTYPE,
            "check_name": check_name,
            "audit_scope": "run_scope_reporting_bookkeeping",
            "checks_executed": "0",
            "failures": "0",
            "status": "not_applicable_no_grade_c",
            # Deliberately blank: no issued certificate was evaluated.
            "false_certificate_count": "",
            "notes": expected_notes,
        }
    )
    validate_row("soundness_audit", row, run_id)
    final_rows = [*tables["soundness_audit"], row]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=list(schema),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(final_rows)
    _atomic_write_bundle(
        {run_dir / "tables" / "soundness_audit.csv": stream.getvalue()}
    )
    tables["soundness_audit"] = final_rows
    return True


def _rows(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    table: str,
    *,
    grade: str | None = None,
    split: str | None = None,
    candidate_source: str | None = None,
) -> list[Mapping[str, str]]:
    result = list(tables[table])
    if grade is not None:
        result = [row for row in result if row["evidence_grade"] == grade]
    if split is not None:
        result = [row for row in result if row["split"] == split]
    if candidate_source is not None:
        result = [
            row for row in result if row["candidate_source"] == candidate_source
        ]
    return result


def _certificate_metrics(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    grade_c_rank_rows = _rows(
        tables,
        "token_certification_by_rank",
        grade="rigorous_suffix_certificate",
        split="test",
        candidate_source=EXPECTED_CANDIDATE_SOURCE,
    )
    if not grade_c_rank_rows:
        core_reason = (
            "no held-out Grade-C rigorous_suffix_certificate rows were "
            "assembled; a Grade-A candidate match is not a token certificate"
        )
        return {
            "by_rank": _unavailable(core_reason),
            "conditional_by_rank": _unavailable(
                "conditional certification requires issued Grade-C certificates; "
                "only Grade-A candidate correctness was measured"
            ),
            "false_certificates": _unavailable(
                "zero certificates were issued, so a genuine-run false-certificate "
                "count/rate was not measured; bookkeeping false_issued=0 is not "
                "a soundness rate"
            ),
            "first_rank": _unavailable(
                "no token certified at any evaluated rank because no Grade-C "
                "certificate procedure was executed"
            ),
            "slack": _unavailable(
                "strict certificate slack was not computed without a complete "
                "Grade-C full-vocabulary bound"
            ),
            "bound_tightness": _unavailable(
                "no rigorous margin bound was produced for comparison with "
                "actual margin error"
            ),
            "dominant_error": _unavailable(
                "no Grade-C error budget separated rank tail, nonlinear, router, "
                "vocabulary-tail, coefficient, arithmetic, and backend terms"
            ),
            "tight_competitors": _unavailable(
                "no full-vocabulary Grade-C certificate measured the number of "
                "tight competitors required"
            ),
            "vocabulary_tail": _unavailable(
                "no Grade-C full-vocabulary tail elimination was executed"
            ),
            "router": _unavailable(
                "the final-down-only Grade-A scope held the authoritative route "
                "exact; it did not measure or certify an uncertain router"
            ),
            "scope_comparison": _unavailable(
                "only final-selected-expert-down approximation was evaluated; no "
                "matched gate/up/down Grade-C run exists"
            ),
            "suffix_depth": _unavailable(
                "no Grade-C certified suffix-depth sweep was executed"
            ),
            "speculative_depth": _unavailable(
                "no rigorous accumulated-state or speculative-depth certificate "
                "was executed"
            ),
            "basis_comparison": _unavailable(
                "the held-out main run used only activation PCA; no matched "
                "primal-dual, residual-SVD, joint-greedy, dual-PCA, random, or "
                "certificate-greedy Grade-B or Grade-C comparison exists"
            ),
            "codebook": _unavailable(
                "no codebook cost experiment was run"
            ),
        }
    by_rank: dict[str, dict[str, Any]] = {}
    for row in grade_c_rank_rows:
        rank = str(_as_int(row["rank"], "certificate rank"))
        if rank in by_rank:
            raise FinalResearchReportError("Duplicate held-out Grade-C rank row")
        by_rank[rank] = {
            "tokens_evaluated": _as_int(
                row["tokens_evaluated"], "certificate tokens_evaluated"
            ),
            "certified_token_count": _as_int(
                row["certified_token_count"], "certified_token_count"
            ),
            "unconditional_certification_rate": _as_float(
                row["unconditional_certification_rate"],
                "unconditional_certification_rate",
            ),
            "conditional_certification_rate": _as_float(
                row["conditional_certification_rate"],
                "conditional_certification_rate",
            ),
            "false_certificate_count": _as_int(
                row["false_certificate_count"], "false_certificate_count"
            ),
        }
    false_count = max(
        value["false_certificate_count"] for value in by_rank.values()
    )
    if false_count:
        raise FinalResearchReportError(
            "A false certificate is a blocking soundness failure"
        )

    first_rows = _rows(
        tables,
        "first_certification_rank",
        grade="rigorous_suffix_certificate",
        split="test",
        candidate_source=EXPECTED_CANDIDATE_SOURCE,
    )
    first_available = next(
        (
            row
            for row in first_rows
            if row.get("rank_p50")
            and row.get("rank_p90")
            and row.get("rank_p99")
        ),
        None,
    )
    slack_rows = _rows(
        tables,
        "certificate_slack",
        grade="rigorous_suffix_certificate",
        split="test",
        candidate_source=EXPECTED_CANDIDATE_SOURCE,
    )
    slack_available = next(
        (
            row
            for row in slack_rows
            if row.get("slack_p10")
            and row.get("slack_p50")
            and row.get("slack_p90")
        ),
        None,
    )
    bounds = _rows(
        tables,
        "bound_tightness",
        grade="rigorous_suffix_certificate",
        split="test",
        candidate_source=EXPECTED_CANDIDATE_SOURCE,
    )
    ratios = [
        _as_float(row["bound_over_actual_error"], "bound_over_actual_error")
        for row in bounds
        if row.get("bound_over_actual_error")
    ]
    errors = _rows(
        tables,
        "error_budget",
        grade="rigorous_suffix_certificate",
        split="test",
        candidate_source=EXPECTED_CANDIDATE_SOURCE,
    )
    dominant = Counter(
        row["dominant_contribution"]
        for row in errors
        if row.get("dominant_contribution")
    )
    return {
        "by_rank": _available(
            by_rank,
            evidence_grade="rigorous_suffix_certificate",
            answer="Held-out Grade-C rates are available by rank.",
        ),
        "conditional_by_rank": _available(
            {
                rank: value["conditional_certification_rate"]
                for rank, value in by_rank.items()
            },
            evidence_grade="rigorous_suffix_certificate",
            answer="Held-out conditional Grade-C rates are available by rank.",
        ),
        "false_certificates": _available(
            false_count,
            evidence_grade="rigorous_suffix_certificate",
            answer=f"Measured held-out false-certificate count: {false_count}.",
        ),
        "first_rank": (
            _available(
                {
                    "p50": _as_float(first_available["rank_p50"], "rank_p50"),
                    "p90": _as_float(first_available["rank_p90"], "rank_p90"),
                    "p99": _as_float(first_available["rank_p99"], "rank_p99"),
                },
                evidence_grade="rigorous_suffix_certificate",
                answer="Held-out first-certification-rank percentiles are available.",
            )
            if first_available is not None
            else _unavailable("Grade-C first-rank percentiles were not reported")
        ),
        "slack": (
            _available(
                {
                    "p10": _as_float(slack_available["slack_p10"], "slack_p10"),
                    "p50": _as_float(slack_available["slack_p50"], "slack_p50"),
                    "p90": _as_float(slack_available["slack_p90"], "slack_p90"),
                },
                evidence_grade="rigorous_suffix_certificate",
                answer="Held-out strict certificate-slack percentiles are available.",
            )
            if slack_available is not None
            else _unavailable("Grade-C certificate-slack percentiles were not reported")
        ),
        "bound_tightness": (
            _available(
                {
                    "comparisons": len(ratios),
                    "bound_over_actual_error_p50": _percentile(ratios, 50),
                    "bound_over_actual_error_p90": _percentile(ratios, 90),
                },
                evidence_grade="rigorous_suffix_certificate",
                answer="Held-out rigorous bound-tightness ratios are available.",
            )
            if ratios
            else _unavailable("Grade-C bound-tightness comparisons were not reported")
        ),
        "dominant_error": (
            _available(
                dominant.most_common(),
                evidence_grade="rigorous_suffix_certificate",
                answer=(
                    f"The most frequent dominant error term was "
                    f"{dominant.most_common(1)[0][0]}."
                ),
            )
            if dominant
            else _unavailable("Grade-C error-budget rows were not reported")
        ),
        "tight_competitors": _unavailable(
            "tight-competitor Grade-C summary was not derived by this builder"
        ),
        "vocabulary_tail": _unavailable(
            "vocabulary-tail Grade-C blocking rows were not reported"
        ),
        "router": _unavailable(
            "router-certification Grade-C rows were not reported"
        ),
        "scope_comparison": _unavailable(
            "matched Grade-C final-down versus gate/up/down rows were not reported"
        ),
        "suffix_depth": _unavailable(
            "matched Grade-C suffix-depth rows were not reported"
        ),
        "speculative_depth": _unavailable(
            "matched Grade-C speculative-depth rows were not reported"
        ),
        "basis_comparison": _unavailable(
            "held-out Grade-C basis-comparison rows were not reported"
        ),
        "codebook": _unavailable(
            "held-out Grade-C codebook comparison was not reported"
        ),
    }


def _cpu_metrics(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    rows = _rows(tables, "cpu_repair_relay", split="test")
    if not rows:
        reason = (
            "no CPU repair-relay measurements were assembled; capture resource "
            "counters do not measure certification-before-CPU or state catch-up"
        )
        return {
            "bytes_cpu_before_certificate": _unavailable(reason),
            "before_cpu_fraction": _unavailable(reason),
            "avoided_or_hidden": _unavailable(reason),
            "state_catch_up": _unavailable(reason),
        }
    before_values = [
        _as_bool(row["certificate_before_cpu"], "certificate_before_cpu")
        for row in rows
        if row.get("certificate_before_cpu") != ""
    ]
    catch_up = [
        _as_float(row["exact_state_catch_up_ms"], "exact_state_catch_up_ms")
        for row in rows
        if row.get("exact_state_catch_up_ms") != ""
    ]
    work_avoided = [
        _as_bool(row["cpu_work_avoided"], "cpu_work_avoided")
        for row in rows
        if row.get("cpu_work_avoided") != ""
    ]
    work_hidden = [
        _as_bool(row["cpu_work_hidden"], "cpu_work_hidden")
        for row in rows
        if row.get("cpu_work_hidden") != ""
    ]
    grade = sorted({row["evidence_grade"] for row in rows})
    return {
        "bytes_cpu_before_certificate": _unavailable(
            "complete pre-certificate byte and CPU-operation accounting was not reported"
        ),
        "before_cpu_fraction": (
            _available(
                sum(before_values) / len(before_values),
                evidence_grade=grade,
                answer="Certificate-before-CPU fraction is available.",
            )
            if len(before_values) == len(rows)
            else _unavailable("certificate-before-CPU flags are incomplete")
        ),
        "avoided_or_hidden": (
            _available(
                {
                    "cpu_work_avoided_fraction": sum(work_avoided) / len(work_avoided),
                    "cpu_work_hidden_fraction": sum(work_hidden) / len(work_hidden),
                },
                evidence_grade=grade,
                answer="CPU work avoided and merely hidden are reported separately.",
            )
            if len(work_avoided) == len(rows) and len(work_hidden) == len(rows)
            else _unavailable("CPU avoided/hidden flags are incomplete")
        ),
        "state_catch_up": (
            _available(
                {
                    "mean_ms": statistics.fmean(catch_up),
                    "p90_ms": _percentile(catch_up, 90),
                },
                evidence_grade=grade,
                answer="Authoritative-state catch-up latency is available.",
            )
            if len(catch_up) == len(rows)
            else _unavailable("authoritative-state catch-up latency is incomplete")
        ),
    }


def _nominal_metrics(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    rows = _rows(
        tables,
        "nominal_oracle_vs_rigorous",
        grade="nominal_vjp_oracle",
    )
    if not rows:
        return {
            "status": "unavailable",
            "row_count": 0,
            "nominal_positive_rate": None,
            "reason": (
                "no corrected-definition Grade-B rows were assembled; historical "
                "nominal rows are intentionally excluded"
            ),
        }
    flags = [
        _as_bool(row["nominal_positive"], "nominal_positive")
        for row in rows
        if row.get("nominal_positive") != ""
    ]
    return {
        "status": "available_nominal_only",
        "row_count": len(rows),
        "nominal_positive_rate": (
            sum(flags) / len(flags) if len(flags) == len(rows) else None
        ),
        "rigorous_comparison_available": any(
            row.get("rigorous_bound") not in (None, "") for row in rows
        ),
        "evidence_grade": "nominal_vjp_oracle",
        "warning": (
            "Nominal local VJPs are diagnostics over the nominal trajectory, "
            "not certificates over a nonlinear uncertainty region."
        ),
    }


def _validate_explicit_nominal_screen(
    root: Path,
    csv_path: Path,
    run_dir: Path,
    sequence_metadata: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[Path]]:
    if csv_path.parent.resolve() != run_dir.resolve():
        raise FinalResearchReportError(
            "Explicit nominal CSV must be directly inside nominal_run_dir"
        )
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "resolved_config.json"
    if not summary_path.is_file() or not config_path.is_file():
        raise FinalResearchReportError(
            "Explicit nominal screen lacks summary.json/resolved_config.json"
        )
    summary = read_json(summary_path)
    config = read_json(config_path)
    rows = _read_csv(csv_path)
    required = {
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
        "nominal_bound",
        "actual_linearized_local_error",
        "sum_absolute_expert_local_error",
        "shadow_margin",
        "would_clear_shadow_margin",
        "vjp_target_contract",
    }
    if not required <= set(rows[0]):
        missing = sorted(required - set(rows[0]))
        raise FinalResearchReportError(
            "Explicit nominal screen lacks the corrected current row schema: "
            + ", ".join(missing)
        )
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "complete"
        or summary.get("evidence_grade") != "nominal_vjp_oracle"
        or summary.get("certificate_claim") is not False
        or summary.get("vjp_target_contract")
        != CONTINUOUS_FLOAT64_VJP_CONTRACT
        or summary.get("authoritative_backend_vjp") is not False
        or not isinstance(config, dict)
        or config.get("command") != "nominal"
        or config.get("split") != "validation"
        or _as_int(config.get("competitor_k"), "nominal competitor_k") != 2
    ):
        raise FinalResearchReportError(
            "Explicit nominal screen summary/config contract mismatch"
        )
    for document, label in ((summary, "summary"), (config, "config")):
        definition = document.get("nominal_local_error_definition")
        if definition is not None and definition != CORRECTED_NOMINAL_DEFINITION:
            raise FinalResearchReportError(
                f"Explicit nominal {label} uses the historical local-error definition"
            )
    validation_sequences = {
        sequence_id
        for sequence_id, metadata in sequence_metadata.items()
        if metadata["split"] == "validation"
    }
    observed_sequences: set[str] = set()
    token_keys: set[tuple[str, int]] = set()
    positive_flags: list[bool] = []
    ranks: set[int] = set()
    component_fields = (
        "nominal_tail_bound",
        "coefficient_contribution",
        "arithmetic_contribution",
        "backend_contribution",
    )
    components_available = all(field in rows[0] for field in component_fields)
    component_values: dict[str, list[float]] = {
        field: [] for field in component_fields
    }
    nominal_over_actual: list[float] = []
    rank_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row_number, row in enumerate(rows, 2):
        sequence_id = row.get("sequence_id", "")
        position = _as_int(row.get("token_position"), "nominal token_position")
        rank = _as_int(row.get("rank"), "nominal rank")
        nominal_bound = _as_float(row.get("nominal_bound"), "nominal_bound")
        signed_sum_absolute = _as_float(
            row.get("sum_absolute_expert_local_error"),
            "sum_absolute_expert_local_error",
        )
        actual_linearized = _as_float(
            row.get("actual_linearized_local_error"),
            "actual_linearized_local_error",
        )
        shadow_margin = _as_float(row.get("shadow_margin"), "shadow_margin")
        would_clear = _as_bool(
            row.get("would_clear_shadow_margin"),
            "would_clear_shadow_margin",
        )
        if (
            row.get("split") != "validation"
            or row.get("evidence_grade") != "nominal_vjp_oracle"
            or (
                row.get("certificate_claim") not in (None, "")
                and _as_bool(row.get("certificate_claim"), "certificate_claim")
            )
            or row.get("candidate_source") != EXPECTED_CANDIDATE_SOURCE
            or _as_int(row.get("suffix_depth"), "nominal suffix_depth") != 1
            or row.get("approximation_scope") != EXPECTED_SCOPE
            or row.get("codec") != EXPECTED_CODEC
            or row.get("basis") != EXPECTED_BASIS
            or _normalise_precision(row.get("coefficient_precision"))
            != EXPECTED_PRECISION
            or _as_int(row.get("competitor_K"), "nominal competitor_K") != 2
            or row.get("target_dtype") != EXPECTED_TARGET_DTYPE
            or row.get("model_sha") != MODEL_SHA256
            or row.get("vjp_target_contract")
            != CONTINUOUS_FLOAT64_VJP_CONTRACT
            or (
                row.get("authoritative_backend_vjp") not in (None, "")
                and _as_bool(
                    row.get("authoritative_backend_vjp"),
                    "authoritative_backend_vjp",
                )
            )
            or sequence_id not in validation_sequences
            or row.get("trace_sha")
            != str(sequence_metadata[sequence_id]["manifest_sha256"])
            or position < 0
            or position >= EXPECTED_TOKENS_PER_SEQUENCE
            or rank not in RANKS
            or nominal_bound < 0
            or signed_sum_absolute < 0
            or actual_linearized < 0
            or actual_linearized
            > signed_sum_absolute
            + 1e-12 * max(1.0, signed_sum_absolute, actual_linearized)
            or would_clear != bool(shadow_margin - nominal_bound > 0)
        ):
            raise FinalResearchReportError(
                f"Explicit nominal row contract mismatch at row {row_number}"
            )
        observed_sequences.add(sequence_id)
        token_keys.add((sequence_id, position))
        ranks.add(rank)
        positive_flags.append(would_clear)
        if actual_linearized > 0:
            nominal_over_actual.append(nominal_bound / actual_linearized)
        rank_records[rank].append(
            {
                "token_key": (sequence_id, position),
                "would_clear": would_clear,
                "nominal_bound": nominal_bound,
                "shadow_margin": shadow_margin,
                "actual_linearized_local_error": actual_linearized,
                "nominal_tail_bound": (
                    _as_float(row.get("nominal_tail_bound"), "nominal_tail_bound")
                    if components_available
                    else None
                ),
            }
        )
        if components_available:
            for field in component_fields:
                value = _as_float(row.get(field), field)
                if value < 0:
                    raise FinalResearchReportError(
                        f"Explicit nominal component is negative at row {row_number}"
                    )
                component_values[field].append(value)
    component_means = (
        {
            field: sum(values) / len(values)
            for field, values in component_values.items()
        }
        if components_available
        else None
    )
    dominant_component = (
        max(component_means, key=component_means.get)
        if component_means
        else None
    )
    rank_metrics: dict[str, dict[str, Any]] = {}
    for rank, records in sorted(rank_records.items()):
        by_token: dict[tuple[str, int], list[bool]] = defaultdict(list)
        for record in records:
            by_token[record["token_key"]].append(record["would_clear"])
        all_clear_count = sum(all(flags) for flags in by_token.values())
        ratios = [
            record["nominal_bound"]
            / record["actual_linearized_local_error"]
            for record in records
            if record["actual_linearized_local_error"] > 0
        ]
        tail_shares = [
            record["nominal_tail_bound"] / record["nominal_bound"]
            for record in records
            if record["nominal_tail_bound"] is not None
            and record["nominal_bound"] > 0
        ]
        rank_metrics[str(rank)] = {
            "row_count": len(records),
            "pair_clear_count": sum(record["would_clear"] for record in records),
            "pair_clear_rate": (
                sum(record["would_clear"] for record in records) / len(records)
            ),
            "token_count": len(by_token),
            "all_competitors_clear_token_count": all_clear_count,
            "all_competitors_clear_token_rate": (
                all_clear_count / len(by_token) if by_token else None
            ),
            "mean_nominal_bound": statistics.fmean(
                record["nominal_bound"] for record in records
            ),
            "mean_shadow_margin": statistics.fmean(
                record["shadow_margin"] for record in records
            ),
            "median_nominal_over_actual_linearized_ratio": (
                statistics.median(ratios) if ratios else None
            ),
            "mean_nominal_tail_share": (
                statistics.fmean(tail_shares) if tail_shares else None
            ),
        }
    rank0_clear = rank_metrics.get("0", {}).get(
        "all_competitors_clear_token_count"
    )
    rank64_clear = rank_metrics.get("64", {}).get(
        "all_competitors_clear_token_count"
    )
    progressive_rank64_token_gain = (
        rank64_clear - rank0_clear
        if rank0_clear is not None and rank64_clear is not None
        else None
    )

    attestation_status = "absent"
    nominal_sources = [csv_path, summary_path, config_path]
    attestation_path = run_dir / "nominal_run_attestation.json"
    if attestation_path.is_file():
        attestation = read_json(attestation_path)
        if (
            not isinstance(attestation, dict)
            or attestation.get("status") != "pass"
            or attestation.get("evidence_grade") != "nominal_vjp_oracle"
            or attestation.get("certificate_claim") is not False
            or attestation.get("authoritative_backend_vjp") is not False
            or attestation.get("nominal_local_error_definition")
            != CORRECTED_NOMINAL_DEFINITION
            or attestation.get("nominal_csv_sha256") != _sha256(csv_path)
            or _as_int(attestation.get("csv_records"), "attestation csv_records")
            != len(rows)
        ):
            raise FinalResearchReportError(
                "Explicit nominal attestation contract mismatch"
            )
        nominal_sources.append(attestation_path)
        precommit_name = attestation.get("precommit_attestation_path")
        precommit_sha = attestation.get("precommit_attestation_sha256")
        if precommit_name or precommit_sha:
            precommit_path = (run_dir / str(precommit_name)).resolve()
            if (
                precommit_path.parent != run_dir.resolve()
                or not precommit_path.is_file()
                or _sha256(precommit_path) != precommit_sha
            ):
                raise FinalResearchReportError(
                    "Explicit nominal precommit attestation mismatch"
                )
            nominal_sources.append(precommit_path)
        attestation_status = "pass"

    return (
        {
            "status": "available_screening_nominal_only",
            "row_count": len(rows),
            "sequence_count": len(observed_sequences),
            "token_count": len(token_keys),
            "rank_schedule": sorted(ranks),
            "competitor_k": 2,
            "nominal_positive_rate": sum(positive_flags) / len(positive_flags),
            "mean_nominal_over_actual_linearized_ratio": (
                sum(nominal_over_actual) / len(nominal_over_actual)
                if nominal_over_actual
                else None
            ),
            "mean_nominal_components": component_means,
            "dominant_nominal_component": dominant_component,
            "rank_metrics": rank_metrics,
            "progressive_rank64_token_gain": progressive_rank64_token_gain,
            "vjp_target_contract": CONTINUOUS_FLOAT64_VJP_CONTRACT,
            "authoritative_backend_vjp": False,
            "attestation_status": attestation_status,
            "screening_only": True,
            "frozen_full_k32_operating_point": False,
            "rigorous_comparison_available": False,
            "evidence_grade": "nominal_vjp_oracle",
            "warning": (
                "Post-test top-2 genuine validation screen only. The continuous "
                "float64 surrogate VJP is not the authoritative Q8 backend VJP, "
                "not the frozen full-K=32 operating point, and not a certificate."
            ),
            "source_csv": _relative(root, csv_path),
            "source_csv_sha256": _sha256(csv_path),
        },
        nominal_sources,
    )


def _candidate_verdict(test_rate: float) -> str:
    if test_rate >= 0.90:
        return "STRONG"
    if test_rate >= 0.70:
        return "MODERATE"
    return "WEAK"


def _questions(
    candidate_results: Mapping[str, Mapping[str, Any]],
    certificate: Mapping[str, Any],
    nominal: Mapping[str, Any],
    cpu: Mapping[str, Any],
) -> list[dict[str, Any]]:
    test_curve = candidate_results["test"]["curves"]
    validation_curve = candidate_results["validation"]["curves"]
    q1_value = {
        "test": test_curve,
        "validation": validation_curve,
        "scope": EXPECTED_SCOPE,
    }
    q1 = _available(
        q1_value,
        evidence_grade="empirical_shadow_agreement",
        answer=(
            "Grade-A target-token agreement is reported for validation and "
            "untouched test sequences at every requested rank. This is a "
            "final-selected-expert-down-only shadow result, not a whole-shadow "
            "or token-certificate result."
        ),
    )
    if str(nominal["status"]).startswith("available"):
        screening_prefix = (
            "A post-test top-2 screening-only "
            if nominal.get("screening_only") is True
            else "A corrected "
        )
        q9 = _partially_available(
            {
                "nominal_row_count": nominal["row_count"],
                "nominal_positive_rate": nominal["nominal_positive_rate"],
                "rigorous_comparison": None,
            },
            evidence_grade="nominal_vjp_oracle",
            answer=(
                f"{screening_prefix}Grade-B nominal diagnostic is available, "
                "but the "
                "nominal-versus-rigorous gap is unavailable without matching "
                "Grade-C bounds."
            ),
            unavailable_components=("rigorous bound", "rigorous-versus-nominal gap"),
        )
    else:
        q9 = _unavailable(nominal["reason"], evidence_grade="nominal_vjp_oracle")
    if nominal.get("mean_nominal_over_actual_linearized_ratio") is not None:
        rank64_nominal = nominal.get("rank_metrics", {}).get("64")
        q8_value = {
            "mean_nominal_over_actual_linearized_ratio": nominal[
                "mean_nominal_over_actual_linearized_ratio"
            ],
            "rank64": rank64_nominal,
            "progressive_rank64_token_gain": nominal.get(
                "progressive_rank64_token_gain"
            ),
            "rigorous_bound_tightness": None,
        }
        if rank64_nominal is not None:
            q8_answer = (
                "The screening Grade-B mean nominal-bound/local-linearized-error "
                f"ratio is {nominal['mean_nominal_over_actual_linearized_ratio']:.3f}x. "
                "At rank 64 the median ratio is "
                f"{rank64_nominal['median_nominal_over_actual_linearized_ratio']:.3f}x; "
                f"the mean bound is {rank64_nominal['mean_nominal_bound']:.3f} "
                f"versus mean shadow margin {rank64_nominal['mean_shadow_margin']:.3f}; "
                f"{rank64_nominal['all_competitors_clear_token_count']}/"
                f"{rank64_nominal['token_count']} tokens clear both K=2 "
                "inequalities and "
                f"{rank64_nominal['pair_clear_count']}/"
                f"{rank64_nominal['row_count']} pairs clear, with "
                f"{nominal.get('progressive_rank64_token_gain')} token-level gain "
                "over rank 0. Rigorous Grade-C bound tightness is unavailable."
            )
        else:
            q8_answer = (
                "The Grade-B nominal bound-to-actual-linearized-error ratio is "
                "available for the screening run, but rigorous Grade-C bound "
                "tightness is unavailable."
            )
        q8 = _partially_available(
            q8_value,
            evidence_grade="nominal_vjp_oracle",
            answer=q8_answer,
            unavailable_components=("rigorous Grade-C bound tightness",),
        )
    else:
        q8 = certificate["bound_tightness"]
    if nominal.get("dominant_nominal_component") is not None:
        q10 = _partially_available(
            {
                "dominant_nominal_component": nominal[
                    "dominant_nominal_component"
                ],
                "mean_nominal_components": nominal["mean_nominal_components"],
                "rank64_mean_nominal_tail_share": nominal.get(
                    "rank_metrics", {}
                ).get("64", {}).get("mean_nominal_tail_share"),
                "rigorous_error_budget": None,
            },
            evidence_grade="nominal_vjp_oracle",
            answer=(
                "The omitted residual tail dominates the "
                + (
                    "attested"
                    if nominal.get("attestation_status") == "pass"
                    else "validated"
                )
                + " Grade-B "
                "nominal screen"
                + (
                    "; at rank 64 its mean share of the nominal bound is "
                    f"{100.0 * nominal['rank_metrics']['64']['mean_nominal_tail_share']:.4f}%"
                    if nominal.get("rank_metrics", {})
                    .get("64", {})
                    .get("mean_nominal_tail_share")
                    is not None
                    else ""
                )
                + ". A complete Grade-C error budget for nonlinear, "
                "router, vocabulary-tail, and authoritative-backend uncertainty "
                "is unavailable."
            ),
            unavailable_components=("complete Grade-C error budget",),
        )
    else:
        q10 = certificate["dominant_error"]
    hard_value = {
        "test_wrong_candidates_at_rank64": candidate_results["test"][
            "wrong_candidates_at_rank64"
        ],
        "test_domain_agreement_at_rank64": candidate_results["test"][
            "domain_agreement_at_rank64"
        ],
        "hard_certificate_layers": None,
    }
    q15 = _partially_available(
        hard_value,
        evidence_grade="empirical_shadow_agreement",
        answer=(
            "There were no Grade-A rank-64 candidate disagreements on the "
            "untouched test split; domain-specific agreement rates are available. "
            "Hard certificate layers are unavailable because no rigorous suffix "
            "was certified."
        ),
        unavailable_components=(
            "hard certificate layers",
            "hard router boundaries",
            "certificate ambiguity concentration",
        ),
    )
    rank64_nominal = nominal.get("rank_metrics", {}).get("64")
    if nominal.get("screening_only") is True and rank64_nominal is not None:
        q23 = _unavailable(
            "the tested activation-PCA, final-down-only, K=2 Grade-B screen "
            f"cleared both inequalities for only "
            f"{rank64_nominal['all_competitors_clear_token_count']}/"
            f"{rank64_nominal['token_count']} tokens at rank 64, with "
            f"{nominal.get('progressive_rank64_token_gain')} token-level gain "
            "over rank 0; the stop rule therefore precluded a codebook, so no "
            "codebook cost comparison exists",
            evidence_grade="nominal_vjp_oracle",
        )
    else:
        q23 = certificate["codebook"]
    q24 = _available(
        {
            "recommendation": (
                "Re-run after the upgrade only to close the analytical/backend "
                "contract and obtain genuine Grade-C and CPU-relay evidence. "
                "Current evidence cannot establish economic value."
            ),
            "current_primary_verdict": "SCIENTIFICALLY BLOCKED",
        },
        evidence_grade=[
            "empirical_shadow_agreement",
            "empirical_capture_backend_certificate",
        ],
        answer=(
            "A post-upgrade recertification is scientifically useful, but the "
            "present experiment does not establish that the method is worth "
            "deploying or economically pursuing."
        ),
    )
    answers = [
        q1,
        certificate["by_rank"],
        certificate["conditional_by_rank"],
        certificate["false_certificates"],
        certificate["by_rank"],
        certificate["first_rank"],
        certificate["slack"],
        q8,
        q9,
        q10,
        certificate["basis_comparison"],
        certificate["tight_competitors"],
        certificate["vocabulary_tail"],
        certificate["router"],
        q15,
        certificate["scope_comparison"],
        certificate["suffix_depth"],
        certificate["speculative_depth"],
        cpu["bytes_cpu_before_certificate"],
        cpu["before_cpu_fraction"],
        cpu["avoided_or_hidden"],
        cpu["state_catch_up"],
        q23,
        q24,
    ]
    if len(answers) != len(QUESTION_TEXTS):
        raise AssertionError("Question answer contract is incomplete")
    return [
        {"number": index, "question": question, **answer}
        for index, (question, answer) in enumerate(
            zip(QUESTION_TEXTS, answers), start=1
        )
    ]


def _format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _candidate_markdown(candidate_results: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        "| Split | Rank | Tokens | Correct | Agreement |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for rank in RANKS:
            row = candidate_results[split]["curves"][str(rank)]
            lines.append(
                f"| {split} | {rank} | {row['tokens_evaluated']} | "
                f"{row['candidate_correct_count']} | "
                f"{_format_percent(row['top_token_agreement'])} |"
            )
    return "\n".join(lines)


def _report_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Progressive rank-band token-certification report",
        "",
        "## Outcome",
        "",
        f"Primary verdict: **{summary['primary_verdict']}**.",
        "",
        (
            "The completed held-out result is Grade A candidate agreement for a "
            "**final-selected-expert-down-only** shadow. It is not a whole-model "
            "or whole-shadow evaluation. No Grade-C rigorous suffix-certificate "
            "rows were assembled, so certification rates, false-certificate "
            "counts, certificate ranks, slack, bounds, and certification economics "
            "are unavailable—not zero."
        ),
        "",
        (
            "The selected 16-bit coefficient format is **`int16_row_scaled`** "
            "(signed int16 values with row scales), not IEEE float16."
        ),
        "",
        "## Evidence separation",
        "",
        "| Grade | Role in this report |",
        "|---|---|",
        (
            "| A — `empirical_shadow_agreement` | Held-out candidate agreement "
            "only; no certificate claim. |"
        ),
        (
            "| B — `nominal_vjp_oracle` | Nominal directional diagnostic only "
            "when corrected-definition rows are present; never a certificate. |"
        ),
        (
            "| C — `rigorous_suffix_certificate` | "
            + (
                "Present."
                if summary["evidence_inventory"]["grade_c_certificate_row_count"]
                else "Unavailable; no rigorous token-certificate claim is made."
            )
            + " |"
        ),
        (
            "| D — `empirical_capture_backend_certificate` | Trace, callback, "
            "backend, and resource diagnostics; no universal analytical claim. |"
        ),
        (
            "| E — `production_backend_validated` | Unavailable pending "
            "post-upgrade production recertification. |"
        ),
        "",
        "## Candidate agreement (Grade A)",
        "",
        _candidate_markdown(summary["candidate_results"]),
        "",
        (
            "These rates compare the rank-corrected final-down-only candidate "
            "against the authoritative Q8 greedy token. They must not be reported "
            "as unconditional or conditional certification."
        ),
        "",
        "## Direct answers to the 24 report questions",
        "",
    ]
    for item in summary["report_questions"]:
        lines.extend(
            [
                f"### {item['number']}. {item['question']}",
                "",
                item["answer"],
                "",
            ]
        )
    lines.extend(
        [
            "## Verdicts",
            "",
            (
                f"- Candidate quality: "
                f"**{summary['separate_verdicts']['candidate_quality']}**"
            ),
            (
                "- Token-directed rank geometry: "
                f"**{summary['separate_verdicts']['token_directed_rank_geometry']}** "
                f"— {summary['verdict_scope_notes']['token_directed_rank_geometry']}"
            ),
            (
                "- Rigorous certification: "
                f"**{summary['separate_verdicts']['rigorous_certification']}**"
            ),
            (
                "- CPU relay systems value: "
                f"**{summary['separate_verdicts']['cpu_relay_systems_value']}**"
            ),
            "",
            f"**{summary['primary_verdict']}**",
            "",
        ]
    )
    return "\n".join(lines)


def _status_markdown(summary: Mapping[str, Any]) -> str:
    capture = summary["dataset"]
    isolation = summary["upstream_isolation"]
    grade_c = summary["evidence_inventory"]["grade_c_certificate_row_count"]
    return "\n".join(
        [
            "# Experiment status",
            "",
            f"Primary verdict: **{summary['primary_verdict']}**.",
            "",
            (
                f"- Genuine capture: {capture['sequence_count']} sequences, "
                f"{capture['token_count']} committed teacher-forced positions."
            ),
            (
                "- Whole-sequence split: "
                f"{capture['split_sequence_counts']['train']} train / "
                f"{capture['split_sequence_counts']['validation']} validation / "
                f"{capture['split_sequence_counts']['test']} test sequences."
            ),
            (
                "- Grade A: complete frozen validation/test candidate curves at "
                "ranks 0, 2, 4, 8, 16, 32, and 64."
            ),
            (
                "- Grade B: "
                + (
                    "corrected-definition nominal diagnostics present."
                    if str(summary["nominal_diagnostics"]["status"]).startswith(
                        "available"
                    )
                    else "unavailable; historical old-definition rows excluded."
                )
            ),
            (
                f"- Grade C: {'present' if grade_c else 'unavailable'}; "
                "false-certificate count is "
                f"{'measured' if grade_c else 'unavailable, not zero'}."
            ),
            "- Grade D: callback/backend and capture-resource diagnostics present.",
            "- Grade E: unavailable pending production-machine recertification.",
            (
                "- Approximation scope: `final_selected_expert_down_only`; not a "
                "whole-shadow result."
            ),
            (
                "- Coefficient precision: `int16_row_scaled`; not IEEE float16."
            ),
            (
                "- CPU repair relay and authoritative-state catch-up: "
                + (
                    "measured."
                    if summary["cpu_relay"]["before_cpu_fraction"]["status"]
                    == "available"
                    else "unavailable."
                )
            ),
            (
                "- Upstream isolation: "
                + (
                    "verified unchanged."
                    if isolation["unchanged"] is True
                    else "final after-snapshot unavailable."
                )
            ),
            "- Reporting builder opened no raw test tensor or logit payload.",
            "",
        ]
    )


def _limitations_markdown(summary: Mapping[str, Any]) -> str:
    blocker = summary["frozen_operating_point"].get("rigorous_blocker")
    return "\n".join(
        [
            "# Limitations",
            "",
            "1. No Grade-C rigorous suffix certificate was completed. Candidate "
            "agreement cannot answer certification efficacy or soundness rates.",
            "2. The shadow approximates only selected experts' final-layer down "
            "projections while holding the authoritative route and remaining "
            "trajectory exact. It is not a whole-shadow model.",
            "3. Router agreement/certification is not measured by this scope; an "
            "exact held-fixed route must not be presented as a certified route.",
            "4. No full final-MoE gate/up/down comparison, deeper certified suffix, "
            "or speculative-token chain was completed.",
            "5. Only activation PCA was frozen for the main held-out run. There is "
            "no held-out basis comparison proving it better than residual SVD, "
            "joint greedy, dual PCA, primal-dual PCA, or certificate greedy.",
            "6. The selected coefficient encoding is `int16_row_scaled`, not "
            "float16. No economic precision comparison was completed.",
            "7. Vocabulary-tail coverage, tight-competitor counts, strict "
            "certificate slack, first-certification rank, and rigorous Grade-C "
            "bound tightness are unavailable. Grade-B nominal/local diagnostic "
            "ratios are reported separately and are not rigorous tightness.",
            "8. CPU/NVMe relay overlap, work avoided versus hidden, "
            "certificate-before-CPU fraction, and authoritative-state catch-up "
            "were not measured.",
            "9. Capture resource counters are labelled "
            "`low_memory_nvme_experiment_timing`; Windows process I/O is not a "
            "physical-NVMe-byte measurement or production throughput result.",
            "10. Four validation and four test sequences provide screening-level "
            "sequence generalisation, not a production-scale confidence claim.",
            (
                "11. The first unsupported rigorous boundary recorded at freeze "
                f"time was: {blocker or 'unavailable'}."
            ),
            "12. This reporting builder reads completed CSV/JSON metadata only. It "
            "does not re-evaluate, decode, or inspect test tensors or logits.",
            "",
        ]
    )


def _source_hashes(root: Path, paths: Iterable[Path]) -> dict[str, str]:
    unique = sorted({path.resolve() for path in paths}, key=lambda value: str(value))
    result: dict[str, str] = {}
    for path in unique:
        if not path.is_file():
            raise FinalResearchReportError(f"Source disappeared: {path}")
        result[_relative(root, path)] = _sha256(path)
    return result


def build_report(
    work_dir: Path | str,
    *,
    assembled_run: Path | str,
    validation_csv: Path | str,
    test_csv: Path | str,
    capture_set: Path | str = DEFAULT_CAPTURE_SET,
    assembly_manifest: Path | str = DEFAULT_ASSEMBLY_MANIFEST,
    frozen_operating_point: Path | str = DEFAULT_FROZEN,
    implementation_freeze: Path | str = DEFAULT_IMPLEMENTATION_FREEZE,
    model_verification: Path | str = DEFAULT_MODEL_VERIFICATION,
    upstream_before: Path | str = DEFAULT_UPSTREAM_BEFORE,
    upstream_after: Path | str | None = None,
    post_upgrade_recertification: Path | str = DEFAULT_POST_UPGRADE,
    nominal_csv: Path | str | None = None,
    nominal_run_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    run_dir = _resolve(root, assembled_run, "assembled_run", require_file=False)
    if not run_dir.is_dir() or run_dir.parent != root / "runs":
        raise FinalResearchReportError(
            "assembled_run must be a direct WORK_DIR/runs child"
        )
    run_id = run_dir.name
    validation_path = _resolve(root, validation_csv, "validation_csv")
    test_path = _resolve(root, test_csv, "test_csv")
    capture_path = _resolve(root, capture_set, "capture_set")
    assembly_manifest_path = _resolve(
        root, assembly_manifest, "assembly_manifest"
    )
    frozen_path = _resolve(root, frozen_operating_point, "frozen_operating_point")
    implementation_path = _resolve(
        root, implementation_freeze, "implementation_freeze"
    )
    model_path = _resolve(root, model_verification, "model_verification")
    before_path = _resolve(root, upstream_before, "upstream_before")
    after_path = (
        _resolve(root, upstream_after, "upstream_after")
        if upstream_after is not None
        else None
    )
    post_upgrade_path = _resolve(
        root, post_upgrade_recertification, "post_upgrade_recertification"
    )
    explicit_nominal_path: Path | None = None
    explicit_nominal_run: Path | None = None
    if nominal_run_dir is not None:
        explicit_nominal_run = _resolve(
            root, nominal_run_dir, "nominal_run_dir", require_file=False
        )
        if (
            not explicit_nominal_run.is_dir()
            or explicit_nominal_run.parent != root / "runs"
        ):
            raise FinalResearchReportError(
                "nominal_run_dir must be a direct WORK_DIR/runs child"
            )
    if nominal_csv is not None:
        explicit_nominal_path = _resolve(root, nominal_csv, "nominal_csv")
        if explicit_nominal_run is None:
            explicit_nominal_run = explicit_nominal_path.parent
    elif explicit_nominal_run is not None:
        explicit_nominal_path = _resolve(
            root,
            explicit_nominal_run / "nominal_vjp_oracle.csv",
            "nominal_csv",
        )
    outputs = {
        "REPORT.md": root / "REPORT.md",
        "STATUS.md": root / "STATUS.md",
        "LIMITATIONS.md": root / "LIMITATIONS.md",
        "summary.json": root / "summary.json",
    }
    existing = [name for name, path in outputs.items() if path.exists()]
    if existing and not force:
        raise FinalResearchReportError(
            "Top-level report outputs already exist; pass --force only for an "
            f"intentional authenticated rebuild: {', '.join(existing)}"
        )

    model = _validate_model_verification(model_path)
    frozen = _validate_frozen_operating_point(frozen_path)
    implementation = _validate_implementation_freeze(implementation_path, root)
    dataset, parts, sequences = _capture_metadata(root, capture_path)
    if dataset["token_count"] != EXPECTED_CAPTURE_TOKENS:
        raise FinalResearchReportError("Capture token count changed")
    training_sequences = sorted(
        sequence_id
        for sequence_id, metadata in sequences.items()
        if metadata["split"] == "train"
    )
    validation_meta, validation_sources = _validate_selection_provenance(
        root,
        validation_path,
        "validation",
        capture_sha256=dataset["sha256"],
        frozen_sha256=frozen["sha256"],
        implementation_sha256=implementation["sha256"],
        expected_training_sequences=training_sequences,
    )
    validation_selection_path = (
        validation_path.parent / "frozen_selection_provenance.json"
    )
    test_meta, test_sources = _validate_selection_provenance(
        root,
        test_path,
        "test",
        capture_sha256=dataset["sha256"],
        frozen_sha256=frozen["sha256"],
        implementation_sha256=implementation["sha256"],
        expected_training_sequences=training_sequences,
        validation_selection_path=validation_selection_path,
    )
    if (
        validation_meta["basis_training_sha256"]
        != test_meta["basis_training_sha256"]
        or validation_meta["basis_sha256"] != test_meta["basis_sha256"]
    ):
        raise FinalResearchReportError(
            "Frozen test basis differs from frozen validation basis"
        )
    candidate_results = {
        "validation": _validate_candidate_csv(
            validation_path, "validation", sequences
        ),
        "test": _validate_candidate_csv(test_path, "test", sequences),
    }
    assembly = _validate_assembly_manifest(
        root,
        assembly_manifest_path,
        capture_path=capture_path,
        capture_sha256=dataset["sha256"],
        validation_csv=validation_path,
        test_csv=test_path,
    )
    tables, evidence_inventory = _validate_assembled_tables(
        root,
        run_dir,
        run_id,
        sequences,
        candidate_results,
        dataset["sha256"],
    )
    assembled_nominal = _nominal_metrics(tables)
    explicit_nominal_sources: list[Path] = []
    explicit_nominal: dict[str, Any] | None = None
    if explicit_nominal_path is not None and explicit_nominal_run is not None:
        explicit_nominal, explicit_nominal_sources = (
            _validate_explicit_nominal_screen(
                root,
                explicit_nominal_path,
                explicit_nominal_run,
                sequences,
            )
        )
    if (
        assembled_nominal["status"] == "available_nominal_only"
        and not assembly["grade_b_source_paths"]
    ):
        raise FinalResearchReportError(
            "Assembled Grade-B rows are not bound by the main assembly manifest"
        )
    if explicit_nominal is not None and assembly["grade_b_source_paths"]:
        assembled_sources = {
            _resolve(root, value, "assembled Grade-B source")
            for value in assembly["grade_b_source_paths"]
        }
        if explicit_nominal_path.resolve() not in assembled_sources:
            raise FinalResearchReportError(
                "Explicit nominal CSV differs from assembled Grade-B source"
            )
    nominal = explicit_nominal or assembled_nominal
    certificate = _certificate_metrics(tables)
    cpu = _cpu_metrics(tables)
    isolation = _validate_upstream_snapshots(before_path, after_path)
    # This is the only canonical-table write performed by the documentation
    # builder.  Delay it until every other source/provenance check has passed.
    bookkeeping_row_created = _ensure_no_grade_c_bookkeeping_row(
        root,
        run_dir,
        run_id,
        tables,
        capture_sha256=dataset["sha256"],
    )
    if bookkeeping_row_created:
        # Re-read through the canonical reporting validator so the newly
        # written row is covered by the same schema/identity checks and is
        # included in the evidence inventory used below.
        tables, evidence_inventory = _validate_assembled_tables(
            root,
            run_dir,
            run_id,
            sequences,
            candidate_results,
            dataset["sha256"],
        )

    grade_c_count = evidence_inventory["grade_c_certificate_row_count"]
    if grade_c_count == 0:
        primary_verdict = "SCIENTIFICALLY BLOCKED"
        rigorous_verdict = "BLOCKED"
    else:
        false_status = certificate["false_certificates"]["status"]
        false_value = certificate["false_certificates"]["value"]
        if false_status != "available" or false_value != 0:
            primary_verdict = "SCIENTIFICALLY BLOCKED"
            rigorous_verdict = "BLOCKED"
        else:
            rank64 = certificate["by_rank"]["value"].get("64", {})
            rate = rank64.get("unconditional_certification_rate")
            if rate is not None and rate >= 0.50:
                primary_verdict = "PROMISING"
                rigorous_verdict = "PROMISING"
            elif rate is not None and rate > 0:
                primary_verdict = "MARGINAL"
                rigorous_verdict = "MARGINAL"
            else:
                primary_verdict = "ECONOMICALLY INEFFECTIVE"
                rigorous_verdict = "INEFFECTIVE"
    test_rank64 = candidate_results["test"]["curves"]["64"][
        "top_token_agreement"
    ]
    if nominal["status"] == "unavailable":
        token_geometry_verdict = "BLOCKED"
    elif nominal.get("screening_only") is True:
        rank64_screen = nominal.get("rank_metrics", {}).get("64", {})
        screening_success_rate = rank64_screen.get(
            "all_competitors_clear_token_rate",
            nominal.get("nominal_positive_rate"),
        )
        token_geometry_verdict = (
            "INEFFECTIVE"
            if screening_success_rate is not None
            and screening_success_rate < 0.25
            else "MARGINAL"
        )
    else:
        token_geometry_verdict = (
            "PROMISING"
            if nominal.get("nominal_positive_rate") is not None
            and nominal["nominal_positive_rate"] >= 0.50
            else "MARGINAL"
        )
    cpu_verdict = (
        "NOT MEASURED"
        if cpu["before_cpu_fraction"]["status"] == "unavailable"
        else "UNCERTAIN"
    )

    questions = _questions(candidate_results, certificate, nominal, cpu)
    source_paths: list[Path] = [
        validation_path,
        test_path,
        capture_path,
        assembly_manifest_path,
        frozen_path,
        implementation_path,
        model_path,
        before_path,
        post_upgrade_path,
        *validation_sources,
        *test_sources,
        *explicit_nominal_sources,
    ]
    if after_path is not None:
        source_paths.append(after_path)
    source_paths.extend(
        run_dir / "tables" / f"{name}.csv" for name in REQUIRED_TABLE_NAMES
    )
    for part in parts:
        source_paths.extend(
            (
                part["manifest_path"],
                part["level0_path"],
                part["coverage_path"],
            )
        )
    source_hashes = _source_hashes(root, source_paths)

    candidate_json = {
        split: {
            key: value
            for key, value in result.items()
            if key not in ("path",)
        }
        for split, result in candidate_results.items()
    }
    summary: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "report_complete",
        "run_id": run_id,
        "primary_verdict": primary_verdict,
        "primary_verdict_reason": (
            "No Grade-C rigorous suffix-certificate rows are available."
            if grade_c_count == 0
            else "Derived from held-out Grade-C rows with zero false certificates."
        ),
        "separate_verdicts": {
            "candidate_quality": _candidate_verdict(test_rank64),
            "token_directed_rank_geometry": token_geometry_verdict,
            "rigorous_certification": rigorous_verdict,
            "cpu_relay_systems_value": cpu_verdict,
        },
        "verdict_scope_notes": {
            "token_directed_rank_geometry": (
                "applies only to the tested activation-PCA, final-down-only, "
                "validation K=2 continuous-float64 surrogate screen; it is not "
                "a verdict on every token-directed basis or a certificate"
            ),
        },
        "scope_contract": {
            "candidate_label": "final-selected-expert-down-only",
            "approximation_scope": EXPECTED_SCOPE,
            "whole_shadow_result": False,
            "router_mode": "authoritative_exact_route_held_fixed_by_scope",
            "coefficient_precision_bits": 16,
            "coefficient_precision_kind": EXPECTED_PRECISION,
            "ieee_float16": False,
            "certificate_claim_from_grade_a": False,
            "raw_test_tensor_or_logit_files_opened_by_reporting_builder": False,
        },
        "model": model,
        "dataset": dataset,
        "frozen_operating_point": frozen,
        "implementation_freeze": implementation,
        "frozen_runs": {
            "validation": validation_meta,
            "test": test_meta,
            "same_basis_file_and_internal_basis": True,
        },
        "assembly_manifest": assembly,
        "candidate_results": candidate_json,
        "nominal_diagnostics": nominal,
        "rigorous_certification": certificate,
        "cpu_relay": cpu,
        "evidence_inventory": evidence_inventory,
        "supplemental_grade_b_screen": (
            {
                "status": "available_screening_only",
                "row_count": nominal["row_count"],
                "source_csv": nominal.get("source_csv"),
            }
            if nominal.get("screening_only") is True
            else {
                "status": "unavailable",
                "row_count": None,
                "source_csv": None,
            }
        ),
        "soundness_bookkeeping": {
            "row_present": True
            if evidence_inventory["grade_c_certificate_row_count"] == 0
            else False,
            "row_created_by_builder": bookkeeping_row_created,
            "certificates_issued": 0
            if evidence_inventory["grade_c_certificate_row_count"] == 0
            else None,
            "false_issued": 0
            if evidence_inventory["grade_c_certificate_row_count"] == 0
            else None,
            "false_certificate_count": None,
            "false_certificate_rate": None,
            "interpretation": (
                "bookkeeping_only_not_a_rigorous_success_or_soundness_rate"
                if evidence_inventory["grade_c_certificate_row_count"] == 0
                else "not_applicable_grade_c_rows_present"
            ),
        },
        "upstream_isolation": isolation,
        "report_questions": questions,
        "source_evidence": {
            "hash_contract": "SHA-256 of every reporting source before and after output write",
            "source_count": len(source_hashes),
            "source_sha256": source_hashes,
            "source_evidence_preserved": True,
        },
        "warnings": [
            "Unavailable measurements are JSON null and never inferred as zero.",
            "Grade A is empirical candidate agreement, not a certificate.",
            "Grade B is a nominal local diagnostic, not a certificate.",
            "Grade D is an empirical backend/capture envelope, not universal Grade C.",
            "A token certificate would not certify hidden, KV, recurrent, or router state.",
            "Capture timings are low_memory_nvme_experiment_timing, not production throughput.",
        ],
    }
    if len(summary["report_questions"]) != 24:
        raise AssertionError("Final report does not answer all 24 questions")

    contents = {
        outputs["REPORT.md"]: _report_markdown(summary),
        outputs["STATUS.md"]: _status_markdown(summary),
        outputs["LIMITATIONS.md"]: _limitations_markdown(summary),
        outputs["summary.json"]: canonical_json(summary),
    }
    if _source_hashes(root, source_paths) != source_hashes:
        raise FinalResearchReportError(
            "Reporting source changed while the report was being constructed"
        )
    _atomic_write_bundle(contents)
    if _source_hashes(root, source_paths) != source_hashes:
        raise FinalResearchReportError(
            "Reporting source changed while outputs were being committed"
        )
    return {
        "status": "created",
        "primary_verdict": primary_verdict,
        "outputs": {
            name: {
                "path": str(path),
                "sha256": _sha256(path),
            }
            for name, path in outputs.items()
        },
        "source_count": len(source_hashes),
        "grade_c_certificate_row_count": grade_c_count,
        "soundness_bookkeeping_row_created": bookkeeping_row_created,
        "raw_test_tensor_or_logit_files_opened": False,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--assembled-run", required=True)
    parser.add_argument("--validation-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--capture-set", default=DEFAULT_CAPTURE_SET)
    parser.add_argument("--assembly-manifest", default=DEFAULT_ASSEMBLY_MANIFEST)
    parser.add_argument("--frozen-operating-point", default=DEFAULT_FROZEN)
    parser.add_argument("--implementation-freeze", default=DEFAULT_IMPLEMENTATION_FREEZE)
    parser.add_argument("--model-verification", default=DEFAULT_MODEL_VERIFICATION)
    parser.add_argument("--upstream-before", default=DEFAULT_UPSTREAM_BEFORE)
    parser.add_argument("--upstream-after")
    parser.add_argument(
        "--post-upgrade-recertification", default=DEFAULT_POST_UPGRADE
    )
    parser.add_argument(
        "--nominal-csv",
        help=(
            "Optional corrected top-2 Grade-B screening CSV; never treated as "
            "the frozen full-K=32 operating point"
        ),
    )
    parser.add_argument(
        "--nominal-run-dir",
        help=(
            "Optional run directory containing nominal_vjp_oracle.csv, "
            "summary.json, and resolved_config.json"
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = build_report(
            args.work_dir,
            assembled_run=args.assembled_run,
            validation_csv=args.validation_csv,
            test_csv=args.test_csv,
            capture_set=args.capture_set,
            assembly_manifest=args.assembly_manifest,
            frozen_operating_point=args.frozen_operating_point,
            implementation_freeze=args.implementation_freeze,
            model_verification=args.model_verification,
            upstream_before=args.upstream_before,
            upstream_after=args.upstream_after,
            post_upgrade_recertification=args.post_upgrade_recertification,
            nominal_csv=args.nominal_csv,
            nominal_run_dir=args.nominal_run_dir,
            force=args.force,
        )
    except (
        OSError,
        ReportingContractError,
        MainAssemblyManifestError,
        FinalResearchReportError,
    ) as exc:
        print(f"build_final_research_report failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
