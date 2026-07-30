"""Fail-closed reporting enrichment for the canonical token experiment.

This program reads only authenticated metadata and completed CSV products.  It
does not open model weights or raw tensor/logit payloads.  Grade-A observations
are allowed to populate descriptive, non-certificate tables only.  Grade-B
nominal VJP observations remain a screening diagnostic in the sidecar and in
the already assembled ``nominal_oracle_vs_rigorous.csv`` table.

The reporting schema intentionally classifies several scientifically tempting
tables (for example ``bound_tightness.csv`` and ``rank_gain_per_byte.csv``) as
certificate tables.  This program never bypasses that guard and never relabels
Grade A or B as Grade C/D/E.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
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

import build_final_research_report as final_report  # noqa: E402
from reporting_fallback import (  # noqa: E402
    CERTIFICATE_TABLES,
    REQUIRED_TABLE_NAMES,
    ROW_IDENTITY_COLUMNS,
    ReportingContractError,
    _atomic_write_bundle,
    canonical_json,
    load_table_schemas,
    read_all_tables,
    read_json,
    validate_row,
)
from result_assembly import (  # noqa: E402
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    clustered_bootstrap_rate,
)


SCHEMA = "rankbounds-token-certification-reporting-enrichment-v1"
RANKS = final_report.RANKS
TOP_K_VALUES = (2, 4, 8, 16, 32, 64, 128)
ALLOWED_TABLES = frozenset(
    ("margin_deciles", "hard_tokens", "confidence_intervals")
)
DEFAULT_VALIDATION = (
    "runs/frozen_main_empirical_validation_20260730/candidate_agreement.csv"
)
DEFAULT_TEST = "runs/frozen_main_empirical_test_20260730/candidate_agreement.csv"
DEFAULT_NOMINAL = (
    "runs/nominal_validation_top2_corrected_ranks0_64_20260730/"
    "nominal_vjp_oracle.csv"
)
OWNED_DECILE_PREFIX = "grade_a_descriptive_"
OWNED_HARD_TOKEN_MISMATCH_REASON = (
    "grade_a_empirical_candidate_mismatch_not_certificate_ambiguity"
)
OWNED_HARD_TOKEN_LOW_MARGIN_REASON = (
    "grade_a_low_exact_margin_first_equal_count_decile_descriptive_only"
)
OWNED_HARD_TOKEN_REASONS = frozenset(
    (OWNED_HARD_TOKEN_MISMATCH_REASON, OWNED_HARD_TOKEN_LOW_MARGIN_REASON)
)
OWNED_CI_PREFIX = "grade_a_target_in_shadow_top"


class EnrichmentError(RuntimeError):
    """Raised when reporting enrichment cannot be supported safely."""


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
        raise EnrichmentError(f"{field} escapes WORK_DIR: {path}") from exc
    return path


def _resolve(root: Path, value: str | Path, field: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, field)
    if not path.is_file():
        raise EnrichmentError(f"{field} does not exist: {path}")
    return path


def _resolve_run(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, "assembled_run")
    runs_root = (root / "runs").resolve()
    try:
        relative = path.resolve().relative_to(runs_root)
    except ValueError as exc:
        raise EnrichmentError("assembled_run must be below WORK_DIR/runs") from exc
    if len(relative.parts) != 1 or not path.is_dir():
        raise EnrichmentError("assembled_run must be a direct WORK_DIR/runs child")
    return path.resolve()


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        text = path.read_text(encoding="utf-8")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise EnrichmentError(f"CSV has missing or duplicate columns: {path}")
        rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EnrichmentError(f"Cannot read CSV {path}: {exc}") from exc
    if not rows:
        raise EnrichmentError(f"CSV has no measurement rows: {path}")
    if any(None in row for row in rows):
        raise EnrichmentError(f"CSV row has too many fields: {path}")
    return rows


def _as_int(value: Any, field: str) -> int:
    text = str(value).strip()
    try:
        numeric = int(text)
    except ValueError as exc:
        raise EnrichmentError(f"{field} is not an integer: {value!r}") from exc
    return numeric


def _as_float(value: Any, field: str) -> float:
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError as exc:
        raise EnrichmentError(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(numeric):
        raise EnrichmentError(f"{field} is not finite")
    return numeric


def _optional_float(value: Any, field: str) -> float | None:
    if value in (None, ""):
        return None
    return _as_float(value, field)


def _as_bool(value: Any, field: str) -> bool:
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise EnrichmentError(f"{field} is not boolean: {value!r}")


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EnrichmentError("Refusing to serialize a non-finite float")
        return format(value, ".17g")
    return str(value)


def _csv_text(
    schema: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=list(schema),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _row(
    table: str,
    schema: Sequence[str],
    identity: Mapping[str, Any],
    metrics: Mapping[str, Any],
    run_id: str,
) -> dict[str, str]:
    result = {column: "" for column in schema}
    for column in ROW_IDENTITY_COLUMNS:
        result[column] = _fmt(identity.get(column, ""))
    for key, value in metrics.items():
        if key not in result:
            raise EnrichmentError(f"Unknown {table}.csv field: {key}")
        result[key] = _fmt(value)
    validate_row(table, result, run_id)
    return result


def _identity(
    run_id: str,
    capture_sha256: str,
    *,
    split: str,
    rank: int,
    competitor_k: int,
    evidence_grade: str = "empirical_shadow_agreement",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_sha256": final_report.MODEL_SHA256,
        "trace_sha256": capture_sha256,
        "split": split,
        "evidence_grade": evidence_grade,
        "candidate_source": final_report.EXPECTED_CANDIDATE_SOURCE,
        "suffix_depth": 1,
        "approximation_scope": final_report.EXPECTED_SCOPE,
        "codec": final_report.EXPECTED_CODEC,
        "basis": final_report.EXPECTED_BASIS,
        "rank": rank,
        "coefficient_precision": final_report.EXPECTED_PRECISION,
        "competitor_k": competitor_k,
        "target_dtype": final_report.EXPECTED_TARGET_DTYPE,
    }


def _validate_candidate_rows(
    path: Path,
    split: str,
    sequence_metadata: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    # Reuse the final-report provenance/coverage validator before reading any
    # enrichment-only columns.
    final_report._validate_candidate_csv(path, split, sequence_metadata)
    raw_rows = _read_csv(path)
    required = {
        "target_in_shadow_top2",
        "target_in_shadow_top4",
        "target_in_shadow_top8",
        "target_in_shadow_top16",
        "target_in_shadow_top32",
        "target_in_shadow_top64",
        "target_in_shadow_top128",
        "worst_margin_error_competitor",
        "coefficient_bytes",
        "basis_bytes",
        "rank_bytes",
    }
    if not required <= set(raw_rows[0]):
        raise EnrichmentError(
            f"Frozen {split} CSV lacks enrichment fields: "
            + ", ".join(sorted(required - set(raw_rows[0])))
        )
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    for row_number, raw in enumerate(raw_rows, 2):
        rank = _as_int(raw["rank"], "rank")
        sequence_id = raw["sequence_id"]
        token_position = _as_int(raw["token_position"], "token_position")
        key = (rank, sequence_id, token_position)
        top_k = {
            k: _as_bool(
                raw[f"target_in_shadow_top{k}"],
                f"target_in_shadow_top{k}",
            )
            for k in TOP_K_VALUES
        }
        if (
            key in seen
            or rank not in RANKS
            or sequence_id not in sequence_metadata
            or sequence_metadata[sequence_id]["split"] != split
            or raw["split"] != split
            or raw["evidence_grade"] != "empirical_shadow_agreement"
        ):
            raise EnrichmentError(
                f"Frozen {split} enrichment identity mismatch at row {row_number}"
            )
        seen.add(key)
        parsed.append(
            {
                "rank": rank,
                "sequence_id": sequence_id,
                "token_position": token_position,
                "prompt_domain": raw["prompt_domain"],
                "exact_target_token": _as_int(
                    raw["exact_target_token"], "exact_target_token"
                ),
                "shadow_candidate": _as_int(
                    raw["shadow_candidate"], "shadow_candidate"
                ),
                "candidate_correct": _as_bool(
                    raw["candidate_correct"], "candidate_correct"
                ),
                "exact_margin": _as_float(
                    raw["exact_top1_top2_margin"],
                    "exact_top1_top2_margin",
                ),
                "shadow_margin": _as_float(
                    raw["shadow_top2_margin"], "shadow_top2_margin"
                ),
                "worst_margin_error_competitor": _as_int(
                    raw["worst_margin_error_competitor"],
                    "worst_margin_error_competitor",
                ),
                "coefficient_bytes": _as_int(
                    raw["coefficient_bytes"], "coefficient_bytes"
                ),
                "basis_bytes": _as_int(raw["basis_bytes"], "basis_bytes"),
                "rank_bytes": _as_int(raw["rank_bytes"], "rank_bytes"),
                "rank_compute_seconds": _optional_float(
                    raw.get("rank_compute_seconds"), "rank_compute_seconds"
                ),
                "top_k": top_k,
            }
        )
    expected = (
        len(
            {
                sequence_id
                for sequence_id, metadata in sequence_metadata.items()
                if metadata["split"] == split
            }
        )
        * final_report.EXPECTED_TOKENS_PER_SEQUENCE
        * len(RANKS)
    )
    if len(parsed) != expected:
        raise EnrichmentError(
            f"Frozen {split} CSV has {len(parsed)} rows; expected {expected}"
        )
    return parsed


def _validate_nominal_rows(
    root: Path,
    path: Path,
    sequence_metadata: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[Path]]:
    summary, sources = final_report._validate_explicit_nominal_screen(
        root, path, path.parent, sequence_metadata
    )
    raw_rows = _read_csv(path)
    seen: set[tuple[int, str, int, int]] = set()
    parsed: list[dict[str, Any]] = []
    for row_number, raw in enumerate(raw_rows, 2):
        rank = _as_int(raw["rank"], "nominal rank")
        sequence_id = raw["sequence_id"]
        token_position = _as_int(
            raw["token_position"], "nominal token_position"
        )
        competitor = _as_int(raw["competitor_token"], "competitor_token")
        key = (rank, sequence_id, token_position, competitor)
        if key in seen:
            raise EnrichmentError(
                f"Duplicate nominal competitor at row {row_number}"
            )
        seen.add(key)
        parsed.append(
            {
                "rank": rank,
                "sequence_id": sequence_id,
                "token_position": token_position,
                "candidate_token": _as_int(
                    raw["candidate_token"], "candidate_token"
                ),
                "competitor_token": competitor,
                "nominal_bound": _as_float(
                    raw["nominal_bound"], "nominal_bound"
                ),
                "nominal_tail_bound": _optional_float(
                    raw.get("nominal_tail_bound"), "nominal_tail_bound"
                ),
                "coefficient_contribution": _optional_float(
                    raw.get("coefficient_contribution"),
                    "coefficient_contribution",
                ),
                "arithmetic_contribution": _optional_float(
                    raw.get("arithmetic_contribution"),
                    "arithmetic_contribution",
                ),
                "backend_contribution": _optional_float(
                    raw.get("backend_contribution"), "backend_contribution"
                ),
                "actual_linearized_local_error": _as_float(
                    raw["actual_linearized_local_error"],
                    "actual_linearized_local_error",
                ),
                "sum_absolute_expert_local_error": _as_float(
                    raw["sum_absolute_expert_local_error"],
                    "sum_absolute_expert_local_error",
                ),
                "actual_whole_suffix_margin_error": _optional_float(
                    raw.get("actual_whole_suffix_margin_error"),
                    "actual_whole_suffix_margin_error",
                ),
                "shadow_margin": _as_float(
                    raw["shadow_margin"], "shadow_margin"
                ),
                "would_clear_shadow_margin": _as_bool(
                    raw["would_clear_shadow_margin"],
                    "would_clear_shadow_margin",
                ),
            }
        )
    expected_tokens = (
        final_report.EXPECTED_SPLIT_SEQUENCE_COUNTS["validation"]
        * final_report.EXPECTED_TOKENS_PER_SEQUENCE
    )
    expected_rows = expected_tokens * len(RANKS) * 2
    token_keys = {
        (row["sequence_id"], row["token_position"]) for row in parsed
    }
    if (
        len(parsed) != expected_rows
        or len(token_keys) != expected_tokens
        or {row["rank"] for row in parsed} != set(RANKS)
    ):
        raise EnrichmentError(
            "Corrected Grade-B input is not the complete 32-token, "
            "two-competitor, seven-rank validation screen"
        )
    for rank in RANKS:
        per_token: dict[tuple[str, int], int] = defaultdict(int)
        for row in parsed:
            if row["rank"] == rank:
                per_token[(row["sequence_id"], row["token_position"])] += 1
        if set(per_token.values()) != {2} or len(per_token) != expected_tokens:
            raise EnrichmentError(
                f"Corrected Grade-B rank {rank} lacks exactly two competitors/token"
            )
    return parsed, summary, sources


def _validate_source_binding(
    root: Path,
    assembly: Mapping[str, Any],
    nominal_path: Path,
) -> None:
    grade_b_paths = {
        (root / value).resolve()
        for value in assembly.get("grade_b_source_paths", [])
    }
    if grade_b_paths != {nominal_path.resolve()}:
        raise EnrichmentError(
            "Assembly manifest does not bind exactly the selected corrected "
            "Grade-B source"
        )


def _context_map(
    tables: Mapping[str, Sequence[Mapping[str, str]]]
) -> dict[tuple[str, int], int]:
    result: dict[tuple[str, int], int] = {}
    for row in tables["trace_coverage"]:
        split = row["split"]
        if split not in ("validation", "test"):
            continue
        key = (row["sequence_id"], _as_int(row["token_position"], "coverage token"))
        context = _as_int(row["context_length"], "context_length")
        if key in result and result[key] != context:
            raise EnrichmentError(f"Conflicting trace coverage context for {key}")
        result[key] = context
    if len(result) != 64:
        raise EnrichmentError(
            f"Expected 64 validation/test context records, found {len(result)}"
        )
    return result


def _equal_count_deciles(
    rows: Sequence[Mapping[str, Any]], value_field: str
) -> list[tuple[int, list[Mapping[str, Any]]]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            float(row[value_field]),
            str(row["sequence_id"]),
            int(row["token_position"]),
        ),
    )
    if not ordered:
        raise EnrichmentError("Cannot form deciles from an empty group")
    bins: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for index, row in enumerate(ordered):
        decile = min(10, (index * 10) // len(ordered) + 1)
        bins[decile].append(row)
    if set(bins) != set(range(1, 11)):
        raise EnrichmentError("Too few observations for ten equal-count deciles")
    return [(decile, bins[decile]) for decile in range(1, 11)]


def _build_margin_deciles(
    schemas: Mapping[str, Sequence[str]],
    run_id: str,
    capture_sha256: str,
    by_split: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for split in ("validation", "test"):
        for rank in RANKS:
            rank_rows = [
                row for row in by_split[split] if row["rank"] == rank
            ]
            for value_field, kind in (
                (
                    "exact_margin",
                    OWNED_DECILE_PREFIX + "exact_top1_top2_margin_equal_count",
                ),
                (
                    "shadow_margin",
                    OWNED_DECILE_PREFIX + "shadow_top2_margin_equal_count",
                ),
            ):
                for decile, bin_rows in _equal_count_deciles(
                    rank_rows, value_field
                ):
                    values = [float(row[value_field]) for row in bin_rows]
                    output.append(
                        _row(
                            "margin_deciles",
                            schemas["margin_deciles"],
                            _identity(
                                run_id,
                                capture_sha256,
                                split=split,
                                rank=rank,
                                competitor_k=final_report.EXPECTED_COMPETITOR_K,
                            ),
                            {
                                "decile_kind": kind,
                                "decile": decile,
                                "lower_edge": min(values),
                                "upper_edge": max(values),
                                "tokens_evaluated": len(bin_rows),
                                "candidate_correct_count": sum(
                                    bool(row["candidate_correct"])
                                    for row in bin_rows
                                ),
                                # Certificate fields are deliberately blank.
                                "certified_token_count": "",
                                "unconditional_certification_rate": "",
                                "conditional_certification_rate": "",
                                "false_certificate_count": "",
                                "mean_first_certification_rank": "",
                            },
                            run_id,
                        )
                    )
    return output


def _build_hard_tokens(
    schemas: Mapping[str, Sequence[str]],
    run_id: str,
    capture_sha256: str,
    by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    contexts: Mapping[tuple[str, int], int],
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for split in ("validation", "test"):
        for rank in RANKS:
            rank_rows = sorted(
                (row for row in by_split[split] if row["rank"] == rank),
                key=lambda row: (
                    str(row["sequence_id"]),
                    int(row["token_position"]),
                ),
            )
            low_margin_rows = _equal_count_deciles(
                rank_rows, "exact_margin"
            )[0][1]
            low_margin_keys = {
                (row["sequence_id"], row["token_position"])
                for row in low_margin_rows
            }
            selected = [
                row
                for row in rank_rows
                if (
                    not row["candidate_correct"]
                    or (row["sequence_id"], row["token_position"])
                    in low_margin_keys
                )
            ]
            for source in selected:
                key = (source["sequence_id"], source["token_position"])
                if key not in contexts:
                    raise EnrichmentError(f"No attested context length for {key}")
                reason = (
                    OWNED_HARD_TOKEN_MISMATCH_REASON
                    if not source["candidate_correct"]
                    else OWNED_HARD_TOKEN_LOW_MARGIN_REASON
                )
                output.append(
                    _row(
                        "hard_tokens",
                        schemas["hard_tokens"],
                        _identity(
                            run_id,
                            capture_sha256,
                            split=split,
                            rank=int(source["rank"]),
                            competitor_k=final_report.EXPECTED_COMPETITOR_K,
                        ),
                        {
                            "sequence_id": source["sequence_id"],
                            "prompt_domain": source["prompt_domain"],
                            "token_position": source["token_position"],
                            "context_length": contexts[key],
                            "exact_target_token_id": source["exact_target_token"],
                            "candidate_token_id": source["shadow_candidate"],
                            "candidate_correct": source["candidate_correct"],
                            "exact_top1_top2_margin": source["exact_margin"],
                            "shadow_margin": source["shadow_margin"],
                            # These are certificate-only concepts and remain absent.
                            "certificate_slack": "",
                            "first_certification_rank": "",
                            "blocking_reason": reason,
                            "worst_competitor_token_id": source[
                                "worst_margin_error_competitor"
                            ],
                            "dominant_layer": "",
                            "exact_repair_that_certifies": "",
                            "total_repair_bytes": "",
                        },
                        run_id,
                    )
                )
    return output


def _build_topk_confidence_intervals(
    schemas: Mapping[str, Sequence[str]],
    run_id: str,
    capture_sha256: str,
    by_split: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    notes = (
        "Grade-A empirical target-in-shadow-top-K containment; 95% percentile "
        "interval resampled by whole sequence; screening-level with four "
        "sequences; not a certificate and not vocabulary-tail elimination."
    )
    for split in ("validation", "test"):
        for rank in RANKS:
            rank_rows = [
                row for row in by_split[split] if row["rank"] == rank
            ]
            for competitor_k in TOP_K_VALUES:
                interval = clustered_bootstrap_rate(
                    [str(row["sequence_id"]) for row in rank_rows],
                    [
                        bool(row["top_k"][competitor_k])
                        for row in rank_rows
                    ],
                    replicates=BOOTSTRAP_REPLICATES,
                    seed=BOOTSTRAP_SEED,
                )
                output.append(
                    _row(
                        "confidence_intervals",
                        schemas["confidence_intervals"],
                        _identity(
                            run_id,
                            capture_sha256,
                            split=split,
                            rank=rank,
                            competitor_k=competitor_k,
                        ),
                        {
                            "metric": (
                                f"{OWNED_CI_PREFIX}{competitor_k}_containment"
                            ),
                            **interval,
                            "notes": notes,
                        },
                        run_id,
                    )
                )
    return output


def _candidate_sidecar(
    by_split: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    topk: dict[str, dict[str, dict[str, Any]]] = {}
    gain: dict[str, list[dict[str, Any]]] = {}
    for split in ("validation", "test"):
        topk[split] = {}
        per_rank: dict[int, dict[str, Any]] = {}
        for rank in RANKS:
            rows = [row for row in by_split[split] if row["rank"] == rank]
            correct = sum(bool(row["candidate_correct"]) for row in rows)
            per_rank[rank] = {
                "candidate_correct_count": correct,
                "candidate_agreement": correct / len(rows),
                "mean_rank_bytes": statistics.fmean(
                    float(row["rank_bytes"]) for row in rows
                ),
            }
            topk[split][str(rank)] = {
                str(k): {
                    "count": sum(bool(row["top_k"][k]) for row in rows),
                    "rate": sum(bool(row["top_k"][k]) for row in rows)
                    / len(rows),
                }
                for k in TOP_K_VALUES
            }
        gain_rows: list[dict[str, Any]] = []
        for rank_from, rank_to in zip(RANKS[:-1], RANKS[1:]):
            before = per_rank[rank_from]
            after = per_rank[rank_to]
            byte_delta = after["mean_rank_bytes"] - before["mean_rank_bytes"]
            rate_delta = (
                after["candidate_agreement"] - before["candidate_agreement"]
            )
            gain_rows.append(
                {
                    "rank_from": rank_from,
                    "rank_to": rank_to,
                    "mean_incremental_rank_bytes": byte_delta,
                    "incremental_candidate_agreement": rate_delta,
                    "candidate_agreement_gain_per_kib": (
                        rate_delta / (byte_delta / 1024.0)
                        if byte_delta > 0
                        else None
                    ),
                    "certificate_gain": None,
                }
            )
        gain[split] = gain_rows
    return {
        "topk_containment": topk,
        "candidate_agreement_gain_per_byte": gain,
        "warnings": [
            "Top-K containment is empirical Grade A, not full-vocabulary elimination.",
            "Rank gain is candidate-agreement gain, not certification gain.",
            "Token rows within a sequence are not independent language samples.",
        ],
    }


def _mean_optional(
    rows: Sequence[Mapping[str, Any]], field: str
) -> float | None:
    values = [
        float(row[field]) for row in rows if row.get(field) is not None
    ]
    return statistics.fmean(values) if len(values) == len(rows) else None


def _nominal_sidecar(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_rank: dict[str, Any] = {}
    for rank in RANKS:
        rank_rows = [row for row in rows if row["rank"] == rank]
        ratios = [
            row["nominal_bound"] / row["actual_linearized_local_error"]
            for row in rank_rows
            if row["actual_linearized_local_error"] > 0
        ]
        components = {
            "nominal_tail_bound": _mean_optional(
                rank_rows, "nominal_tail_bound"
            ),
            "coefficient_contribution": _mean_optional(
                rank_rows, "coefficient_contribution"
            ),
            "arithmetic_contribution": _mean_optional(
                rank_rows, "arithmetic_contribution"
            ),
            "backend_contribution": _mean_optional(
                rank_rows, "backend_contribution"
            ),
        }
        available_components = {
            name: value for name, value in components.items() if value is not None
        }
        dominant = (
            max(available_components, key=available_components.get)
            if available_components
            else None
        )
        by_rank[str(rank)] = {
            "rows": len(rank_rows),
            "nominal_positive_count": sum(
                bool(row["would_clear_shadow_margin"]) for row in rank_rows
            ),
            "nominal_positive_rate": sum(
                bool(row["would_clear_shadow_margin"]) for row in rank_rows
            )
            / len(rank_rows),
            "mean_nominal_bound": statistics.fmean(
                row["nominal_bound"] for row in rank_rows
            ),
            "mean_actual_linearized_local_error": statistics.fmean(
                row["actual_linearized_local_error"] for row in rank_rows
            ),
            "mean_sum_absolute_expert_local_error": statistics.fmean(
                row["sum_absolute_expert_local_error"] for row in rank_rows
            ),
            "mean_actual_whole_suffix_margin_error": _mean_optional(
                rank_rows, "actual_whole_suffix_margin_error"
            ),
            "mean_nominal_over_actual_linearized_ratio": (
                statistics.fmean(ratios) if ratios else None
            ),
            "mean_components": components,
            "dominant_available_nominal_component": dominant,
            "rigorous_bound": None,
            "certificate_rate": None,
        }
    return {
        "evidence_grade": "nominal_vjp_oracle",
        "screening_only": True,
        "vjp_target_contract": final_report.CONTINUOUS_FLOAT64_VJP_CONTRACT,
        "authoritative_backend_vjp": False,
        "competitor_k": 2,
        "split": "validation",
        "by_rank": by_rank,
        "warning": (
            "Continuous-float64 local/suffix surrogate diagnostics only. "
            "These are not rigorous bounds over a nonlinear region, not the "
            "authoritative Q8 backend VJP, and not token certificates."
        ),
    }


def _population_decisions(
    row_counts: Mapping[str, int]
) -> dict[str, dict[str, Any]]:
    certificate_schema_reason = (
        "left header-only: the canonical schema classifies this as a "
        "certificate table and rejects evidence grades A/B"
    )
    decisions: dict[str, dict[str, Any]] = {
        "margin_deciles": {
            "status": "populated_grade_a_descriptive",
            "row_count": row_counts["margin_deciles"],
            "reason": (
                "exact and shadow margin equal-count deciles; all certificate "
                "fields deliberately blank"
            ),
        },
        "hard_tokens": {
            "status": "populated_grade_a_descriptive",
            "row_count": row_counts["hard_tokens"],
            "reason": (
                "empirically wrong shadow candidates plus the lowest exact-"
                "margin equal-count decile; no ambiguity, slack, repair, or "
                "certificate claim"
            ),
        },
        "confidence_intervals": {
            "status": "enriched_grade_a_descriptive",
            "row_count": row_counts["confidence_intervals"],
            "reason": (
                "whole-sequence clustered intervals for empirical top-K "
                "containment"
            ),
        },
        "hard_layers": {
            "status": "left_header_only",
            "row_count": row_counts["hard_layers"],
            "reason": (
                "only final layer 39 was evaluated nominally; no sound "
                "cross-layer ambiguity attribution exists"
            ),
        },
        "hard_routes": {
            "status": "left_header_only",
            "row_count": row_counts["hard_routes"],
            "reason": (
                "the evaluated scope held the authoritative exact route fixed; "
                "router uncertainty was not evaluated"
            ),
        },
    }
    for table in sorted(CERTIFICATE_TABLES):
        decisions[table] = {
            "status": "left_header_only",
            "row_count": row_counts[table],
            "reason": certificate_schema_reason,
        }
    decisions["nominal_oracle_vs_rigorous"] = {
        "status": "preexisting_grade_b_rows_preserved",
        "row_count": row_counts["nominal_oracle_vs_rigorous"],
        "reason": (
            "corrected-definition nominal diagnostics were already assembled; "
            "rigorous comparison fields remain blank"
        ),
    }
    return decisions


def _markdown(sidecar: Mapping[str, Any]) -> str:
    lines = [
        "# Reporting enrichment",
        "",
        "This is a reporting-only enrichment. It opened no raw tensor or logit "
        "payload and issued no certificate.",
        "",
        "## Canonical tables",
        "",
        "| Table | Status | Rows | Reason |",
        "|---|---:|---:|---|",
    ]
    decisions = sidecar["population_decisions"]
    for name in sorted(decisions):
        item = decisions[name]
        reason = str(item["reason"]).replace("|", "\\|")
        lines.append(
            f"| `{name}.csv` | {item['status']} | {item['row_count']} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Evidence contract",
            "",
            "- Grade A supplies descriptive candidate/margin/top-K observations only.",
            "- Grade B supplies a continuous-float64 nominal VJP screen only.",
            "- No Grade C row exists; rigorous certification metrics are unavailable, not zero.",
            "- Exact routes were held fixed in the evaluated scope, so router certification is unavailable.",
            "- All bootstrap intervals resample whole sequence IDs; four sequences per held-out split make them screening-level.",
            "",
        ]
    )
    return "\n".join(lines)


def enrich(
    work_dir: str | Path,
    *,
    assembled_run: str | Path,
    validation_csv: str | Path = DEFAULT_VALIDATION,
    test_csv: str | Path = DEFAULT_TEST,
    nominal_csv: str | Path = DEFAULT_NOMINAL,
    capture_set: str | Path = final_report.DEFAULT_CAPTURE_SET,
    assembly_manifest: str | Path = final_report.DEFAULT_ASSEMBLY_MANIFEST,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    run_dir = _resolve_run(root, assembled_run)
    validation_path = _resolve(root, validation_csv, "validation_csv")
    test_path = _resolve(root, test_csv, "test_csv")
    nominal_path = _resolve(root, nominal_csv, "nominal_csv")
    capture_path = _resolve(root, capture_set, "capture_set")
    assembly_path = _resolve(root, assembly_manifest, "assembly_manifest")

    config = read_json(run_dir / "resolved_config.json")
    if not isinstance(config, dict) or not isinstance(config.get("run_id"), str):
        raise EnrichmentError("Assembled run has no valid resolved run_id")
    run_id = config["run_id"]
    if run_dir.name != run_id:
        raise EnrichmentError("Assembled directory name differs from resolved run_id")

    dataset, _parts, sequence_metadata = final_report._capture_metadata(
        root, capture_path
    )
    if dataset["token_count"] != final_report.EXPECTED_CAPTURE_TOKENS:
        raise EnrichmentError("Authenticated capture token count changed")
    candidate_rows = {
        "validation": _validate_candidate_rows(
            validation_path, "validation", sequence_metadata
        ),
        "test": _validate_candidate_rows(
            test_path, "test", sequence_metadata
        ),
    }
    assembly = final_report._validate_assembly_manifest(
        root,
        assembly_path,
        capture_path=capture_path,
        capture_sha256=dataset["sha256"],
        validation_csv=validation_path,
        test_csv=test_path,
    )
    _validate_source_binding(root, assembly, nominal_path)
    nominal_rows, nominal_summary, nominal_sources = _validate_nominal_rows(
        root, nominal_path, sequence_metadata
    )

    schemas = load_table_schemas(root)
    tables = read_all_tables(root, run_dir, run_id)
    if set(tables) != set(REQUIRED_TABLE_NAMES):
        raise EnrichmentError("Canonical table inventory changed")
    grade_c_rows = [
        (table, row)
        for table, rows in tables.items()
        for row in rows
        if row["evidence_grade"] == "rigorous_suffix_certificate"
    ]
    if grade_c_rows:
        raise EnrichmentError(
            "Reporting-only blocked-run enrichment refuses existing Grade-C rows"
        )
    for table in CERTIFICATE_TABLES:
        if tables[table]:
            raise EnrichmentError(
                f"{table}.csv is not header-only; refusing Grade-A/B enrichment"
            )

    for row in tables["margin_deciles"]:
        if not row["decile_kind"].startswith(OWNED_DECILE_PREFIX):
            raise EnrichmentError(
                "margin_deciles.csv contains rows not owned by this enrichment"
            )
    for row in tables["hard_tokens"]:
        if row["blocking_reason"] not in OWNED_HARD_TOKEN_REASONS:
            raise EnrichmentError(
                "hard_tokens.csv contains rows not owned by this enrichment"
            )
    existing_ci = [
        row
        for row in tables["confidence_intervals"]
        if not row["metric"].startswith(OWNED_CI_PREFIX)
    ]

    contexts = _context_map(tables)
    margin_rows = _build_margin_deciles(
        schemas, run_id, dataset["sha256"], candidate_rows
    )
    hard_rows = _build_hard_tokens(
        schemas, run_id, dataset["sha256"], candidate_rows, contexts
    )
    topk_ci_rows = _build_topk_confidence_intervals(
        schemas, run_id, dataset["sha256"], candidate_rows
    )
    confidence_rows = [*existing_ci, *topk_ci_rows]
    updated = {
        "margin_deciles": margin_rows,
        "hard_tokens": hard_rows,
        "confidence_intervals": confidence_rows,
    }
    for table, rows in updated.items():
        for row in rows:
            validate_row(table, row, run_id)

    protected_tables = sorted(set(REQUIRED_TABLE_NAMES) - ALLOWED_TABLES)
    protected_before = {
        table: _sha256(run_dir / "tables" / f"{table}.csv")
        for table in protected_tables
    }
    source_paths = {
        validation_path,
        test_path,
        nominal_path,
        capture_path,
        assembly_path,
        *nominal_sources,
    }
    source_before = {str(path): _sha256(path) for path in sorted(source_paths)}

    prospective_counts = {
        table: (
            len(updated[table]) if table in updated else len(tables[table])
        )
        for table in REQUIRED_TABLE_NAMES
    }
    sidecar: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "dry_run" if dry_run else "complete",
        "run_id": run_id,
        "model_sha256": final_report.MODEL_SHA256,
        "capture_set_sha256": dataset["sha256"],
        "source_csv_sha256": {
            "validation_grade_a": _sha256(validation_path),
            "test_grade_a": _sha256(test_path),
            "validation_grade_b_nominal": _sha256(nominal_path),
        },
        "source_rows": {
            "validation_grade_a": len(candidate_rows["validation"]),
            "test_grade_a": len(candidate_rows["test"]),
            "validation_grade_b_nominal": len(nominal_rows),
        },
        "nominal_source_validation": nominal_summary,
        "canonical_tables_written": {
            table: {
                "row_count": len(rows),
                "evidence_grades": sorted(
                    {row["evidence_grade"] for row in rows}
                ),
            }
            for table, rows in updated.items()
        },
        "canonical_tables_not_written": protected_tables,
        "population_decisions": _population_decisions(prospective_counts),
        "grade_a_diagnostics": _candidate_sidecar(candidate_rows),
        "grade_b_nominal_diagnostics": _nominal_sidecar(nominal_rows),
        "single_observed_configuration": {
            "basis": final_report.EXPECTED_BASIS,
            "basis_comparison_available": False,
            "coefficient_precision": final_report.EXPECTED_PRECISION,
            "coefficient_precision_comparison_available": False,
            "approximation_scope": final_report.EXPECTED_SCOPE,
            "approximation_scope_comparison_available": False,
            "winner_claim": None,
        },
        "certificate_contract": {
            "grade_c_rows": 0,
            "certificate_tables_written": [],
            "rigorous_certification_metrics_available": False,
            "false_certificate_count": None,
            "router_certificate_available": False,
            "cpu_relay_available": False,
            "unavailable_is_not_zero": True,
        },
        "sequence_cluster_caveat": (
            "Bootstrap resampling unit is the whole sequence. Each held-out "
            "split has only four sequences, so intervals are screening-level."
        ),
        "raw_tensor_or_logit_payloads_opened": False,
        "protected_table_sha256_before": protected_before,
    }

    contents = {
        run_dir / "tables" / f"{table}.csv": _csv_text(
            schemas[table], rows
        )
        for table, rows in updated.items()
    }
    sidecar_json = run_dir / "reporting_enrichment.json"
    sidecar_md = run_dir / "REPORTING_ENRICHMENT.md"
    if not dry_run:
        contents[sidecar_json] = canonical_json(sidecar)
        contents[sidecar_md] = _markdown(sidecar)
        if {str(path): _sha256(path) for path in sorted(source_paths)} != source_before:
            raise EnrichmentError("An authenticated input changed during enrichment")
        _atomic_write_bundle(contents)
        if {str(path): _sha256(path) for path in sorted(source_paths)} != source_before:
            raise EnrichmentError("An authenticated input changed during commit")

    protected_after = {
        table: _sha256(run_dir / "tables" / f"{table}.csv")
        for table in protected_tables
    }
    if protected_after != protected_before:
        raise EnrichmentError("A protected canonical table changed")
    if not dry_run:
        reread = read_all_tables(root, run_dir, run_id)
        for table, expected_rows in updated.items():
            if reread[table] != expected_rows:
                raise EnrichmentError(f"Post-write verification failed for {table}")
        if not sidecar_json.is_file() or not sidecar_md.is_file():
            raise EnrichmentError("Enrichment sidecars were not committed")

    return {
        "status": "dry_run" if dry_run else "complete",
        "run_id": run_id,
        "updated_table_rows": {
            table: len(rows) for table, rows in updated.items()
        },
        "protected_table_count": len(protected_tables),
        "protected_tables_unchanged": True,
        "certificate_tables_updated": [],
        "raw_tensor_or_logit_payloads_opened": False,
        "sidecar_json": str(sidecar_json),
        "sidecar_markdown": str(sidecar_md),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--assembled-run", required=True)
    parser.add_argument("--validation-csv", default=DEFAULT_VALIDATION)
    parser.add_argument("--test-csv", default=DEFAULT_TEST)
    parser.add_argument("--nominal-csv", default=DEFAULT_NOMINAL)
    parser.add_argument(
        "--capture-set", default=final_report.DEFAULT_CAPTURE_SET
    )
    parser.add_argument(
        "--assembly-manifest", default=final_report.DEFAULT_ASSEMBLY_MANIFEST
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = enrich(
            args.work_dir,
            assembled_run=args.assembled_run,
            validation_csv=args.validation_csv,
            test_csv=args.test_csv,
            nominal_csv=args.nominal_csv,
            capture_set=args.capture_set,
            assembly_manifest=args.assembly_manifest,
            dry_run=args.dry_run,
        )
    except (
        OSError,
        ReportingContractError,
        final_report.FinalResearchReportError,
        EnrichmentError,
    ) as exc:
        print(f"enrich_main_noncertificate_tables failed: {exc}", file=sys.stderr)
        return 1
    print(canonical_json(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
