"""Dependency-free reporting and resume validation fallback.

This module mirrors the checked-in JavaScript reporting contract without
executing JavaScript.  It deliberately fails closed:

* every one of the 36 required CSV files must have its exact versioned header;
* every measurement row must have the complete canonical identity;
* evidence grades are exact, and grades A/B cannot populate certificate tables;
* missing measurements remain explicitly unavailable;
* checkpoint, state, configuration, and chain hashes are recomputed; and
* report outputs are fully staged before per-file atomic replacement.

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = "token-certification-reporting-v1"
SAFE_INTEGER_MAX = 9_007_199_254_740_991

EVIDENCE_GRADES = (
    "empirical_shadow_agreement",
    "nominal_vjp_oracle",
    "rigorous_suffix_certificate",
    "empirical_capture_backend_certificate",
    "production_backend_validated",
)
CERTIFICATE_EVIDENCE_GRADES = frozenset(EVIDENCE_GRADES[2:])

ROW_IDENTITY_COLUMNS = (
    "run_id",
    "model_sha256",
    "trace_sha256",
    "split",
    "evidence_grade",
    "candidate_source",
    "suffix_depth",
    "approximation_scope",
    "codec",
    "basis",
    "rank",
    "coefficient_precision",
    "competitor_k",
    "target_dtype",
)

REQUIRED_TABLE_NAMES = (
    "trace_coverage",
    "backend_equivalence",
    "candidate_agreement",
    "exact_margin_distribution",
    "shadow_margin_distribution",
    "token_certification_by_rank",
    "conditional_certification",
    "unconditional_certification",
    "first_certification_rank",
    "certificate_slack",
    "bound_tightness",
    "nominal_oracle_vs_rigorous",
    "error_budget",
    "vocabulary_competitors",
    "vocabulary_tail",
    "router_certification",
    "suffix_depth_results",
    "approximation_scope_results",
    "basis_comparison",
    "coefficient_precision",
    "rank_gain_per_byte",
    "exact_repair_actions",
    "oracle_action_regret",
    "cpu_repair_relay",
    "speculative_depth",
    "domain_generalisation",
    "margin_deciles",
    "hard_tokens",
    "hard_layers",
    "hard_routes",
    "resource_usage",
    "nvme_io",
    "memory_footprint",
    "soundness_audit",
    "failure_reproductions",
    "confidence_intervals",
)

CERTIFICATE_TABLES = frozenset(
    (
        "token_certification_by_rank",
        "conditional_certification",
        "unconditional_certification",
        "first_certification_rank",
        "certificate_slack",
        "bound_tightness",
        "error_budget",
        "vocabulary_competitors",
        "vocabulary_tail",
        "router_certification",
        "suffix_depth_results",
        "approximation_scope_results",
        "basis_comparison",
        "coefficient_precision",
        "rank_gain_per_byte",
        "exact_repair_actions",
        "oracle_action_regret",
        "cpu_repair_relay",
        "speculative_depth",
    )
)
NOMINAL_ONLY_TABLES = frozenset(("nominal_oracle_vs_rigorous",))

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
CHECKPOINT_FILE_PATTERN = re.compile(
    r"^(?P<sequence>\d{6})-(?P<stage>[A-Za-z0-9][A-Za-z0-9._-]{0,127})\.json$"
)
JS_STRING_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"')


class ReportingContractError(ValueError):
    """Raised when reporting evidence violates the versioned contract."""


def _find_matching(source: str, start: int, opening: str, closing: str) -> int:
    if start >= len(source) or source[start] != opening:
        raise ReportingContractError(f"Expected {opening!r} at schema offset {start}")
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(source)):
        character = source[index]
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return index
    raise ReportingContractError(f"Unterminated {opening!r} declaration in reporting schema")


def _string_array(source: str, start: int) -> tuple[str, ...]:
    end = _find_matching(source, start, "[", "]")
    values = tuple(json.loads(token) for token in JS_STRING_PATTERN.findall(source[start : end + 1]))
    if not all(isinstance(value, str) for value in values):
        raise ReportingContractError("Reporting schema array contains a non-string value")
    return values


def load_table_schemas(work_dir: Path | str) -> dict[str, tuple[str, ...]]:
    """Load the exact v1 CSV contract from the checked-in JavaScript source.

    The fallback parses declarations only; it never evaluates JavaScript.
    Hard-coded table and row-identity names ensure that an accidental schema
    drift fails closed instead of silently redefining the Python contract.
    """

    root = Path(work_dir).resolve()
    schema_path = resolve_inside(root, "src", "reporting_schema.mjs")
    source = schema_path.read_text(encoding="utf-8")

    version_match = re.search(
        r'export const SCHEMA_VERSION = "([^"]+)";',
        source,
    )
    if version_match is None or version_match.group(1) != SCHEMA_VERSION:
        raise ReportingContractError("Unsupported or missing reporting schema version")

    identity_marker = "export const ROW_IDENTITY_COLUMNS = Object.freeze("
    identity_marker_offset = source.find(identity_marker)
    if identity_marker_offset < 0:
        raise ReportingContractError("ROW_IDENTITY_COLUMNS declaration is missing")
    identity_start = source.find("[", identity_marker_offset + len(identity_marker))
    identity = _string_array(source, identity_start)
    if identity != ROW_IDENTITY_COLUMNS:
        raise ReportingContractError("Canonical row identity changed unexpectedly")

    metrics_marker = "const METRIC_COLUMNS = Object.freeze("
    metrics_marker_offset = source.find(metrics_marker)
    if metrics_marker_offset < 0:
        raise ReportingContractError("METRIC_COLUMNS declaration is missing")
    object_start = source.find("{", metrics_marker_offset + len(metrics_marker))
    object_end = _find_matching(source, object_start, "{", "}")
    metric_source = source[object_start + 1 : object_end]

    entries: list[tuple[str, tuple[str, ...]]] = []
    property_pattern = re.compile(r"(?m)^  ([a-z][a-z0-9_]*):\s*\[")
    for match in property_pattern.finditer(metric_source):
        array_start = match.end() - 1
        entries.append((match.group(1), _string_array(metric_source, array_start)))

    names = tuple(name for name, _ in entries)
    if names != REQUIRED_TABLE_NAMES:
        raise ReportingContractError(
            "Required reporting table declaration changed unexpectedly: "
            f"expected {len(REQUIRED_TABLE_NAMES)}, found {len(names)}"
        )
    schemas = {
        name: ROW_IDENTITY_COLUMNS + metric_columns
        for name, metric_columns in entries
    }
    for name, columns in schemas.items():
        if len(set(columns)) != len(columns):
            raise ReportingContractError(f"Duplicate canonical column in {name}.csv")
    return schemas


def _json_string(value: str) -> str:
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ReportingContractError("Canonical JSON refuses unpaired UTF-16 surrogates")
    return json.dumps(value, ensure_ascii=False)


def _javascript_number(value: float) -> str:
    """Serialize a finite binary64 using JSON.stringify's notation thresholds.

    CPython and modern JavaScript both select a shortest round-tripping decimal
    for ordinary binary64 values.  Their main JSON-visible difference is when
    fixed versus exponential notation is selected, handled below.
    """

    if not math.isfinite(value):
        raise ReportingContractError("Canonical JSON refuses NaN and infinite values")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    rendered = repr(abs(value)).lower()
    if "e" in rendered:
        coefficient, exponent_text = rendered.split("e", 1)
        exponent = int(exponent_text)
    else:
        coefficient = rendered
        exponent = 0
    if "." in coefficient:
        whole, fraction = coefficient.split(".", 1)
    else:
        whole, fraction = coefficient, ""
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return "0"
    digits = digits.rstrip("0") or "0"
    decimal_position = len(whole.lstrip("0")) + exponent
    if whole == "0":
        leading_fraction_zeros = len(fraction) - len(fraction.lstrip("0"))
        decimal_position = -leading_fraction_zeros + exponent

    digit_count = len(digits)
    if digit_count <= decimal_position <= 21:
        body = digits + ("0" * (decimal_position - digit_count))
    elif 0 < decimal_position <= 21:
        body = digits[:decimal_position] + "." + digits[decimal_position:]
    elif -6 < decimal_position <= 0:
        body = "0." + ("0" * (-decimal_position)) + digits
    else:
        mantissa = digits[0] if digit_count == 1 else f"{digits[0]}.{digits[1:]}"
        scientific_exponent = decimal_position - 1
        exponent_sign = "+" if scientific_exponent >= 0 else ""
        body = f"{mantissa}e{exponent_sign}{scientific_exponent}"
    return sign + body


def _canonical_json_lines(value: Any, indent: int) -> list[str]:
    prefix = " " * indent
    if value is None:
        return [prefix + "null"]
    if value is True:
        return [prefix + "true"]
    if value is False:
        return [prefix + "false"]
    if isinstance(value, int):
        if abs(value) > SAFE_INTEGER_MAX:
            raise ReportingContractError("Canonical JSON integer exceeds JavaScript safe range")
        return [prefix + str(value)]
    if isinstance(value, float):
        return [prefix + _javascript_number(value)]
    if isinstance(value, str):
        return [prefix + _json_string(value)]
    if isinstance(value, list):
        if not value:
            return [prefix + "[]"]
        lines = [prefix + "["]
        for index, item in enumerate(value):
            child = _canonical_json_lines(item, indent + 2)
            if index < len(value) - 1:
                child[-1] += ","
            lines.extend(child)
        lines.append(prefix + "]")
        return lines
    if isinstance(value, dict):
        if not value:
            return [prefix + "{}"]
        if not all(isinstance(key, str) for key in value):
            raise ReportingContractError("Canonical JSON object keys must be strings")
        keys = sorted(value)
        lines = [prefix + "{"]
        for index, key in enumerate(keys):
            child = _canonical_json_lines(value[key], indent + 2)
            key_prefix = (" " * (indent + 2)) + _json_string(key) + ": "
            child[0] = key_prefix + child[0].lstrip(" ")
            if index < len(keys) - 1:
                child[-1] += ","
            lines.extend(child)
        lines.append(prefix + "}")
        return lines
    raise ReportingContractError(f"Canonical JSON refuses value of type {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return "\n".join(_canonical_json_lines(value, 0)) + "\n"


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def resolve_inside(root: Path | str, *parts: str) -> Path:
    absolute_root = Path(root).resolve()
    candidate = absolute_root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(absolute_root)
    except ValueError as exc:
        raise ReportingContractError(f"Path escapes experiment root: {candidate}") from exc
    return candidate


def run_directory(work_dir: Path | str, run_id: str) -> Path:
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ReportingContractError(
            "run_id must contain only letters, digits, dot, underscore, or hyphen"
        )
    return resolve_inside(work_dir, "runs", run_id)


def _reject_json_constant(value: str) -> None:
    raise ReportingContractError(f"JSON contains forbidden numeric constant {value}")


def _reject_duplicate_pairs(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReportingContractError(f"Duplicate JSON object key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReportingContractError(f"Cannot read valid JSON from {path}: {exc}") from exc


def _atomic_write_bundle(contents: Mapping[Path, str]) -> None:
    """Stage a report bundle, then atomically replace each destination.

    Every temporary and rollback file is in the destination directory.  All
    content is written and fsynced before the first destination changes.  If a
    replacement raises, already-replaced files are restored from their staged
    rollback copies.
    """

    token = secrets.token_hex(16)
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for target, content in contents.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f"{target.name}.tmp.{token}")
            with temporary.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            staged[target] = temporary

        for target in contents:
            if target.exists():
                backup = target.with_name(f"{target.name}.rollback.{token}")
                with target.open("rb") as source, backup.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
                backups[target] = backup

        for target, temporary in staged.items():
            os.replace(temporary, target)
            replaced.append(target)
    except Exception:
        for target in reversed(replaced):
            backup = backups.get(target)
            if backup is not None and backup.exists():
                os.replace(backup, target)
            else:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
        raise
    finally:
        for temporary in staged.values():
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        for backup in backups.values():
            try:
                backup.unlink()
            except FileNotFoundError:
                pass


def _parse_nonnegative_safe_integer(value: str, field: str) -> int:
    text = value.strip()
    try:
        numeric = float(text)
    except ValueError as exc:
        raise ReportingContractError(f"{field} must be a non-negative safe integer") from exc
    if (
        not math.isfinite(numeric)
        or numeric < 0
        or numeric > SAFE_INTEGER_MAX
        or not numeric.is_integer()
    ):
        raise ReportingContractError(f"{field} must be a non-negative safe integer")
    return int(numeric)


def validate_row(
    table_name: str,
    row: Mapping[str, str],
    expected_run_id: str,
) -> None:
    for column in ROW_IDENTITY_COLUMNS:
        if column not in row or row[column] is None or not str(row[column]).strip():
            raise ReportingContractError(f"Missing required row identity field: {column}")
    if row["run_id"] != expected_run_id:
        raise ReportingContractError(
            f"{table_name}.csv row run_id {row['run_id']!r} does not match {expected_run_id!r}"
        )
    grade = row["evidence_grade"]
    if grade not in EVIDENCE_GRADES:
        raise ReportingContractError(
            f"Invalid evidence_grade {grade!r}; expected exactly one of "
            + ", ".join(EVIDENCE_GRADES)
        )
    for field in ("model_sha256", "trace_sha256"):
        if SHA256_PATTERN.fullmatch(row[field]) is None:
            raise ReportingContractError(
                f"{field} must be a lowercase 64-character SHA-256"
            )
    for field in ("suffix_depth", "rank", "competitor_k"):
        _parse_nonnegative_safe_integer(row[field], field)
    if table_name in CERTIFICATE_TABLES and grade not in CERTIFICATE_EVIDENCE_GRADES:
        raise ReportingContractError(
            f"{table_name} cannot contain evidence grade {grade}; "
            "grades A and B cannot issue certificates"
        )
    if table_name in NOMINAL_ONLY_TABLES and grade != "nominal_vjp_oracle":
        raise ReportingContractError(
            f"{table_name} requires evidence grade nominal_vjp_oracle"
        )


def read_table(
    run_dir: Path,
    table_name: str,
    expected_columns: Sequence[str],
    expected_run_id: str,
) -> list[dict[str, str]]:
    table_path = resolve_inside(run_dir, "tables", f"{table_name}.csv")
    try:
        text = table_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ReportingContractError(f"Cannot read required table {table_path}: {exc}") from exc
    try:
        parsed = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise ReportingContractError(f"Malformed CSV in {table_name}.csv: {exc}") from exc
    if not parsed:
        raise ReportingContractError(f"Header mismatch in {table_name}.csv: file is empty")
    header = parsed[0]
    if header != list(expected_columns):
        raise ReportingContractError(f"Header mismatch in {table_name}.csv")
    if len(set(header)) != len(header):
        raise ReportingContractError(f"Duplicate CSV column in {table_name}.csv")
    rows: list[dict[str, str]] = []
    for row_number, cells in enumerate(parsed[1:], start=2):
        if not cells or (len(cells) == 1 and cells[0] == ""):
            continue
        if len(cells) != len(header):
            raise ReportingContractError(
                f"{table_name}.csv row {row_number} has {len(cells)} fields; "
                f"expected {len(header)}"
            )
        row = dict(zip(header, cells))
        validate_row(table_name, row, expected_run_id)
        rows.append(row)
    return rows


def read_all_tables(
    work_dir: Path,
    run_dir: Path,
    expected_run_id: str,
) -> dict[str, list[dict[str, str]]]:
    schemas = load_table_schemas(work_dir)
    return {
        name: read_table(run_dir, name, schemas[name], expected_run_id)
        for name in REQUIRED_TABLE_NAMES
    }


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason}


def _exact_rows(
    rows: Sequence[Mapping[str, str]],
    columns: Sequence[str],
) -> dict[str, Any]:
    if not rows:
        return _unavailable("source table has no measurement rows")
    return {
        "status": "available_as_reported_rows",
        "aggregation": "none",
        "rows": [
            {column: row[column] for column in columns}
            for row in rows
        ],
    }


def _run_scope_false_certificate_count(
    soundness_rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    candidates = [
        row
        for row in soundness_rows
        if row["audit_scope"] == "run"
        and row["check_name"] == "false_token_certificate"
        and row["status"] == "pass"
    ]
    if len(candidates) != 1:
        return _unavailable(
            "requires exactly one passing run-scope false_token_certificate audit row"
        )
    value = candidates[0]["false_certificate_count"]
    if re.fullmatch(r"\d+", value) is None:
        return _unavailable("run-scope false_certificate_count is not an integer")
    return {
        "status": "available",
        "value": int(value),
        "source": "soundness_audit.csv",
        "source_rule": "single passing run-scope false_token_certificate row",
    }


def aggregate_run(work_dir: Path | str, run_dir: Path | str) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    target = Path(run_dir).resolve()
    config = read_json(resolve_inside(target, "resolved_config.json"))
    if not isinstance(config, dict):
        raise ReportingContractError("resolved_config.json must contain an object")
    run_id = config.get("run_id")
    if not isinstance(run_id, str) or RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ReportingContractError("resolved_config.json has an invalid run_id")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ReportingContractError("resolved_config.json has an unsupported schema_version")
    expected_target = run_directory(root, run_id)
    if target != expected_target:
        raise ReportingContractError("Run directory does not match resolved_config.json run_id")

    data = read_all_tables(root, target, run_id)
    inventory = {
        table_name: {
            "row_count": len(rows),
            "status": "available" if rows else "unavailable",
        }
        for table_name, rows in data.items()
    }
    total_rows = sum(item["row_count"] for item in inventory.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": "measurements_present" if total_rows > 0 else "initialized",
        "data_availability": (
            "partial_or_complete_measurements"
            if total_rows > 0
            else "no_measurement_rows"
        ),
        "warning": (
            "No absent measurement is converted to zero. "
            "Reported-row arrays are not pooled across configurations."
        ),
        "primary_metrics": {
            "candidate_agreement_by_rank": _exact_rows(
                data["candidate_agreement"],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "rank",
                    "tokens_evaluated",
                    "candidate_correct_count",
                    "top_token_agreement",
                ),
            ),
            "rigorous_certification_by_rank": _exact_rows(
                [
                    row
                    for row in data["token_certification_by_rank"]
                    if row["evidence_grade"] == "rigorous_suffix_certificate"
                ],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "suffix_depth",
                    "approximation_scope",
                    "basis",
                    "rank",
                    "coefficient_precision",
                    "competitor_k",
                    "tokens_evaluated",
                    "certified_token_count",
                    "unconditional_certification_rate",
                    "conditional_certification_rate",
                    "false_certificate_count",
                ),
            ),
            "empirical_backend_certification_by_rank": _exact_rows(
                [
                    row
                    for row in data["token_certification_by_rank"]
                    if row["evidence_grade"]
                    == "empirical_capture_backend_certificate"
                ],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "suffix_depth",
                    "approximation_scope",
                    "basis",
                    "rank",
                    "coefficient_precision",
                    "competitor_k",
                    "tokens_evaluated",
                    "certified_token_count",
                    "unconditional_certification_rate",
                    "conditional_certification_rate",
                    "false_certificate_count",
                ),
            ),
            "false_certificate_count": _run_scope_false_certificate_count(
                data["soundness_audit"]
            ),
            "first_certification_rank": _exact_rows(
                data["first_certification_rank"],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "rank_p50",
                    "rank_p90",
                    "rank_p95",
                    "rank_p99",
                    "uncertified_count",
                ),
            ),
            "certificate_slack": _exact_rows(
                data["certificate_slack"],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "slack_min",
                    "slack_p10",
                    "slack_p50",
                    "slack_p90",
                    "slack_p99",
                ),
            ),
            "cpu_repair_relay": _exact_rows(
                data["cpu_repair_relay"],
                (
                    "split",
                    "evidence_grade",
                    "candidate_source",
                    "sequence_id",
                    "token_position",
                    "speculative_block_size",
                    "time_to_first_certificate_ms",
                    "cpu_exact_verification_ms",
                    "certificate_before_cpu",
                    "exact_state_catch_up_ms",
                    "cpu_work_avoided",
                    "cpu_work_hidden",
                ),
            ),
        },
        "table_inventory": inventory,
    }


def _metric_markdown(label: str, metric: Mapping[str, Any]) -> str:
    if metric["status"] == "unavailable":
        return f"- {label}: unavailable — {metric['reason']}"
    if metric["status"] == "available":
        return f"- {label}: {metric['value']} ({metric['source']})"
    return (
        f"- {label}: {len(metric['rows'])} explicitly reported configuration "
        "row(s); no cross-configuration pooling"
    )


def _report_markdown(summary: Mapping[str, Any]) -> str:
    metrics = summary["primary_metrics"]
    lines = [
        "# Run report",
        "",
        f"Run: `{summary['run_id']}`",
        "",
        "## Evidence availability",
        "",
        (
            "No experimental measurement rows are available. This report makes "
            "no efficacy, soundness, or performance claim."
            if summary["data_availability"] == "no_measurement_rows"
            else (
                "One or more measurement tables contain rows. Each row retains "
                "its full configuration and evidence-grade identity."
            )
        ),
        "",
        "Empty tables and blank fields are treated as unavailable evidence, never as measured zeros.",
        "",
        "## Primary metrics",
        "",
        _metric_markdown("Candidate agreement by rank", metrics["candidate_agreement_by_rank"]),
        _metric_markdown(
            "Rigorous certification by rank",
            metrics["rigorous_certification_by_rank"],
        ),
        _metric_markdown(
            "Empirical-backend certificate results by rank",
            metrics["empirical_backend_certification_by_rank"],
        ),
        _metric_markdown(
            "Run-scope false certificate count",
            metrics["false_certificate_count"],
        ),
        _metric_markdown(
            "First-certification rank (evidence grade shown)",
            metrics["first_certification_rank"],
        ),
        _metric_markdown(
            "Certificate slack (evidence grade shown)",
            metrics["certificate_slack"],
        ),
        _metric_markdown("CPU repair relay", metrics["cpu_repair_relay"]),
        "",
        "## Required table inventory",
        "",
        "| Table | Rows | Availability |",
        "|---|---:|---|",
    ]
    lines.extend(
        f"| {name}.csv | {item['row_count']} | {item['status']} |"
        for name, item in summary["table_inventory"].items()
    )
    lines.extend(
        (
            "",
            "## Interpretation guardrails",
            "",
            "- Evidence grades A and B are not mathematical certificates.",
            "- A certificate requires strict positive slack and full-vocabulary coverage.",
            "- Token certification does not certify hidden, recurrent, or KV state.",
            "- Timing belongs to the low-memory NVMe experiment and is not production throughput.",
            "",
        )
    )
    return "\n".join(lines) + "\n"


def generate_run_report(work_dir: Path | str, run_id: str) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    target = run_directory(root, run_id)
    summary = aggregate_run(root, target)
    status = (
        "# Run status\n\n"
        f"Status: `{summary['status']}`\n\n"
        f"Data availability: `{summary['data_availability']}`\n\n"
        "See `summary.json` and `REPORT.md`. "
        "No absent result is represented as zero.\n"
    )
    _atomic_write_bundle(
        {
            resolve_inside(target, "summary.json"): canonical_json(summary),
            resolve_inside(target, "REPORT.md"): _report_markdown(summary),
            resolve_inside(target, "STATUS.md"): status,
        }
    )
    return summary


def _require_checkpoint_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReportingContractError(f"Checkpoint must be a JSON object: {name}")
    required = (
        "schema_version",
        "run_id",
        "sequence",
        "stage",
        "resolved_config_sha256",
        "input_sha256",
        "previous_checkpoint_sha256",
        "state",
        "state_sha256",
        "checkpoint_sha256",
    )
    missing = [field for field in required if field not in value]
    if missing:
        raise ReportingContractError(
            f"Checkpoint is missing fields in {name}: {', '.join(missing)}"
        )
    return value


def validate_checkpoint_chain(
    run_dir: Path,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    checkpoint_dir = resolve_inside(run_dir, "checkpoints")
    if not checkpoint_dir.is_dir():
        raise ReportingContractError(f"Checkpoint directory is missing: {checkpoint_dir}")
    names = sorted(
        entry.name
        for entry in checkpoint_dir.iterdir()
        if entry.is_file() and CHECKPOINT_FILE_PATTERN.fullmatch(entry.name)
    )
    config_sha256 = sha256_canonical(config)
    previous_digest: str | None = None
    previous_sequence = -1
    checkpoints: list[dict[str, Any]] = []
    for name in names:
        filename_match = CHECKPOINT_FILE_PATTERN.fullmatch(name)
        assert filename_match is not None
        checkpoint = _require_checkpoint_object(
            read_json(resolve_inside(checkpoint_dir, name)),
            name,
        )
        claimed_digest = checkpoint["checkpoint_sha256"]
        if not isinstance(claimed_digest, str) or SHA256_PATTERN.fullmatch(claimed_digest) is None:
            raise ReportingContractError(f"Invalid checkpoint digest: {name}")
        payload = dict(checkpoint)
        del payload["checkpoint_sha256"]
        if claimed_digest != sha256_canonical(payload):
            raise ReportingContractError(f"Checkpoint digest mismatch: {name}")
        state_digest = checkpoint["state_sha256"]
        if (
            not isinstance(state_digest, str)
            or SHA256_PATTERN.fullmatch(state_digest) is None
            or state_digest != sha256_canonical(checkpoint["state"])
        ):
            raise ReportingContractError(f"Checkpoint state digest mismatch: {name}")
        if checkpoint["previous_checkpoint_sha256"] != previous_digest:
            raise ReportingContractError(f"Checkpoint chain mismatch: {name}")
        sequence = checkpoint["sequence"]
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or sequence < 0
            or sequence > 999_999
            or sequence <= previous_sequence
        ):
            raise ReportingContractError(
                f"Checkpoint sequence is not strictly increasing: {name}"
            )
        stage = checkpoint["stage"]
        if not isinstance(stage, str) or RUN_ID_PATTERN.fullmatch(stage) is None:
            raise ReportingContractError(f"Checkpoint stage is invalid: {name}")
        if (
            sequence != int(filename_match.group("sequence"))
            or stage != filename_match.group("stage")
        ):
            raise ReportingContractError(
                f"Checkpoint filename does not match its sequence/stage: {name}"
            )
        if checkpoint["schema_version"] != SCHEMA_VERSION:
            raise ReportingContractError(f"Checkpoint schema mismatch: {name}")
        if checkpoint["run_id"] != config["run_id"]:
            raise ReportingContractError(f"Checkpoint run_id mismatch: {name}")
        if checkpoint["resolved_config_sha256"] != config_sha256:
            raise ReportingContractError(
                f"Checkpoint resolved configuration digest mismatch: {name}"
            )
        input_sha = checkpoint["input_sha256"]
        if input_sha is not None and (
            not isinstance(input_sha, str)
            or SHA256_PATTERN.fullmatch(input_sha) is None
        ):
            raise ReportingContractError(f"Checkpoint input digest is invalid: {name}")
        previous_sequence = sequence
        previous_digest = claimed_digest
        checkpoints.append(checkpoint)
    return checkpoints


def resume_run(
    work_dir: Path | str,
    run_id: str,
    expected_config_sha256: str | None = None,
    expected_input_sha256: str | None = None,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    target = run_directory(root, run_id)
    config = read_json(resolve_inside(target, "resolved_config.json"))
    if not isinstance(config, dict):
        raise ReportingContractError("resolved_config.json must contain an object")
    if config.get("schema_version") != SCHEMA_VERSION or config.get("run_id") != run_id:
        raise ReportingContractError("resolved_config.json identity does not match resume request")
    config_sha256 = sha256_canonical(config)
    if expected_config_sha256 is not None:
        if SHA256_PATTERN.fullmatch(expected_config_sha256) is None:
            raise ReportingContractError(
                "expected_config_sha256 must be a lowercase 64-character SHA-256"
            )
        if config_sha256 != expected_config_sha256:
            raise ReportingContractError(
                "Resolved configuration digest differs from resume expectation"
            )
    if expected_input_sha256 is not None and SHA256_PATTERN.fullmatch(
        expected_input_sha256
    ) is None:
        raise ReportingContractError(
            "expected_input_sha256 must be a lowercase 64-character SHA-256"
        )

    # Resume validates existing result evidence too, so it cannot continue from
    # a run whose schema or evidence-grade identity has silently drifted.
    read_all_tables(root, target, run_id)
    checkpoints = validate_checkpoint_chain(target, config)
    latest = checkpoints[-1] if checkpoints else None
    if (
        expected_input_sha256 is not None
        and latest is not None
        and latest["input_sha256"] != expected_input_sha256
    ):
        raise ReportingContractError(
            "Checkpoint input digest differs from resume expectation"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_dir": str(target),
        "resolved_config_sha256": config_sha256,
        "validated_table_count": len(REQUIRED_TABLE_NAMES),
        "checkpoint_count": len(checkpoints),
        "resume_status": (
            "checkpoint_available" if latest is not None else "initialized_no_checkpoint"
        ),
        "latest_checkpoint": latest,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    report = subparsers.add_parser("generate-report")
    report.add_argument("--work-dir", required=True)
    report.add_argument("--run-id", required=True)

    resume = subparsers.add_parser("resume")
    resume.add_argument("--work-dir", required=True)
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--expected-config-sha256")
    resume.add_argument("--expected-input-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "generate-report":
            summary = generate_run_report(args.work_dir, args.run_id)
            target = run_directory(args.work_dir, args.run_id)
            result = {
                "run_id": summary["run_id"],
                "status": summary["status"],
                "data_availability": summary["data_availability"],
                "report": str(resolve_inside(target, "REPORT.md")),
                "summary": str(resolve_inside(target, "summary.json")),
                "implementation": "dependency_free_python_fallback",
            }
        else:
            result = resume_run(
                args.work_dir,
                args.run_id,
                expected_config_sha256=args.expected_config_sha256,
                expected_input_sha256=args.expected_input_sha256,
            )
            result["implementation"] = "dependency_free_python_fallback"
    except (OSError, ReportingContractError) as exc:
        print(f"reporting_fallback failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
