"""Fail-closed assembly of heterogeneous stage results into the main CSV schema.

The stage programs intentionally write narrow, evidence-specific CSV files.
This module is the single normalization boundary for the *non-certificate*
inputs that are safe to combine before the final report:

* validated Level-0 trace coverage;
* callback or projection-backend equivalence diagnostics;
* evidence-grade A per-token shadow-candidate observations;
* evidence-grade B nominal VJP observations;
* capture resource manifests;
* failure reproductions; and
* controlled-test soundness summaries.

It does not ingest token certificates.  In particular, grade A/B rows and
unauthorized final-down diagnostics cannot reach a certificate table through
this tool.  Missing measurements remain empty CSV cells; they are never
converted to numeric zero.

The CLI consumes one JSON manifest and atomically updates only the main tables
produced by that manifest.  Paths must remain inside WORK_DIR.

Example:

    python src/result_assembly.py assemble \
      --work-dir . \
      --run-dir runs/20260730T124800Z_token_certification_pilot \
      --manifest config/result_assembly_inputs.json \
      --mode replace

Use ``print-contract`` for the exact manifest contract.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

import numpy as np

from capture_set_integrity import validate_capture_set
from reporting_fallback import (
    CERTIFICATE_TABLES,
    EVIDENCE_GRADES,
    NOMINAL_ONLY_TABLES,
    REQUIRED_TABLE_NAMES,
    ROW_IDENTITY_COLUMNS,
    ReportingContractError,
    _atomic_write_bundle,
    load_table_schemas,
    read_json,
    read_table,
    resolve_inside,
    validate_row,
)


ASSEMBLY_SCHEMA = "token-certification-result-assembly-input-v1"
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_730
SCREENING_SEQUENCE_THRESHOLD = 30

INPUT_KINDS = (
    "level0_trace",
    "backend_equivalence",
    "grade_a_candidates",
    "grade_b_nominal",
    "resource_manifest",
    "failures",
    "controlled_soundness",
)

KIND_TABLES = {
    "level0_trace": frozenset(("trace_coverage",)),
    "backend_equivalence": frozenset(("backend_equivalence",)),
    "grade_a_candidates": frozenset(
        (
            "candidate_agreement",
            "exact_margin_distribution",
            "shadow_margin_distribution",
            "domain_generalisation",
            "confidence_intervals",
        )
    ),
    "grade_b_nominal": frozenset(("nominal_oracle_vs_rigorous",)),
    "resource_manifest": frozenset(
        ("resource_usage", "nvme_io", "memory_footprint")
    ),
    "failures": frozenset(("failure_reproductions",)),
    "controlled_soundness": frozenset(("soundness_audit",)),
}

# This is checked at import time so future schema changes cannot silently turn
# one of the accepted inputs into a certificate statistic.
_UNSAFE_KIND_TABLES = {
    kind: sorted(tables & CERTIFICATE_TABLES)
    for kind, tables in KIND_TABLES.items()
    if tables & CERTIFICATE_TABLES
}
if _UNSAFE_KIND_TABLES:
    raise RuntimeError(
        "Result assembly input kind unexpectedly reaches certificate tables: "
        + repr(_UNSAFE_KIND_TABLES)
    )

IDENTITY_ALIASES = {
    "model_sha256": ("model_sha256", "model_sha"),
    "trace_sha256": ("trace_sha256", "trace_sha"),
    "competitor_k": ("competitor_k", "competitor_K"),
}

DEFAULT_IDENTITY = {
    "evidence_grade": "empirical_capture_backend_certificate",
    "candidate_source": "not_applicable",
    "suffix_depth": "0",
    "approximation_scope": "not_applicable",
    "codec": "not_applicable",
    "basis": "not_applicable",
    "rank": "0",
    "coefficient_precision": "not_applicable",
    "competitor_k": "0",
    "target_dtype": "float32",
}

REQUIRED_LEVEL0_SEMANTICS = frozenset(
    (
        "exact_final_residual_state",
        "exact_final_normalised_state_for_current_token",
        "exact_full_vocabulary_logits",
        "exact_router_logits",
        "exact_router_top8",
        "exact_post_top8_normalised_routing_weights",
        "final_moe_gate_up_and_router_input",
        "selected_expert_gate_outputs",
        "selected_expert_up_outputs",
        "materialised_selected_expert_down_inputs",
        "selected_expert_down_outputs",
        "routed_expert_aggregate_before_shared_expert",
    )
)

INPUT_CONTRACT: dict[str, Any] = {
    "schema": ASSEMBLY_SCHEMA,
    "top_level": {
        "schema": f"required literal {ASSEMBLY_SCHEMA}",
        "inputs": "required non-empty array of input entries",
    },
    "common_entry_fields": {
        "kind": f"one of: {', '.join(INPUT_KINDS)}",
        "path": "required path inside WORK_DIR, relative or absolute",
        "identity": (
            "optional canonical identity overrides; run_id is always replaced "
            "by the target main run ID"
        ),
    },
    "kinds": {
        "level0_trace": {
            "path": "level0_validation.json",
            "coverage_path": "trace_coverage.csv (defaults beside path)",
            "manifest_path": "capture manifest.json (defaults beside path)",
            "requires": "status=pass, zero soundness failures, verified raw hashes",
            "produces": ["trace_coverage"],
        },
        "backend_equivalence": {
            "path": "callback-equivalence or projection-equivalence CSV",
            "requires": "passing empirical comparison; failed rows are rejected",
            "produces": ["backend_equivalence"],
        },
        "grade_a_candidates": {
            "path": "per-token grade-A stage CSV",
            "trace_manifest_paths": (
                "required list of authenticated raw manifest paths unless the "
                "adjacent resolved_config.json supplies eval_trace directories"
            ),
            "dataset_manifest_path": (
                "optional authenticated complete capture_set.json; its SHA may "
                "be used as the output trace_sha256 aggregate identity"
            ),
            "oracle_control": (
                "optional boolean, default true; adds an explicitly oracle-only "
                "exact_target_oracle_control row for training/validation/test"
            ),
            "requires": (
                "evidence_grade=empirical_shadow_agreement and per-token "
                "sequence_id/token_position/target/candidate observations"
            ),
            "produces": sorted(KIND_TABLES["grade_a_candidates"]),
        },
        "grade_b_nominal": {
            "path": "per-competitor nominal VJP stage CSV",
            "trace_manifest_paths": (
                "required list of authenticated raw manifest paths unless the "
                "adjacent resolved_config.json supplies eval_trace directories"
            ),
            "dataset_manifest_path": (
                "optional authenticated complete capture_set.json; its SHA may "
                "be used as the output trace_sha256 aggregate identity"
            ),
            "requires": "evidence_grade=nominal_vjp_oracle",
            "produces": ["nominal_oracle_vs_rigorous"],
        },
        "resource_manifest": {
            "path": "capture manifest.json with resource_start/end/deltas",
            "requires": "verified capture raw-file hashes",
            "produces": sorted(KIND_TABLES["resource_manifest"]),
        },
        "failures": {
            "path": "stage failure CSV; an empty file produces a header-only table",
            "produces": ["failure_reproductions"],
        },
        "controlled_soundness": {
            "path": "CSV or JSON controlled-test audit rows",
            "rule": (
                "controlled tests never imply a genuine-run false-certificate "
                "count; absent counters remain unavailable"
            ),
            "produces": ["soundness_audit"],
        },
    },
    "identity_aliases": IDENTITY_ALIASES,
    "bootstrap": {
        "cluster_unit": "whole sequence_id",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "interval": "percentile 95%",
        "screening_if_sequence_count_below": SCREENING_SEQUENCE_THRESHOLD,
    },
    "write_modes": {
        "replace": "replace rows in only the tables produced by supplied inputs",
        "append": (
            "preserve existing rows and append new non-identical rows in only "
            "the tables produced by supplied inputs"
        ),
    },
    "certificate_policy": (
        "No accepted input kind populates a certificate table. "
        "Unavailable is represented by an empty cell or a header-only table."
    ),
}


class AssemblyError(ReportingContractError):
    """Raised when a stage artifact is invalid or unsafe to assemble."""


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise AssemblyError(f"Cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _bool(value: Any, field: str, *, allow_empty: bool = False) -> bool | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_empty:
            return None
        raise AssemblyError(f"{field} is required as a boolean")
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "pass"):
        return True
    if text in ("false", "0", "no", "fail"):
        return False
    raise AssemblyError(f"{field} is not a boolean: {value!r}")


def _float(value: Any, field: str, *, allow_empty: bool = False) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_empty:
            return None
        raise AssemblyError(f"{field} is required as a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AssemblyError(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise AssemblyError(f"{field} must be finite")
    return result


def _int(value: Any, field: str, *, allow_empty: bool = False) -> int | None:
    numeric = _float(value, field, allow_empty=allow_empty)
    if numeric is None:
        return None
    if not numeric.is_integer():
        raise AssemblyError(f"{field} must be an integer")
    return int(numeric)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise AssemblyError("Cannot serialize a non-finite measurement")
        return format(numeric, ".17g")
    return str(value)


def _first(row: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _normalise_precision(value: Any) -> str:
    if value is None or not str(value).strip():
        return ""
    text = str(value).strip()
    return {
        "64": "float64",
        "32": "float32",
        "16": "int16_row_scaled",
        "8": "int8_row_scaled",
        "4": "int4_row_scaled",
    }.get(text, text)


def _infer_split(sequence_id: str) -> str:
    lowered = sequence_id.lower()
    if "_train_" in lowered or lowered.endswith("_train"):
        return "training"
    if "_val_" in lowered or lowered.endswith("_val"):
        return "validation"
    if "_test_" in lowered or lowered.endswith("_test"):
        return "test"
    return ""


def _read_csv(path: Path, *, allow_empty_file: bool = False) -> list[dict[str, str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise AssemblyError(f"Cannot read CSV {path}: {exc}") from exc
    if not text:
        if allow_empty_file:
            return []
        raise AssemblyError(f"CSV is empty: {path}")
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise AssemblyError(f"CSV has missing or duplicate header columns: {path}")
        rows = list(reader)
    except csv.Error as exc:
        raise AssemblyError(f"Malformed CSV {path}: {exc}") from exc
    if any(None in row for row in rows):
        raise AssemblyError(f"CSV row has too many fields: {path}")
    return rows


def _identity(
    source: Mapping[str, Any],
    overrides: Mapping[str, Any],
    target_run_id: str,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    merged_defaults = dict(DEFAULT_IDENTITY)
    if defaults:
        merged_defaults.update(defaults)
    result: dict[str, str] = {}
    for column in ROW_IDENTITY_COLUMNS:
        if column == "run_id":
            value: Any = target_run_id
        elif column in overrides and str(overrides[column]).strip():
            value = overrides[column]
        elif column in IDENTITY_ALIASES:
            value = _first(source, IDENTITY_ALIASES[column])
        else:
            value = source.get(column)
        if value is None or not str(value).strip():
            value = merged_defaults.get(column)
        if column == "coefficient_precision":
            value = _normalise_precision(value)
        result[column] = _fmt(value)
    if not result["split"]:
        sequence_id = str(source.get("sequence_id", ""))
        result["split"] = _infer_split(sequence_id)
    return result


def _row(
    table: str,
    schema: Sequence[str],
    identity: Mapping[str, str],
    metrics: Mapping[str, Any],
) -> dict[str, str]:
    result = {column: "" for column in schema}
    for column in ROW_IDENTITY_COLUMNS:
        result[column] = _fmt(identity.get(column, ""))
    for column, value in metrics.items():
        if column not in result:
            raise AssemblyError(f"Unknown output column {column!r} for {table}.csv")
        result[column] = _fmt(value)
    return result


def _validate_hashes_from_manifest(manifest_path: Path, manifest: Mapping[str, Any]) -> None:
    raw_files = manifest.get("raw_files")
    if not isinstance(raw_files, list) or not raw_files:
        raise AssemblyError(f"Capture manifest has no raw_files list: {manifest_path}")
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict):
            raise AssemblyError(f"Invalid raw_files entry in {manifest_path}")
        name = item.get("path")
        expected = item.get("sha256")
        expected_bytes = item.get("bytes")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or len(Path(name).parts) != 1
            or name in seen
            or not isinstance(expected, str)
        ):
            raise AssemblyError(f"Incomplete raw_files entry in {manifest_path}")
        seen.add(name)
        raw_path = resolve_inside(manifest_path.parent, name)
        if expected_bytes is None:
            raise AssemblyError(f"Raw file declaration has no byte count: {raw_path}")
        try:
            declared_size = int(expected_bytes)
        except (TypeError, ValueError) as exc:
            raise AssemblyError(
                f"Raw file declaration has invalid byte count: {raw_path}"
            ) from exc
        if not raw_path.is_file() or raw_path.stat().st_size != declared_size:
            raise AssemblyError(f"Raw capture byte count mismatch: {raw_path}")
        observed = _sha256(raw_path)
        if observed != expected:
            raise AssemblyError(
                f"Raw capture hash mismatch for {raw_path}: {observed} != {expected}"
            )


def _raw_declaration_hashes(manifest: Mapping[str, Any]) -> dict[str, str]:
    raw_files = manifest.get("raw_files", [])
    if not isinstance(raw_files, list):
        return {}
    return {
        str(item.get("path")): str(item.get("sha256", "")).lower()
        for item in raw_files
        if isinstance(item, dict)
    }


def _percentiles(values: Sequence[float]) -> dict[str, str]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    quantiles = np.percentile(array, [10, 25, 50, 75, 90, 99])
    return {
        "margin_mean": _fmt(np.mean(array)),
        "margin_p10": _fmt(quantiles[0]),
        "margin_p25": _fmt(quantiles[1]),
        "margin_p50": _fmt(quantiles[2]),
        "margin_p75": _fmt(quantiles[3]),
        "margin_p90": _fmt(quantiles[4]),
        "margin_p99": _fmt(quantiles[5]),
        "margin_min": _fmt(np.min(array)),
        "margin_max": _fmt(np.max(array)),
    }


def clustered_bootstrap_rate(
    sequence_ids: Sequence[str],
    outcomes: Sequence[bool | int | float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return a whole-sequence clustered percentile interval for a rate.

    Each bootstrap replicate samples sequence IDs with replacement and keeps
    every token observation belonging to each sampled sequence.  This avoids
    treating several token positions from one prompt as independent language
    samples.
    """

    if replicates != BOOTSTRAP_REPLICATES:
        raise AssemblyError(
            f"Grade-A bootstrap must use exactly {BOOTSTRAP_REPLICATES} replicates"
        )
    if seed != BOOTSTRAP_SEED:
        raise AssemblyError(f"Grade-A bootstrap seed must be {BOOTSTRAP_SEED}")
    if len(sequence_ids) != len(outcomes) or not sequence_ids:
        raise AssemblyError("Clustered bootstrap needs equally sized non-empty inputs")
    clusters: dict[str, list[float]] = defaultdict(list)
    for sequence_id, outcome in zip(sequence_ids, outcomes):
        if not sequence_id:
            raise AssemblyError("Clustered bootstrap sequence_id cannot be empty")
        numeric = _float(outcome, "bootstrap outcome")
        assert numeric is not None
        if numeric < 0 or numeric > 1:
            raise AssemblyError("Rate outcomes must lie in [0, 1]")
        clusters[sequence_id].append(numeric)
    names = sorted(clusters)
    arrays = [np.asarray(clusters[name], dtype=np.float64) for name in names]
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = rng.integers(0, len(arrays), size=len(arrays))
        numerator = 0.0
        denominator = 0
        for index in selected:
            values = arrays[int(index)]
            numerator += float(np.sum(values))
            denominator += int(values.size)
        estimates[replicate] = numerator / denominator
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return {
        "point_estimate": float(np.mean(np.asarray(outcomes, dtype=np.float64))),
        "ci_lower_95": float(lower),
        "ci_upper_95": float(upper),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "cluster_unit": "whole_sequence_id",
        "sequence_count": len(names),
        "token_count": len(outcomes),
        "interval_grade": (
            "screening_level_few_sequences"
            if len(names) < SCREENING_SEQUENCE_THRESHOLD
            else "held_out_sequence_clustered"
        ),
    }


class ResultAssembler:
    """Normalize approved inputs and atomically write selected main tables."""

    def __init__(self, work_dir: Path | str, run_dir: Path | str):
        self.work_dir = Path(work_dir).resolve()
        self.run_dir = Path(run_dir).resolve()
        expected_runs = resolve_inside(self.work_dir, "runs")
        try:
            self.run_dir.relative_to(expected_runs)
        except ValueError as exc:
            raise AssemblyError("run_dir must be inside WORK_DIR/runs") from exc
        if not self.run_dir.is_dir():
            raise AssemblyError(f"Target run directory does not exist: {self.run_dir}")
        self.schemas = load_table_schemas(self.work_dir)
        config_path = resolve_inside(self.run_dir, "resolved_config.json")
        config = read_json(config_path)
        if not isinstance(config, dict) or not isinstance(config.get("run_id"), str):
            raise AssemblyError("Target resolved_config.json has no run_id")
        self.run_id = config["run_id"]
        if self.run_dir.name != self.run_id:
            raise AssemblyError("Target run directory name differs from resolved run_id")
        self._validate_target_headers()

    def _validate_target_headers(self) -> None:
        tables_dir = resolve_inside(self.run_dir, "tables")
        if not tables_dir.is_dir():
            raise AssemblyError(f"Target tables directory is missing: {tables_dir}")
        for table, schema in self.schemas.items():
            path = resolve_inside(tables_dir, f"{table}.csv")
            try:
                with path.open("r", encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle), None)
            except (OSError, csv.Error) as exc:
                raise AssemblyError(f"Cannot validate target table {path}: {exc}") from exc
            if header != list(schema):
                raise AssemblyError(f"Header mismatch in target {table}.csv")

    def _source_path(self, value: Any) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise AssemblyError("Every input entry requires a non-empty path")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.work_dir / candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(self.work_dir)
        except ValueError as exc:
            raise AssemblyError(f"Input path escapes WORK_DIR: {candidate}") from exc
        if not candidate.is_file():
            raise AssemblyError(f"Input file does not exist: {candidate}")
        return candidate

    def _path_inside_work_dir(self, value: Any) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise AssemblyError("Artifact path must be a non-empty string")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.work_dir / candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(self.work_dir)
        except ValueError as exc:
            raise AssemblyError(f"Artifact path escapes WORK_DIR: {candidate}") from exc
        return candidate

    def _entry_path(
        self, entry: Mapping[str, Any], field: str, default: Path | None = None
    ) -> Path:
        if field not in entry:
            if default is None:
                raise AssemblyError(f"Input entry requires {field}")
            return default
        return self._source_path(entry[field])

    @staticmethod
    def _overrides(entry: Mapping[str, Any]) -> Mapping[str, Any]:
        value = entry.get("identity", {})
        if not isinstance(value, dict):
            raise AssemblyError("input.identity must be an object")
        unknown = sorted(set(value) - set(ROW_IDENTITY_COLUMNS))
        if unknown:
            raise AssemblyError(f"Unknown identity overrides: {', '.join(unknown)}")
        return value

    def _label_manifest_index(
        self,
        entry: Mapping[str, Any],
        stage_path: Path,
    ) -> tuple[dict[str, set[str]], set[str], tuple[str, ...]]:
        """Authenticate manifests that bind every stage label and exact logit.

        ``tensors.bin`` authenticates tensor payload bytes only.  It does not
        bind sequence IDs, token positions, tensor roles, or exact-logit
        labels.  Grade-A/B rows therefore must name the SHA of an authenticated
        raw ``manifest.json`` whose declarations include both metadata and
        full-logit files.
        """

        values = entry.get("trace_manifest_paths")
        manifest_values: list[Any] = []
        if values is not None:
            if not isinstance(values, list) or not values:
                raise AssemblyError("trace_manifest_paths must be a non-empty array")
            manifest_values.extend(values)
        else:
            resolved_config_path = stage_path.parent / "resolved_config.json"
            if resolved_config_path.is_file():
                config = read_json(resolved_config_path)
                eval_trace = config.get("eval_trace") if isinstance(config, dict) else None
                if isinstance(eval_trace, list):
                    manifest_values.extend(eval_trace)
        if not manifest_values:
            raise AssemblyError(
                "Grade-A/B label rows require authenticated trace_manifest_paths "
                "or adjacent resolved_config.json eval_trace entries"
            )

        by_sequence: dict[str, set[str]] = defaultdict(set)
        tensors_only_hashes: set[str] = set()
        manifest_hashes: set[str] = set()
        for value in manifest_values:
            path = self._path_inside_work_dir(value)
            if path.is_dir():
                path = path / "manifest.json"
            if path.name != "manifest.json" or not path.is_file():
                raise AssemblyError(f"Trace manifest path is invalid: {path}")
            manifest = read_json(path)
            if not isinstance(manifest, dict):
                raise AssemblyError(f"Trace manifest must be a JSON object: {path}")
            _validate_hashes_from_manifest(path, manifest)
            declarations = _raw_declaration_hashes(manifest)
            required = {
                "tensors.jsonl",
                "tensors.bin",
                "final_logits.jsonl",
                "final_logits.f32",
            }
            missing = sorted(required - set(declarations))
            if missing or manifest.get("final_logits_written") is not True:
                raise AssemblyError(
                    f"Trace manifest does not bind labels/full logits {path}: "
                    + ", ".join(missing)
                )
            sequence_id = manifest.get("sequence_id")
            if not isinstance(sequence_id, str) or not sequence_id:
                raise AssemblyError(f"Trace manifest has no sequence_id: {path}")
            manifest_sha = _sha256(path)
            by_sequence[sequence_id].add(manifest_sha)
            manifest_hashes.add(manifest_sha)
            tensors_only_hashes.add(declarations["tensors.bin"])
        return dict(by_sequence), tensors_only_hashes, tuple(sorted(manifest_hashes))

    @staticmethod
    def _validate_label_rows(
        rows: Sequence[Mapping[str, str]],
        manifest_index: Mapping[str, set[str]],
        tensors_only_hashes: set[str],
    ) -> None:
        for source in rows:
            sequence_id = str(source.get("sequence_id", "")).strip()
            trace_sha = str(
                _first(source, IDENTITY_ALIASES["trace_sha256"]) or ""
            ).lower()
            if trace_sha in tensors_only_hashes:
                raise AssemblyError(
                    "Stage trace_sha is a tensors.bin-only digest and does not "
                    f"bind labels for sequence {sequence_id}"
                )
            allowed = manifest_index.get(sequence_id, set())
            if trace_sha not in allowed:
                raise AssemblyError(
                    "Stage trace_sha is not an authenticated label-binding raw "
                    f"manifest for sequence {sequence_id}"
                )

    def _validate_dataset_trace_identity(
        self,
        entry: Mapping[str, Any],
        manifest_hashes: Sequence[str],
    ) -> str:
        """Validate the aggregate trace identity used for dataset-level rows."""

        if not manifest_hashes:
            raise AssemblyError("No authenticated part-manifest hashes are available")
        combined = hashlib.sha256(
            "\n".join(sorted(set(manifest_hashes))).encode("ascii")
        ).hexdigest()
        dataset_hash: str | None = None
        dataset_path_value = entry.get("dataset_manifest_path")
        if dataset_path_value is not None:
            dataset_path = self._path_inside_work_dir(dataset_path_value)
            result = validate_capture_set(
                self.work_dir,
                dataset_path,
                expected_status="complete",
            )
            dataset_hash = str(result["capture_set_sha256"])
        overrides = self._overrides(entry)
        requested = str(overrides.get("trace_sha256", "")).lower()
        if len(set(manifest_hashes)) > 1 and not requested:
            raise AssemblyError(
                "Multiple immutable trace parts require identity.trace_sha256 "
                "equal to the authenticated capture_set digest or combined "
                "sorted part-manifest digest"
            )
        if requested:
            allowed = {combined}
            if dataset_hash is not None:
                allowed.add(dataset_hash)
            if requested not in allowed:
                raise AssemblyError(
                    "identity.trace_sha256 is not the authenticated capture-set "
                    "digest or combined sorted part-manifest digest"
                )
            return requested
        return manifest_hashes[0]

    def _level0(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        validation_path = self._source_path(entry.get("path"))
        coverage_path = self._entry_path(
            entry, "coverage_path", validation_path.parent / "trace_coverage.csv"
        )
        manifest_path = self._entry_path(
            entry, "manifest_path", validation_path.parent / "manifest.json"
        )
        validation = read_json(validation_path)
        manifest = read_json(manifest_path)
        if not isinstance(validation, dict) or not isinstance(manifest, dict):
            raise AssemblyError("Level-0 validation and manifest must be JSON objects")
        if (
            validation.get("status") != "pass"
            or _int(validation.get("soundness_failures"), "soundness_failures") != 0
            or validation.get("certification_claim")
            != "none_level0_trace_validation_only"
        ):
            raise AssemblyError(f"Level-0 validation did not pass: {validation_path}")
        if validation.get("model_sha256") != manifest.get("observed_model_sha256"):
            raise AssemblyError("Level-0 validation/model manifest SHA mismatch")
        if manifest.get("model_sha256_verified_by_tool") is not True:
            raise AssemblyError("Level-0 manifest does not verify the model SHA")
        _validate_hashes_from_manifest(manifest_path, manifest)
        coverage = _read_csv(coverage_path)
        semantics = {
            row.get("semantic", "")
            for row in coverage
            if _bool(row.get("coverage_complete"), "coverage_complete")
        }
        missing = sorted(REQUIRED_LEVEL0_SEMANTICS - semantics)
        if missing:
            raise AssemblyError(
                "Level-0 coverage is missing required semantics: " + ", ".join(missing)
            )
        committed = _int(validation.get("committed_tokens"), "committed_tokens")
        if committed is None or committed <= 0:
            raise AssemblyError("Level-0 trace has no committed token")
        if _int(validation.get("full_logits_records"), "full_logits_records") != committed:
            raise AssemblyError("Level-0 full-logit record count mismatch")
        trace_sha = _sha256(manifest_path)
        declared_validation_manifest = str(
            validation.get("trace_manifest_sha256", "")
        ).lower()
        if declared_validation_manifest != trace_sha:
            raise AssemblyError(
                "Level-0 validation does not bind the authenticated raw manifest"
            )
        overrides = dict(self._overrides(entry))
        overrides.setdefault("model_sha256", validation["model_sha256"])
        overrides.setdefault("trace_sha256", trace_sha)
        overrides.setdefault("split", _infer_split(str(validation["sequence_id"])))
        defaults = {
            "evidence_grade": "empirical_capture_backend_certificate",
            "candidate_source": "not_applicable_level0_trace",
            "approximation_scope": "level0_trace_validation",
            "target_dtype": "authoritative_q8_backend_f32_output",
        }
        identity = _identity(validation, overrides, self.run_id, defaults)
        arrays = ";".join(sorted(row.get("tensor_name", "") for row in coverage))
        dtypes = ";".join(sorted({row.get("dtype", "") for row in coverage}))
        manifest_backend = manifest.get("backend")
        manifest_execution = manifest.get("execution")
        prompt_tokens = manifest.get("prompt_token_ids", [])
        prompt_length = len(prompt_tokens) if isinstance(prompt_tokens, list) else None
        all_complete = all(
            _bool(row.get("coverage_complete"), "coverage_complete") for row in coverage
        )
        for token_position in range(committed):
            output["trace_coverage"].append(
                _row(
                    "trace_coverage",
                    self.schemas["trace_coverage"],
                    identity,
                    {
                        "sequence_id": validation["sequence_id"],
                        "prompt_domain": validation.get("prompt_domain"),
                        "token_position": token_position,
                        "context_length": (
                            prompt_length + token_position
                            if prompt_length is not None
                            else None
                        ),
                        "trace_schema": (
                            f"{manifest.get('format', '')};"
                            f"{validation.get('schema', '')}"
                        ),
                        "arrays_present": arrays,
                        "arrays_missing": ";".join(missing),
                        "raw_dtypes": dtypes,
                        "backend_metadata_present": bool(
                            manifest_backend and manifest_execution
                        ),
                        "checksum_valid": True,
                        "model_hash_valid": True,
                        "shape_stride_valid": True,
                        "routing_semantics_valid": True,
                        "coverage_status": "complete" if all_complete else "partial",
                        "notes": (
                            "Level-0 validation only; no token-certification claim; "
                            f"payload_checksums_verified="
                            f"{validation.get('payload_checksums_verified', '')}"
                        ),
                    },
                )
            )

    def _callback_equivalence(
        self,
        path: Path,
        rows: Sequence[Mapping[str, str]],
        entry: Mapping[str, Any],
        output: MutableMapping[str, list[dict[str, str]]],
    ) -> None:
        overrides = dict(self._overrides(entry))
        enabled_manifest_path = path.parent / "callback_enabled" / "manifest.json"
        enabled_manifest: Mapping[str, Any] = {}
        if enabled_manifest_path.is_file():
            loaded = read_json(enabled_manifest_path)
            if not isinstance(loaded, dict):
                raise AssemblyError("Callback-enabled manifest is not an object")
            enabled_manifest = loaded
            _validate_hashes_from_manifest(enabled_manifest_path, enabled_manifest)
            overrides.setdefault(
                "model_sha256", enabled_manifest.get("observed_model_sha256", "")
            )
            overrides.setdefault("trace_sha256", _sha256(enabled_manifest_path))
            overrides.setdefault(
                "split", _infer_split(str(enabled_manifest.get("sequence_id", "")))
            )
        for source in rows:
            if (
                source.get("status") != "pass"
                or _bool(source.get("exact_byte_match"), "exact_byte_match") is not True
                or _bool(
                    source.get("committed_token_ids_match"),
                    "committed_token_ids_match",
                )
                is not True
                or _bool(
                    source.get("false_equivalence_claim"),
                    "false_equivalence_claim",
                )
                is not False
            ):
                raise AssemblyError(f"Callback equivalence row did not pass: {path}")
            for side, subdir in (("left", "callback_disabled"), ("right", "callback_enabled")):
                manifest_path = path.parent / subdir / "manifest.json"
                expected = source.get(f"{side}_manifest_sha256")
                if manifest_path.is_file() and expected and _sha256(manifest_path) != expected:
                    raise AssemblyError(
                        f"Callback {side} manifest hash mismatch: {manifest_path}"
                    )
            defaults = {
                "evidence_grade": "empirical_capture_backend_certificate",
                "candidate_source": "not_applicable_callback_equivalence",
                "approximation_scope": "level0_callback_equivalence",
                "target_dtype": "authoritative_q8_backend_f32_output",
            }
            identity = _identity(source, overrides, self.run_id, defaults)
            output["backend_equivalence"].append(
                _row(
                    "backend_equivalence",
                    self.schemas["backend_equivalence"],
                    identity,
                    {
                        "sequence_id": source.get("sequence_id"),
                        "token_position": "all_committed",
                        "backend_name": "pinned_llama_cpp_cpu_callback",
                        "backend_version": enabled_manifest.get("llama_cpp_commit"),
                        "token_equal": source.get("committed_token_ids_match"),
                        "max_abs_logit_diff": source.get("max_abs_difference"),
                        "tie_convention": (
                            "strict greater-than vocabulary scan; lowest token ID "
                            "wins an exact tie"
                        ),
                        "equivalence_status": "pass_exact_byte_match",
                        "notes": (
                            f"values_compared={source.get('values_compared', '')}; "
                            "empirical callback equivalence only; no analytical "
                            "universality or certificate claim"
                        ),
                    },
                )
            )

    def _projection_equivalence(
        self,
        path: Path,
        rows: Sequence[Mapping[str, str]],
        entry: Mapping[str, Any],
        output: MutableMapping[str, list[dict[str, str]]],
    ) -> None:
        overrides = self._overrides(entry)
        for source in rows:
            mismatches = _int(source.get("mismatches"), "mismatches")
            c_mismatches = _int(
                source.get("c_helper_mismatches", "0"),
                "c_helper_mismatches",
                allow_empty=True,
            )
            bound_violations = _int(
                source.get("bound_violations", "0"),
                "bound_violations",
                allow_empty=True,
            )
            if mismatches != 0 or (c_mismatches not in (None, 0)):
                raise AssemblyError(f"Projection equivalence mismatch in {path}")
            if bound_violations not in (None, 0):
                raise AssemblyError(f"Projection bound violation in {path}")
            identity = _identity(source, overrides, self.run_id)
            if identity["evidence_grade"] not in (
                "empirical_capture_backend_certificate",
                "rigorous_suffix_certificate",
            ):
                raise AssemblyError(
                    "Projection backend equivalence must be grade C or D diagnostics"
                )
            projection = source.get("comparison", source.get("scope", ""))
            notes = (
                f"scope={source.get('scope', '')}; comparison={projection}; "
                f"values={source.get('values', '')}; bound_contained="
                f"{source.get('bound_contained', '')}; grade_c_projection_eligible="
                f"{source.get('backend_bound_grade_c_eligible', '')}"
            )
            blocker = source.get("grade_c_blocker")
            if blocker:
                notes += f"; grade_c_blocker={blocker}"
            output["backend_equivalence"].append(
                _row(
                    "backend_equivalence",
                    self.schemas["backend_equivalence"],
                    identity,
                    {
                        "sequence_id": source.get("sequence_id"),
                        "token_position": source.get("token_position"),
                        "backend_name": "pinned_q8_0_x_q8_0_avx2_fma",
                        "backend_version": "llama.cpp-0e4a036",
                        "selected_outputs_max_abs_diff": source.get(
                            "max_abs_difference"
                        ),
                        "equivalence_status": "pass_exact_projection_match",
                        "notes": notes,
                    },
                )
            )

    def _backend(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        rows = _read_csv(path)
        if not rows:
            raise AssemblyError(f"Backend equivalence source has no rows: {path}")
        columns = set(rows[0])
        if "exact_byte_match" in columns and "committed_token_ids_match" in columns:
            self._callback_equivalence(path, rows, entry, output)
        elif "mismatches" in columns and "max_abs_difference" in columns:
            self._projection_equivalence(path, rows, entry, output)
        else:
            raise AssemblyError(f"Unrecognized backend-equivalence schema: {path}")

    @staticmethod
    def _token_key(row: Mapping[str, Any]) -> tuple[str, int]:
        sequence_id = str(row.get("sequence_id", "")).strip()
        token_position = _int(row.get("token_position"), "token_position")
        if not sequence_id or token_position is None or token_position < 0:
            raise AssemblyError("Grade-A row needs sequence_id and token_position")
        return sequence_id, token_position

    @staticmethod
    def _candidate_fields(row: Mapping[str, Any]) -> dict[str, Any]:
        exact = _first(
            row,
            (
                "exact_target_token",
                "exact_target_token_id",
                "target_token",
            ),
        )
        candidate = _first(
            row,
            (
                "shadow_candidate",
                "candidate_token",
                "candidate_token_id",
            ),
        )
        if exact is None or candidate is None:
            raise AssemblyError("Grade-A row lacks exact target or shadow candidate")
        candidate_correct = _bool(
            row.get("candidate_correct", str(exact) == str(candidate)),
            "candidate_correct",
        )
        if candidate_correct != (str(exact) == str(candidate)):
            raise AssemblyError("Grade-A candidate_correct disagrees with token IDs")
        second = _first(
            row,
            (
                "shadow_top2_competitor",
                "shadow_runner_up_token",
                "runner_up_token",
            ),
        )
        top2 = bool(candidate_correct or (second is not None and str(second) == str(exact)))
        topk_value = _first(row, ("topk_contains_target", "top_k_contains_target"))
        if topk_value is None:
            competitor_k = _int(
                _first(row, IDENTITY_ALIASES["competitor_k"]),
                "competitor_k",
                allow_empty=True,
            )
            if competitor_k is not None:
                topk_value = row.get(f"target_in_shadow_top{competitor_k}")
        topk = (
            _bool(topk_value, "topk_contains_target")
            if topk_value is not None
            else None
        )
        exact_margin = _float(
            _first(
                row,
                (
                    "exact_top1_top2_margin",
                    "exact_margin",
                    "target_margin",
                ),
            ),
            "exact_top1_top2_margin",
            allow_empty=True,
        )
        shadow_margin = _float(
            _first(row, ("shadow_top2_margin", "shadow_margin")),
            "shadow_margin",
            allow_empty=True,
        )
        margin_error = _float(
            _first(row, ("exact_margin_error", "margin_error")),
            "exact_margin_error",
            allow_empty=True,
        )
        if margin_error is None:
            exact_at_worst = _float(
                row.get("exact_candidate_margin_at_worst_error"),
                "exact_candidate_margin_at_worst_error",
                allow_empty=True,
            )
            shadow_at_worst = _float(
                row.get("shadow_candidate_margin_at_worst_error"),
                "shadow_candidate_margin_at_worst_error",
                allow_empty=True,
            )
            if exact_at_worst is not None and shadow_at_worst is not None:
                margin_error = abs(exact_at_worst - shadow_at_worst)
        router = _bool(
            row.get("router_agreement"), "router_agreement", allow_empty=True
        )
        return {
            "exact": exact,
            "candidate": candidate,
            "candidate_correct": candidate_correct,
            "top2": top2,
            "topk": topk,
            "exact_margin": exact_margin,
            "shadow_margin": shadow_margin,
            "margin_error": margin_error,
            "router": router,
        }

    def _candidate_group_rows(
        self,
        source_rows: Sequence[Mapping[str, str]],
        entry: Mapping[str, Any],
        output: MutableMapping[str, list[dict[str, str]]],
        source_manifest_hashes: Sequence[str],
    ) -> None:
        overrides = self._overrides(entry)
        groups: dict[tuple[str, ...], list[tuple[Mapping[str, str], dict[str, Any]]]] = (
            defaultdict(list)
        )
        for source in source_rows:
            if source.get("evidence_grade") != "empirical_shadow_agreement":
                raise AssemblyError("Grade-A input contains a non-grade-A row")
            identity = _identity(source, overrides, self.run_id)
            if identity["evidence_grade"] != "empirical_shadow_agreement":
                raise AssemblyError("Grade-A identity override changed the evidence grade")
            fields = self._candidate_fields(source)
            self._token_key(source)
            key = tuple(identity[column] for column in ROW_IDENTITY_COLUMNS)
            groups[key].append((source, fields))

        for key in sorted(groups):
            records = groups[key]
            identity = dict(zip(ROW_IDENTITY_COLUMNS, key))
            # One observation per token and rank is required.  Silent duplicate
            # token rows would make agreement and bootstrap counts wrong.
            seen: set[tuple[str, int]] = set()
            for source, _ in records:
                token_key = self._token_key(source)
                if token_key in seen:
                    raise AssemblyError(
                        f"Duplicate Grade-A token observation in one identity: {token_key}"
                    )
                seen.add(token_key)
            tokens = len(records)
            correct = [bool(fields["candidate_correct"]) for _, fields in records]
            top2 = [bool(fields["top2"]) for _, fields in records]
            topk = [
                bool(fields["topk"])
                for _, fields in records
                if fields["topk"] is not None
            ]
            exact_margins = [
                float(fields["exact_margin"])
                for _, fields in records
                if fields["exact_margin"] is not None
            ]
            shadow_margins = [
                float(fields["shadow_margin"])
                for _, fields in records
                if fields["shadow_margin"] is not None
            ]
            margin_errors = [
                float(fields["margin_error"])
                for _, fields in records
                if fields["margin_error"] is not None
            ]
            routers = [
                bool(fields["router"])
                for _, fields in records
                if fields["router"] is not None
            ]
            output["candidate_agreement"].append(
                _row(
                    "candidate_agreement",
                    self.schemas["candidate_agreement"],
                    identity,
                    {
                        "tokens_evaluated": tokens,
                        "candidate_correct_count": sum(correct),
                        "top_token_agreement": np.mean(correct),
                        "top2_containment": np.mean(top2),
                        "topk_containment": np.mean(topk) if len(topk) == tokens else None,
                        "exact_margin_mean": (
                            np.mean(exact_margins)
                            if len(exact_margins) == tokens
                            else None
                        ),
                        "shadow_margin_mean": (
                            np.mean(shadow_margins)
                            if len(shadow_margins) == tokens
                            else None
                        ),
                        "exact_margin_error_mean": (
                            np.mean(margin_errors)
                            if len(margin_errors) == tokens
                            else None
                        ),
                        "router_agreement": (
                            np.mean(routers) if len(routers) == tokens else None
                        ),
                        "mtp_context_valid": None,
                        "notes": (
                            "Measured grade-A shadow agreement only; no interval "
                            "or token-certificate claim. Missing top-K/router "
                            "measurements remain unavailable. Authenticated source "
                            "part manifest SHA-256 values="
                            + ";".join(sorted(set(source_manifest_hashes)))
                        ),
                    },
                )
            )
            if len(exact_margins) == tokens:
                output["exact_margin_distribution"].append(
                    _row(
                        "exact_margin_distribution",
                        self.schemas["exact_margin_distribution"],
                        identity,
                        {"tokens_evaluated": tokens, **_percentiles(exact_margins)},
                    )
                )
            if len(shadow_margins) == tokens:
                shadow_metrics: dict[str, Any] = {
                    "tokens_evaluated": tokens,
                    **_percentiles(shadow_margins),
                }
                if len(margin_errors) == tokens:
                    error_array = np.asarray(margin_errors, dtype=np.float64)
                    shadow_metrics.update(
                        {
                            "margin_error_mean": np.mean(error_array),
                            "margin_error_p90": np.percentile(error_array, 90),
                            "margin_error_p99": np.percentile(error_array, 99),
                        }
                    )
                output["shadow_margin_distribution"].append(
                    _row(
                        "shadow_margin_distribution",
                        self.schemas["shadow_margin_distribution"],
                        identity,
                        shadow_metrics,
                    )
                )

            sequence_ids = [self._token_key(source)[0] for source, _ in records]
            measured_rates: list[tuple[str, Sequence[bool]]] = [
                ("top_token_agreement", correct),
                ("top2_containment", top2),
            ]
            if len(topk) == tokens:
                measured_rates.append(("topk_containment", topk))
            if len(routers) == tokens:
                measured_rates.append(("router_agreement", routers))
            for metric, outcomes in measured_rates:
                interval = clustered_bootstrap_rate(sequence_ids, outcomes)
                output["confidence_intervals"].append(
                    _row(
                        "confidence_intervals",
                        self.schemas["confidence_intervals"],
                        identity,
                        {
                            "metric": metric,
                            **interval,
                            "notes": (
                                "Grade-A empirical rate; 95% percentile interval "
                                "resampled by whole sequence; not a certificate. "
                                "Per-part manifest SHA-256 values remain in the "
                                "narrow stage rows."
                            ),
                        },
                    )
                )

            by_domain: dict[str, list[bool]] = defaultdict(list)
            domain_sequences: dict[str, set[str]] = defaultdict(set)
            for (source, fields) in records:
                domain = str(source.get("prompt_domain", "")).strip()
                if not domain:
                    continue
                sequence_id, _ = self._token_key(source)
                by_domain[domain].append(bool(fields["candidate_correct"]))
                domain_sequences[domain].add(sequence_id)
            for domain in sorted(by_domain):
                outcomes = by_domain[domain]
                output["domain_generalisation"].append(
                    _row(
                        "domain_generalisation",
                        self.schemas["domain_generalisation"],
                        identity,
                        {
                            "prompt_domain": domain,
                            "sequence_count": len(domain_sequences[domain]),
                            "tokens_evaluated": len(outcomes),
                            "candidate_correct_count": sum(outcomes),
                            "top_token_agreement": np.mean(outcomes),
                            # Certificate fields deliberately remain unavailable.
                        },
                    )
                )

    def _oracle_controls(
        self,
        source_rows: Sequence[Mapping[str, str]],
        entry: Mapping[str, Any],
        output: MutableMapping[str, list[dict[str, str]]],
    ) -> None:
        if entry.get("oracle_control", True) is False:
            return
        overrides = self._overrides(entry)
        groups: dict[
            tuple[str, str, str], dict[tuple[str, int], tuple[Mapping[str, str], dict[str, Any]]]
        ] = defaultdict(dict)
        for source in source_rows:
            identity = _identity(source, overrides, self.run_id)
            if identity["split"] not in ("training", "train", "validation", "test"):
                continue
            fields = self._candidate_fields(source)
            token_key = self._token_key(source)
            group_key = (
                "training" if identity["split"] == "train" else identity["split"],
                identity["trace_sha256"],
                identity["target_dtype"],
            )
            previous = groups[group_key].get(token_key)
            if previous is not None:
                previous_margin = previous[1]["exact_margin"]
                if previous_margin != fields["exact_margin"]:
                    raise AssemblyError(
                        "Exact target margin differs across ranks for oracle control"
                    )
            groups[group_key][token_key] = (source, fields)
        for (split, trace_sha, target_dtype), token_map in sorted(groups.items()):
            records = [token_map[key] for key in sorted(token_map)]
            if not records:
                continue
            model_hashes = {
                _identity(source, overrides, self.run_id)["model_sha256"]
                for source, _ in records
            }
            if len(model_hashes) != 1:
                raise AssemblyError("Oracle-control group contains multiple model SHAs")
            exact_margins = [
                fields["exact_margin"]
                for _, fields in records
                if fields["exact_margin"] is not None
            ]
            tokens = len(records)
            identity = {
                "run_id": self.run_id,
                "model_sha256": next(iter(model_hashes)),
                "trace_sha256": trace_sha,
                "split": split,
                "evidence_grade": "empirical_shadow_agreement",
                "candidate_source": "exact_target_oracle_control",
                "suffix_depth": "0",
                "approximation_scope": "oracle_candidate_only_no_shadow_deployment",
                "codec": "not_applicable_oracle_control",
                "basis": "not_applicable_oracle_control",
                "rank": "0",
                "coefficient_precision": "exact_target_logits",
                "competitor_k": "0",
                "target_dtype": target_dtype,
            }
            output["candidate_agreement"].append(
                _row(
                    "candidate_agreement",
                    self.schemas["candidate_agreement"],
                    identity,
                    {
                        "tokens_evaluated": tokens,
                        "candidate_correct_count": tokens,
                        "top_token_agreement": 1.0,
                        "top2_containment": 1.0,
                        "topk_containment": 1.0,
                        "exact_margin_mean": (
                            np.mean(exact_margins)
                            if len(exact_margins) == tokens
                            else None
                        ),
                        "shadow_margin_mean": (
                            np.mean(exact_margins)
                            if len(exact_margins) == tokens
                            else None
                        ),
                        "exact_margin_error_mean": 0.0,
                        "router_agreement": None,
                        "mtp_context_valid": None,
                        "notes": (
                            "ORACLE-ONLY CONTROL: exact target logits choose the "
                            "candidate. Excluded from deployable candidate, "
                            "unconditional-certification, and policy metrics."
                        ),
                    },
                )
            )
            sequence_ids = [self._token_key(source)[0] for source, _ in records]
            interval = clustered_bootstrap_rate(sequence_ids, [True] * tokens)
            output["confidence_intervals"].append(
                _row(
                    "confidence_intervals",
                    self.schemas["confidence_intervals"],
                    identity,
                    {
                        "metric": "oracle_top_token_agreement",
                        **interval,
                        "notes": (
                            "Oracle-only control interval; not deployable and not "
                            "a token-certificate statistic."
                        ),
                    },
                )
            )

    def _grade_a(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        rows = _read_csv(path)
        if not rows:
            raise AssemblyError(f"Grade-A source has no rows: {path}")
        manifest_index, tensors_only, manifest_hashes = self._label_manifest_index(
            entry, path
        )
        self._validate_label_rows(rows, manifest_index, tensors_only)
        self._validate_dataset_trace_identity(entry, manifest_hashes)
        self._candidate_group_rows(rows, entry, output, manifest_hashes)
        self._oracle_controls(rows, entry, output)

    def _grade_b(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        rows = _read_csv(path)
        if not rows:
            raise AssemblyError(f"Grade-B source has no rows: {path}")
        manifest_index, tensors_only, manifest_hashes = self._label_manifest_index(
            entry, path
        )
        self._validate_label_rows(rows, manifest_index, tensors_only)
        self._validate_dataset_trace_identity(entry, manifest_hashes)
        overrides = self._overrides(entry)
        for source in rows:
            if source.get("evidence_grade") != "nominal_vjp_oracle":
                raise AssemblyError("Grade-B input contains a non-grade-B row")
            identity = _identity(source, overrides, self.run_id)
            if identity["evidence_grade"] != "nominal_vjp_oracle":
                raise AssemblyError("Grade-B identity override changed evidence grade")
            nominal = _float(source.get("nominal_bound"), "nominal_bound")
            shadow = _float(source.get("shadow_margin"), "shadow_margin")
            would_clear = _bool(
                source.get("would_clear_shadow_margin"),
                "would_clear_shadow_margin",
                allow_empty=True,
            )
            if would_clear is not None and would_clear != bool(shadow - nominal > 0):
                raise AssemblyError("Nominal positive diagnostic uses inconsistent rule")
            output["nominal_oracle_vs_rigorous"].append(
                _row(
                    "nominal_oracle_vs_rigorous",
                    self.schemas["nominal_oracle_vs_rigorous"],
                    identity,
                    {
                        "sequence_id": source.get("sequence_id"),
                        "token_position": source.get("token_position"),
                        "site": source.get(
                            "site", "final_selected_expert_down_projection"
                        ),
                        "layer": source.get("layer", "39"),
                        "projection": source.get("projection", "down"),
                        "competitor_token_id": _first(
                            source, ("competitor_token", "competitor_token_id")
                        ),
                        "shadow_margin": shadow,
                        "actual_local_margin_error": source.get(
                            "actual_linearized_local_error"
                        ),
                        "actual_suffix_margin_error": source.get(
                            "actual_whole_suffix_margin_error"
                        ),
                        "nominal_oracle_bound": nominal,
                        # No rigorous value is invented from a nominal diagnostic.
                        "rigorous_bound": None,
                        "rigorous_over_nominal": None,
                        "nominal_positive": bool(shadow - nominal > 0),
                        "rigorous_positive": None,
                        "notes": (
                            "Nominal local VJP oracle only; no nonlinear-region "
                            "validity and no token-certificate claim. Authenticated "
                            "source part manifest SHA-256="
                            + str(
                                _first(
                                    source,
                                    IDENTITY_ALIASES["trace_sha256"],
                                )
                            )
                        ),
                    },
                )
            )

    def _resource(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        manifest = read_json(path)
        if not isinstance(manifest, dict):
            raise AssemblyError("Resource manifest must be a JSON object")
        _validate_hashes_from_manifest(path, manifest)
        start = manifest.get("resource_start")
        end = manifest.get("resource_end")
        deltas = manifest.get("resource_deltas")
        if not all(isinstance(item, dict) for item in (start, end, deltas)):
            raise AssemblyError("Resource manifest lacks start/end/delta objects")
        overrides = dict(self._overrides(entry))
        overrides.setdefault(
            "model_sha256", manifest.get("observed_model_sha256", "")
        )
        overrides.setdefault("trace_sha256", _sha256(path))
        overrides.setdefault(
            "split", _infer_split(str(manifest.get("sequence_id", "")))
        )
        defaults = {
            "evidence_grade": "empirical_capture_backend_certificate",
            "candidate_source": "not_applicable_resource_measurement",
            "approximation_scope": "trace_capture_resources",
            "target_dtype": "authoritative_q8_backend_f32_output",
        }
        identity = _identity(manifest, overrides, self.run_id, defaults)
        elapsed_ms = _float(
            manifest.get("elapsed_committed_seconds"),
            "elapsed_committed_seconds",
            allow_empty=True,
        )
        if elapsed_ms is not None:
            elapsed_ms *= 1000.0
        sequence_id = manifest.get("sequence_id")
        decode_measurement = (
            "Committed teacher-forced decode elapsed only; excludes model "
            "hashing, model load, and process startup"
        )
        process_measurement = (
            "Windows GetProcessIoCounters/process memory counters over the "
            "capture process observation interval; I/O is process logical "
            "traffic, not physical NVMe bytes, and is not normalized by the "
            "committed-decode elapsed"
        )
        output["resource_usage"].append(
            _row(
                "resource_usage",
                self.schemas["resource_usage"],
                identity,
                {
                    "sequence_id": sequence_id,
                    "token_position": "all_committed",
                    "stage": "teacher_forced_committed_decode_only",
                    "wall_time_ms": elapsed_ms,
                    "cpu_time_ms": None,
                    "working_set_bytes": end.get("process_working_set_bytes"),
                    "private_bytes": end.get("process_private_commit_bytes"),
                    "peak_working_set_bytes": manifest.get(
                        "process_peak_working_set_bytes"
                    ),
                    "page_fault_count": deltas.get("process_page_faults"),
                    "read_bytes": deltas.get("process_io_read_bytes"),
                    "write_bytes": deltas.get("process_io_write_bytes"),
                    "timing_label": "low_memory_nvme_experiment_timing",
                    "measurement_method": (
                        f"{decode_measurement}; {process_measurement}"
                    ),
                },
            )
        )
        output["nvme_io"].append(
            _row(
                "nvme_io",
                self.schemas["nvme_io"],
                identity,
                {
                    "sequence_id": sequence_id,
                    "token_position": "all_committed",
                    "stage": "teacher_forced_capture_process_lifetime_io",
                    "logical_read_bytes": deltas.get("process_io_read_bytes"),
                    "logical_write_bytes": deltas.get("process_io_write_bytes"),
                    # Physical/observed NVMe counters were not measured.
                    "observed_read_bytes": None,
                    "observed_write_bytes": None,
                    "read_operations": deltas.get("process_io_read_operations"),
                    "write_operations": deltas.get("process_io_write_operations"),
                    "queue_depth": None,
                    # This is deliberately blank: the only captured duration
                    # excludes startup/load while these counters do not.
                    "elapsed_ms": None,
                    "measurement_method": process_measurement,
                },
            )
        )
        queue = manifest.get("queue", {})
        if not isinstance(queue, dict):
            queue = {}
        backend = manifest.get("backend", {})
        cpu_only = isinstance(backend, dict) and backend.get("cpu_only") is True
        output["memory_footprint"].append(
            _row(
                "memory_footprint",
                self.schemas["memory_footprint"],
                identity,
                {
                    "stage": "teacher_forced_capture_process_memory",
                    "mapped_model_bytes": None,
                    "resident_model_bytes": None,
                    "working_set_bytes": end.get("process_working_set_bytes"),
                    "private_bytes": end.get("process_private_commit_bytes"),
                    "gpu_allocated_bytes": 0 if cpu_only else None,
                    "gpu_reserved_bytes": 0 if cpu_only else None,
                    "rank_metadata_resident_bytes": None,
                    "trace_buffer_bytes": queue.get("peak_bytes"),
                    "peak_total_host_bytes": manifest.get(
                        "process_peak_working_set_bytes"
                    ),
                    "measurement_method": (
                        "capture manifest process counters; mapped-versus-resident "
                        "model split unavailable"
                    ),
                },
            )
        )

    def _failures(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        rows = _read_csv(path, allow_empty_file=True)
        overrides = self._overrides(entry)
        metric_columns = set(self.schemas["failure_reproductions"]) - set(
            ROW_IDENTITY_COLUMNS
        )
        for index, source in enumerate(rows):
            identity = _identity(source, overrides, self.run_id)
            metrics = {
                column: source.get(column)
                for column in metric_columns
                if source.get(column) not in (None, "")
            }
            if not metrics.get("failure_id"):
                payload = (
                    str(path.relative_to(self.work_dir))
                    + "\0"
                    + str(index)
                    + "\0"
                    + json.dumps(source, sort_keys=True)
                )
                metrics["failure_id"] = hashlib.sha256(
                    payload.encode("utf-8")
                ).hexdigest()[:20]
            output["failure_reproductions"].append(
                _row(
                    "failure_reproductions",
                    self.schemas["failure_reproductions"],
                    identity,
                    metrics,
                )
            )

    def _controlled_soundness(
        self, entry: Mapping[str, Any], output: MutableMapping[str, list[dict[str, str]]]
    ) -> None:
        path = self._source_path(entry.get("path"))
        if path.suffix.lower() == ".csv":
            rows: list[Mapping[str, Any]] = _read_csv(path)
        else:
            value = read_json(path)
            if isinstance(value, list):
                rows = value
            elif isinstance(value, dict) and isinstance(value.get("checks"), list):
                rows = value["checks"]
            elif isinstance(value, dict):
                rows = [value]
            else:
                raise AssemblyError("Controlled soundness JSON has no audit rows")
            if not all(isinstance(row, dict) for row in rows):
                raise AssemblyError("Controlled soundness rows must be objects")
        overrides = dict(self._overrides(entry))
        overrides.setdefault("trace_sha256", _sha256(path))
        defaults = {
            "evidence_grade": "empirical_capture_backend_certificate",
            "candidate_source": "controlled_test_suite",
            "approximation_scope": "controlled_math_and_rejection_tests",
            "target_dtype": "controlled_test_dtype",
        }
        metric_columns = set(self.schemas["soundness_audit"]) - set(
            ROW_IDENTITY_COLUMNS
        )
        for source in rows:
            identity = _identity(source, overrides, self.run_id, defaults)
            metrics = {
                column: source.get(column)
                for column in metric_columns
                if source.get(column) not in (None, "")
            }
            metrics.setdefault("check_name", source.get("name", "controlled_test_suite"))
            metrics["audit_scope"] = "controlled_tests"
            checks = _first(source, ("checks_executed", "tests", "checks"))
            failures = _first(source, ("failures", "failed"))
            if checks is not None:
                metrics["checks_executed"] = checks
            if failures is not None:
                metrics["failures"] = failures
            if source.get("status") is not None:
                metrics["status"] = source.get("status")
            elif failures is not None:
                metrics["status"] = (
                    "pass" if _int(failures, "failures") == 0 else "fail"
                )
            # Controlled examples establish rejection behavior, not a measured
            # genuine-run false-certificate count.
            for field in (
                "false_certificate_count",
                "margin_containment_failures",
                "router_certificate_failures",
                "vocabulary_tail_failures",
                "coefficient_error_omissions",
                "nonlinear_nominal_substitutions",
                "split_leakage_count",
                "callback_mismatch_count",
                "hash_mismatch_count",
                "resume_mismatch_count",
                "state_certificate_conflation_count",
            ):
                if field not in source or source.get(field) in (None, ""):
                    metrics.pop(field, None)
            prior_notes = str(metrics.get("notes", "")).strip()
            disclosure = (
                "Controlled-test evidence only; no genuine-run false-certificate "
                "count is inferred."
            )
            metrics["notes"] = f"{prior_notes} {disclosure}".strip()
            output["soundness_audit"].append(
                _row(
                    "soundness_audit",
                    self.schemas["soundness_audit"],
                    identity,
                    metrics,
                )
            )

    def assemble_manifest(
        self,
        manifest_path: Path | str,
    ) -> dict[str, list[dict[str, str]]]:
        path = self._source_path(str(manifest_path))
        manifest = read_json(path)
        if not isinstance(manifest, dict) or manifest.get("schema") != ASSEMBLY_SCHEMA:
            raise AssemblyError(f"Assembly manifest schema must be {ASSEMBLY_SCHEMA}")
        inputs = manifest.get("inputs")
        if not isinstance(inputs, list) or not inputs:
            raise AssemblyError("Assembly manifest inputs must be a non-empty array")
        output: dict[str, list[dict[str, str]]] = defaultdict(list)
        handlers = {
            "level0_trace": self._level0,
            "backend_equivalence": self._backend,
            "grade_a_candidates": self._grade_a,
            "grade_b_nominal": self._grade_b,
            "resource_manifest": self._resource,
            "failures": self._failures,
            "controlled_soundness": self._controlled_soundness,
        }
        for entry in inputs:
            if not isinstance(entry, dict):
                raise AssemblyError("Every assembly input entry must be an object")
            kind = entry.get("kind")
            if kind not in handlers:
                raise AssemblyError(
                    f"Unknown assembly input kind {kind!r}; expected one of "
                    + ", ".join(INPUT_KINDS)
                )
            handlers[kind](entry, output)
        supplied_tables = set(output)
        # Empty failure input still means the failure table was supplied.
        for entry in inputs:
            supplied_tables.update(KIND_TABLES[str(entry["kind"])])
        # Some kinds conditionally omit tables with unavailable measurements.
        # They are nevertheless supplied and must be represented header-only
        # in replace mode, not as a fabricated zero-valued row.
        for table in supplied_tables:
            output.setdefault(table, [])
        return dict(output)

    def _validate_rows(
        self, assembled: Mapping[str, Sequence[Mapping[str, str]]]
    ) -> None:
        unexpected = sorted(set(assembled) - set(REQUIRED_TABLE_NAMES))
        if unexpected:
            raise AssemblyError(f"Unexpected output tables: {', '.join(unexpected)}")
        forbidden = sorted(set(assembled) & CERTIFICATE_TABLES)
        if forbidden:
            raise AssemblyError(
                "Non-certificate result assembler refuses certificate tables: "
                + ", ".join(forbidden)
            )
        for table, rows in assembled.items():
            schema = self.schemas[table]
            for row in rows:
                if tuple(row) != tuple(schema):
                    raise AssemblyError(f"Output row/header mismatch for {table}.csv")
                validate_row(table, row, self.run_id)

    @staticmethod
    def _csv_text(schema: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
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

    def write(
        self,
        assembled: Mapping[str, Sequence[Mapping[str, str]]],
        *,
        mode: str = "replace",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if mode not in ("replace", "append"):
            raise AssemblyError("write mode must be replace or append")
        self._validate_rows(assembled)
        final_rows: dict[str, list[dict[str, str]]] = {}
        for table in sorted(assembled):
            incoming = [dict(row) for row in assembled[table]]
            if mode == "append":
                existing = read_table(
                    self.run_dir, table, self.schemas[table], self.run_id
                )
                seen = {tuple(row[column] for column in self.schemas[table]) for row in existing}
                for row in incoming:
                    key = tuple(row[column] for column in self.schemas[table])
                    if key not in seen:
                        existing.append(row)
                        seen.add(key)
                incoming = existing
            final_rows[table] = incoming
        if not dry_run:
            contents = {
                resolve_inside(self.run_dir, "tables", f"{table}.csv"): self._csv_text(
                    self.schemas[table], rows
                )
                for table, rows in final_rows.items()
            }
            _atomic_write_bundle(contents)
        return {
            "schema": ASSEMBLY_SCHEMA,
            "run_id": self.run_id,
            "mode": mode,
            "dry_run": dry_run,
            "updated_tables": {
                table: len(rows) for table, rows in sorted(final_rows.items())
            },
            "certificate_tables_updated": [],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    assemble = subparsers.add_parser("assemble")
    assemble.add_argument("--work-dir", required=True)
    assemble.add_argument("--run-dir", required=True)
    assemble.add_argument("--manifest", required=True)
    assemble.add_argument("--mode", choices=("replace", "append"), default="replace")
    assemble.add_argument("--dry-run", action="store_true")
    subparsers.add_parser("print-contract")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "print-contract":
        print(json.dumps(INPUT_CONTRACT, indent=2, sort_keys=True))
        return 0
    try:
        assembler = ResultAssembler(args.work_dir, args.run_dir)
        assembled = assembler.assemble_manifest(args.manifest)
        result = assembler.write(assembled, mode=args.mode, dry_run=args.dry_run)
    except (OSError, ReportingContractError, AssemblyError) as exc:
        print(f"result_assembly failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
