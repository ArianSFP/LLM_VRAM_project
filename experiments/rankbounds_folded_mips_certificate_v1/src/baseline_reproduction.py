"""Fail-closed reproduction of the twelve signed-dual source baseline facts.

The implementation reads a hash-pinned allow-list of immutable aggregate
metadata and train/validation evidence.  It never opens a test-shard manifest,
tensor, target, final-logit file, or other test payload.  Test sequence names
and counts are read only from the two explicitly allowed aggregate metadata
files.

This module uses only the Python standard library.  It re-aggregates persisted
row-level evidence; it does not treat the source experiment's narrative report
or its older ten-fact baseline artifact as scientific input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


RUN_ID = "baseline_reproduction"
SCHEMA = "rankbounds-folded-mips-baseline-v1"
SOURCE_BRANCH = "agent/rankbounds-signed-dual-atlas-v1"
SOURCE_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_CAPTURE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"

SOURCE_EXPERIMENT_RELATIVE = Path("experiments/rankbounds_signed_dual_atlas_v1")
TRACE_EXPERIMENT_RELATIVE = Path("experiments/rankbounds_token_certification_v1")


class BaselineFailure(RuntimeError):
    """A fail-closed input, schema, arithmetic, or reproduction failure."""

    def __init__(self, code: str, message: str, details: Any | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


def require(
    condition: bool,
    code: str,
    message: str,
    details: Any | None = None,
) -> None:
    if not condition:
        raise BaselineFailure(code, message, details)


@dataclass(frozen=True)
class EvidenceSpec:
    root: str
    relative_path: str
    sha256: str
    kind: str


# No source report or precomputed source baseline summary is used.  These are
# the smallest persisted row-level inputs that independently reproduce the
# requested facts.  The only TRACE_SOURCE_DIR reads are the two aggregate
# metadata JSON files listed first.
EVIDENCE_SPECS: Mapping[str, EvidenceSpec] = {
    "trace_split_manifest": EvidenceSpec(
        "trace",
        "corpus/split_manifest.json",
        "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f",
        "json",
    ),
    "trace_capture_set": EvidenceSpec(
        "trace",
        "traces/pilot_128_q8_contract_20260730/capture_set.json",
        TRACE_CAPTURE_SHA256,
        "json",
    ),
    "model_verification": EvidenceSpec(
        "source",
        "provenance/model_verification.json",
        "9efe0776322294e2a3f99792e4a8601ba6cb6568e550eaa30eb4518190a123b4",
        "json",
    ),
    "source_split_manifest": EvidenceSpec(
        "source",
        "config/split_manifest.json",
        "4846b991603874b77ed98c0d7e2e406f78e3baff7f0ad6b9b17f8b98c46dcfa9",
        "json",
    ),
    "frozen_operating_point": EvidenceSpec(
        "source",
        "config/frozen_operating_point.json",
        "dd5bbeb18e88381883a3256be9682c097bac3b0c45e51aec4481060ae0c3beb9",
        "json",
    ),
    "implementation_freeze": EvidenceSpec(
        "source",
        "provenance/implementation_freeze.json",
        "d0f6ad778f0dbbf56078bbb08ac26b4c8d8fe708f27853f69b8e957940bccbe2",
        "json",
    ),
    "folded_audit": EvidenceSpec(
        "source",
        "runs/folded_head/tables/rmsnorm_cancellation_audit.csv",
        "379388dc42425e61e90bb654e93905b1ca2fdc49631986aa4d589a2def60c009",
        "csv",
    ),
    "dual_first_clear": EvidenceSpec(
        "source",
        "runs/dual_pilot_k8/tables/dual_precision_first_clear.csv",
        "3170e00fd73940068a6cd95e717650c9d09116a5fd2b9d957dc6275a3adea030",
        "csv",
    ),
    "dual_progressive": EvidenceSpec(
        "source",
        "runs/dual_pilot_k8/tables/progressive_dual_precision.csv",
        "5ef5ac9a5122ef2a03bdc283405627990c307e541570482d896a145480ab42ec",
        "csv",
    ),
    "exact_pair_margins": EvidenceSpec(
        "source",
        "runs/dual_pilot_k8/tables/exact_pair_margins.csv",
        "6b2845e3d45b2b29ac739415ab05722fec0a255adabb119a9030206d6f6ddc18",
        "csv",
    ),
    "direct_difference_audit": EvidenceSpec(
        "source",
        "runs/dual_pilot_k8/tables/direct_difference_audit.csv",
        "cb98e406505e74f6a9f3536a206be0227d918e39835c7748ca53d9c1a707abf0",
        "csv",
    ),
    "atlas_results": EvidenceSpec(
        "source",
        "runs/proof_atlas/tables/proof_atlas_results.csv",
        "f982dd53f780336d8f34d797e5e962d88e90cdafbf02ecefec2acb7ea77e19dc",
        "csv",
    ),
    "tree_results": EvidenceSpec(
        "source",
        "runs/vocabulary_tree/tables/vocabulary_tree_results.csv",
        "248217524c079df5d484dd54acecad2187fabc7babace597e0a33948b2f889b6",
        "csv",
    ),
    "tree_page_reads": EvidenceSpec(
        "source",
        "runs/vocabulary_tree/tables/vocabulary_tree_page_reads.csv",
        "77f1a69f3abbb498012138253291d13140cbf21fd9cea66f5e8d6e3cb09b78ba",
        "csv",
    ),
    "surviving_competitors": EvidenceSpec(
        "source",
        "runs/vocabulary_tree/tables/surviving_competitors.csv",
        "9554621d2d63f81d579f45f034bcb7d27a1c03e907345c656efa1d57acfe31c7",
        "csv",
    ),
    "combined_soundness": EvidenceSpec(
        "source",
        "runs/combined_cascade/tables/soundness_audit.csv",
        "c8dbca4d2d35c7af2550b0f40ad3bfe82b838aad172d794181d3515b2ca0bdee",
        "csv",
    ),
    "combined_cascade": EvidenceSpec(
        "source",
        "runs/combined_cascade/tables/repair_cascade.csv",
        "77e251522b705accbfed080cb3537e78f30263e56a953e9170b640662f1f7b19",
        "csv",
    ),
    "final_soundness": EvidenceSpec(
        "source",
        "runs/final_report/tables/soundness_audit.csv",
        "b94d171fa77d280400fdc9b26ba9bc536b391c4083cc764aae2f0eb05ad42075",
        "csv",
    ),
    "final_summary": EvidenceSpec(
        "source",
        "runs/final_report/summary.json",
        "f252bb4b552132386b521d1ffdb80e97a54a305ac22a4b38253cae5ceb5e0f35",
        "json",
    ),
}

ALLOWED_TRACE_METADATA_PATHS = {
    spec.relative_path for spec in EVIDENCE_SPECS.values() if spec.root == "trace"
}

REQUIRED_COLUMNS: Mapping[str, set[str]] = {
    "folded_audit": {
        "split",
        "sequence_id",
        "token_position",
        "model_sha256",
        "denominator_finite_positive",
        "full_rmsnorm_head_argmax",
        "folded_head_argmax",
        "high2_centered_shadow_argmax",
        "argmax_match",
        "test_shard_opened",
        "passed",
    },
    "dual_first_clear": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "precision_stage",
        "runtime_bytes",
        "containment_status",
        "k_competitors",
        "candidate_correct_continuous",
        "topk_progressive_clear",
        "full_vocabulary_status",
        "false_certificate",
        "test_opened",
    },
    "dual_progressive": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "stage_center",
        "stage_radius",
        "stage_lower",
        "exact_margin_lower",
        "containment_status",
        "containment_failure",
        "false_certificate",
    },
    "exact_pair_margins": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "exact_margin_lower",
        "exact_margin_upper",
        "nominal_margin",
        "nominal_margin_contained",
        "containment_status",
        "false_certificate",
    },
    "direct_difference_audit": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "containment_status",
        "direct_separate_intervals_overlap",
    },
    "atlas_results": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "retrieval_hit",
        "point_contained",
        "interval_contained",
        "cell_valid",
        "certified",
        "false_cell_retrieval",
        "failure_reason",
        "test_opened",
    },
    "tree_results": {
        "split",
        "token_key",
        "sequence_id",
        "token_position",
        "candidate_id",
        "total_vocabulary_rows",
        "total_competitors",
        "visited_nodes",
        "nodes_eliminated",
        "surviving_competitors",
        "candidate_nominal_contained",
        "direct_residual_tail_contained",
        "all_competitors_accounted",
        "complete_vocabulary_covered",
        "full_vocabulary_elimination_status",
        "certificate",
        "grade_b2_claim",
        "logical_pages_4k",
        "test_opened",
    },
    "tree_page_reads": {
        "token_key",
        "candidate_id",
        "tree_node_records_read",
        "total_logical_pages_4k",
        "page_size_bytes",
        "test_opened",
    },
    "surviving_competitors": {
        "token_key",
        "candidate_id",
        "competitor_count",
        "competitor_ranges",
        "leaf_node_id",
        "exact_D_generated",
        "test_opened",
    },
    "combined_soundness": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "all_prerequisites_pass",
        "signed_block_pair_contained",
        "atlas_certificate_contained",
        "vocabulary_all_competitors_accounted",
        "grade_b2_only_if_tree_certified",
        "containment_failure",
        "false_certificate",
        "test_opened",
    },
    "combined_cascade": {
        "split",
        "sequence",
        "token_position",
        "model_sha",
        "candidate_correct_continuous",
        "tree_visited_nodes",
        "tree_surviving_competitors",
        "tree_full_vocabulary_certificate",
        "false_certificate",
        "containment_failure",
        "test_opened",
    },
    "final_soundness": {
        "record_status",
        "source_artifact",
        "failure_count",
        "metric",
        "test_opened_status",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any, *, pretty: bool = True) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        indent=2 if pretty else None,
        sort_keys=True,
        separators=None if pretty else (",", ":"),
    ) + ("\n" if pretty else "")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_bool(value: Any, *, field: str) -> bool:
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise BaselineFailure(
        "invalid_boolean",
        f"{field} is not an exact True/False value",
        {"field": field, "value": value},
    )


def parse_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise BaselineFailure(
            "invalid_integer",
            f"{field} is Boolean rather than integer",
            {"field": field, "value": value},
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure(
            "invalid_integer",
            f"{field} is not an integer",
            {"field": field, "value": value},
        ) from exc
    if isinstance(value, str):
        require(
            str(parsed) == value,
            "noncanonical_integer",
            f"{field} is not a canonical integer",
            {"field": field, "value": value},
        )
    return parsed


def parse_optional_int(value: Any, *, field: str) -> int | None:
    if value == "" or value is None:
        return None
    return parse_int(value, field=field)


def parse_float(value: Any, *, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure(
            "invalid_float",
            f"{field} is not a float",
            {"field": field, "value": value},
        ) from exc
    require(
        math.isfinite(parsed),
        "nonfinite_float",
        f"{field} is non-finite",
        {"field": field, "value": value},
    )
    return parsed


def linear_quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    require(bool(ordered), "empty_quantile", "cannot quantify an empty input")
    require(0.0 <= q <= 1.0, "invalid_quantile", "q must be in [0,1]", {"q": q})
    require(
        all(math.isfinite(value) for value in ordered),
        "nonfinite_quantile_input",
        "quantile input contains a non-finite value",
    )
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def median(values: Iterable[float]) -> float:
    return linear_quantile(values, 0.5)


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_work_dir(repo_root: Path, work_dir: Path) -> None:
    repo = repo_root.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    expected_parent = (repo / "experiments").resolve(strict=True)
    require(
        is_relative_to(work, expected_parent),
        "work_dir_outside_experiments",
        "work directory is outside the repository experiments directory",
        {"work_dir": str(work), "expected_parent": str(expected_parent)},
    )
    require(
        work.name == "rankbounds_folded_mips_certificate_v1",
        "unexpected_work_dir",
        "refusing to write to an unexpected experiment directory",
        {"work_dir": str(work)},
    )


def load_pinned_evidence(
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    repo = repo_root.resolve(strict=True)
    roots = {
        "source": (repo / SOURCE_EXPERIMENT_RELATIVE).resolve(strict=True),
        "trace": (repo / TRACE_EXPERIMENT_RELATIVE).resolve(strict=True),
    }
    loaded: dict[str, Any] = {}
    inventory: dict[str, dict[str, Any]] = {}

    for name, spec in EVIDENCE_SPECS.items():
        require(
            spec.root in roots,
            "invalid_evidence_root",
            f"unknown evidence root for {name}",
        )
        if spec.root == "trace":
            require(
                spec.relative_path in ALLOWED_TRACE_METADATA_PATHS,
                "test_payload_allowlist_violation",
                "TRACE_SOURCE_DIR access is not one of the aggregate metadata files",
                {"name": name, "relative_path": spec.relative_path},
            )
        root = roots[spec.root]
        path = (root / Path(spec.relative_path)).resolve(strict=True)
        require(
            is_relative_to(path, root),
            "evidence_path_escape",
            f"evidence path escapes its immutable root: {name}",
            {"path": str(path), "root": str(root)},
        )
        require(path.is_file(), "missing_evidence", f"evidence is not a file: {path}")
        data = path.read_bytes()
        observed_sha = sha256_bytes(data)
        require(
            observed_sha == spec.sha256,
            "evidence_hash_mismatch",
            f"SHA-256 mismatch for {name}",
            {
                "path": str(path),
                "expected": spec.sha256,
                "observed": observed_sha,
            },
        )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BaselineFailure(
                "evidence_decode_failure",
                f"{name} is not valid UTF-8",
                {"path": str(path)},
            ) from exc
        if spec.kind == "json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise BaselineFailure(
                    "evidence_json_failure",
                    f"{name} is invalid JSON",
                    {"path": str(path), "error": str(exc)},
                ) from exc
            header: list[str] | None = None
        elif spec.kind == "csv":
            reader = csv.DictReader(io.StringIO(text, newline=""))
            require(
                reader.fieldnames is not None,
                "missing_csv_header",
                f"{name} has no CSV header",
            )
            header = list(reader.fieldnames)
            require(
                len(header) == len(set(header)),
                "duplicate_csv_column",
                f"{name} has duplicate CSV columns",
                {"header": header},
            )
            required = REQUIRED_COLUMNS.get(name, set())
            missing = sorted(required - set(header))
            require(
                not missing,
                "missing_csv_columns",
                f"{name} is missing required columns",
                {"missing": missing, "header": header},
            )
            parsed = list(reader)
            require(
                all(None not in row for row in parsed),
                "csv_extra_fields",
                f"{name} has rows with extra fields",
            )
        else:
            raise BaselineFailure(
                "invalid_evidence_kind",
                f"unsupported evidence kind for {name}",
                {"kind": spec.kind},
            )
        loaded[name] = parsed
        inventory[name] = {
            "root": spec.root,
            "relative_path": spec.relative_path,
            "absolute_path": str(path),
            "sha256_expected": spec.sha256,
            "sha256_observed": observed_sha,
            "bytes": len(data),
            "kind": spec.kind,
            "csv_columns": header,
            "row_count": len(parsed) if isinstance(parsed, list) else None,
            "access_class": (
                "aggregate_test_metadata_only" if spec.root == "trace" else "source_evidence"
            ),
        }
    return loaded, inventory


def require_unique(
    rows: Sequence[Mapping[str, str]],
    columns: Sequence[str],
    *,
    label: str,
) -> None:
    keys = [tuple(row[column] for column in columns) for row in rows]
    require(
        len(keys) == len(set(keys)),
        "duplicate_token_rows",
        f"{label} contains duplicate keys",
        {"columns": list(columns), "rows": len(rows), "unique": len(set(keys))},
    )


def require_model_sha(rows: Sequence[Mapping[str, str]], column: str, label: str) -> None:
    bad = sorted({row[column] for row in rows if row[column] != MODEL_SHA256})
    require(
        not bad,
        "model_sha_mismatch",
        f"{label} contains unexpected model hashes",
        {"unexpected": bad},
    )


def exact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def make_fact(
    fact_id: int,
    metric: str,
    expected: Any,
    observed: Any,
    evidence: Sequence[str],
    *,
    reproduction_kind: str,
    evidence_grade: str = "provenance_or_source_reproduction",
    full_vocabulary_status: str = "not_applicable",
    containment_status: str = "not_applicable",
    note: str = "",
) -> dict[str, Any]:
    require(
        observed == expected,
        "baseline_fact_mismatch",
        f"fact {fact_id} did not reproduce: {metric}",
        {"expected": expected, "observed": observed},
    )
    return {
        "fact_id": fact_id,
        "metric": metric,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "evidence": list(evidence),
        "reproduction_kind": reproduction_kind,
        "evidence_grade": evidence_grade,
        "full_vocabulary_status": full_vocabulary_status,
        "containment_status": containment_status,
        "note": note,
    }


def validate_model_manifest(model: Mapping[str, Any]) -> dict[str, Any]:
    require(model.get("status") == "verified", "model_not_verified", "model status is not verified")
    require(
        model.get("sha256_expected") == MODEL_SHA256,
        "model_expected_sha_mismatch",
        "model manifest expected SHA differs",
    )
    require(
        model.get("sha256_observed") == MODEL_SHA256,
        "model_observed_sha_mismatch",
        "model manifest observed SHA differs",
    )
    require(model.get("sha256_match") is True, "model_sha_not_matched", "model SHA match is false")
    geometry = model.get("geometry")
    require(isinstance(geometry, dict), "model_geometry_missing", "model geometry is missing")
    expected_geometry = {
        "transformer_layers": 40,
        "routed_experts_per_layer": 256,
        "selected_experts_per_token": 8,
        "residual_width": 2048,
        "expert_intermediate_width": 512,
        "vocabulary_rows": 248320,
        "final_layer_down_shape_per_expert": [2048, 512],
        "output_head_shape": [248320, 2048],
    }
    observed = {key: geometry.get(key) for key in expected_geometry}
    require(
        observed == expected_geometry,
        "model_geometry_mismatch",
        "model geometry does not match the frozen contract",
        {"expected": expected_geometry, "observed": observed},
    )
    return {
        "status": "verified_from_hash_pinned_manifest",
        "model_sha256": MODEL_SHA256,
        "manifest_sha_match": True,
        "geometry": observed,
    }


def aggregate_baseline(
    evidence: Mapping[str, Any],
    *,
    source_commit: str,
) -> dict[str, Any]:
    require(
        source_commit == SOURCE_COMMIT,
        "source_commit_mismatch",
        "resolved source commit differs from the frozen checkpoint",
        {"expected": SOURCE_COMMIT, "observed": source_commit},
    )

    model_check = validate_model_manifest(evidence["model_verification"])
    split_manifest = evidence["trace_split_manifest"]
    capture_set = evidence["trace_capture_set"]
    source_split = evidence["source_split_manifest"]
    frozen = evidence["frozen_operating_point"]
    implementation_freeze = evidence["implementation_freeze"]

    require(
        capture_set.get("split_manifest_sha256")
        == EVIDENCE_SPECS["trace_split_manifest"].sha256,
        "capture_split_hash_mismatch",
        "capture-set split-manifest hash does not match the pinned split manifest",
    )
    require(
        capture_set.get("model_sha256") == MODEL_SHA256,
        "capture_model_hash_mismatch",
        "capture-set model SHA differs",
    )
    require(
        capture_set.get("committed_positions_observed") == 128,
        "capture_position_count_mismatch",
        "capture set does not contain 128 observed positions",
    )

    parts = capture_set.get("immutable_parts")
    require(isinstance(parts, list), "capture_parts_missing", "immutable_parts is not a list")
    split_expectations = {
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test": {"sequences": 4, "positions": 32},
    }
    corpus_observed: dict[str, Any] = {"total_sequences": len(parts)}
    all_ids: list[str] = []
    split_ids: dict[str, set[str]] = {}
    total_positions = 0
    for split, expected in split_expectations.items():
        rows = [part for part in parts if part.get("split") == split]
        ids = [str(part.get("sequence_id")) for part in rows]
        positions = sum(
            parse_int(part.get("committed_token_count"), field="committed_token_count")
            for part in rows
        )
        require(
            all(part.get("run_status") == "complete" for part in rows),
            "capture_part_incomplete",
            f"{split} contains an incomplete capture part",
        )
        require(
            all(
                parse_int(part.get("committed_token_count"), field="committed_token_count")
                == 8
                for part in rows
            ),
            "capture_part_position_mismatch",
            f"{split} contains a part with other than eight positions",
        )
        manifest_ids = set(split_manifest["splits"][split]["sequence_ids"])
        require(
            set(ids) == manifest_ids,
            "split_id_mismatch",
            f"{split} capture IDs differ from the split manifest",
            {"capture": sorted(ids), "manifest": sorted(manifest_ids)},
        )
        require(
            len(rows) == expected["sequences"] and positions == expected["positions"],
            "split_count_mismatch",
            f"{split} counts differ",
            {
                "expected": expected,
                "observed": {"sequences": len(rows), "positions": positions},
            },
        )
        split_ids[split] = set(ids)
        all_ids.extend(ids)
        total_positions += positions
        corpus_observed[split] = {"sequences": len(rows), "positions": positions}
    corpus_observed["total_positions"] = total_positions

    corpus_expected = {
        "test": {"positions": 32, "sequences": 4},
        "total_positions": 128,
        "total_sequences": 16,
        "train": {"positions": 64, "sequences": 8},
        "validation": {"positions": 32, "sequences": 4},
    }
    fact1 = make_fact(
        1,
        "corpus_counts",
        corpus_expected,
        corpus_observed,
        ["trace_split_manifest", "trace_capture_set"],
        reproduction_kind="authenticated_metadata_reaggregation",
    )

    overlap = (
        len(split_ids["train"] & split_ids["validation"])
        + len(split_ids["train"] & split_ids["test"])
        + len(split_ids["validation"] & split_ids["test"])
    )
    isolation_observed = {
        "cross_split_overlap": overlap,
        "sequence_ids_total": len(all_ids),
        "sequence_ids_unique": len(set(all_ids)),
        "split_unit": split_manifest["isolation_contract"]["split_unit"],
        "whole_sequence_split": bool(capture_set["whole_sequence_split_isolation"]),
    }
    isolation_expected = {
        "cross_split_overlap": 0,
        "sequence_ids_total": 16,
        "sequence_ids_unique": 16,
        "split_unit": "whole sequence",
        "whole_sequence_split": True,
    }
    fact2 = make_fact(
        2,
        "whole_sequence_split_isolation",
        isolation_expected,
        isolation_observed,
        ["trace_split_manifest", "trace_capture_set"],
        reproduction_kind="authenticated_metadata_reaggregation",
    )

    folded: list[dict[str, str]] = evidence["folded_audit"]
    first_clear: list[dict[str, str]] = evidence["dual_first_clear"]
    progressive: list[dict[str, str]] = evidence["dual_progressive"]
    exact_pairs: list[dict[str, str]] = evidence["exact_pair_margins"]
    direct_difference: list[dict[str, str]] = evidence["direct_difference_audit"]
    atlas: list[dict[str, str]] = evidence["atlas_results"]
    tree: list[dict[str, str]] = evidence["tree_results"]
    tree_pages: list[dict[str, str]] = evidence["tree_page_reads"]
    survivors: list[dict[str, str]] = evidence["surviving_competitors"]
    combined_soundness: list[dict[str, str]] = evidence["combined_soundness"]
    cascade: list[dict[str, str]] = evidence["combined_cascade"]
    final_soundness: list[dict[str, str]] = evidence["final_soundness"]
    final_summary: Mapping[str, Any] = evidence["final_summary"]

    require_model_sha(folded, "model_sha256", "folded audit")
    for label, rows in (
        ("direct-D first clear", first_clear),
        ("direct-D progression", progressive),
        ("exact pair margins", exact_pairs),
        ("direct-difference audit", direct_difference),
        ("atlas results", atlas),
        ("combined soundness", combined_soundness),
        ("combined cascade", cascade),
    ):
        require_model_sha(rows, "model_sha", label)

    # Test payload access is prohibited.  The two trace reads above were
    # aggregate metadata; all scientific tables must exclude test rows.
    csv_groups: list[tuple[str, list[dict[str, str]], str | None]] = [
        ("folded_audit", folded, "test_shard_opened"),
        ("dual_first_clear", first_clear, "test_opened"),
        ("atlas_results", atlas, "test_opened"),
        ("tree_results", tree, "test_opened"),
        ("tree_page_reads", tree_pages, "test_opened"),
        ("surviving_competitors", survivors, "test_opened"),
        ("combined_soundness", combined_soundness, "test_opened"),
        ("combined_cascade", cascade, "test_opened"),
    ]
    opened_flags = 0
    test_scientific_rows = 0
    for label, rows, flag in csv_groups:
        if flag:
            opened_flags += sum(parse_bool(row[flag], field=f"{label}.{flag}") for row in rows)
        if rows and "split" in rows[0]:
            test_scientific_rows += sum(row["split"] == "test" for row in rows)
    final_opened_status = sum(row["test_opened_status"].lower() != "false" for row in final_soundness)
    test_status_observed = {
        "baseline_test_payload_files_read": 0,
        "csv_test_opened_true": opened_flags,
        "historical_access_evidence": "provenance_attested_not_historically_provable",
        "implementation_freeze_test_opened": bool(implementation_freeze["test_opened"]),
        "new_scientific_test_rows_read": test_scientific_rows,
        "source_frozen_operating_point_test_opened": bool(frozen["test_opened"]),
        "source_split_test_opened": bool(source_split["new_method_test_opened"]),
        "summary_test_opened_nonfalse_rows": final_opened_status,
        "trace_source_reads": sorted(ALLOWED_TRACE_METADATA_PATHS),
    }
    test_status_expected = {
        "baseline_test_payload_files_read": 0,
        "csv_test_opened_true": 0,
        "historical_access_evidence": "provenance_attested_not_historically_provable",
        "implementation_freeze_test_opened": False,
        "new_scientific_test_rows_read": 0,
        "source_frozen_operating_point_test_opened": False,
        "source_split_test_opened": False,
        "summary_test_opened_nonfalse_rows": 0,
        "trace_source_reads": [
            "corpus/split_manifest.json",
            "traces/pilot_128_q8_contract_20260730/capture_set.json",
        ],
    }
    require(frozen["test_authorized"] is False, "test_authorized", "source test was authorized")
    require(frozen["frozen"] is False, "source_test_frozen", "source unexpectedly froze a test point")
    fact3 = make_fact(
        3,
        "new_method_test_unopened",
        test_status_expected,
        test_status_observed,
        [
            "trace_split_manifest",
            "trace_capture_set",
            "source_split_manifest",
            "frozen_operating_point",
            "implementation_freeze",
            "all_scientific_csv_test_flags",
        ],
        reproduction_kind="access_allowlist_plus_provenance_attestation",
        note=(
            "The reproduction proves its own zero test-payload reads and audits "
            "persisted source flags; historical non-access remains an attestation."
        ),
    )

    folded_tv = [row for row in folded if row["split"] in {"train", "validation"}]
    require_unique(
        folded_tv,
        ("split", "sequence_id", "token_position"),
        label="folded train/validation audit",
    )
    identity_matches = sum(
        parse_bool(row["argmax_match"], field="folded.argargmax_match")
        and parse_int(row["full_rmsnorm_head_argmax"], field="full_rmsnorm_head_argmax")
        == parse_int(row["folded_head_argmax"], field="folded_head_argmax")
        for row in folded_tv
    )
    folded_observed = {
        "finite_positive_denominators": sum(
            parse_bool(row["denominator_finite_positive"], field="denominator_finite_positive")
            for row in folded_tv
        ),
        "identity_matches": identity_matches,
        "passed_rows": sum(parse_bool(row["passed"], field="folded.passed") for row in folded_tv),
        "tokens": len(folded_tv),
        "train": sum(row["split"] == "train" for row in folded_tv),
        "validation": sum(row["split"] == "validation" for row in folded_tv),
    }
    folded_expected = {
        "finite_positive_denominators": 96,
        "identity_matches": 96,
        "passed_rows": 96,
        "tokens": 96,
        "train": 64,
        "validation": 32,
    }
    fact4 = make_fact(
        4,
        "continuous_folded_head_identity",
        folded_expected,
        folded_observed,
        ["folded_audit"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B_nominal_continuous_full_vocabulary_identity",
        full_vocabulary_status="continuous_full_vocabulary_argmax_identity",
    )

    folded_val = [row for row in folded_tv if row["split"] == "validation"]
    candidate_agreement = sum(
        parse_int(row["high2_centered_shadow_argmax"], field="high2_centered_shadow_argmax")
        == parse_int(row["full_rmsnorm_head_argmax"], field="full_rmsnorm_head_argmax")
        for row in folded_val
    )
    fact5 = make_fact(
        5,
        "rank_zero_shadow_candidate_agreement_validation",
        {"agreed": 31, "tokens": 32},
        {"agreed": candidate_agreement, "tokens": len(folded_val)},
        ["folded_audit"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_A_empirical_shadow_agreement",
        full_vocabulary_status="candidate_only_not_certificate",
    )

    k8 = [
        row
        for row in first_clear
        if row["split"] == "validation"
        and parse_int(row["k_competitors"], field="k_competitors") == 8
    ]
    require_unique(
        k8,
        ("split", "sequence", "token_position", "k_competitors"),
        label="validation K=8 first-clear rows",
    )
    require(
        all(row["containment_status"] == "contained" for row in k8),
        "k8_not_contained",
        "a K=8 validation row is not contained",
    )
    clear4 = 0
    clear6 = 0
    stage_distribution: dict[str, int] = {}
    for row in k8:
        clear = parse_bool(row["topk_progressive_clear"], field="topk_progressive_clear")
        stage = parse_optional_int(row["precision_stage"], field="precision_stage")
        stage_key = "unresolved" if stage is None else str(stage)
        stage_distribution[stage_key] = stage_distribution.get(stage_key, 0) + 1
        clear4 += int(clear and stage is not None and stage <= 4)
        clear6 += int(clear and stage is not None and stage <= 6)
    direct_d_observed = {
        "by_6bit_clears": clear6,
        "candidate_correct": sum(
            parse_bool(row["candidate_correct_continuous"], field="candidate_correct_continuous")
            for row in k8
        ),
        "four_bit_clears": clear4,
        "stage_distribution": dict(sorted(stage_distribution.items())),
        "tokens": len(k8),
    }
    direct_d_expected = {
        "by_6bit_clears": 31,
        "candidate_correct": 31,
        "four_bit_clears": 26,
        "stage_distribution": {"4": 26, "6": 5, "unresolved": 1},
        "tokens": 32,
    }
    fact6 = make_fact(
        6,
        "direct_D_scoped_K8_precision_clearance",
        direct_d_expected,
        direct_d_observed,
        ["dual_first_clear"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B_nominal_geometry_or_oracle",
        full_vocabulary_status="incomplete_top8_not_certificate",
        containment_status="contained_scoped_pairs",
    )

    runtime_bytes = [parse_int(row["runtime_bytes"], field="runtime_bytes") for row in k8]
    payload_observed = {
        "maximum_bytes": max(runtime_bytes),
        "median_bytes": median(runtime_bytes),
        "median_kib": median(runtime_bytes) / 1024.0,
        "minimum_bytes": min(runtime_bytes),
        "p95_bytes_linear": linear_quantile(runtime_bytes, 0.95),
        "p95_kib_linear": linear_quantile(runtime_bytes, 0.95) / 1024.0,
        "runtime_byte_distribution": {
            str(value): runtime_bytes.count(value) for value in sorted(set(runtime_bytes))
        },
        "tokens": len(runtime_bytes),
    }
    payload_expected = {
        "maximum_bytes": 100864,
        "median_bytes": 36864.0,
        "median_kib": 36.0,
        "minimum_bytes": 36864,
        "p95_bytes_linear": 39936.0,
        "p95_kib_linear": 39.0,
        "runtime_byte_distribution": {"100864": 1, "36864": 26, "39936": 5},
        "tokens": 32,
    }
    fact7 = make_fact(
        7,
        "direct_D_K8_logical_payload",
        payload_expected,
        payload_observed,
        ["dual_first_clear"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B_nominal_geometry_or_oracle",
        full_vocabulary_status="incomplete_top8_not_certificate",
    )

    atlas_val = [row for row in atlas if row["split"] == "validation"]
    require_unique(
        atlas_val,
        ("split", "sequence", "token_position"),
        label="atlas validation rows",
    )
    atlas_observed = {
        "certificates": sum(parse_bool(row["certified"], field="atlas.certified") for row in atlas_val),
        "false_cell_retrievals_failed_closed": sum(
            parse_bool(row["false_cell_retrieval"], field="false_cell_retrieval")
            and not parse_bool(row["certified"], field="atlas.certified")
            for row in atlas_val
        ),
        "retrieval_hits": sum(
            parse_bool(row["retrieval_hit"], field="atlas.retrieval_hit") for row in atlas_val
        ),
        "tokens": len(atlas_val),
    }
    atlas_expected = {
        "certificates": 0,
        "false_cell_retrievals_failed_closed": 32,
        "retrieval_hits": 0,
        "tokens": 32,
    }
    require(
        all(row["failure_reason"] == "route_or_candidate_mismatch" for row in atlas_val),
        "atlas_failure_reason_mismatch",
        "atlas wrong proposals did not all fail for route/candidate mismatch",
    )
    fact8 = make_fact(
        8,
        "exact_route_proof_atlas_validation",
        atlas_expected,
        atlas_observed,
        ["atlas_results"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B_nominal_geometry_or_oracle",
        full_vocabulary_status="incomplete_top8_cells_only",
        containment_status="wrong_proposals_failed_closed",
    )

    tree_val = [row for row in tree if row["split"] == "validation"]
    require_unique(
        tree_val,
        ("split", "sequence_id", "token_position"),
        label="tree validation rows",
    )
    require_unique(tree_pages, ("token_key", "candidate_id"), label="tree page rows")
    require(
        {row["token_key"] for row in tree_val} == {row["token_key"] for row in tree_pages},
        "tree_page_token_mismatch",
        "tree result and page-read token keys differ",
    )
    survivor_total = sum(
        parse_int(row["competitor_count"], field="competitor_count") for row in survivors
    )
    page_values = [
        parse_int(row["total_logical_pages_4k"], field="total_logical_pages_4k")
        for row in tree_pages
    ]
    page_size_values = {
        parse_int(row["page_size_bytes"], field="page_size_bytes") for row in tree_pages
    }
    require(page_size_values == {4096}, "tree_page_size_mismatch", "tree page size is not 4096")
    page_median = median(page_values)
    tree_observed = {
        "all_competitors_accounted_rows": sum(
            parse_bool(row["all_competitors_accounted"], field="all_competitors_accounted")
            for row in tree_val
        ),
        "certificates": sum(parse_bool(row["certificate"], field="tree.certificate") for row in tree_val),
        "every_token_survivors_248319": sum(
            parse_int(row["surviving_competitors"], field="surviving_competitors") == 248319
            for row in tree_val
        ),
        "every_token_visited_nodes_1939": sum(
            parse_int(row["visited_nodes"], field="visited_nodes") == 1939 for row in tree_val
        ),
        "median_logical_bytes": int(page_median * 4096),
        "median_logical_mib": page_median * 4096 / (2**20),
        "median_logical_pages_4k": page_median,
        "survivor_range_rows": len(survivors),
        "survivor_range_total": survivor_total,
        "tokens": len(tree_val),
    }
    tree_expected = {
        "all_competitors_accounted_rows": 32,
        "certificates": 0,
        "every_token_survivors_248319": 32,
        "every_token_visited_nodes_1939": 32,
        "median_logical_bytes": 592142336,
        "median_logical_mib": 564.7109375,
        "median_logical_pages_4k": 144566.0,
        "survivor_range_rows": 31040,
        "survivor_range_total": 7946208,
        "tokens": 32,
    }
    require(
        all(parse_int(row["total_vocabulary_rows"], field="total_vocabulary_rows") == 248320 for row in tree_val),
        "tree_vocabulary_size_mismatch",
        "tree result has a non-248320 vocabulary size",
    )
    require(
        all(parse_int(row["total_competitors"], field="total_competitors") == 248319 for row in tree_val),
        "tree_competitor_count_mismatch",
        "tree result has a non-248319 competitor count",
    )
    require(
        all(parse_int(row["nodes_eliminated"], field="nodes_eliminated") == 0 for row in tree_val),
        "tree_eliminated_nodes",
        "the source tree unexpectedly eliminated a node",
    )
    require(
        all(not parse_bool(row["complete_vocabulary_covered"], field="complete_vocabulary_covered") for row in tree_val),
        "tree_coverage_status_changed",
        "source incomplete-status semantics changed",
    )
    require(
        all(row["full_vocabulary_elimination_status"] == "incomplete" for row in tree_val),
        "tree_status_changed",
        "tree rows are not all incomplete",
    )
    fact9 = make_fact(
        9,
        "full_vocabulary_tree_validation",
        tree_expected,
        tree_observed,
        ["tree_results", "tree_page_reads", "surviving_competitors"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B_nominal_geometry_or_oracle",
        full_vocabulary_status="all_competitors_accounted_but_unresolved",
        containment_status="contained_but_no_elimination",
        note=(
            "Every competitor was accounted as a survivor.  The source field "
            "complete_vocabulary_covered remains false because no complete "
            "certificate was established."
        ),
    )

    progressive_failures = sum(
        parse_bool(row["containment_failure"], field="progressive.containment_failure")
        for row in progressive
    )
    exact_pair_not_contained = sum(
        not parse_bool(row["nominal_margin_contained"], field="nominal_margin_contained")
        for row in exact_pairs
    )
    direct_difference_not_overlap = sum(
        not parse_bool(
            row["direct_separate_intervals_overlap"],
            field="direct_separate_intervals_overlap",
        )
        for row in direct_difference
    )
    tree_containment_failures = sum(
        not (
            parse_bool(row["candidate_nominal_contained"], field="candidate_nominal_contained")
            and parse_bool(
                row["direct_residual_tail_contained"],
                field="direct_residual_tail_contained",
            )
            and parse_bool(row["all_competitors_accounted"], field="all_competitors_accounted")
        )
        for row in tree_val
    )
    combined_containment_failures = sum(
        parse_bool(row["containment_failure"], field="combined.containment_failure")
        for row in combined_soundness
    )
    final_report_failure_sum = sum(
        parse_int(row["failure_count"], field="failure_count") for row in final_soundness
    )
    require(
        all(row["containment_status"] == "contained" for row in progressive),
        "progressive_status_not_contained",
        "progressive table contains a non-contained status",
    )
    require(
        all(row["containment_status"] == "contained" for row in exact_pairs),
        "exact_pair_status_not_contained",
        "exact-pair table contains a non-contained status",
    )
    require(
        all(row["containment_status"] == "contained" for row in direct_difference),
        "direct_difference_status_not_contained",
        "direct-difference table contains a non-contained status",
    )
    require(
        all(parse_bool(row["all_prerequisites_pass"], field="all_prerequisites_pass") for row in combined_soundness),
        "combined_prerequisite_failure",
        "combined soundness has a failed prerequisite",
    )
    containment_observed = {
        "combined_audit_failures": combined_containment_failures,
        "combined_audit_rows": len(combined_soundness),
        "direct_difference_nonoverlap": direct_difference_not_overlap,
        "direct_difference_rows": len(direct_difference),
        "exact_pair_not_contained": exact_pair_not_contained,
        "exact_pair_rows": len(exact_pairs),
        "final_summary_failure_count_crosscheck": final_report_failure_sum,
        "final_summary_rows_crosscheck": len(final_soundness),
        "progressive_failures": progressive_failures,
        "progressive_rows": len(progressive),
        "tree_containment_failures": tree_containment_failures,
        "tree_rows": len(tree_val),
    }
    containment_expected = {
        "combined_audit_failures": 0,
        "combined_audit_rows": 32,
        "direct_difference_nonoverlap": 0,
        "direct_difference_rows": 6108,
        "exact_pair_not_contained": 0,
        "exact_pair_rows": 1282,
        "final_summary_failure_count_crosscheck": 0,
        "final_summary_rows_crosscheck": 30,
        "progressive_failures": 0,
        "progressive_rows": 6144,
        "tree_containment_failures": 0,
        "tree_rows": 32,
    }
    fact10 = make_fact(
        10,
        "containment_failures",
        containment_expected,
        containment_observed,
        [
            "dual_progressive",
            "exact_pair_margins",
            "direct_difference_audit",
            "tree_results",
            "combined_soundness",
            "final_soundness",
        ],
        reproduction_kind="row_level_reaggregation_with_summary_crosscheck",
        containment_status="zero_failures",
        note="The final-report table is secondary; row-level component checks are primary.",
    )

    progressive_false = sum(
        parse_bool(row["false_certificate"], field="progressive.false_certificate")
        for row in progressive
    )
    exact_pair_false = sum(
        parse_bool(row["false_certificate"], field="exact_pair.false_certificate")
        for row in exact_pairs
    )
    combined_false = sum(
        parse_bool(row["false_certificate"], field="combined.false_certificate")
        for row in combined_soundness
    )
    cascade_false = sum(
        parse_bool(row["false_certificate"], field="cascade.false_certificate")
        for row in cascade
    )
    false_certificate_observed = {
        "combined_false_certificates": combined_false,
        "combined_rows": len(combined_soundness),
        "exact_pair_false_certificates": exact_pair_false,
        "exact_pair_rows": len(exact_pairs),
        "full_vocabulary_certificates_issued": sum(
            parse_bool(row["certificate"], field="tree.certificate") for row in tree_val
        ),
        "grade_b2_interpretation": "vacuous_no_grade_b2_certificates_issued",
        "progressive_false_certificates": progressive_false,
        "progressive_rows": len(progressive),
        "repair_cascade_false_certificates": cascade_false,
        "repair_cascade_rows": len(cascade),
    }
    false_certificate_expected = {
        "combined_false_certificates": 0,
        "combined_rows": 32,
        "exact_pair_false_certificates": 0,
        "exact_pair_rows": 1282,
        "full_vocabulary_certificates_issued": 0,
        "grade_b2_interpretation": "vacuous_no_grade_b2_certificates_issued",
        "progressive_false_certificates": 0,
        "progressive_rows": 6144,
        "repair_cascade_false_certificates": 0,
        "repair_cascade_rows": 32,
    }
    fact11 = make_fact(
        11,
        "false_certificates",
        false_certificate_expected,
        false_certificate_observed,
        [
            "dual_progressive",
            "exact_pair_margins",
            "tree_results",
            "combined_soundness",
            "combined_cascade",
        ],
        reproduction_kind="authenticated_row_level_reaggregation",
        containment_status="zero_false_certificates_but_grade_b2_vacuous",
        note="Zero is not an accuracy estimate because no Grade-B2 certificate was issued.",
    )

    b2_observed = {
        "cascade_full_vocabulary_certificates": sum(
            parse_bool(
                row["tree_full_vocabulary_certificate"],
                field="tree_full_vocabulary_certificate",
            )
            for row in cascade
        ),
        "cascade_tokens": len(cascade),
        "final_summary_grade_b2_claim": bool(final_summary["grade_b2_certificate_claim"]),
        "tree_certificates": sum(
            parse_bool(row["certificate"], field="tree.certificate") for row in tree_val
        ),
        "tree_grade_b2_claims": sum(
            parse_bool(row["grade_b2_claim"], field="tree.grade_b2_claim")
            for row in tree_val
        ),
        "tree_tokens": len(tree_val),
    }
    b2_expected = {
        "cascade_full_vocabulary_certificates": 0,
        "cascade_tokens": 32,
        "final_summary_grade_b2_claim": False,
        "tree_certificates": 0,
        "tree_grade_b2_claims": 0,
        "tree_tokens": 32,
    }
    fact12 = make_fact(
        12,
        "no_grade_b2_full_vocabulary_certificate",
        b2_expected,
        b2_observed,
        ["tree_results", "combined_cascade", "final_summary"],
        reproduction_kind="authenticated_row_level_reaggregation",
        evidence_grade="GRADE_B2_continuous_full_vocabulary_certificate",
        full_vocabulary_status="no_grade_b2_certificate",
    )

    facts = [
        fact1,
        fact2,
        fact3,
        fact4,
        fact5,
        fact6,
        fact7,
        fact8,
        fact9,
        fact10,
        fact11,
        fact12,
    ]
    return {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "baseline_gate_passed": True,
        "facts_passed": len(facts),
        "facts_failed": 0,
        "source_branch": SOURCE_BRANCH,
        "source_commit": source_commit,
        "model_sha256": MODEL_SHA256,
        "trace_capture_set_sha256": TRACE_CAPTURE_SHA256,
        "test_opened": False,
        "test_payload_files_read": 0,
        "model_verification": model_check,
        "facts": facts,
        "headline": {
            "corpus": corpus_observed,
            "whole_sequence_split": True,
            "folded_identity": {"matches": 96, "tokens": 96},
            "validation_candidate_agreement": {"agreed": 31, "tokens": 32},
            "direct_D_K8": {
                "four_bit_clears": 26,
                "by_six_bit_clears": 31,
                "median_logical_bytes": 36864,
                "p95_logical_bytes": 39936,
            },
            "proof_atlas": {"hits": 0, "certificates": 0, "tokens": 32},
            "vocabulary_tree": {
                "certificates": 0,
                "tokens": 32,
                "visited_nodes_per_token": 1939,
                "survivors_per_token": 248319,
                "median_mib": 564.7109375,
            },
            "containment_failures": 0,
            "false_certificates": 0,
            "grade_b2_certificates": 0,
        },
        "interpretation": (
            "All twelve requested source facts reproduce from hash-pinned "
            "aggregate metadata and row-level train/validation evidence. "
            "Top-K clearance remains Grade B and is not a token certificate. "
            "The zero Grade-B2 false-certificate count is vacuous because the "
            "source issued no Grade-B2 certificates. Test payloads were not read."
        ),
    }


BASELINE_TABLE_COLUMNS = [
    "run_id",
    "fact_id",
    "metric",
    "expected",
    "observed",
    "tolerance",
    "status",
    "evidence",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "candidate",
    "competitor_or_node",
    "expert",
    "evidence_grade",
    "factorisation",
    "rank",
    "bound_family",
    "block_width",
    "metric_id",
    "search_method",
    "D_precision_or_correction_count",
    "full_vocabulary_status",
    "containment_status",
    "reproduction_kind",
    "test_opened",
    "note",
]


def baseline_csv(summary: Mapping[str, Any]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=BASELINE_TABLE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for fact in summary["facts"]:
        writer.writerow(
            {
                "run_id": RUN_ID,
                "fact_id": fact["fact_id"],
                "metric": fact["metric"],
                "expected": exact_json(fact["expected"]),
                "observed": exact_json(fact["observed"]),
                "tolerance": "exact_integer_boolean_or_declared_linear_quantile",
                "status": fact["status"],
                "evidence": ";".join(fact["evidence"]),
                "source_commit": summary["source_commit"],
                "model_sha": MODEL_SHA256,
                "trace_sha": TRACE_CAPTURE_SHA256,
                "split": "aggregate",
                "sequence": "",
                "token_position": "",
                "candidate": "",
                "competitor_or_node": "",
                "expert": "",
                "evidence_grade": fact["evidence_grade"],
                "factorisation": "source_baseline_reproduction",
                "rank": 0,
                "bound_family": "source_baseline_reproduction",
                "block_width": "",
                "metric_id": "",
                "search_method": (
                    "source_full_vocabulary_tree" if fact["fact_id"] in {9, 12} else ""
                ),
                "D_precision_or_correction_count": (
                    "4_then_6_bit_K8" if fact["fact_id"] in {6, 7} else ""
                ),
                "full_vocabulary_status": fact["full_vocabulary_status"],
                "containment_status": fact["containment_status"],
                "reproduction_kind": fact["reproduction_kind"],
                "test_opened": "False",
                "note": fact["note"],
            }
        )
    return buffer.getvalue()


def safe_write_text(path: Path, text: str, work_dir: Path) -> None:
    work = work_dir.resolve(strict=True)
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = parent.resolve(strict=True)
    require(
        is_relative_to(resolved_parent, work),
        "output_path_escape",
        "refusing to write outside WORK_DIR",
        {"path": str(path), "work_dir": str(work)},
    )
    path.write_text(text, encoding="utf-8", newline="")


def markdown_report(summary: Mapping[str, Any]) -> str:
    h = summary["headline"]
    return f"""# Stage-0 baseline reproduction

Status: **PASS — 12/12 facts reproduced**

The baseline was independently re-aggregated from a hash-pinned allow-list of
aggregate metadata and row-level train/validation evidence. No test-shard
manifest, tensor, target, final-logit file, or other test payload was opened.

## Reproduced facts

- Corpus: train 8 sequences / 64 positions; validation 4 / 32; closed test
  metadata 4 / 32.
- Whole-sequence split isolation: valid; cross-split overlap 0.
- Continuous folded-head identity: 96/96 train/validation positions.
- Rank-zero shadow candidate agreement: 31/32 validation positions.
- Direct-D scoped K=8: 26/32 clear at 4 bits; 31/32 clear by 6 bits.
- Direct-D K=8 logical bytes: median 36,864; p95 39,936.
- Exact-route atlas: 0/32 hits and 0/32 certificates.
- Full-vocabulary tree: 0/32 certificates; all 248,319 competitors survived;
  all 1,939 nodes visited; median 564.7109375 MiB/token.
- Containment failures: 0.
- False certificates: 0. This is vacuous for Grade B2 because none were issued.
- Grade-B2 full-vocabulary certificates: 0.

## Scope

Top-K direct-D and atlas clearance remains Grade B diagnostic evidence, not a
token certificate. The tree accounted for every competitor as unresolved but
did not establish complete vocabulary elimination. Historical source test
non-access is provenance-attested; this reproduction independently guarantees
that it read zero test payload files.

- Source branch: `{summary["source_branch"]}`
- Source commit: `{summary["source_commit"]}`
- Model SHA-256: `{summary["model_sha256"]}`
- Trace capture-set SHA-256: `{summary["trace_capture_set_sha256"]}`
"""


def markdown_status(summary: Mapping[str, Any]) -> str:
    return f"""# Status

Status: **PASS**

- Baseline gate: PASS ({summary["facts_passed"]}/12 facts).
- Containment failures: 0.
- False certificates: 0; Grade-B2 count is vacuous because none were issued.
- Grade-B2 certificates: 0.
- Test payload files read: 0.
- Source commit: `{summary["source_commit"]}`.
"""


def implementation_inventory(work_dir: Path) -> dict[str, str]:
    relative_paths = [
        "src/baseline_reproduction.py",
        "scripts/reproduce_baseline.ps1",
        "tests/test_baseline_reproduction.py",
    ]
    result: dict[str, str] = {}
    for relative in relative_paths:
        path = work_dir / relative
        require(path.is_file(), "implementation_file_missing", f"missing {relative}")
        result[relative] = sha256_file(path)
    return result


def write_outputs(
    work_dir: Path,
    summary: dict[str, Any],
    input_inventory: Mapping[str, Mapping[str, Any]],
    *,
    started_utc: str,
) -> dict[str, str]:
    run_dir = work_dir / "runs" / RUN_ID
    for relative in (
        "tables",
        "plots",
        "checkpoints",
        "logs",
        "failures",
    ):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)

    resolved_config = {
        "schema": f"{SCHEMA}-resolved-config",
        "run_id": RUN_ID,
        "source_branch": SOURCE_BRANCH,
        "source_commit": summary["source_commit"],
        "source_dir": str((work_dir.parents[1] / SOURCE_EXPERIMENT_RELATIVE).resolve()),
        "trace_source_dir": str((work_dir.parents[1] / TRACE_EXPERIMENT_RELATIVE).resolve()),
        "model_sha256": MODEL_SHA256,
        "trace_capture_set_sha256": TRACE_CAPTURE_SHA256,
        "evidence_allowlist": {
            name: {
                "root": spec.root,
                "relative_path": spec.relative_path,
                "sha256": spec.sha256,
                "kind": spec.kind,
            }
            for name, spec in EVIDENCE_SPECS.items()
        },
        "test_access_policy": {
            "trace_source_allowed_paths": sorted(ALLOWED_TRACE_METADATA_PATHS),
            "test_shard_payloads_allowed": False,
            "test_payload_files_read": 0,
        },
        "quantile_contract": "sorted linear interpolation at index (n-1)*q",
        "boolean_contract": "only exact JSON booleans or CSV strings True/False",
    }
    finished_utc = utc_now()
    provenance = {
        "schema": f"{SCHEMA}-provenance",
        "run_id": RUN_ID,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "source_branch": SOURCE_BRANCH,
        "source_commit": summary["source_commit"],
        "model_sha256": MODEL_SHA256,
        "trace_capture_set_sha256": TRACE_CAPTURE_SHA256,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "input_files": dict(input_inventory),
        "implementation_files": implementation_inventory(work_dir),
        "access_audit": {
            "source_mode": "read_only",
            "trace_source_mode": "aggregate_metadata_only",
            "trace_source_files_read": sorted(ALLOWED_TRACE_METADATA_PATHS),
            "test_shard_manifests_read": 0,
            "test_tensor_files_read": 0,
            "test_target_files_read": 0,
            "test_logit_files_read": 0,
            "test_payload_files_read": 0,
        },
    }
    summary = dict(summary)
    summary["started_utc"] = started_utc
    summary["finished_utc"] = finished_utc

    files: dict[Path, str] = {
        run_dir / "resolved_config.json": canonical_json(resolved_config),
        run_dir / "provenance.json": canonical_json(provenance),
        run_dir / "summary.json": canonical_json(summary),
        run_dir / "STATUS.md": markdown_status(summary),
        run_dir / "REPORT.md": markdown_report(summary),
        run_dir / "tables" / "baseline_metrics.csv": baseline_csv(summary),
        run_dir / "plots" / "README.md": (
            "# Plots\n\nNo plot is required for the Stage-0 source baseline gate.\n"
        ),
        run_dir / "checkpoints" / "README.md": (
            "# Checkpoints\n\nThe deterministic baseline aggregation requires no checkpoint.\n"
        ),
        run_dir / "logs" / "README.md": (
            "# Logs\n\nThe launcher writes its concise result to the invoking terminal.\n"
        ),
        run_dir / "failures" / "README.md": (
            "# Failures\n\nNo baseline reproduction failure occurred.\n"
        ),
    }
    for path, text in files.items():
        safe_write_text(path, text, work_dir)

    output_hashes: dict[str, str] = {}
    for path in sorted(files, key=lambda item: item.as_posix()):
        relative = path.relative_to(work_dir).as_posix()
        output_hashes[relative] = sha256_file(path)

    artifact = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "baseline_gate_passed": True,
        "facts_passed": 12,
        "facts_failed": 0,
        "source_branch": SOURCE_BRANCH,
        "source_commit": summary["source_commit"],
        "model_sha256": MODEL_SHA256,
        "trace_capture_set_sha256": TRACE_CAPTURE_SHA256,
        "test_opened": False,
        "test_payload_files_read": 0,
        "input_sha256": {
            name: record["sha256_observed"] for name, record in input_inventory.items()
        },
        "run_output_sha256": output_hashes,
        "summary": summary,
    }
    artifact_path = work_dir / "artifacts" / "baseline_reproduction.json"
    safe_write_text(artifact_path, canonical_json(artifact), work_dir)
    output_hashes[artifact_path.relative_to(work_dir).as_posix()] = sha256_file(artifact_path)
    return output_hashes


def write_failure(
    work_dir: Path,
    failure: BaseException,
    *,
    started_utc: str,
) -> None:
    run_dir = work_dir / "runs" / RUN_ID
    failure_dir = run_dir / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(failure, BaselineFailure):
        code = failure.code
        message = failure.message
        details = failure.details
    else:
        code = "unexpected_exception"
        message = str(failure)
        details = None
    record = {
        "schema": f"{SCHEMA}-failure",
        "run_id": RUN_ID,
        "status": "blocked",
        "started_utc": started_utc,
        "failed_utc": utc_now(),
        "code": code,
        "message": message,
        "details": details,
        "traceback": traceback.format_exc(),
        "test_payload_files_read": 0,
    }
    safe_write_text(
        failure_dir / "baseline_failure.json",
        canonical_json(record),
        work_dir,
    )
    safe_write_text(
        run_dir / "STATUS.md",
        f"# Status\n\nStatus: **BLOCKED**\n\nFailure: `{code}` — {message}\n",
        work_dir,
    )


def run(
    repo_root: Path,
    work_dir: Path,
    *,
    source_commit: str,
    write: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    validate_work_dir(repo_root, work_dir)
    evidence, inventory = load_pinned_evidence(repo_root)
    summary = aggregate_baseline(evidence, source_commit=source_commit)
    if write:
        write_outputs(work_dir, summary, inventory, started_utc=utc_now())
    return summary, inventory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="authenticate and aggregate without emitting run artifacts",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = utc_now()
    try:
        validate_work_dir(args.repo_root, args.work_dir)
        evidence, inventory = load_pinned_evidence(args.repo_root)
        summary = aggregate_baseline(evidence, source_commit=args.source_commit)
        if not args.no_write:
            write_outputs(args.work_dir, summary, inventory, started_utc=started)
        print(
            exact_json(
                {
                    "run_id": RUN_ID,
                    "status": summary["status"],
                    "facts_passed": summary["facts_passed"],
                    "facts_failed": summary["facts_failed"],
                    "test_payload_files_read": summary["test_payload_files_read"],
                }
            )
        )
        return 0
    except BaseException as exc:
        try:
            if args.work_dir.exists():
                write_failure(args.work_dir, exc, started_utc=started)
        except BaseException:
            pass
        if isinstance(exc, BaselineFailure):
            print(
                exact_json(
                    {
                        "status": "blocked",
                        "code": exc.code,
                        "message": exc.message,
                        "details": exc.details,
                    }
                ),
                file=sys.stderr,
            )
            return 2
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
