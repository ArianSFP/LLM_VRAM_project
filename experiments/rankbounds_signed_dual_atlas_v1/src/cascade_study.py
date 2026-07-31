"""Fail-closed genuine validation-only proof-cascade aggregation.

This module does not read traces, model tensors, or the unopened test split.
It authenticates five completed validation runs and joins their genuine rows
by ``(sequence, token_position)``.  It never turns top-K clearance into a
token certificate: Grade B2 is assigned only when the full-vocabulary tree
row eliminates every competitor.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
SCHEMA = "rankbounds-signed-dual-combined-cascade-v1"
GATE_SCHEMA = "rankbounds-signed-dual-validation-gate-v1"
PAGE_BYTES = 4096
VALIDATION_TOKENS = 32
SELECTED_CODEBOOK = (
    "activation_rpq_b008_k0016_s04_i06_seed20260730"
)
SELECTED_SIGNED_BLOCK_POLICY = "deficit_reduction_per_byte"
SELECTED_SIGNED_BLOCK_WIDTH = 64
THRESHOLDS = {
    "top_two_continuous_clearance_rate_minimum": 0.95,
    "full_vocabulary_continuous_certification_rate_minimum": 0.80,
    "median_logical_proof_bytes_per_token_maximum": 256 * 1024,
    "p95_logical_proof_bytes_per_token_maximum": 2 * 1024 * 1024,
    "exact_dual_fallback_rate_maximum": 0.20,
    "expert_weight_fallback_rate_maximum": 0.10,
    "containment_failures_required": 0,
    "false_certificates_required": 0,
}


class CascadeRefusal(RuntimeError):
    """A fail-closed input or soundness refusal."""


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _write_json(path: Path, value: Any) -> str:
    _atomic_bytes(path, _canonical_json(value))
    return _sha256(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise CascadeRefusal(f"refusing to write empty table: {path.name}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise CascadeRefusal(f"inconsistent columns in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return _sha256(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise CascadeRefusal(f"invalid or absent JSON: {path}") from exc
    if not isinstance(value, dict):
        raise CascadeRefusal(f"JSON root is not an object: {path}")
    return value


def _safe_child(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise CascadeRefusal(f"path escapes WORK_DIR: {path}") from exc
    return path


def _as_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise CascadeRefusal(f"{label} is not a strict boolean: {value!r}")


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise CascadeRefusal(f"{label} is boolean, not integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise CascadeRefusal(f"{label} is not an integer: {value!r}") from exc
    return result


def _as_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise CascadeRefusal(f"{label} is boolean, not numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CascadeRefusal(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise CascadeRefusal(f"{label} is not finite: {result!r}")
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise CascadeRefusal(f"CSV has no header: {path}")
            rows = [dict(row) for row in reader]
    except FileNotFoundError as exc:
        raise CascadeRefusal(f"required CSV is absent: {path}") from exc
    if not rows:
        raise CascadeRefusal(f"required CSV is empty: {path}")
    for ordinal, row in enumerate(rows, start=2):
        split = str(row.get("split", "")).strip().lower()
        sequence = str(
            row.get("sequence", row.get("sequence_id", ""))
        ).lower()
        if split == "test" or "_test_" in sequence:
            raise CascadeRefusal(
                f"closed test split appears in {path.name}:{ordinal}"
            )
        if row.get("test_opened", "") != "" and _as_bool(
            row["test_opened"], f"{path.name}:{ordinal}.test_opened"
        ):
            raise CascadeRefusal(
                f"test_opened=true in {path.name}:{ordinal}"
            )
    return rows


def _iter_failure_counts(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        label = f"{prefix}.{key}" if prefix else key
        lowered = key.lower()
        if (
            lowered == "false_certificates"
            or lowered == "containment_failures"
            or lowered.endswith("_failures")
        ):
            yield label, item
        if isinstance(item, dict):
            yield from _iter_failure_counts(item, label)


def _require_pass_summary(run_id: str, path: Path) -> dict[str, Any]:
    summary = _read_json(path)
    if str(summary.get("status", "")).lower() != "pass":
        raise CascadeRefusal(f"{run_id} is not a genuine PASS run")
    for field in ("test_opened", "new_method_test_opened"):
        if field in summary and _as_bool(
            summary[field], f"{run_id}.{field}"
        ):
            raise CascadeRefusal(f"{run_id} opened the test split")
    for label, value in _iter_failure_counts(summary):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CascadeRefusal(f"{run_id}.{label} is not numeric")
        if value != 0:
            raise CascadeRefusal(f"{run_id}.{label} is nonzero: {value}")
    observed = summary.get("model_sha256")
    if observed is not None and str(observed).lower() != MODEL_SHA256:
        raise CascadeRefusal(f"{run_id} model SHA differs")
    return summary


def _load_authenticated_table(
    work: Path,
    run_id: str,
    summary: Mapping[str, Any],
    filename: str,
) -> tuple[list[dict[str, str]], str]:
    path = _safe_child(work, "runs", run_id, "tables", filename)
    actual = _sha256(path)
    outputs = summary.get("outputs")
    if isinstance(outputs, dict):
        declared = outputs.get(f"tables/{filename}")
        if declared is not None and str(declared).lower() != actual:
            raise CascadeRefusal(
                f"{run_id}/{filename} hash differs from PASS summary"
            )
    return _read_csv(path), actual


def _token_key(row: Mapping[str, Any]) -> tuple[str, int]:
    sequence = str(row.get("sequence", row.get("sequence_id", ""))).strip()
    if not sequence:
        token_key = str(row.get("token_key", ""))
        pieces = token_key.split("/")
        if len(pieces) == 3 and pieces[0] == "validation":
            sequence = pieces[1]
    position_raw = row.get("token_position", "")
    if not sequence or position_raw == "":
        raise CascadeRefusal("validation row lacks sequence/token_position")
    return sequence, _as_int(position_raw, "token_position")


def _require_validation_rows(
    rows: Sequence[Mapping[str, Any]], label: str
) -> list[Mapping[str, Any]]:
    result = [
        row
        for row in rows
        if str(row.get("split", "validation")).strip().lower()
        == "validation"
    ]
    if not result:
        raise CascadeRefusal(f"{label} contains no validation rows")
    return result


def _unique_index(
    rows: Iterable[Mapping[str, Any]],
    *,
    label: str,
    discriminator: str | None = None,
) -> dict[Any, Mapping[str, Any]]:
    result: dict[Any, Mapping[str, Any]] = {}
    for row in rows:
        key: Any = _token_key(row)
        if discriminator is not None:
            key = (key, str(row.get(discriminator, "")))
        if key in result:
            raise CascadeRefusal(f"duplicate {label} row for {key!r}")
        result[key] = row
    return result


def _percentile_higher(values: Sequence[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise CascadeRefusal("invalid percentile request")
    ordered = sorted(map(float, values))
    index = min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)
    return ordered[max(0, index)]


def _median(values: Sequence[float]) -> float:
    ordered = sorted(map(float, values))
    if not ordered:
        raise CascadeRefusal("median requires data")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _directory_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _implementation_hash(work: Path) -> str:
    names = (
        "cascade_study.py",
        "progressive_dual.py",
        "scalar_lookup.py",
        "proof_atlas.py",
        "vocabulary_tree.py",
        "signed_block_tree.py",
        "signed_block_study.py",
        "action_policy.py",
    )
    manifest = {
        name: _sha256(_safe_child(work, "src", name)) for name in names
    }
    return _sha256_bytes(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    )


def _common(
    *,
    run_id: str,
    canonical: Mapping[str, Any],
    evidence_grade: str,
    representation: str,
    precision_stage: Any,
    block_size: Any,
    codebook: str,
    atlas_cell: str,
    tree_depth: Any,
    static_bytes: int,
    runtime_bytes: int,
    containment_status: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_sha": MODEL_SHA256,
        "trace_sha": canonical["trace_sha"],
        "split": "validation",
        "sequence": canonical["sequence"],
        "token_position": canonical["token_position"],
        "route_signature": canonical["route_signature"],
        "candidate": canonical["candidate"],
        "competitor_or_vocabulary_node": "complete_vocabulary",
        "expert": "ordered_selected_8",
        "evidence_grade": evidence_grade,
        "representation": representation,
        "precision_stage": precision_stage,
        "block_size": block_size,
        "codebook": codebook,
        "atlas_cell": atlas_cell,
        "tree_depth": tree_depth,
        "static_database_bytes": static_bytes,
        "runtime_bytes": runtime_bytes,
        "containment_status": containment_status,
    }


def _load_inputs(work: Path) -> dict[str, Any]:
    run_tables = {
        "progressive_dual": ("dual_precision_first_clear.csv",),
        "activation_codebooks": ("activation_codebook_results.csv",),
        "scalar_lookup": ("scalar_lookup_token_results.csv",),
        "proof_atlas": ("proof_atlas_results.csv",),
        "vocabulary_tree": (
            "vocabulary_tree_results.csv",
            "vocabulary_tree_page_reads.csv",
        ),
        "signed_block_refinement": (
            "signed_block_tree.csv",
            "oracle_action_regret.csv",
        ),
    }
    result: dict[str, Any] = {"summaries": {}, "tables": {}, "hashes": {}}
    for run_id, filenames in run_tables.items():
        summary_path = _safe_child(work, "runs", run_id, "summary.json")
        summary = _require_pass_summary(run_id, summary_path)
        result["summaries"][run_id] = summary
        result["hashes"][f"runs/{run_id}/summary.json"] = _sha256(
            summary_path
        )
        for filename in filenames:
            rows, digest = _load_authenticated_table(
                work, run_id, summary, filename
            )
            result["tables"][(run_id, filename)] = rows
            result["hashes"][f"runs/{run_id}/tables/{filename}"] = digest
    return result


def run_cascade(*, work_dir: Path, run_id: str = "combined_cascade") -> dict[str, Any]:
    """Aggregate the fixed validation cascade without touching trace data."""

    started = time.perf_counter()
    work = work_dir.resolve()
    if not work.is_dir():
        raise CascadeRefusal(f"WORK_DIR does not exist: {work}")
    if (
        not run_id
        or "test" in run_id.lower()
        or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in run_id
        )
    ):
        raise CascadeRefusal(f"unsafe validation run ID: {run_id!r}")

    inputs = _load_inputs(work)
    summaries = inputs["summaries"]
    tables = inputs["tables"]

    progressive_summary = summaries["progressive_dual"]
    token_counts = progressive_summary.get("tokens")
    if (
        not isinstance(token_counts, dict)
        or _as_int(token_counts.get("validation", 0), "progressive validation")
        != VALIDATION_TOKENS
    ):
        raise CascadeRefusal("progressive run is not the 32-token validation run")

    activation_summary = summaries["activation_codebooks"]
    if (
        _as_int(
            activation_summary.get("train_tokens", 0),
            "activation train_tokens",
        )
        != 64
        or _as_int(
            activation_summary.get("validation_tokens", 0),
            "activation validation_tokens",
        )
        != VALIDATION_TOKENS
        or _as_bool(
            activation_summary.get("labels_used", True),
            "activation labels_used",
        )
        or _as_int(
            activation_summary.get("train_activation_vectors", 0),
            "activation train vectors",
        )
        != 512
        or _as_int(
            activation_summary.get("validation_activation_vectors", 0),
            "activation validation vectors",
        )
        != 256
    ):
        raise CascadeRefusal("activation codebook split/training contract differs")
    best = activation_summary.get("best_reconstruction_only")
    if not isinstance(best, dict) or best.get("codebook") != SELECTED_CODEBOOK:
        raise CascadeRefusal("selected train-only codebook differs")

    progressive_rows = _require_validation_rows(
        tables[("progressive_dual", "dual_precision_first_clear.csv")],
        "progressive dual",
    )
    by_k = _unique_index(
        progressive_rows,
        label="progressive",
        discriminator="k_competitors",
    )
    progressive_keys = {key for key, k in by_k if k in {"2", "8"}}
    for token_key in progressive_keys:
        for k in ("2", "8"):
            if (token_key, k) not in by_k:
                raise CascadeRefusal(f"{token_key!r} lacks genuine K={k}")
    if len(progressive_keys) != VALIDATION_TOKENS:
        raise CascadeRefusal(
            f"expected 32 progressive validation tokens, got "
            f"{len(progressive_keys)}"
        )
    if len(by_k) != VALIDATION_TOKENS * 2:
        raise CascadeRefusal("progressive table has unexpected K rows")

    activation_rows = tables[
        ("activation_codebooks", "activation_codebook_results.csv")
    ]
    selected_activation = [
        row for row in activation_rows if row.get("codebook") == SELECTED_CODEBOOK
    ]
    if len(selected_activation) != 1:
        raise CascadeRefusal("selected activation-codebook aggregate is ambiguous")
    if (
        str(selected_activation[0].get("model_sha", "")).lower()
        != MODEL_SHA256
        or _as_int(
            selected_activation[0].get("containment_failures", -1),
            "activation row containment_failures",
        )
        != 0
        or _as_int(
            selected_activation[0].get(
                "validation_vectors_used_for_training", -1
            ),
            "activation validation training vectors",
        )
        != 0
        or _as_int(
            selected_activation[0].get("test_vectors_used", -1),
            "activation test vectors used",
        )
        != 0
    ):
        raise CascadeRefusal("selected activation codebook failed authentication")

    scalar_summary = summaries["scalar_lookup"]
    if SELECTED_CODEBOOK not in scalar_summary.get("models", []):
        raise CascadeRefusal("scalar PASS run lacks selected train-only codebook")
    scalar_rows = [
        row
        for row in _require_validation_rows(
            tables[("scalar_lookup", "scalar_lookup_token_results.csv")],
            "scalar lookup",
        )
        if row.get("codebook") == SELECTED_CODEBOOK
    ]
    scalar_index = _unique_index(
        scalar_rows,
        label="scalar lookup",
        discriminator="precision_stage",
    )
    scalar_keys = {key for key, _ in scalar_index}
    if scalar_keys != progressive_keys:
        raise CascadeRefusal("scalar/progressive token keys differ")
    scalar_depths: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for (key, depth), row in scalar_index.items():
        if not depth.isdigit() or not 1 <= int(depth) <= 4:
            raise CascadeRefusal("scalar lookup has unsupported RVQ depth")
        scalar_depths.setdefault(key, []).append(row)
    if any(
        sorted(_as_int(row["precision_stage"], "scalar depth") for row in rows)
        != [1, 2, 3, 4]
        for rows in scalar_depths.values()
    ):
        raise CascadeRefusal("scalar lookup lacks the complete 1..4 progression")

    atlas_rows = _require_validation_rows(
        tables[("proof_atlas", "proof_atlas_results.csv")],
        "proof atlas",
    )
    atlas_index = _unique_index(atlas_rows, label="proof atlas")
    if set(atlas_index) != progressive_keys:
        raise CascadeRefusal("atlas/progressive token keys differ")

    tree_rows = _require_validation_rows(
        tables[("vocabulary_tree", "vocabulary_tree_results.csv")],
        "vocabulary tree",
    )
    tree_index = _unique_index(tree_rows, label="vocabulary tree")
    page_rows = tables[
        ("vocabulary_tree", "vocabulary_tree_page_reads.csv")
    ]
    page_index: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in page_rows:
        raw = str(row.get("token_key", ""))
        parts = raw.split("/")
        if len(parts) != 3 or parts[0] != "validation":
            raise CascadeRefusal(f"invalid vocabulary page token key: {raw!r}")
        key = (parts[1], _as_int(parts[2], "page token position"))
        if key in page_index:
            raise CascadeRefusal(f"duplicate vocabulary page row: {key!r}")
        if _as_bool(row.get("test_opened", True), "tree page test_opened"):
            raise CascadeRefusal("tree page row opened test")
        page_index[key] = row
    if set(tree_index) != progressive_keys or set(page_index) != progressive_keys:
        raise CascadeRefusal("tree/progressive token keys differ")

    signed_summary = summaries["signed_block_refinement"]
    signed_best = signed_summary.get("best_screening_operating_point")
    if (
        not isinstance(signed_best, dict)
        or signed_best.get("policy") != SELECTED_SIGNED_BLOCK_POLICY
        or _as_int(
            signed_best.get("block_width", -1), "signed block width"
        )
        != SELECTED_SIGNED_BLOCK_WIDTH
        or _as_int(signed_summary.get("tokens", 0), "signed tokens")
        != VALIDATION_TOKENS
    ):
        raise CascadeRefusal("signed-block selected operating point differs")
    signed_rows = [
        row
        for row in _require_validation_rows(
            tables[
                ("signed_block_refinement", "signed_block_tree.csv")
            ],
            "signed block refinement",
        )
        if row.get("policy") == SELECTED_SIGNED_BLOCK_POLICY
        and _as_int(row.get("block_size", -1), "signed row block size")
        == SELECTED_SIGNED_BLOCK_WIDTH
    ]
    signed_index = _unique_index(
        signed_rows,
        label="signed block",
        discriminator="competitor_rank",
    )
    signed_keys = {key for key, _ in signed_index}
    if signed_keys != progressive_keys:
        raise CascadeRefusal("signed-block/progressive token keys differ")
    for token_key in progressive_keys:
        for rank in ("1", "2"):
            if (token_key, rank) not in signed_index:
                raise CascadeRefusal(
                    f"{token_key!r} lacks signed-block competitor rank {rank}"
                )
    if len(signed_index) != VALIDATION_TOKENS * 2:
        raise CascadeRefusal("signed-block selected rows are not 32x2")

    oracle_rows = [
        row
        for row in _require_validation_rows(
            tables[
                ("signed_block_refinement", "oracle_action_regret.csv")
            ],
            "signed-block oracle regret",
        )
        if row.get("policy") == SELECTED_SIGNED_BLOCK_POLICY
        and _as_int(row.get("block_size", -1), "oracle block size")
        == SELECTED_SIGNED_BLOCK_WIDTH
    ]
    oracle_by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in oracle_rows:
        oracle_by_key.setdefault(_token_key(row), []).append(row)
        if str(row.get("model_sha", "")).lower() != MODEL_SHA256:
            raise CascadeRefusal("signed oracle model SHA differs")

    sequence_counts: dict[str, int] = {}
    for sequence, _ in progressive_keys:
        sequence_counts[sequence] = sequence_counts.get(sequence, 0) + 1
    if len(sequence_counts) != 4 or set(sequence_counts.values()) != {8}:
        raise CascadeRefusal(
            "validation rows are not four whole sequences of eight positions"
        )

    source_dual_run = str(
        progressive_summary.get("source_run_id", "dual_pilot_k8")
    )
    static_total = (
        _directory_bytes(_safe_child(work, "databases", source_dual_run))
        + _directory_bytes(_safe_child(work, "databases", "scalar_lookup"))
        + _directory_bytes(_safe_child(work, "databases", "vocabulary_tree"))
        + _directory_bytes(_safe_child(work, "codebooks"))
        + _as_int(
            summaries["proof_atlas"].get("static_bytes", 0),
            "atlas static bytes",
        )
    )

    repair_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    expert_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    regret_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    nvme_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []

    for key in sorted(progressive_keys):
        k2 = by_k[(key, "2")]
        k8 = by_k[(key, "8")]
        atlas = atlas_index[key]
        tree = tree_index[key]
        tree_page = page_index[key]
        signed_pairs = (
            signed_index[(key, "1")],
            signed_index[(key, "2")],
        )
        scalar_progression = sorted(
            scalar_depths[key],
            key=lambda row: _as_int(row["precision_stage"], "scalar depth"),
        )
        scalar_selected = next(
            (
                row
                for row in scalar_progression
                if _as_bool(row["top2_clear"], "scalar top2_clear")
            ),
            scalar_progression[-1],
        )

        sequence, position = key
        candidate = _as_int(k8["candidate"], "progressive candidate")
        route = str(k8["route_signature"])
        trace_sha = str(k8["trace_sha"]).lower()
        for label, row, candidate_field in (
            ("K2", k2, "candidate"),
            ("scalar", scalar_selected, "candidate"),
            ("atlas", atlas, "candidate"),
            ("tree", tree, "candidate_id"),
            ("signed_rank1", signed_pairs[0], "candidate"),
            ("signed_rank2", signed_pairs[1], "candidate"),
        ):
            if _as_int(row[candidate_field], f"{label} candidate") != candidate:
                raise CascadeRefusal(f"{key!r} candidate differs in {label}")
        # The atlas intentionally hashes its richer RouteSignature contract
        # (ordered expert IDs + model + trace + routing semantics).  The D,
        # scalar, and tree tables carry TokenState.route_signature instead.
        # Authenticate the atlas through its PASS proof row, token key,
        # candidate, and trace hash; do not equate unlike digest schemas.
        for label, row in (
            ("K2", k2),
            ("scalar", scalar_selected),
            ("tree", tree),
            ("signed_rank1", signed_pairs[0]),
            ("signed_rank2", signed_pairs[1]),
        ):
            if str(row["route_signature"]) != route:
                raise CascadeRefusal(f"{key!r} route differs in {label}")
        atlas_route = str(atlas.get("route_signature", ""))
        if not atlas_route:
            raise CascadeRefusal(f"{key!r} atlas route signature is absent")
        for label, row in (
            ("K2", k2),
            ("scalar", scalar_selected),
            ("atlas", atlas),
            ("signed_rank1", signed_pairs[0]),
            ("signed_rank2", signed_pairs[1]),
        ):
            if str(row.get("trace_sha", "")).lower() != trace_sha:
                raise CascadeRefusal(f"{key!r} trace hash differs in {label}")
            if str(row.get("model_sha", "")).lower() != MODEL_SHA256:
                raise CascadeRefusal(f"{key!r} model hash differs in {label}")
        for label, row in (("K2", k2), ("K8", k8)):
            if (
                str(row.get("containment_status", "")).lower()
                != "contained"
                or _as_bool(
                    row.get("false_certificate", True),
                    f"{label} false certificate",
                )
            ):
                raise CascadeRefusal(f"{key!r} {label} soundness row failed")
        if str(scalar_selected.get("containment_status", "")).lower() != "contained":
            raise CascadeRefusal(f"{key!r} scalar row is not contained")
        for rank, row in enumerate(signed_pairs, start=1):
            if (
                str(row.get("containment_status", "")).lower()
                != "contained"
                or _as_bool(
                    row.get("false_certificate", True),
                    f"signed rank {rank} false certificate",
                )
                or _as_int(
                    row.get("containment_failures", -1),
                    f"signed rank {rank} containment failures",
                )
                != 0
            ):
                raise CascadeRefusal(
                    f"{key!r} signed-block rank {rank} soundness failed"
                )

        atlas_proposed = bool(str(atlas.get("atlas_cell", "")))
        atlas_metadata_hit = _as_bool(
            atlas["retrieval_hit"], "atlas retrieval_hit"
        )
        atlas_contained = _as_bool(
            atlas["interval_contained"], "atlas interval_contained"
        )
        atlas_certified = _as_bool(atlas["certified"], "atlas certified")
        if atlas_certified and not (
            atlas_proposed
            and atlas_metadata_hit
            and atlas_contained
            and _as_bool(atlas["cell_valid"], "atlas cell_valid")
        ):
            raise CascadeRefusal(f"{key!r} atlas certificate is not contained")

        scalar_clear = _as_bool(
            scalar_selected["top2_clear"], "scalar top2_clear"
        )
        k2_progressive = _as_bool(
            k2["topk_progressive_clear"], "K2 progressive clear"
        )
        k2_exact_clear = _as_bool(
            k2["topk_pair_clear_exact_D"], "K2 exact clear"
        )
        k8_progressive = _as_bool(
            k8["topk_progressive_clear"], "K8 progressive clear"
        )
        k8_exact_clear = _as_bool(
            k8["topk_pair_clear_exact_D"], "K8 exact clear"
        )
        candidate_correct = _as_bool(
            k8["candidate_correct_continuous"], "candidate correct"
        )
        if _as_bool(k2["candidate_correct_continuous"], "K2 candidate correct") != candidate_correct:
            raise CascadeRefusal(f"{key!r} candidate correctness differs by K")

        tree_certificate = _as_bool(tree["certificate"], "tree certificate")
        full_covered = _as_bool(
            tree["complete_vocabulary_covered"], "tree full coverage"
        )
        all_accounted = _as_bool(
            tree["all_competitors_accounted"], "tree accounting"
        )
        survivors = _as_int(
            tree["surviving_competitors"], "tree survivors"
        )
        if (
            _as_int(tree["total_vocabulary_rows"], "tree vocabulary rows")
            != 248320
            or _as_int(tree["total_competitors"], "tree competitors")
            != 248319
            or not _as_bool(
                tree["candidate_nominal_contained"],
                "tree candidate containment",
            )
            or not _as_bool(
                tree["direct_residual_tail_contained"],
                "tree residual containment",
            )
        ):
            raise CascadeRefusal(f"{key!r} tree geometry/soundness differs")
        if tree_certificate != (full_covered and survivors == 0):
            raise CascadeRefusal(f"{key!r} inconsistent tree certificate")
        if not all_accounted:
            raise CascadeRefusal(f"{key!r} tree did not account vocabulary")
        false_certificate = tree_certificate and not candidate_correct
        if false_certificate:
            raise CascadeRefusal(
                f"{key!r} would be a false full-vocabulary certificate"
            )

        atlas_bytes = _as_int(atlas["runtime_bytes"], "atlas bytes")
        atlas_pages = math.ceil(atlas_bytes / PAGE_BYTES)
        scalar_attempted = not atlas_certified
        scalar_bytes = (
            _as_int(scalar_selected["runtime_bytes"], "scalar bytes")
            if scalar_attempted
            else 0
        )
        scalar_pages = (
            _as_int(scalar_selected["pages_4k"], "scalar pages")
            if scalar_attempted
            else 0
        )
        signed_attempted = scalar_attempted and not scalar_clear
        signed_clear = all(
            _as_bool(row["final_pair_clear"], "signed final pair clear")
            for row in signed_pairs
        )
        signed_bytes = (
            sum(_as_int(row["runtime_bytes"], "signed bytes") for row in signed_pairs)
            if signed_attempted
            else 0
        )
        signed_pages = (
            sum(_as_int(row["pages_4k"], "signed pages") for row in signed_pairs)
            if signed_attempted
            else 0
        )
        signed_blocks = sum(
            _as_int(
                row["coordinate_blocks_refined"],
                "signed coordinate blocks refined",
            )
            for row in signed_pairs
        )
        signed_macs = sum(
            _as_int(row["macs"], "signed MACs") for row in signed_pairs
        )
        token_oracle_rows = oracle_by_key.get(key, [])
        if len(token_oracle_rows) != signed_blocks:
            raise CascadeRefusal(
                f"{key!r} signed-block action/regret count differs: "
                f"{len(token_oracle_rows)} != {signed_blocks}"
            )
        oracle_absolute_regret = sum(
            _as_float(
                row["absolute_lower_gain_regret"],
                "oracle absolute lower-gain regret",
            )
            for row in token_oracle_rows
        )
        oracle_normalized_regret = [
            _as_float(row["normalized_regret"], "oracle normalized regret")
            for row in token_oracle_rows
        ]
        k2_attempted = signed_attempted and not signed_clear
        k2_bytes = _as_int(k2["runtime_bytes"], "K2 bytes") if k2_attempted else 0
        k2_pages = _as_int(k2["pages_4k"], "K2 pages") if k2_attempted else 0
        k8_attempted = not atlas_certified
        k2_total_bytes = _as_int(k2["runtime_bytes"], "K2 total bytes")
        k2_total_pages = _as_int(k2["pages_4k"], "K2 total pages")
        k8_total_bytes = _as_int(k8["runtime_bytes"], "K8 bytes")
        k8_total_pages = _as_int(k8["pages_4k"], "K8 pages")
        # Atlas/scalar/signed/K2 has resolved or evaluated ranks 1 and 2.
        # The K=8 aggregate can therefore charge only genuine ranks 3..8.
        k8_bytes = (
            max(0, k8_total_bytes - k2_total_bytes)
            if k8_attempted
            else 0
        )
        k8_pages = (
            max(0, k8_total_pages - k2_total_pages)
            if k8_attempted
            else 0
        )
        tree_pages = _as_int(
            tree_page["total_logical_pages_4k"], "tree pages"
        )
        if tree_pages != _as_int(tree["logical_pages_4k"], "tree result pages"):
            raise CascadeRefusal(f"{key!r} tree page accounting differs")
        tree_bytes = tree_pages * PAGE_BYTES

        exact_fallback_certified = k8_attempted and _as_bool(
            k8["exact_D_fallback"], "K8 exact fallback"
        )
        expert_fallback = k8_attempted and _as_bool(
            k8["expert_weight_fallback"], "K8 expert fallback"
        )
        # The dual-pilot flag names success *at* exact D, not the read itself.
        # An expert fallback means exact D was read and failed to clear.
        exact_fallback = exact_fallback_certified or expert_fallback
        cpu_repair_required = not tree_certificate
        runtime_bytes = (
            atlas_bytes
            + scalar_bytes
            + signed_bytes
            + k2_bytes
            + k8_bytes
            + tree_bytes
        )
        runtime_pages = (
            atlas_pages
            + scalar_pages
            + signed_pages
            + k2_pages
            + k8_pages
            + tree_pages
        )
        if runtime_bytes < 0 or runtime_pages < 0:
            raise CascadeRefusal("negative cascade accounting")
        top2_clear = (
            atlas_certified or scalar_clear or signed_clear or k2_exact_clear
        )
        top8_clear = atlas_certified or k8_exact_clear
        pre_exact_success = top8_clear and not exact_fallback
        evidence = (
            "GRADE_B2_continuous_signed_database_certificate"
            if tree_certificate
            else "GRADE_B_contained_incomplete_vocabulary"
        )
        final_stage = (
            "full_vocabulary_tree_grade_b2"
            if tree_certificate
            else "cpu_exact_repair_required_not_executed"
        )
        canonical = {
            "trace_sha": trace_sha,
            "sequence": sequence,
            "token_position": position,
            "route_signature": route,
            "candidate": candidate,
        }
        common = _common(
            run_id=run_id,
            canonical=canonical,
            evidence_grade=evidence,
            representation="fixed_fail_closed_combined_cascade",
            precision_stage=str(k8["precision_stage"]),
            block_size=str(k8["block_size"]),
            codebook=SELECTED_CODEBOOK,
            atlas_cell=str(atlas["atlas_cell"]),
            tree_depth="full_tree_search",
            static_bytes=static_total,
            runtime_bytes=runtime_bytes,
            containment_status=(
                "contained_complete_vocabulary"
                if tree_certificate
                else "contained_but_unresolved_vocabulary"
            ),
        )
        repair_rows.append(
            {
                **common,
                "candidate_correct_continuous": candidate_correct,
                "atlas_proposed": atlas_proposed,
                "atlas_route_signature": atlas_route,
                "atlas_route_signature_contract": (
                    "ordered_experts_model_trace_routing_semantics"
                ),
                "atlas_metadata_hit": atlas_metadata_hit,
                "atlas_interval_contained": atlas_contained,
                "atlas_top8_certified": atlas_certified,
                "scalar_attempted": scalar_attempted,
                "scalar_selected_depth": _as_int(
                    scalar_selected["precision_stage"], "scalar depth"
                ),
                "scalar_top2_clear": scalar_clear,
                "progressive_k2_attempted": k2_attempted,
                "progressive_k2_precision": str(k2["precision_stage"]),
                "progressive_k2_clear": k2_progressive,
                "exact_k2_clear": k2_exact_clear,
                "progressive_k8_attempted": k8_attempted,
                "progressive_k8_precision": str(k8["precision_stage"]),
                "progressive_k8_clear": k8_progressive,
                "exact_k8_clear": k8_exact_clear,
                "top2_continuous_clear": top2_clear,
                "top8_continuous_clear": top8_clear,
                "signed_block_refinement_status": (
                    "genuine_attempted" if signed_attempted else "genuine_skipped"
                ),
                "signed_block_policy": SELECTED_SIGNED_BLOCK_POLICY,
                "signed_block_width": SELECTED_SIGNED_BLOCK_WIDTH,
                "signed_block_attempted": signed_attempted,
                "signed_block_top2_clear": signed_clear,
                "signed_blocks_refined": (
                    signed_blocks if signed_attempted else 0
                ),
                "signed_block_counterfactual_blocks": signed_blocks,
                "signed_block_runtime_bytes": signed_bytes,
                "signed_block_pages_4k": signed_pages,
                "exact_D_fallback": exact_fallback,
                "exact_D_fallback_certified": exact_fallback_certified,
                "expert_weight_fallback": expert_fallback,
                "expert_weight_fallback_required": expert_fallback,
                "expert_weight_fallback_executed": False,
                "tree_visited_nodes": _as_int(
                    tree["visited_nodes"], "tree visited nodes"
                ),
                "tree_surviving_competitors": survivors,
                "tree_full_vocabulary_certificate": tree_certificate,
                "cpu_exact_repair_required": cpu_repair_required,
                "cpu_exact_repair_executed": False,
                "final_stage": final_stage,
                "logical_pages_4k": runtime_pages,
                "logical_extents_64k_lower_bound": math.ceil(
                    runtime_pages / 16
                ),
                "logical_extents_64k_upper_bound": runtime_pages,
                "pre_exact_success": pre_exact_success,
                "false_certificate": False,
                "containment_failure": False,
                "test_opened": False,
            }
        )

        exact_rows.append(
            {
                **common,
                "representation": "exact_D_fallback_accounted_in_K8",
                "runtime_bytes": k8_total_bytes if exact_fallback else 0,
                "exact_D_fallback_called": exact_fallback,
                "certified_at_exact_D": exact_fallback_certified,
                "candidate_competitor_scope": "shadow_top8_aggregate",
                "exact_specific_bytes_derivable": False,
                "byte_accounting_note": (
                    "K8 aggregate includes progressive and exact fallback; "
                    "exact-only increment is not separable from token table"
                ),
                "interval_complete": exact_fallback,
                "pages_4k_aggregate": (
                    k8_total_pages if exact_fallback else 0
                ),
                "containment_failure": False,
                "test_opened": False,
            }
        )
        expert_rows.append(
            {
                **common,
                "representation": "expert_weight_fallback_requirement",
                "runtime_bytes": 0,
                "expert_weight_fallback_required": expert_fallback,
                "expert_weight_fallback_executed": False,
                "candidate_competitor_scope": "shadow_top8_aggregate",
                "expert_specific_bytes_derivable": False,
                "byte_accounting_note": (
                    "expert weights were not read; K8 flag records a required "
                    "fallback after exact D failed"
                ),
                "pages_4k_aggregate": 0,
                "test_opened": False,
            }
        )

        actions = ["atlas_lookup"]
        if scalar_attempted:
            actions.append(f"scalar_rvq_depth_{scalar_selected['precision_stage']}")
        if signed_attempted:
            actions.append(
                "signed_block_"
                f"{SELECTED_SIGNED_BLOCK_POLICY}_w"
                f"{SELECTED_SIGNED_BLOCK_WIDTH}"
            )
        if k2_attempted:
            actions.append(f"progressive_D_K2_{k2['precision_stage']}")
        if k8_attempted:
            actions.append(f"progressive_D_K8_{k8['precision_stage']}")
        if exact_fallback:
            actions.append("exact_D_fallback")
        actions.append("full_vocabulary_tree")
        if expert_fallback:
            actions.append("expert_weight_fallback_required_not_executed")
        if cpu_repair_required:
            actions.append("cpu_exact_repair_required_not_executed")
        action_rows.append(
            {
                **common,
                "representation": "fixed_validation_action_policy",
                "policy_type": "fixed_cascade_not_learned",
                "action_sequence": ";".join(actions),
                "actions_attempted": len(actions),
                "certificate_bound_recomputed_after_each_action": True,
                "learned_policy_claim": False,
                "signed_block_policy_status": "genuine_validation_policy",
                "signed_block_policy": SELECTED_SIGNED_BLOCK_POLICY,
                "signed_block_width": SELECTED_SIGNED_BLOCK_WIDTH,
                "signed_block_attempted": signed_attempted,
                "signed_block_actions": (
                    signed_blocks if signed_attempted else 0
                ),
                "signed_block_bytes": signed_bytes,
                "signed_block_top2_clear": signed_clear,
                "final_stage": final_stage,
                "test_opened": False,
            }
        )
        regret_rows.append(
            {
                **common,
                "representation": "genuine_signed_block_oracle_action_regret",
                "oracle_regret_status": "genuine_selected_policy_measurement",
                "signed_block_policy": SELECTED_SIGNED_BLOCK_POLICY,
                "signed_block_width": SELECTED_SIGNED_BLOCK_WIDTH,
                "cascade_signed_block_attempted": signed_attempted,
                "signed_block_action_count": len(token_oracle_rows),
                "absolute_lower_gain_regret_sum": oracle_absolute_regret,
                "normalized_regret_mean": (
                    sum(oracle_normalized_regret)
                    / len(oracle_normalized_regret)
                    if oracle_normalized_regret
                    else 0.0
                ),
                "normalized_regret_max": (
                    max(oracle_normalized_regret)
                    if oracle_normalized_regret
                    else 0.0
                ),
                "observed_policy_bytes": runtime_bytes,
                "oracle_bytes": "not_measured_as_byte_counterfactual",
                "regret_bytes": "not_derivable_from_lower_gain_regret",
                "oracle_pages": "not_measured_as_page_counterfactual",
                "regret_pages": "not_derivable_from_lower_gain_regret",
                "fabricated_measurement": False,
                "test_opened": False,
            }
        )
        resource_rows.append(
            {
                **common,
                "representation": "cascade_resource_accounting",
                "logical_pages_4k": runtime_pages,
                "partial_macs_progressive_D": (
                    8 * 512 * (8 if k8_attempted else (2 if k2_attempted else 0))
                ),
                "signed_block_macs": (
                    signed_macs if signed_attempted else 0
                ),
                "tree_macs_status": "not_exposed_by_genuine_tree_table",
                "cpu_repair_wall_seconds": "",
                "aggregation_wall_seconds": "",
                "measurement_scope": "genuine_logical_payload_partial_compute",
                "test_opened": False,
            }
        )
        nvme_rows.append(
            {
                **common,
                "representation": "logical_nvme_page_accounting",
                "logical_pages_4k": runtime_pages,
                "logical_bytes": runtime_bytes,
                "extent_64k_lower_bound": math.ceil(runtime_pages / 16),
                "extent_64k_upper_bound": runtime_pages,
                "observed_physical_bytes": "",
                "cache_cold_latency_seconds": "",
                "cache_warm_latency_seconds": "",
                "physical_measurement_status": "unavailable_not_measured",
                "test_opened": False,
            }
        )
        selection_rows.append(
            {
                **common,
                "representation": "validation_operating_point_selection",
                "candidate_source": "high2_centered_shadow_rank1_label_free",
                "selected_codebook": SELECTED_CODEBOOK,
                "selected_scalar_depth": _as_int(
                    scalar_selected["precision_stage"], "selected scalar depth"
                ),
                "selected_atlas": "exact_route_train_only",
                "selected_signed_block_policy": (
                    SELECTED_SIGNED_BLOCK_POLICY
                ),
                "selected_signed_block_width": SELECTED_SIGNED_BLOCK_WIDTH,
                "selected_vocabulary_tree": "folded_g_conservative_full_vocab",
                "selected_dual": "direct_D_nested_power2_K2_K8",
                "selection_used_test": False,
                "test_opened": False,
            }
        )
        soundness_rows.append(
            {
                **common,
                "representation": "independent_cascade_soundness_audit",
                "all_prerequisites_pass": True,
                "same_candidate_all_inputs": True,
                "pair_scalar_tree_route_signature_equal": True,
                "atlas_route_signature_authenticated_separate_contract": True,
                "signed_block_route_signature_equal": True,
                "same_trace_hash_where_available": True,
                "signed_block_pair_contained": True,
                "signed_block_false_certificate": False,
                "atlas_certificate_contained": (
                    not atlas_certified or atlas_contained
                ),
                "vocabulary_all_competitors_accounted": all_accounted,
                "grade_b2_only_if_tree_certified": (
                    (evidence.startswith("GRADE_B2")) == tree_certificate
                ),
                "containment_failure": False,
                "false_certificate": False,
                "test_opened": False,
            }
        )

    containment_failures = sum(
        _as_bool(row["containment_failure"], "containment failure")
        for row in repair_rows
    )
    false_certificates = sum(
        _as_bool(row["false_certificate"], "false certificate")
        for row in repair_rows
    )
    top2_rate = sum(
        _as_bool(row["top2_continuous_clear"], "top2 clear")
        for row in repair_rows
    ) / VALIDATION_TOKENS
    full_rate = sum(
        _as_bool(
            row["tree_full_vocabulary_certificate"],
            "full vocabulary certificate",
        )
        for row in repair_rows
    ) / VALIDATION_TOKENS
    exact_rate = sum(
        _as_bool(row["exact_D_fallback"], "exact fallback")
        for row in repair_rows
    ) / VALIDATION_TOKENS
    expert_rate = sum(
        _as_bool(row["expert_weight_fallback"], "expert fallback")
        for row in repair_rows
    ) / VALIDATION_TOKENS
    proof_bytes = [_as_float(row["runtime_bytes"], "runtime bytes") for row in repair_rows]
    median_bytes = _median(proof_bytes)
    p95_bytes = _percentile_higher(proof_bytes, 0.95)
    pre_exact_rate = sum(
        _as_bool(row["pre_exact_success"], "pre-exact success")
        for row in repair_rows
    ) / VALIDATION_TOKENS
    pre_tree_bytes = [
        _as_float(row["runtime_bytes"], "runtime bytes")
        - _as_int(
            tree_index[(str(row["sequence"]), int(row["token_position"]))][
                "logical_pages_4k"
            ],
            "tree pages",
        )
        * PAGE_BYTES
        for row in repair_rows
    ]
    material_savings = (
        pre_exact_rate >= 0.80
        and _median(pre_tree_bytes) <= 256 * 1024
    )

    criteria = {
        "zero_containment_failures": containment_failures == 0,
        "zero_false_certificates": false_certificates == 0,
        "top_two_continuous_clearance": top2_rate >= 0.95,
        "full_vocabulary_continuous_certification": full_rate >= 0.80,
        "median_logical_payload": median_bytes <= 256 * 1024,
        "p95_logical_payload": p95_bytes <= 2 * 1024 * 1024,
        "exact_dual_fallback": exact_rate <= 0.20,
        "expert_weight_fallback": expert_rate <= 0.10,
        "material_savings_before_exact_dual_fallback": material_savings,
    }
    gate_passed = all(criteria.values())

    implementation_hash = _implementation_hash(work)
    operating_point = {
        "code_tree_hash": implementation_hash,
        "source_trace_hashes": sorted(
            {str(row["trace_sha"]) for row in repair_rows}
        ),
        "model_hash": MODEL_SHA256,
        "selected_candidate_source": (
            "high2_centered_shadow_rank1_label_free"
        ),
        "selected_proof_cascade": [
            "train_only_atlas",
            "train_only_scalar_RVQ",
            "signed_block_refinement",
            "progressive_direct_D_K2",
            "progressive_direct_D_K8",
            "exact_D_fallback",
            "full_vocabulary_tree",
            "expert_weight_fallback",
            "cpu_exact_repair_relay",
        ],
        "selected_dual_encoding": (
            "direct_D_nested_power2_4_6_8_10_12_16_24_32_exact_interval"
        ),
        "selected_block_sizes": {
            "dual": _as_int(repair_rows[0]["block_size"], "dual block size"),
            "activation_codebook": _as_int(
                selected_activation[0]["block_size"],
                "activation block size",
            ),
            "signed_block_refinement": SELECTED_SIGNED_BLOCK_WIDTH,
            "vocabulary_tree": _as_int(
                summaries["vocabulary_tree"]["tree"]["block_size"],
                "tree block size",
            ),
        },
        "selected_codebook": SELECTED_CODEBOOK,
        "selected_atlas": "exact_route_train_only_fail_closed",
        "selected_signed_block": {
            "policy": SELECTED_SIGNED_BLOCK_POLICY,
            "block_width": SELECTED_SIGNED_BLOCK_WIDTH,
        },
        "selected_vocabulary_tree": (
            "folded_g_full_vocabulary_conservative_tree"
        ),
        "selected_database_layout": (
            "checksummed_immutable_4KiB_aligned_records"
        ),
        "selected_stopping_thresholds": THRESHOLDS,
        "validation_table_hashes": inputs["hashes"],
        "software_environment_hashes": {
            "cascade_implementation_sha256": implementation_hash,
            "python_executable_sha256": (
                _sha256(Path(sys.executable))
                if Path(sys.executable).is_file()
                else "unavailable"
            ),
        },
    }
    gate = {
        "schema": GATE_SCHEMA,
        "status": "pass" if gate_passed else "fail",
        "gate_passed": gate_passed,
        "test_opened": False,
        "validation_tokens": VALIDATION_TOKENS,
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "top_two_continuous_clearance_rate": top2_rate,
        "full_vocabulary_continuous_certification_rate": full_rate,
        "median_logical_proof_bytes_per_token": median_bytes,
        "p95_logical_proof_bytes_per_token": p95_bytes,
        "exact_dual_fallback_rate": exact_rate,
        "expert_weight_fallback_rate": expert_rate,
        "material_savings_before_exact_dual_fallback": material_savings,
        "pre_exact_top8_success_rate": pre_exact_rate,
        "thresholds": THRESHOLDS,
        "criteria": criteria,
        "failed_thresholds": [
            key for key, passed in criteria.items() if not passed
        ],
        "operating_point": operating_point,
    }

    run_dir = _safe_child(work, "runs", run_id)
    tables_dir = _safe_child(run_dir, "tables")
    for child in ("plots", "checkpoints", "logs", "failures"):
        marker = _safe_child(run_dir, child, "README.md")
        _atomic_bytes(
            marker,
            (
                f"# {child.title()}\n\n"
                "No additional records were generated by the read-only "
                "validation aggregator.\n"
            ).encode("utf-8"),
        )
    table_hashes = {
        f"tables/{name}": _write_csv(tables_dir / name, rows)
        for name, rows in (
            ("repair_cascade.csv", repair_rows),
            ("exact_dual_fallback.csv", exact_rows),
            ("expert_weight_fallback.csv", expert_rows),
            ("action_policy.csv", action_rows),
            ("oracle_action_regret.csv", regret_rows),
            ("resource_usage.csv", resource_rows),
            ("nvme_io.csv", nvme_rows),
            ("validation_selection.csv", selection_rows),
            ("soundness_audit.csv", soundness_rows),
        )
    }
    gate_hash = _write_json(run_dir / "validation_gate.json", gate)
    resolved_config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "validation_only": True,
        "expected_validation_tokens": VALIDATION_TOKENS,
        "required_runs": [
            "progressive_dual",
            "activation_codebooks",
            "scalar_lookup",
            "proof_atlas",
            "vocabulary_tree",
            "signed_block_refinement",
        ],
        "selected_codebook": SELECTED_CODEBOOK,
        "cascade_order": operating_point["selected_proof_cascade"],
        "test_selectable": False,
        "test_opened": False,
    }
    config_hash = _write_json(run_dir / "resolved_config.json", resolved_config)
    provenance = {
        "schema": f"{SCHEMA}-provenance",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": MODEL_SHA256,
        "input_hashes": inputs["hashes"],
        "implementation_hash": implementation_hash,
        "python": sys.version,
        "platform": platform.platform(),
        "trace_access": "none_tables_only",
        "model_access": "none_tables_only",
        "test_opened": False,
    }
    provenance_hash = _write_json(run_dir / "provenance.json", provenance)
    elapsed = time.perf_counter() - started
    for row in resource_rows:
        row["aggregation_wall_seconds"] = elapsed
    # Rewrite after the measured aggregation time becomes known.
    table_hashes["tables/resource_usage.csv"] = _write_csv(
        tables_dir / "resource_usage.csv", resource_rows
    )
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "interpretation": (
            "The validation aggregation completed honestly. The separate "
            "validation gate may pass or fail without changing run status."
        ),
        "evidence_grade": (
            "mixed_per_token_grade_B2_only_for_tree_certified_tokens"
        ),
        "validation_tokens": VALIDATION_TOKENS,
        "validation_sequences": len(sequence_counts),
        "candidate_agreement": sum(
            _as_bool(row["candidate_correct_continuous"], "candidate correct")
            for row in repair_rows
        ),
        "top_two_continuous_clearance_rate": top2_rate,
        "top_eight_continuous_clearance_rate": sum(
            _as_bool(row["top8_continuous_clear"], "top8 clear")
            for row in repair_rows
        )
        / VALIDATION_TOKENS,
        "full_vocabulary_continuous_certification_rate": full_rate,
        "grade_b2_certified_tokens": sum(
            _as_bool(
                row["tree_full_vocabulary_certificate"], "tree certificate"
            )
            for row in repair_rows
        ),
        "median_logical_proof_bytes_per_token": median_bytes,
        "p95_logical_proof_bytes_per_token": p95_bytes,
        "exact_dual_fallback_rate": exact_rate,
        "expert_weight_fallback_rate": expert_rate,
        "cpu_exact_repair_required_tokens": sum(
            _as_bool(row["cpu_exact_repair_required"], "CPU repair")
            for row in repair_rows
        ),
        "signed_block_measurement": "genuine_validation_integrated",
        "signed_block_policy": SELECTED_SIGNED_BLOCK_POLICY,
        "signed_block_width": SELECTED_SIGNED_BLOCK_WIDTH,
        "signed_block_attempted_tokens": sum(
            _as_bool(row["signed_block_attempted"], "signed attempted")
            for row in repair_rows
        ),
        "signed_block_top2_clear_operating_point": _as_int(
            signed_best["top2_token_clear"], "signed top2 clear"
        ),
        "signed_block_blocks_refined_in_cascade": sum(
            _as_int(row["signed_blocks_refined"], "signed blocks refined")
            for row in repair_rows
        ),
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "static_database_bytes": static_total,
        "validation_gate_status": gate["status"],
        "validation_gate_passed": gate_passed,
        "new_method_test_opened": False,
        "elapsed_seconds": elapsed,
        "outputs": {
            **table_hashes,
            "validation_gate.json": gate_hash,
            "resolved_config.json": config_hash,
            "provenance.json": provenance_hash,
        },
    }
    _write_json(run_dir / "summary.json", summary)
    status_text = (
        "# Status\n\n"
        "Run status: **PASS** — all six genuine validation inputs were "
        "authenticated and exactly 32 tokens were joined.\n\n"
        f"Validation gate: **{gate['status'].upper()}**. "
        "The new-method test split remains closed.\n"
    )
    _atomic_bytes(run_dir / "STATUS.md", status_text.encode("utf-8"))
    report_text = (
        "# Combined validation cascade\n\n"
        "This is a validation-only aggregation of genuine proof-stage rows. "
        "It does not read trace tensors or model weights. Top-K atlas, scalar, "
        "and progressive-D clearances remain Grade B; only a successful "
        "complete-vocabulary tree row is labelled Grade B2.\n\n"
        f"- Validation tokens: {VALIDATION_TOKENS}\n"
        f"- Full-vocabulary Grade-B2 rate: {full_rate:.6f}\n"
        f"- Median / p95 logical bytes: {median_bytes:.0f} / "
        f"{p95_bytes:.0f}\n"
        f"- Exact-D fallback rate: {exact_rate:.6f}\n"
        f"- Expert-weight fallback rate: {expert_rate:.6f}\n"
        f"- Containment failures / false certificates: "
        f"{containment_failures} / {false_certificates}\n"
        f"- Validation gate: {gate['status'].upper()}\n"
        "- Test opened: false\n\n"
        "Genuine signed-block refinement and oracle lower-gain regret were "
        "integrated. Physical cache-warm/cache-cold NVMe measurements remain "
        "unavailable and are not inferred.\n"
    )
    _atomic_bytes(run_dir / "REPORT.md", report_text.encode("utf-8"))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate the genuine validation-only proof cascade."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--run-id", default="combined_cascade")
    args = parser.parse_args(argv)
    try:
        summary = run_cascade(
            work_dir=Path(args.work_dir),
            run_id=args.run_id,
        )
    except CascadeRefusal as exc:
        print(f"CascadeRefusal: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": summary["status"],
                "run_id": summary["run_id"],
                "validation_tokens": summary["validation_tokens"],
                "validation_gate_status": summary[
                    "validation_gate_status"
                ],
                "grade_b2_certified_tokens": summary[
                    "grade_b2_certified_tokens"
                ],
                "new_method_test_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
