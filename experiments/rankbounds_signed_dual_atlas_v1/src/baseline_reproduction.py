"""Fail-closed, independently recomputed Stage-0 baseline.

This module intentionally uses only the Python standard library and reads a
small, explicit allow-list of immutable source evidence.  In particular, it
never opens a test-shard manifest, tensor, target, or logit payload.  Test
status is established from already-published split/run metadata only.

The baseline is diagnostic evidence.  No result produced here is a token
certificate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


RUN_ID = "baseline_reproduction"
SCHEMA = "rankbounds-signed-dual-atlas-baseline-v1"
SOURCE_BRANCH = "agent/rankbounds-affine-certificate-v1"
SOURCE_CHECKPOINT = "34ae6a40dc324236ec9b97fc7a7a88c9338aa351"
SOURCE_PARENT_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_CAPTURE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"


class BaselineFailure(RuntimeError):
    """Raised whenever source evidence cannot reproduce the frozen baseline."""

    def __init__(self, code: str, message: str, details: Any | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


def require(condition: bool, code: str, message: str, details: Any | None = None) -> None:
    if not condition:
        raise BaselineFailure(code, message, details)


@dataclass(frozen=True)
class EvidenceSpec:
    root: str
    relative_path: str
    sha256: str


# The allow-list is deliberately restricted to aggregate source evidence and
# train/validation tables.  No path descends into a *_test_* trace shard.
EVIDENCE_SPECS: Mapping[str, EvidenceSpec] = {
    "source_experiment_config": EvidenceSpec(
        "source",
        "config/experiment.json",
        "dda2fd94091145e00ad1ee12ae8123568d9791974886c3f63ee771e793f42d4b",
    ),
    "source_split_manifest": EvidenceSpec(
        "source",
        "config/split_manifest.json",
        "6b5b98673064e9f9e24bdb833107135d0f1a17eb1f6eec1f156036a99f04ab52",
    ),
    "source_report": EvidenceSpec(
        "source",
        "REPORT.md",
        "63abe55109d9d2199c84a85a5d2f52d07d9d8a350b98e09f3b26cdd04b5477b0",
    ),
    "source_summary": EvidenceSpec(
        "source",
        "artifacts/summary.json",
        "73785b13fd5fcbd577d28f738362ab088d6a572aae947119700674ffcd837b3b",
    ),
    "gap_summary": EvidenceSpec(
        "source",
        "runs/gap_decomposition/summary.json",
        "242e1ebbbe666156623da2bd71f2100c1c22c039bd919dc27742f48f7cd99fdf",
    ),
    "gap_rows": EvidenceSpec(
        "source",
        "runs/gap_decomposition/tables/token_gap_decomposition.csv",
        "2bbba8fa3f42939d23986000921056dd271812d9ab45414d1eb985d82a1a1420",
    ),
    "gap_oracles": EvidenceSpec(
        "source",
        "runs/gap_decomposition/tables/gap_oracles.csv",
        "870c0f1c01d93e02222cc285a67c7ca6c0183b07dac84d5fcd1855017c5b4d81",
    ),
    "gap_soundness": EvidenceSpec(
        "source",
        "runs/gap_decomposition/tables/soundness_audit.csv",
        "fee928f93f547207ee7b31cc9608104ef6fdf2fe44936fd124a5c09b246d60fc",
    ),
    "basis_summary": EvidenceSpec(
        "source",
        "runs/basis_screen/summary.json",
        "647146be4dafafa711bfed596c837c488d256fbc968a19f2b8174cf4f09ec9f0",
    ),
    "basis_soundness": EvidenceSpec(
        "source",
        "runs/basis_screen/tables/soundness_audit.csv",
        "ce62086a251b7505ba6b95e2efe02fb5785ef70e7320ae3fd02be5acc8c5558f",
    ),
    "blockwise_summary": EvidenceSpec(
        "source",
        "runs/blockwise_screen/summary.json",
        "8904a899051d23f65a9e00c1c58e14397358a2247809908861311d942e9712f2",
    ),
    "blockwise_bounds": EvidenceSpec(
        "source",
        "runs/blockwise_screen/tables/blockwise_bounds.csv",
        "9a5d2cc8639ed06976d33c79ce1517f61e48d4e3508f0a59de7f517dc97adbb7",
    ),
    "blockwise_pairs": EvidenceSpec(
        "source",
        "runs/blockwise_screen/tables/blockwise_pair_results.csv",
        "b561cb1b1d11c5d600c36343e0e7cd3b862e3cf9bd98bd1deaae6f3d56eabbae",
    ),
    "blockwise_soundness": EvidenceSpec(
        "source",
        "runs/blockwise_screen/tables/soundness_audit.csv",
        "936a3196b6b1463cbd1ce70d540d768e2611098d9003cc3419a4aa149030af92",
    ),
    "affine_summary": EvidenceSpec(
        "source",
        "runs/affine_core_screen/summary.json",
        "07300ed60a4496335e4eebf1829dcefc9cfd43d6d32c9687e3463a135542617c",
    ),
    "affine_results": EvidenceSpec(
        "source",
        "runs/affine_core_screen/tables/shared_affine_core_results.csv",
        "5b58551e2700195d2cb42b6486cca868929494726bdbc9c8471b65096fb434b2",
    ),
    "affine_pairs": EvidenceSpec(
        "source",
        "runs/affine_core_screen/tables/shared_affine_core_pair_results.csv",
        "b03eaf4e707ed7ed574372bcf4ae9dedc743295bb97dc7e7096df44497efedfe",
    ),
    "affine_soundness": EvidenceSpec(
        "source",
        "runs/affine_core_screen/tables/soundness_audit.csv",
        "495c099d08631b74869d168b64ed9ca5abf349d06f650627653123ca8f4f055e",
    ),
    "repair_summary": EvidenceSpec(
        "source",
        "runs/repair_benchmark/summary.json",
        "4daf42bd6cc10a953656c1411705fa49d73d47abbd715f9a77c9bf81b7e45144",
    ),
    "repair_rows": EvidenceSpec(
        "source",
        "runs/repair_benchmark/tables/repair_benchmark.csv",
        "6536eddc7d5ec7a238d1793fa42f5991ffbac4c2a8b6ab9598869d78e3cb36d3",
    ),
    "trace_split_manifest": EvidenceSpec(
        "trace",
        "corpus/split_manifest.json",
        "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f",
    ),
    "trace_capture_set": EvidenceSpec(
        "trace",
        "traces/pilot_128_q8_contract_20260730/capture_set.json",
        TRACE_CAPTURE_SHA256,
    ),
    "trace_contract": EvidenceSpec(
        "trace",
        "MATHEMATICAL_CONTRACT.md",
        "1552acfb8b6d56dd5724873af86b7f1085dc7bde52c209623682ccbb81acb123",
    ),
    "trace_summary": EvidenceSpec(
        "trace",
        "summary.json",
        "23647c5fa894ce4b6d5ad75ba4504e8b98dee03749548e9b76fa0c5950aad3f9",
    ),
}


TEST_SHARD_PATTERN = re.compile(r"(?:^|_)test(?:_|$)", re.IGNORECASE)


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
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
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
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure(
            "invalid_integer", f"{field} is not an integer", {"field": field, "value": value}
        ) from exc
    require(str(parsed) == str(value) or isinstance(value, int), "noncanonical_integer", f"{field} is noncanonical")
    return parsed


def parse_float(value: Any, *, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure(
            "invalid_float", f"{field} is not a float", {"field": field, "value": value}
        ) from exc
    require(math.isfinite(parsed), "nonfinite_float", f"{field} is not finite", {"value": value})
    return parsed


def median_even(values: Iterable[float]) -> float:
    ordered = sorted(float(value) for value in values)
    require(bool(ordered), "empty_median", "cannot compute a median of zero values")
    require(all(math.isfinite(value) for value in ordered), "nonfinite_median", "median input is nonfinite")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def token_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    sequence = row.get("sequence_id") or row.get("sequence") or ""
    candidate = row.get("candidate_token") or row.get("candidate") or ""
    return (
        row.get("trace_sha", ""),
        sequence,
        row.get("token_position", ""),
        candidate,
    )


def aggregate_two_competitor_tokens(
    rows: Sequence[Mapping[str, Any]],
    *,
    clear_field: str,
    competitor_fields: Sequence[str] = ("competitor_token", "competitor"),
) -> dict[str, int]:
    require(bool(rows), "empty_pair_rows", "no candidate/competitor rows were supplied")
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(token_key(row), []).append(row)
    clear_tokens = 0
    clear_pairs = 0
    for key, group in groups.items():
        require(len(group) == 2, "bad_competitor_count", "token does not have exactly two rows", {"key": key, "rows": len(group)})
        competitors: list[str] = []
        for row in group:
            competitor = ""
            for field in competitor_fields:
                competitor = str(row.get(field, ""))
                if competitor:
                    break
            require(bool(competitor), "missing_competitor", "competitor identifier is empty", {"key": key})
            competitors.append(competitor)
        require(
            len(set(competitors)) == 2,
            "duplicate_competitor",
            "token has duplicate competitor rows",
            {"key": key, "competitors": competitors},
        )
        flags = [bool(row[clear_field]) for row in group]
        clear_pairs += sum(flags)
        if all(flags):
            clear_tokens += 1
    return {
        "pairs": len(rows),
        "pair_clear": clear_pairs,
        "tokens": len(groups),
        "token_clear": clear_tokens,
    }


def assert_no_test_payload_path(path: Path, *, trace_root: Path) -> None:
    resolved = path.resolve()
    trace_resolved = trace_root.resolve()
    if resolved.is_relative_to(trace_resolved / "traces"):
        relative = resolved.relative_to(trace_resolved / "traces")
        # Aggregate capture_set.json is safe; any descendant shard with a
        # test-like directory component is forbidden.
        for component in relative.parts[:-1]:
            if TEST_SHARD_PATTERN.search(component):
                raise BaselineFailure(
                    "test_payload_access_forbidden",
                    "evidence allow-list descends into a test trace shard",
                    {"path": str(resolved)},
                )


class EvidenceReader:
    """Hash-verifying reader for the immutable evidence allow-list."""

    def __init__(self, source_root: Path, trace_root: Path):
        self.roots = {
            "source": source_root.resolve(),
            "trace": trace_root.resolve(),
        }
        self._cache: dict[str, bytes] = {}
        self.access_log: list[dict[str, Any]] = []

    def path_for(self, name: str) -> Path:
        require(name in EVIDENCE_SPECS, "unknown_evidence", "evidence key is not allow-listed", {"name": name})
        spec = EVIDENCE_SPECS[name]
        root = self.roots[spec.root]
        path = (root / Path(spec.relative_path)).resolve()
        require(path.is_relative_to(root), "evidence_path_escape", "evidence path escapes its immutable root", {"name": name})
        assert_no_test_payload_path(path, trace_root=self.roots["trace"])
        return path

    def bytes(self, name: str) -> bytes:
        if name in self._cache:
            return self._cache[name]
        spec = EVIDENCE_SPECS[name]
        path = self.path_for(name)
        require(path.is_file(), "missing_evidence", "required source evidence is missing", {"name": name, "path": str(path)})
        with path.open("rb") as handle:
            data = handle.read()
        observed = sha256_bytes(data)
        require(
            observed == spec.sha256,
            "evidence_hash_mismatch",
            "required source evidence hash changed",
            {"name": name, "path": str(path), "expected": spec.sha256, "observed": observed},
        )
        self._cache[name] = data
        self.access_log.append(
            {
                "name": name,
                "path": str(path),
                "root": spec.root,
                "relative_path": spec.relative_path,
                "bytes": len(data),
                "sha256": observed,
                "access": "read_only",
                "test_payload": False,
            }
        )
        return data

    def text(self, name: str) -> str:
        try:
            return self.bytes(name).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BaselineFailure("invalid_utf8", "evidence is not UTF-8", {"name": name}) from exc

    def json(self, name: str) -> Any:
        try:
            return json.loads(self.text(name))
        except json.JSONDecodeError as exc:
            raise BaselineFailure("invalid_json", "evidence JSON cannot be parsed", {"name": name}) from exc

    def csv(self, name: str) -> list[dict[str, str]]:
        stream = io.StringIO(self.text(name), newline="")
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, "missing_csv_header", "evidence CSV has no header", {"name": name})
        rows = list(reader)
        for index, row in enumerate(rows):
            require(None not in row, "malformed_csv_row", "CSV row has excess fields", {"name": name, "row": index})
            require(all(value is not None for value in row.values()), "short_csv_row", "CSV row has missing fields", {"name": name, "row": index})
        return rows

    def verify_all(self) -> None:
        for name in sorted(EVIDENCE_SPECS):
            self.bytes(name)


def json_path(value: Any, path: Sequence[str]) -> Any:
    current = value
    for component in path:
        require(isinstance(current, dict), "missing_json_path", "JSON path enters a non-object", {"path": list(path)})
        require(component in current, "missing_json_path", "JSON path is absent", {"path": list(path)})
        current = current[component]
    return current


def assert_table_identity(rows: Sequence[Mapping[str, str]], *, table: str) -> None:
    require(bool(rows), "empty_table", "source table is empty", {"table": table})
    for index, row in enumerate(rows):
        require(
            row.get("model_sha") == MODEL_SHA256,
            "table_model_mismatch",
            "source table model SHA differs from the authoritative model",
            {"table": table, "row": index, "observed": row.get("model_sha")},
        )
        require(
            row.get("source_commit") == SOURCE_PARENT_COMMIT,
            "table_source_commit_mismatch",
            "source table trace-parent commit differs from the frozen parent",
            {"table": table, "row": index, "observed": row.get("source_commit")},
        )


def check_corpus(reader: EvidenceReader) -> dict[str, Any]:
    source_split = reader.json("source_split_manifest")
    trace_split = reader.json("trace_split_manifest")
    capture = reader.json("trace_capture_set")

    require(source_split.get("policy") == "whole_sequence_no_overlap", "split_policy_mismatch", "source split policy changed")
    require(source_split.get("test_opened") is False, "test_already_open", "source split metadata says test was opened")
    require(trace_split.get("schema") == "rankbounds-token-certification-corpus-v1", "trace_split_schema", "trace split schema changed")
    require(trace_split.get("sequence_count") == 16, "sequence_count", "trace split does not contain 16 sequences")
    require(trace_split.get("requested_committed_positions_total") == 128, "position_count", "trace split does not declare 128 positions")
    require(json_path(trace_split, ("isolation_contract", "cross_split_sequence_overlap")) == 0, "split_overlap", "trace split has overlap")
    require(json_path(trace_split, ("isolation_contract", "sequence_ids_unique")) is True, "duplicate_sequence_id", "trace split sequence IDs are not unique")

    expected_counts = {
        "train": {"sequences": 8, "tokens": 64},
        "validation": {"sequences": 4, "tokens": 32},
        "test": {"sequences": 4, "tokens": 32},
    }
    source_sets: dict[str, set[str]] = {}
    trace_sets: dict[str, set[str]] = {}
    for split, expected in expected_counts.items():
        source_info = json_path(source_split, (split,))
        trace_info = json_path(trace_split, ("splits", split))
        source_ids = list(source_info.get("sequences", []))
        trace_ids = list(trace_info.get("sequence_ids", []))
        require(len(source_ids) == expected["sequences"], "source_split_count", "source split sequence count changed", {"split": split})
        require(source_info.get("tokens") == expected["tokens"], "source_token_count", "source token count changed", {"split": split})
        require(source_info.get("token_positions_per_sequence") == 8, "positions_per_sequence", "positions per sequence changed", {"split": split})
        require(trace_info.get("sequence_count") == expected["sequences"], "trace_split_count", "trace sequence count changed", {"split": split})
        require(set(source_ids) == set(trace_ids), "split_membership_mismatch", "source/trace split membership differs", {"split": split})
        source_sets[split] = set(source_ids)
        trace_sets[split] = set(trace_ids)
    require(not (source_sets["train"] & source_sets["validation"]), "split_overlap", "train/validation overlap")
    require(not (source_sets["train"] & source_sets["test"]), "split_overlap", "train/test overlap")
    require(not (source_sets["validation"] & source_sets["test"]), "split_overlap", "validation/test overlap")
    require(len(set().union(*source_sets.values())) == 16, "sequence_union", "split union is not 16 unique sequences")

    require(capture.get("schema") == "rankbounds-token-certification-capture-set-v1", "capture_schema", "capture schema changed")
    require(capture.get("run_status") == "complete", "capture_incomplete", "capture set is incomplete")
    require(capture.get("model_sha256") == MODEL_SHA256, "capture_model", "capture model SHA changed")
    require(capture.get("split_manifest_sha256") == EVIDENCE_SPECS["trace_split_manifest"].sha256, "capture_split_hash", "capture references a different split manifest")
    require(capture.get("sequence_count_target") == 16, "capture_sequence_count", "capture target sequence count changed")
    require(capture.get("committed_positions_per_sequence_target") == 8, "capture_positions_per_sequence", "capture positions/sequence changed")
    require(capture.get("committed_positions_target") == 128, "capture_position_target", "capture target positions changed")
    require(capture.get("committed_positions_observed") == 128, "capture_position_observed", "capture observed positions changed")
    require(capture.get("whole_sequence_split_isolation") is True, "capture_split_isolation", "capture split isolation is false")

    return {
        "sequences": 16,
        "positions": 128,
        "split_sequences": {"train": 8, "validation": 4, "test": 4},
        "split_positions": {"train": 64, "validation": 32, "test": 32},
        "whole_sequence_split": True,
        "cross_split_overlap": 0,
    }


def check_scope(reader: EvidenceReader) -> tuple[str, list[str]]:
    config = reader.json("source_experiment_config")
    source_report = reader.text("source_report")
    trace_contract = reader.text("trace_contract")
    require(config.get("model_sha256") == MODEL_SHA256, "config_model", "source experiment model SHA changed")
    require(config.get("source_commit") == SOURCE_PARENT_COMMIT, "config_source_commit", "source experiment parent commit changed")
    require(config.get("work_package") == "final_selected_expert_down_only", "scope_changed", "approximation scope changed")

    report_markers = (
        "Approximation scope: `final_selected_expert_down_only`",
        "exact route, routing",
        "weights, gate/up, materialized SwiGLU input, shared expert, earlier layers,",
        "and target trajectory were held fixed.",
    )
    contract_markers = (
        "At Level 3 the final-MoE input, route, weights, gate/up results, and",
        "materialised down inputs are exact captured target values.",
        "Only the eight",
        "selected routed down projections are approximated.",
        "Captured shared-expert and residual branches are held",
        "fixed.",
    )
    for marker in report_markers:
        require(marker in source_report, "scope_report_marker", "source report scope marker is absent", {"marker": marker})
    for marker in contract_markers:
        require(marker in trace_contract, "scope_contract_marker", "trace contract scope marker is absent", {"marker": marker})

    exact_components = [
        "earlier_layers",
        "final_layer_input",
        "router",
        "selected_experts",
        "routing_weights",
        "gate",
        "up",
        "materialized_swiglu_down_input",
        "shared_expert",
        "other_residual_branches",
    ]
    return "final_selected_expert_down_only", exact_components


def check_rank64_geometry(reader: EvidenceReader) -> dict[str, Any]:
    all_rows = reader.csv("gap_rows")
    selected = [
        row
        for row in all_rows
        if row["split"] == "validation"
        and row["rank"] == "64"
        and row["right_rank"] == "64"
        and row["method"] == "signed_gap_decomposition"
    ]
    assert_table_identity(selected, table="gap_rows_rank64_validation")
    require(len(selected) == 64, "geometry_row_count", "rank-64 validation geometry does not have 64 rows")
    require(len({row["sequence"] for row in selected}) == 4, "geometry_sequence_count", "geometry does not have four validation sequences")
    grouped = aggregate_two_competitor_tokens(
        [{**row, "_clear": True} for row in selected], clear_field="_clear"
    )
    require(grouped["tokens"] == 32, "geometry_token_count", "geometry does not have 32 validation tokens")
    require(all(parse_bool(row["active_source_top2_competitor"], field="active_source_top2_competitor") for row in selected), "inactive_competitor", "geometry includes a non-top-two competitor")
    for row in selected:
        for field in ("G_cs_zero_denominator", "G_cancel_zero_denominator", "G_total_zero_denominator"):
            require(not parse_bool(row[field], field=field), "zero_geometry_denominator", "geometry ratio has a zero denominator", {"field": field})
        require(
            abs(parse_float(row["ratio_identity_absolute_error"], field="ratio_identity_absolute_error")) <= 1.0e-12,
            "ratio_identity_failure",
            "gap ratio identity exceeds tolerance",
        )

    medians = {
        field: median_even(parse_float(row[field], field=field) for row in selected)
        for field in ("G_cs", "G_cancel", "G_total")
    }
    expected = {
        "G_cs": 28.231983363234505,
        "G_cancel": 2.2000149383344887,
        "G_total": 61.60540702076942,
    }
    require(medians == expected, "geometry_median_mismatch", "rank-64 geometry medians changed", {"expected": expected, "observed": medians})
    return {"rows": 64, "tokens": 32, **medians}


def check_oracle_ladder(reader: EvidenceReader) -> dict[str, Any]:
    all_rows = reader.csv("gap_oracles")
    methods = (
        "oracle_0_global_cauchy",
        "oracle_1_exact_absolute_experts",
        "oracle_2_signed_expert_aggregation",
    )
    expected = {
        "oracle_0_global_cauchy": {"pairs": 64, "pair_clear": 11, "tokens": 32, "token_clear": 3},
        "oracle_1_exact_absolute_experts": {"pairs": 64, "pair_clear": 63, "tokens": 32, "token_clear": 31},
        "oracle_2_signed_expert_aggregation": {"pairs": 64, "pair_clear": 63, "tokens": 32, "token_clear": 31},
    }
    observed: dict[str, Any] = {}
    for method in methods:
        selected = [
            row
            for row in all_rows
            if row["split"] == "validation" and row["rank"] == "64" and row["method"] == method
        ]
        assert_table_identity(selected, table=f"gap_oracles_{method}")
        require(len(selected) == 64, "oracle_row_count", "oracle method does not have 64 rows", {"method": method})
        recomputed: list[dict[str, Any]] = []
        seen_rows: set[tuple[str, str, str, str, str]] = set()
        for row in selected:
            margin = parse_float(row["shadow_margin"], field="shadow_margin")
            value = parse_float(row["oracle_value"], field="oracle_value")
            clear = margin + value > 0.0 if method == "oracle_2_signed_expert_aggregation" else margin - value > 0.0
            stored = parse_bool(row["pair_clear"], field="pair_clear")
            require(clear == stored, "oracle_boolean_mismatch", "stored oracle pair_clear differs from strict recomputation", {"method": method})
            require(parse_bool(row["active_source_top2_competitor"], field="active_source_top2_competitor"), "inactive_oracle_competitor", "oracle row is not an active source top-two competitor")
            unique_key = (*token_key(row), row["competitor_token"])
            require(unique_key not in seen_rows, "duplicate_oracle_row", "oracle table contains a duplicate row", {"method": method, "key": unique_key})
            seen_rows.add(unique_key)
            recomputed.append({**row, "_clear": clear})
        aggregate = aggregate_two_competitor_tokens(recomputed, clear_field="_clear")
        require(aggregate == expected[method], "oracle_aggregate_mismatch", "oracle aggregate changed", {"method": method, "expected": expected[method], "observed": aggregate})
        observed[method] = aggregate
    return observed


def check_width_one(reader: EvidenceReader) -> dict[str, Any]:
    rows = reader.csv("blockwise_pairs")
    selected = [
        row
        for row in rows
        if row["split"] == "validation"
        and row["basis_method"] == "standard_coordinates"
        and row["right_rank"] == "0"
        and row["output_rank"] == "0"
        and row["block_size"] == "1"
        and row["coefficient_precision"] == "exact_float64"
        and row["method"] == "fixed_width_blockwise_cauchy"
    ]
    assert_table_identity(selected, table="blockwise_width_one")
    require(len(selected) == 64, "width_one_row_count", "width-one standard-coordinate screen does not have 64 rows")
    recomputed: list[dict[str, Any]] = []
    for row in selected:
        margin = parse_float(row["linearized_shadow_margin"], field="linearized_shadow_margin")
        bound = parse_float(row["bound"], field="bound")
        slack = margin - bound
        stored_slack = parse_float(row["nominal_slack"], field="nominal_slack")
        require(math.isclose(slack, stored_slack, rel_tol=1.0e-12, abs_tol=1.0e-12), "width_one_slack_mismatch", "width-one stored slack differs from margin-bound")
        clear = slack > 0.0
        require(clear == parse_bool(row["nominal_pair_clear"], field="nominal_pair_clear"), "width_one_boolean_mismatch", "width-one stored clear differs from strict recomputation")
        require(parse_bool(row["contained"], field="contained"), "width_one_containment_failure", "width-one row is not contained")
        require(parse_bool(row["not_above_global"], field="not_above_global"), "width_one_global_dominance_failure", "width-one bound exceeds global bound")
        recomputed.append({**row, "_clear": clear})
    aggregate = aggregate_two_competitor_tokens(recomputed, clear_field="_clear")
    expected = {"pairs": 64, "pair_clear": 33, "tokens": 32, "token_clear": 14}
    require(aggregate == expected, "width_one_aggregate_mismatch", "width-one clearance changed", {"expected": expected, "observed": aggregate})

    aggregates = [
        row
        for row in reader.csv("blockwise_bounds")
        if row["split"] == "validation"
        and row["basis_method"] == "standard_coordinates"
        and row["right_rank"] == "0"
        and row["output_rank"] == "0"
        and row["block_size"] == "1"
        and row["coefficient_precision"] == "exact_float64"
        and row["method"] == "blockwise_validation_aggregate"
    ]
    require(len(aggregates) == 1, "width_one_summary_rows", "width-one aggregate row is not unique")
    assert_table_identity(aggregates, table="blockwise_bounds_width_one")
    summary = aggregates[0]
    require(parse_int(summary["pairs"], field="pairs") == 64, "width_one_summary_pairs", "width-one aggregate pair count changed")
    require(parse_float(summary["pair_clear_rate"], field="pair_clear_rate") == 0.515625, "width_one_summary_pair_rate", "width-one pair rate changed")
    require(parse_float(summary["token_clear_rate"], field="token_clear_rate") == 0.4375, "width_one_summary_token_rate", "width-one token rate changed")
    require(parse_int(summary["containment_failures"], field="containment_failures") == 0, "width_one_summary_containment", "width-one summary has containment failures")
    require(parse_bool(summary["projection_arithmetic_enclosed"], field="projection_arithmetic_enclosed"), "width_one_projection_not_enclosed", "width-one projection arithmetic is not enclosed")
    return {
        **aggregate,
        "basis_method": "standard_coordinates",
        "right_rank": 0,
        "block_size": 1,
        "median_bound": parse_float(summary["median_bound"], field="median_bound"),
    }


def affine_configuration_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return (
        row["basis_method"],
        row["right_rank"],
        row["output_rank"],
        row["generator_count"],
    )


def check_shared_affine(reader: EvidenceReader) -> dict[str, Any]:
    rows = [
        row
        for row in reader.csv("affine_pairs")
        if row["split"] == "validation" and row["method"] == "shared_two_sided_affine_core"
    ]
    assert_table_identity(rows, table="shared_affine_core_pairs")
    configurations: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        margin = parse_float(row["linearized_shadow_margin"], field="linearized_shadow_margin")
        radius = parse_float(row["total_cross_radius"], field="total_cross_radius")
        slack = margin - radius
        require(math.isclose(slack, parse_float(row["nominal_slack"], field="nominal_slack"), rel_tol=1.0e-12, abs_tol=1.0e-12), "affine_slack_mismatch", "shared-affine stored slack differs from margin-radius")
        clear = slack > 0.0
        require(clear == parse_bool(row["nominal_pair_clear"], field="nominal_pair_clear"), "affine_boolean_mismatch", "shared-affine clear differs from strict recomputation")
        require(parse_bool(row["contained"], field="contained"), "affine_containment_failure", "shared-affine pair is not contained")
        configurations.setdefault(affine_configuration_key(row), []).append({**row, "_clear": clear})
    require(len(configurations) == 6, "affine_configuration_count", "shared-affine configuration count changed")
    per_configuration: dict[str, Any] = {}
    for key, group in sorted(configurations.items()):
        aggregate = aggregate_two_competitor_tokens(group, clear_field="_clear")
        require(aggregate == {"pairs": 64, "pair_clear": 0, "tokens": 32, "token_clear": 0}, "affine_nonzero_clearance", "a shared-affine configuration no longer reproduces 0/32", {"configuration": key, "observed": aggregate})
        per_configuration["/".join(key)] = aggregate

    aggregate_rows = reader.csv("affine_results")
    assert_table_identity(aggregate_rows, table="shared_affine_core_results")
    require(len(aggregate_rows) == 6, "affine_summary_count", "shared-affine aggregate table does not have six rows")
    for row in aggregate_rows:
        require(parse_float(row["pair_clear_rate"], field="pair_clear_rate") == 0.0, "affine_summary_pair_clear", "shared-affine aggregate pair rate is nonzero")
        require(parse_float(row["token_clear_rate"], field="token_clear_rate") == 0.0, "affine_summary_token_clear", "shared-affine aggregate token rate is nonzero")
        require(parse_int(row["containment_failures"], field="containment_failures") == 0, "affine_summary_containment", "shared-affine aggregate has containment failures")

    selected_key = ("activation_pca", "4", "4", "16")
    selected_summary = [row for row in aggregate_rows if affine_configuration_key(row) == selected_key]
    require(len(selected_summary) == 1, "affine_selected_missing", "selected 4x4 shared-affine row is missing")
    return {
        "configurations": len(configurations),
        "all_configurations_token_clear": 0,
        "selected": {
            "basis_method": "activation_pca",
            "right_rank": 4,
            "output_rank": 4,
            "generator_count": 16,
            "pairs": 64,
            "pair_clear": 0,
            "tokens": 32,
            "token_clear": 0,
            "median_radius": parse_float(selected_summary[0]["median_radius"], field="median_radius"),
        },
        "per_configuration": per_configuration,
    }


def check_test_closed_and_grade_c(reader: EvidenceReader) -> tuple[dict[str, Any], dict[str, Any]]:
    source_summary = reader.json("source_summary")
    trace_summary = reader.json("trace_summary")
    summaries = {
        "gap": reader.json("gap_summary"),
        "basis": reader.json("basis_summary"),
        "blockwise": reader.json("blockwise_summary"),
        "affine": reader.json("affine_summary"),
        "repair": reader.json("repair_summary"),
    }
    require(source_summary.get("model_sha256") == MODEL_SHA256, "source_summary_model", "source summary model SHA changed")
    require(source_summary.get("test_authorized") is False, "source_test_authorized", "source summary authorizes test")
    require(source_summary.get("test_evaluated") is False, "source_test_evaluated", "source summary says test evaluated")
    require(source_summary.get("test_split_opened_by_new_method_screens") is False, "source_test_opened", "source new-method screen opened test")
    for name in ("basis", "blockwise", "affine", "repair"):
        require(summaries[name].get("test_opened") is False, "run_test_opened", "a source new-method run opened test", {"run": name})

    require(source_summary.get("certificate_claim") is False, "source_certificate_claim", "source summary makes a certificate claim")
    require(source_summary.get("highest_evidence_grade") == "nominal_affine_geometry", "source_evidence_grade", "source highest evidence grade changed")
    grade_c_rows = json_path(trace_summary, ("evidence_inventory", "grade_c_certificate_row_count"))
    require(grade_c_rows == 0, "grade_c_rows_present", "trace source has Grade-C certificate rows", {"rows": grade_c_rows})

    test_status = {
        "test_authorized": False,
        "test_evaluated": False,
        "test_opened": False,
        "evidence_access": "metadata_only",
        "test_shard_payload_files_read": 0,
    }
    grade_c_status = {
        "grade_c_certificate_rows": 0,
        "certificate_claim": False,
        "highest_source_evidence_grade": "nominal_affine_geometry",
    }
    return test_status, grade_c_status


def count_failed_booleans(
    rows: Sequence[Mapping[str, str]],
    *,
    field: str,
    expected_rows: int,
    table: str,
) -> dict[str, int]:
    require(len(rows) == expected_rows, "soundness_row_count", "soundness audit row count changed", {"table": table, "expected": expected_rows, "observed": len(rows)})
    failed = sum(not parse_bool(row[field], field=f"{table}.{field}") for row in rows)
    require(failed == 0, "containment_failure", "soundness audit contains a failed row", {"table": table, "failed": failed})
    return {"rows_checked": len(rows), "failures": failed}


def check_containment(reader: EvidenceReader) -> dict[str, Any]:
    gap_rows = reader.csv("gap_soundness")
    require(len(gap_rows) == 1, "gap_soundness_rows", "gap soundness summary is not unique")
    gap = gap_rows[0]
    require(parse_int(gap["rows_checked"], field="gap.rows_checked") == 10752, "gap_rows_checked", "gap checked-row count changed")
    require(parse_int(gap["containment_failures"], field="gap.containment_failures") == 0, "gap_containment", "gap audit has containment failures")
    require(parse_bool(gap["passed"], field="gap.passed"), "gap_not_passed", "gap soundness did not pass")
    require(not parse_bool(gap["test_split_opened"], field="gap.test_split_opened"), "gap_test_opened", "gap soundness opened test")

    basis = count_failed_booleans(
        reader.csv("basis_soundness"),
        field="passed",
        expected_rows=5248,
        table="basis_soundness",
    )
    blockwise = count_failed_booleans(
        reader.csv("blockwise_soundness"),
        field="passed",
        expected_rows=19584,
        table="blockwise_soundness",
    )
    affine = count_failed_booleans(
        reader.csv("affine_soundness"),
        field="passed",
        expected_rows=3264,
        table="affine_soundness",
    )
    for name, summary_key in (
        ("gap", "gap_summary"),
        ("basis", "basis_summary"),
        ("blockwise", "blockwise_summary"),
        ("affine", "affine_summary"),
    ):
        summary = reader.json(summary_key)
        require(summary.get("status") == "complete", "incomplete_soundness_run", "soundness source run is incomplete", {"run": name})
        require(summary.get("containment_failures") == 0, "summary_containment_failure", "source run summary has containment failures", {"run": name})

    repairs = reader.csv("repair_rows")
    require(len(repairs) == 16, "repair_row_count", "repair reproduction audit does not have 16 rows")
    repair_failures = 0
    maximum_error = 0.0
    for row in repairs:
        error = parse_float(row["maximum_scalar_reproduction_error"], field="maximum_scalar_reproduction_error")
        tolerance = parse_float(row["reproduction_tolerance"], field="reproduction_tolerance")
        passed = parse_bool(row["reproduction_passed"], field="reproduction_passed")
        require(passed == (error <= tolerance), "repair_boolean_mismatch", "repair pass flag differs from error/tolerance")
        repair_failures += int(not passed)
        maximum_error = max(maximum_error, error)
    repair_summary = reader.json("repair_summary")
    require(repair_summary.get("reproduction_failures") == 0, "repair_summary_failure", "repair summary has failures")
    require(repair_failures == 0, "repair_reproduction_failure", "repair reproduction contains a failed row")

    total_checks = 10752 + basis["rows_checked"] + blockwise["rows_checked"] + affine["rows_checked"]
    return {
        "containment_failures": 0,
        "containment_checks": total_checks,
        "by_method": {
            "gap_decomposition": {"rows_checked": 10752, "failures": 0},
            "basis_screen": basis,
            "blockwise_screen": blockwise,
            "shared_affine_core": affine,
        },
        "repair_reproduction": {
            "rows_checked": 16,
            "failures": 0,
            "maximum_scalar_error": maximum_error,
        },
    }


def metric_row(
    fact_id: int,
    metric: str,
    expected: Any,
    observed: Any,
    *,
    evidence: Sequence[str],
    evidence_grade: str,
    split: str = "aggregate",
    representation: str = "baseline_recomputation",
    block_size: str = "",
    containment_status: str = "not_applicable",
) -> dict[str, Any]:
    status = "pass" if observed == expected else "fail"
    return {
        "run_id": RUN_ID,
        "fact_id": fact_id,
        "metric": metric,
        "expected": json.dumps(expected, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")),
        "observed": json.dumps(observed, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")),
        "tolerance": "exact_binary64_and_integer_recomputation",
        "status": status,
        "evidence": ";".join(evidence),
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_CAPTURE_SHA256,
        "split": split,
        "sequence": "",
        "token_position": "",
        "route_signature": "",
        "candidate": "",
        "competitor_or_vocabulary_node": "",
        "expert": "",
        "evidence_grade": evidence_grade,
        "representation": representation,
        "precision_stage": "source_binary64",
        "block_size": block_size,
        "codebook": "",
        "atlas_cell": "",
        "tree_depth": "",
        "static_database_bytes": "0",
        "runtime_bytes": "0",
        "containment_status": containment_status,
    }


def compute_baseline(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    source_root = repo_root / "experiments" / "rankbounds_affine_certificate_v1"
    trace_root = repo_root / "experiments" / "rankbounds_token_certification_v1"
    require(source_root.is_dir(), "source_dir_missing", "SOURCE_DIR is missing", {"path": str(source_root)})
    require(trace_root.is_dir(), "trace_source_dir_missing", "TRACE_SOURCE_DIR is missing", {"path": str(trace_root)})
    reader = EvidenceReader(source_root, trace_root)
    reader.verify_all()

    corpus = check_corpus(reader)
    scope, exact_components = check_scope(reader)
    geometry = check_rank64_geometry(reader)
    oracle = check_oracle_ladder(reader)
    width_one = check_width_one(reader)
    affine = check_shared_affine(reader)
    test_status, grade_c = check_test_closed_and_grade_c(reader)
    containment = check_containment(reader)

    metrics = [
        metric_row(
            1,
            "corpus_counts_and_whole_sequence_split",
            {
                "sequences": 16,
                "positions": 128,
                "split_sequences": {"train": 8, "validation": 4, "test": 4},
                "split_positions": {"train": 64, "validation": 32, "test": 32},
                "whole_sequence_split": True,
                "cross_split_overlap": 0,
            },
            corpus,
            evidence=("source_split_manifest", "trace_split_manifest", "trace_capture_set"),
            evidence_grade="provenance",
        ),
        metric_row(
            2,
            "approximation_scope",
            "final_selected_expert_down_only",
            scope,
            evidence=("source_experiment_config", "source_report", "trace_contract"),
            evidence_grade="provenance",
        ),
        metric_row(
            3,
            "exact_components_held_fixed",
            [
                "earlier_layers",
                "final_layer_input",
                "router",
                "selected_experts",
                "routing_weights",
                "gate",
                "up",
                "materialized_swiglu_down_input",
                "shared_expert",
                "other_residual_branches",
            ],
            exact_components,
            evidence=("source_report", "trace_contract"),
            evidence_grade="provenance",
        ),
        metric_row(
            4,
            "validation_rank64_geometry",
            {
                "rows": 64,
                "tokens": 32,
                "G_cs": 28.231983363234505,
                "G_cancel": 2.2000149383344887,
                "G_total": 61.60540702076942,
            },
            geometry,
            evidence=("gap_rows",),
            evidence_grade="GRADE_B_nominal_continuous_oracle",
            split="validation",
        ),
        metric_row(
            5,
            "validation_rank64_oracle_clearance",
            {
                "oracle_0_global_cauchy": {"pairs": 64, "pair_clear": 11, "tokens": 32, "token_clear": 3},
                "oracle_1_exact_absolute_experts": {"pairs": 64, "pair_clear": 63, "tokens": 32, "token_clear": 31},
                "oracle_2_signed_expert_aggregation": {"pairs": 64, "pair_clear": 63, "tokens": 32, "token_clear": 31},
            },
            oracle,
            evidence=("gap_oracles",),
            evidence_grade="GRADE_B_nominal_continuous_oracle",
            split="validation",
        ),
        metric_row(
            6,
            "validation_width_one_blockwise_oracle",
            {
                "pairs": 64,
                "pair_clear": 33,
                "tokens": 32,
                "token_clear": 14,
                "basis_method": "standard_coordinates",
                "right_rank": 0,
                "block_size": 1,
                "median_bound": 3.0970098906631964,
            },
            width_one,
            evidence=("blockwise_pairs", "blockwise_bounds"),
            evidence_grade="GRADE_B_nominal_continuous_oracle",
            split="validation",
            representation="standard_coordinate_blockwise_oracle",
            block_size="1",
            containment_status="passed",
        ),
        metric_row(
            7,
            "validation_shared_affine_core",
            {
                "configurations": 6,
                "all_configurations_token_clear": 0,
                "selected": {
                    "basis_method": "activation_pca",
                    "right_rank": 4,
                    "output_rank": 4,
                    "generator_count": 16,
                    "pairs": 64,
                    "pair_clear": 0,
                    "tokens": 32,
                    "token_clear": 0,
                    "median_radius": 282.245262151818,
                },
                "per_configuration": affine["per_configuration"],
            },
            affine,
            evidence=("affine_pairs", "affine_results"),
            evidence_grade="GRADE_B_nominal_continuous_oracle",
            split="validation",
            representation="shared_affine_core",
            block_size="512",
            containment_status="passed",
        ),
        metric_row(
            8,
            "new_method_test_remained_closed",
            {
                "test_authorized": False,
                "test_evaluated": False,
                "test_opened": False,
                "evidence_access": "metadata_only",
                "test_shard_payload_files_read": 0,
            },
            test_status,
            evidence=("source_split_manifest", "source_summary", "basis_summary", "blockwise_summary", "affine_summary", "repair_summary"),
            evidence_grade="provenance",
            split="test_closed",
        ),
        metric_row(
            9,
            "grade_c_token_certificates",
            {
                "grade_c_certificate_rows": 0,
                "certificate_claim": False,
                "highest_source_evidence_grade": "nominal_affine_geometry",
            },
            grade_c,
            evidence=("source_summary", "trace_summary"),
            evidence_grade="provenance",
        ),
        metric_row(
            10,
            "existing_containment_failures",
            {
                "containment_failures": 0,
                "containment_checks": 38848,
                "by_method": {
                    "gap_decomposition": {"rows_checked": 10752, "failures": 0},
                    "basis_screen": {"rows_checked": 5248, "failures": 0},
                    "blockwise_screen": {"rows_checked": 19584, "failures": 0},
                    "shared_affine_core": {"rows_checked": 3264, "failures": 0},
                },
                "repair_reproduction": {
                    "rows_checked": 16,
                    "failures": 0,
                    "maximum_scalar_error": containment["repair_reproduction"]["maximum_scalar_error"],
                },
            },
            containment,
            evidence=("gap_soundness", "basis_soundness", "blockwise_soundness", "affine_soundness", "repair_rows"),
            evidence_grade="GRADE_B_nominal_continuous_oracle",
            containment_status="passed",
        ),
    ]
    failed = [row for row in metrics if row["status"] != "pass"]
    require(not failed, "baseline_fact_mismatch", "one or more required baseline facts failed", {"failed": [row["fact_id"] for row in failed]})
    require(
        all(not entry["test_payload"] for entry in reader.access_log),
        "test_payload_accessed",
        "test payload appeared in evidence access log",
    )

    return {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "baseline_gate_passed": True,
        "source_branch": SOURCE_BRANCH,
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_parent_commit_recorded_in_tables": SOURCE_PARENT_COMMIT,
        "model_sha256": MODEL_SHA256,
        "test_opened": False,
        "test_payload_files_read": 0,
        "facts_passed": len(metrics),
        "facts_failed": 0,
        "metrics": metrics,
        "details": {
            "corpus": corpus,
            "scope": scope,
            "exact_components": exact_components,
            "validation_rank64_geometry": geometry,
            "validation_rank64_oracles": oracle,
            "width_one": width_one,
            "shared_affine_core": affine,
            "test_status": test_status,
            "grade_c": grade_c,
            "soundness": containment,
        },
        "evidence_access_log": sorted(reader.access_log, key=lambda entry: entry["name"]),
        "interpretation": (
            "All required PR #3 facts independently reproduce from immutable aggregate "
            "and train/validation evidence. Grade-B oracle geometry is diagnostic and is "
            "not a token certificate. No test-shard payload was opened."
        ),
    }


METRIC_COLUMNS = [
    "run_id",
    "fact_id",
    "metric",
    "expected",
    "observed",
    "tolerance",
    "status",
    "evidence",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "route_signature",
    "candidate",
    "competitor_or_vocabulary_node",
    "expert",
    "evidence_grade",
    "representation",
    "precision_stage",
    "block_size",
    "codebook",
    "atlas_cell",
    "tree_depth",
    "static_database_bytes",
    "runtime_bytes",
    "containment_status",
]


def render_metrics_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=METRIC_COLUMNS, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue()


def ensure_within_work(path: Path, work_dir: Path) -> Path:
    resolved = path.resolve()
    root = work_dir.resolve()
    require(resolved.is_relative_to(root), "output_path_escape", "output path escapes WORK_DIR", {"path": str(resolved), "work_dir": str(root)})
    return resolved


def write_text(path: Path, text: str, *, work_dir: Path) -> None:
    path = ensure_within_work(path, work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def output_file_hashes(run_dir: Path) -> dict[str, str]:
    files = sorted(path for path in run_dir.rglob("*") if path.is_file())
    return {
        path.relative_to(run_dir.parent.parent).as_posix(): sha256_file(path)
        for path in files
    }


def write_outputs(result: Mapping[str, Any], *, repo_root: Path, work_dir: Path) -> None:
    work_dir = work_dir.resolve()
    expected_work = (repo_root.resolve() / "experiments" / "rankbounds_signed_dual_atlas_v1").resolve()
    require(work_dir == expected_work, "wrong_work_dir", "baseline outputs may only be written to WORK_DIR", {"expected": str(expected_work), "observed": str(work_dir)})

    run_dir = work_dir / "runs" / RUN_ID
    table_dir = run_dir / "tables"
    for directory in ("plots", "checkpoints", "logs", "failures"):
        write_text(
            run_dir / directory / "README.md",
            f"# {directory}\n\nNo {directory} payload was required for the deterministic Stage-0 aggregation.\n",
            work_dir=work_dir,
        )

    resolved_config = {
        "schema": f"{SCHEMA}-resolved-config",
        "run_id": RUN_ID,
        "repo_root": str(repo_root.resolve()),
        "work_dir": str(work_dir),
        "source_dir": str((repo_root / "experiments" / "rankbounds_affine_certificate_v1").resolve()),
        "trace_source_dir": str((repo_root / "experiments" / "rankbounds_token_certification_v1").resolve()),
        "source_branch": SOURCE_BRANCH,
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_parent_commit_recorded_in_tables": SOURCE_PARENT_COMMIT,
        "model_sha256": MODEL_SHA256,
        "test_policy": "metadata_only_no_test_shard_manifest_tensor_target_or_logit_access",
        "filters": {
            "geometry": {
                "split": "validation",
                "rank": 64,
                "right_rank": 64,
                "method": "signed_gap_decomposition",
                "aggregation": "median_over_64_candidate_competitor_rows",
            },
            "oracle": {
                "split": "validation",
                "rank": 64,
                "competitors_per_token": 2,
                "token_rule": "all_pair_rows_strictly_clear",
            },
            "width_one": {
                "split": "validation",
                "basis_method": "standard_coordinates",
                "right_rank": 0,
                "output_rank": 0,
                "block_size": 1,
                "coefficient_precision": "exact_float64",
            },
            "shared_affine_selected": {
                "split": "validation",
                "basis_method": "activation_pca",
                "right_rank": 4,
                "output_rank": 4,
                "generator_count": 16,
            },
        },
        "expected_evidence_sha256": {
            name: spec.sha256 for name, spec in sorted(EVIDENCE_SPECS.items())
        },
    }
    provenance = {
        "schema": f"{SCHEMA}-provenance",
        "run_id": RUN_ID,
        "source_branch": SOURCE_BRANCH,
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_parent_commit_recorded_in_tables": SOURCE_PARENT_COMMIT,
        "model_sha256": MODEL_SHA256,
        "python_implementation": sys.implementation.name,
        "python_version": list(sys.version_info[:3]),
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", ""),
        "test_opened": False,
        "test_payload_files_read": 0,
        "evidence_access_log": result["evidence_access_log"],
        "output_determinism": "no timestamps; canonical sorted-key JSON; LF text; stable CSV order",
    }
    summary = {
        key: result[key]
        for key in (
            "schema",
            "run_id",
            "status",
            "baseline_gate_passed",
            "source_branch",
            "source_checkpoint",
            "source_parent_commit_recorded_in_tables",
            "model_sha256",
            "test_opened",
            "test_payload_files_read",
            "facts_passed",
            "facts_failed",
            "details",
            "interpretation",
        )
    }

    report = f"""# Stage-0 baseline reproduction

The required PR #3 baseline reproduced exactly and the Stage-0 gate passed.
This run read only an explicit, hash-pinned evidence allow-list. It did not
open a new-method test shard manifest, tensor, target, or logit payload.

## Corpus and scope

- 16 independent sequences and 128 teacher-forced positions.
- Whole-sequence split: train 8/64, validation 4/32, test 4/32.
- Approximation scope: `final_selected_expert_down_only`.
- Earlier layers, final-layer input, route/selected experts, routing weights,
  gate/up, materialized SwiGLU/down inputs, the shared expert, and other
  residual branches were held fixed.

## Independently recomputed validation facts

- Rank-64 median `G_cs`: `{result["details"]["validation_rank64_geometry"]["G_cs"]:.15g}`.
- Rank-64 median `G_cancel`: `{result["details"]["validation_rank64_geometry"]["G_cancel"]:.15g}`.
- Rank-64 median `G_total`: `{result["details"]["validation_rank64_geometry"]["G_total"]:.15g}`.
- Global Cauchy: 11/64 pairs and 3/32 tokens.
- Exact absolute expert scalar oracle: 63/64 pairs and 31/32 tokens.
- Exact signed expert aggregation oracle: 63/64 pairs and 31/32 tokens.
- Standard-coordinate width-one oracle: 33/64 pairs and 14/32 tokens.
- Shared affine core: 0/64 pairs and 0/32 tokens for all six configurations.
- Mathematical containment checks: 38,848; failures: 0.
- Repair reproduction checks: 16; failures: 0.
- Existing Grade-C certificate rows: 0.

The oracle and geometry results are Grade B diagnostics, not deployable token
certificates. New-method test data remains closed.
"""
    status = f"""# Status

- Stage: `0`
- Run: `{RUN_ID}`
- Status: `PASS`
- Baseline facts: `10/10`
- Containment failures: `0`
- Test payload files read: `0`
- Grade-C certificate rows: `0`
- Safe to continue to Stage 1: `yes`
"""

    write_text(run_dir / "resolved_config.json", canonical_json(resolved_config), work_dir=work_dir)
    write_text(run_dir / "provenance.json", canonical_json(provenance), work_dir=work_dir)
    write_text(run_dir / "summary.json", canonical_json(summary), work_dir=work_dir)
    write_text(run_dir / "REPORT.md", report, work_dir=work_dir)
    write_text(run_dir / "STATUS.md", status, work_dir=work_dir)
    write_text(table_dir / "baseline_metrics.csv", render_metrics_csv(result["metrics"]), work_dir=work_dir)

    artifact = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "baseline_gate_passed": True,
        "model_sha256": MODEL_SHA256,
        "source_branch": SOURCE_BRANCH,
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_parent_commit_recorded_in_tables": SOURCE_PARENT_COMMIT,
        "test_opened": False,
        "test_payload_files_read": 0,
        "facts_passed": 10,
        "facts_failed": 0,
        "source_evidence_sha256": {
            name: spec.sha256 for name, spec in sorted(EVIDENCE_SPECS.items())
        },
        "run_output_sha256": output_file_hashes(run_dir),
        "summary": summary,
    }
    write_text(work_dir / "artifacts" / "baseline_reproduction.json", canonical_json(artifact), work_dir=work_dir)


def write_failure(work_dir: Path, failure: BaseException) -> None:
    try:
        expected_name = "rankbounds_signed_dual_atlas_v1"
        if work_dir.resolve().name != expected_name:
            return
        if isinstance(failure, BaselineFailure):
            payload = {
                "schema": f"{SCHEMA}-failure",
                "run_id": RUN_ID,
                "status": "blocked",
                "error_code": failure.code,
                "message": failure.message,
                "details": failure.details,
                "test_opened": False,
            }
        else:
            payload = {
                "schema": f"{SCHEMA}-failure",
                "run_id": RUN_ID,
                "status": "blocked",
                "error_code": "unexpected_exception",
                "message": f"{type(failure).__name__}: {failure}",
                "test_opened": False,
            }
        write_text(
            work_dir / "runs" / RUN_ID / "failures" / "baseline_failure.json",
            canonical_json(payload),
            work_dir=work_dir,
        )
    except Exception:
        # A failure recorder must never mask the original fail-closed error.
        pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = compute_baseline(args.repo_root)
        write_outputs(result, repo_root=args.repo_root, work_dir=args.work_dir)
    except BaselineFailure as failure:
        write_failure(args.work_dir, failure)
        print(str(failure), file=sys.stderr)
        return 2
    except Exception as failure:
        write_failure(args.work_dir, failure)
        print(f"unexpected_exception: {type(failure).__name__}: {failure}", file=sys.stderr)
        return 3
    compact = {
        "status": result["status"],
        "baseline_gate_passed": result["baseline_gate_passed"],
        "facts_passed": result["facts_passed"],
        "facts_failed": result["facts_failed"],
        "test_payload_files_read": result["test_payload_files_read"],
        "containment_failures": result["details"]["soundness"]["containment_failures"],
    }
    print(json.dumps(compact, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
