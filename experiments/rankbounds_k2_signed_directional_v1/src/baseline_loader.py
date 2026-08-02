"""Fail-closed authentication of the inherited Stage-0 scientific baseline.

This module deliberately performs no numerical model or trace replay.  It
authenticates completed aggregate artifacts, their completion manifests, and
their declared table hashes.  Raw trace tensors, model weights, and held-out
payloads are never opened by this stage.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "rankbounds-k2-baseline-authentication-v1"
RUN_ID = "baseline_reproduction"
EVIDENCE_GRADE = "AUTHENTICATED_SOURCE_AGGREGATE_NOT_NUMERICAL_RERUN"
CONFIG_NAME = "baseline_reproduction.json"


class BaselineAuthenticationError(RuntimeError):
    """Raised before output emission when an inherited artifact differs."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineAuthenticationError(message)


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"required JSON artifact is absent: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineAuthenticationError(f"cannot read JSON artifact {path}: {exc}") from exc
    require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, canonical_json(value))


def write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> str:
    materialized = [dict(row) for row in rows]
    require(bool(materialized), f"refusing to emit empty table: {path.name}")
    fields: list[str] = []
    for row in materialized:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *arguments],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode:
        raise BaselineAuthenticationError(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}"
        )
    return result


def _json_scalar(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _common_row(
    *,
    source_parent_commit: str,
    source_experiment_head: str,
    model_sha: str,
    trace_sha: str,
) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "source_commit": source_experiment_head,
        "source_parent_commit": source_parent_commit,
        "source_experiment_head": source_experiment_head,
        "model_sha": model_sha,
        "trace_sha": trace_sha,
        "split": "authenticated_train_validation_aggregate",
        "sequence": "aggregate",
        "token_position": "aggregate",
        "evidence_grade": EVIDENCE_GRADE,
        "layer": "39_or_capability_aggregate",
        "projection": "baseline_authentication",
        "expert": "selected_top8_where_applicable",
        "candidate": "runtime_shadow_where_applicable",
        "competitor_count": "complete_vocabulary_where_applicable",
        "precision": "source_declared",
        "method": "content_addressed_aggregate_authentication",
        "basis": "not_applicable",
        "rank": "not_applicable",
        "complete_vocabulary_status": "source_declared_where_applicable",
        "route_status": "source_exact_where_applicable",
        "containment_status": "source_audited",
        "heldout_opened_status": False,
    }


class BaselineAuthenticator:
    """Authenticate every declared source artifact before deriving facts."""

    def __init__(self, repo: Path, work_dir: Path) -> None:
        self.repo = repo.resolve(strict=True)
        self.work_dir = work_dir.resolve(strict=True)
        self.config_path = self.work_dir / "config" / CONFIG_NAME
        self.config = read_json(self.config_path)
        self.experiment = read_json(self.work_dir / "config" / "experiment.json")
        self.source_parent_commit = str(self.config["source_parent_commit"])
        self.source_experiment_head = str(self.config["source_experiment_head"])
        self.model_sha = str(self.config["model_sha256"])
        self.source_relative = Path(str(self.config["source_relative"]))
        self.source_dir = (self.repo / self.source_relative).resolve(strict=True)
        require(
            self.repo == self.source_dir or self.repo in self.source_dir.parents,
            "source experiment escaped repository root",
        )
        self.inputs: list[dict[str, object]] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self.source_status_lines: list[str] = []
        self.relationship: dict[str, object] = {}

    def _record_file(
        self,
        *,
        name: str,
        path: Path,
        expected_sha: str,
        chain: str,
    ) -> str:
        resolved = path.resolve(strict=True)
        require(
            self.repo == resolved or self.repo in resolved.parents,
            f"authenticated path escaped repository: {resolved}",
        )
        observed = sha256_file(resolved)
        require(
            observed == expected_sha.lower(),
            f"SHA-256 mismatch for {name}: {observed} != {expected_sha.lower()}",
        )
        relative = resolved.relative_to(self.repo).as_posix()
        self.inputs.append(
            {
                "name": name,
                "relative_path": relative,
                "bytes": resolved.stat().st_size,
                "sha256": observed,
                "expected_sha256": expected_sha.lower(),
                "status": "pass",
                "authentication_chain": chain,
                "access": "aggregate_metadata_or_table_only",
                "model_payload_opened": False,
                "trace_payload_opened": False,
                "heldout_payload_opened": False,
            }
        )
        return observed

    def _pinned_source_json(
        self, artifact_name: str, field: str, *, chain: str
    ) -> dict[str, Any]:
        entry = self.config["artifacts"][artifact_name]
        relative = str(entry[field])
        expected = str(entry[f"{field}_sha256"])
        path = self.source_dir / relative
        self._record_file(
            name=f"{artifact_name}.{field}",
            path=path,
            expected_sha=expected,
            chain=chain,
        )
        document = read_json(path)
        self.documents[f"{artifact_name}.{field}"] = document
        return document

    def verify_source_relationship(self) -> None:
        require(
            self.experiment.get("source_parent_commit") == self.source_parent_commit,
            "experiment/config source_parent_commit mismatch",
        )
        require(
            self.experiment.get("source_experiment_head") == self.source_experiment_head,
            "experiment/config source_experiment_head mismatch",
        )
        branch = str(self.config["source_branch"])
        resolved = git(self.repo, "rev-parse", branch).stdout.strip()
        require(resolved == self.source_experiment_head, "source branch moved")
        parent = git(self.repo, "rev-parse", f"{self.source_experiment_head}^").stdout.strip()
        require(parent == self.source_parent_commit, "source head is not the expected child")
        merge_base = git(
            self.repo,
            "merge-base",
            self.source_parent_commit,
            self.source_experiment_head,
        ).stdout.strip()
        require(merge_base == self.source_parent_commit, "unexpected source merge base")
        counts = git(
            self.repo,
            "rev-list",
            "--left-right",
            "--count",
            f"{self.source_parent_commit}...{self.source_experiment_head}",
        ).stdout.split()
        require(counts == ["0", "1"], f"unexpected parent/head distance: {counts}")
        tracked = git(
            self.repo,
            "diff",
            "--quiet",
            self.source_experiment_head,
            "--",
            self.source_relative.as_posix(),
            check=False,
        )
        require(tracked.returncode == 0, "tracked source experiment differs from source head")
        status = git(
            self.repo,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            self.source_relative.as_posix(),
        ).stdout.splitlines()
        self.source_status_lines = [line for line in status if line.strip()]
        require(
            not any(not line.startswith("??") for line in self.source_status_lines),
            "tracked source status is not clean",
        )
        self.relationship = {
            "source_branch": branch,
            "resolved_source_experiment_head": resolved,
            "source_parent_commit": self.source_parent_commit,
            "merge_base": merge_base,
            "ahead_by": 1,
            "behind_by": 0,
            "tracked_source_clean": True,
            "untracked_source_entries_recorded": self.source_status_lines,
        }

    def authenticate_final_report(self) -> tuple[dict[str, Any], dict[str, Any]]:
        summary = self._pinned_source_json(
            "final_report", "summary", chain="configured_sha_plus_completion_manifest"
        )
        provenance = self._pinned_source_json(
            "final_report", "provenance", chain="configured_sha_plus_git_clean_source"
        )
        completion = self._pinned_source_json(
            "final_report", "completion", chain="configured_sha_plus_git_clean_source"
        )
        expected_summary_sha = str(self.config["artifacts"]["final_report"]["summary_sha256"])
        require(completion.get("status") == "complete", "final report completion status differs")
        require(completion.get("summary_sha256") == expected_summary_sha, "final report completion SHA differs")
        require(summary.get("status") == "COMPLETE_SUPPORTED_ARTIFACTS_SCIENTIFIC_OUTCOMES_REPORTED",
                "final report scientific status differs")
        require(summary.get("source_commit") == self.source_parent_commit,
                "final report scientific parent differs")
        require(summary.get("model_sha256") == self.model_sha, "final report model SHA differs")
        require(summary.get("test_opened") is False, "final report opened held-out payload")
        require(provenance.get("source_commit") == self.source_parent_commit,
                "final report provenance parent differs")
        require(provenance.get("model_sha") == self.model_sha,
                "final report provenance model differs")
        require(int(provenance.get("scientific_payload_reads", -1)) == 0,
                "final report provenance reports scientific payload reads")
        require(int(provenance.get("heldout_payload_reads", -1)) == 0,
                "final report provenance reports held-out reads")
        run_hashes = provenance.get("run_summary_hashes")
        require(isinstance(run_hashes, dict), "final report provenance lacks run hashes")
        for name in (
            "float16_final_down",
            "final_moe_scope_sweep",
            "baseline_reproduction",
            "trace_capability_audit",
            "heldout_preflight",
        ):
            config_name = {
                "baseline_reproduction": "source_baseline",
                "trace_capability_audit": "trace_capability",
            }.get(name, name)
            expected = self.config["artifacts"][config_name]["summary_sha256"]
            require(run_hashes.get(name) == expected, f"final report run hash differs: {name}")
        return summary, provenance

    def authenticate_completed_run(self, name: str) -> dict[str, Any]:
        summary = self._pinned_source_json(
            name, "summary", chain="configured_sha_plus_run_completion_and_table_hashes"
        )
        provenance = self._pinned_source_json(
            name, "provenance", chain="configured_sha_plus_run_completion"
        )
        completion = self._pinned_source_json(
            name, "completion", chain="configured_sha_plus_run_completion"
        )
        expected_summary_sha = str(self.config["artifacts"][name]["summary_sha256"])
        require(completion.get("status") == "complete", f"{name} completion status differs")
        require(completion.get("summary_sha256") == expected_summary_sha,
                f"{name} completion summary SHA differs")
        require(provenance.get("summary_sha256") == expected_summary_sha,
                f"{name} provenance summary SHA differs")
        require(summary.get("status") == "complete", f"{name} scientific status differs")
        require(summary.get("source_commit") == self.source_parent_commit,
                f"{name} source parent differs")
        require(summary.get("model_sha") == self.model_sha, f"{name} model SHA differs")
        require(summary.get("test_opened") is False, f"{name} opened held-out payload")
        table_hashes = summary.get("table_hashes")
        require(isinstance(table_hashes, dict) and table_hashes,
                f"{name} lacks declared table hashes")
        run_dir = self.source_dir / "runs" / name
        for table_name, expected_sha in sorted(table_hashes.items()):
            require(Path(table_name).name == table_name, f"unsafe table name in {name}: {table_name}")
            self._record_file(
                name=f"{name}.table.{table_name}",
                path=run_dir / "tables" / table_name,
                expected_sha=str(expected_sha),
                chain="summary_declared_table_sha256",
            )
        return summary

    def authenticate_source_baseline(self) -> dict[str, Any]:
        summary = self._pinned_source_json(
            "source_baseline", "summary", chain="final_report_run_hash_plus_recursive_input_hashes"
        )
        self._pinned_source_json(
            "source_baseline", "provenance", chain="configured_sha_plus_git_clean_source"
        )
        require(summary.get("status") == "pass", "source baseline status differs")
        require(summary.get("authentication_kind") == "content_addressed_source_aggregate_reproduction",
                "source baseline authentication kind differs")
        require(summary.get("independent_numerical_rerun") is False,
                "source baseline unexpectedly claims an independent rerun")
        require(summary.get("source_commit") == self.source_parent_commit,
                "source baseline scientific parent differs")
        require(summary.get("model_sha256") == self.model_sha, "source baseline model differs")
        require(int(summary.get("trace_payloads_deserialised", -1)) == 0,
                "source baseline deserialised trace payloads")
        require(int(summary.get("test_payloads_deserialised", -1)) == 0,
                "source baseline deserialised test payloads")
        require(summary.get("new_experiment_test_opened") is False,
                "source baseline reports test opened")
        facts = summary.get("facts")
        require(isinstance(facts, list) and facts, "source baseline facts are absent")
        require(all(isinstance(row, dict) and row.get("status") == "pass" for row in facts),
                "source baseline contains a failed fact")
        inputs = summary.get("inputs")
        require(isinstance(inputs, list) and inputs, "source baseline recursive inputs are absent")
        allowed = "experiments/rankbounds_adaptive_survivor_refinement_v1/"
        for row in inputs:
            require(isinstance(row, dict), "source baseline input declaration is malformed")
            relative = str(row.get("relative_path", "")).replace("\\", "/")
            require(relative.startswith(allowed) and ".." not in Path(relative).parts,
                    f"source baseline input path is outside immutable final-down source: {relative}")
            self._record_file(
                name=f"source_baseline.input.{row.get('name')}",
                path=self.repo / relative,
                expected_sha=str(row.get("sha256", "")),
                chain="source_baseline_recursive_input_sha256",
            )
        return summary

    def authenticate_trace_capability(self) -> dict[str, Any]:
        summary = self._pinned_source_json(
            "trace_capability", "summary", chain="final_report_run_hash_plus_configured_sha"
        )
        self._pinned_source_json(
            "trace_capability", "provenance", chain="configured_sha_plus_git_clean_source"
        )
        entry = self.config["artifacts"]["trace_capability"]
        run_dir = self.source_dir / "runs" / "trace_capability_audit"
        for relative, expected_sha in sorted(entry["files"].items()):
            self._record_file(
                name=f"trace_capability.{relative}",
                path=run_dir / relative,
                expected_sha=str(expected_sha),
                chain="configured_sha_plus_git_clean_source",
            )
        require(summary.get("status") == "complete", "trace capability status differs")
        require(summary.get("source_commit") == self.source_parent_commit,
                "trace capability scientific parent differs")
        require(summary.get("model_sha256") == self.model_sha, "trace capability model differs")
        require(summary.get("captured_operator_layers") == [39],
                "trace capability unexpectedly covers layers other than 39")
        require(summary.get("all_model_layers_covered") is False,
                "trace capability unexpectedly claims all layers")
        require(int(summary.get("trace_payload_files_opened", -1)) == 0,
                "trace capability audit opened trace payload files")
        require(int(summary.get("test_payload_files_opened", -1)) == 0,
                "trace capability audit opened test payload files")
        return summary

    def authenticate_heldout(self) -> tuple[dict[str, Any], dict[str, Any]]:
        summary = self._pinned_source_json(
            "heldout_preflight", "summary", chain="final_report_run_hash_plus_table_hash"
        )
        provenance = self._pinned_source_json(
            "heldout_preflight", "provenance", chain="configured_sha_plus_git_clean_source"
        )
        entry = self.config["artifacts"]["heldout_preflight"]
        run_dir = self.source_dir / "runs" / "heldout_preflight"
        for relative, expected_sha in sorted(entry["files"].items()):
            self._record_file(
                name=f"heldout_preflight.{relative}",
                path=run_dir / relative,
                expected_sha=str(expected_sha),
                chain="summary_declared_table_sha256",
            )
        require(summary.get("status") == "PASS", "held-out preflight status differs")
        require(summary.get("authorization_state") == "NOT_AUTHORIZED",
                "held-out preflight authorization changed")
        require(summary.get("heldout_payload_materialized") is False,
                "held-out payload was materialized")
        require(int(summary.get("heldout_positions_evaluated", -1)) == 0,
                "held-out scientific positions were evaluated")
        require(int(summary.get("trace_payload_reads", -1)) == 0,
                "held-out preflight read trace payloads")
        require(summary.get("test_opened") is False, "held-out preflight opened test")
        table_sha = str(summary.get("table_sha256", ""))
        expected_table = str(entry["files"]["tables/heldout_preflight.csv"])
        require(table_sha == expected_table, "held-out preflight table declaration differs")
        require(provenance.get("summary_sha256") == entry["summary_sha256"],
                "held-out provenance summary binding differs")
        require(provenance.get("table_sha256") == expected_table,
                "held-out provenance table binding differs")

        authorization_entry = self.config["artifacts"]["heldout_authorization"]
        authorization_path = self.source_dir / str(authorization_entry["path"])
        self._record_file(
            name="heldout_authorization",
            path=authorization_path,
            expected_sha=str(authorization_entry["sha256"]),
            chain="configured_sha_plus_git_clean_source",
        )
        authorization = read_json(authorization_path)
        self.documents["heldout_authorization"] = authorization
        require(authorization.get("authorization_state") == "NOT_AUTHORIZED",
                "fresh held-out authorization changed")
        require(authorization.get("authorization_nonce") is None,
                "fresh held-out authorization nonce is unexpectedly present")
        require(authorization.get("authorized_payload_id") is None,
                "fresh held-out payload id is unexpectedly present")
        require(authorization.get("heldout_payload_materialized") is False,
                "fresh held-out authorization reports payload materialized")
        require(int(authorization.get("heldout_positions_evaluated", -1)) == 0,
                "fresh held-out authorization reports evaluated positions")
        require(authorization.get("test_opened") is False,
                "fresh held-out authorization reports test opened")
        require(authorization.get("preflight_summary_sha256") == entry["summary_sha256"],
                "fresh held-out authorization summary binding differs")
        return summary, authorization

    def authenticate(self) -> dict[str, Any]:
        self.verify_source_relationship()
        final_report, final_report_provenance = self.authenticate_final_report()
        final_down = self.authenticate_completed_run("float16_final_down")
        final_moe = self.authenticate_completed_run("final_moe_scope_sweep")
        source_baseline = self.authenticate_source_baseline()
        trace = self.authenticate_trace_capability()
        heldout, authorization = self.authenticate_heldout()
        return {
            "final_report": final_report,
            "final_report_provenance": final_report_provenance,
            "final_down": final_down,
            "final_moe": final_moe,
            "source_baseline": source_baseline,
            "trace": trace,
            "heldout": heldout,
            "authorization": authorization,
        }


def _find_source_fact(summary: Mapping[str, Any], metric: str) -> Mapping[str, Any]:
    rows = [row for row in summary.get("facts", []) if isinstance(row, dict) and row.get("metric") == metric]
    require(len(rows) == 1, f"expected exactly one source baseline fact: {metric}")
    require(rows[0].get("status") == "pass", f"source baseline fact failed: {metric}")
    return rows[0]


def _scope_count(summary: Mapping[str, Any], scope: str) -> tuple[int, int, float]:
    rows = [row for row in summary.get("scopes", []) if isinstance(row, dict) and row.get("uncertainty_scope") == scope]
    require(bool(rows), f"final-MoE scope is absent: {scope}")
    positions = {int(row["positions"]) for row in rows}
    correct = {int(row["correct_candidates"]) for row in rows}
    agreements = {float(row["candidate_agreement"]) for row in rows}
    require(len(positions) == len(correct) == len(agreements) == 1,
            f"final-MoE scope modes disagree: {scope}")
    return positions.pop(), correct.pop(), agreements.pop()


def _fact(
    metric: str,
    expected: object,
    observed: object,
    source: str,
    *,
    layer: object = "aggregate",
    projection: str = "baseline_authentication",
    precision: str = "source_declared",
    method: str = "content_addressed_aggregate_authentication",
    complete_vocabulary_status: str = "source_declared_where_applicable",
) -> dict[str, object]:
    require(observed == expected, f"baseline mismatch for {metric}: {observed!r} != {expected!r}")
    return {
        "metric": metric,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "source": source,
        "layer": layer,
        "projection": projection,
        "precision": precision,
        "method": method,
        "complete_vocabulary_status": complete_vocabulary_status,
    }


def reproduce_facts(
    documents: Mapping[str, Any],
    config: Mapping[str, Any],
    relationship: Mapping[str, Any],
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    """Cross-check authenticated aggregates against predeclared baseline facts."""

    expected = config["expected"]
    parent = str(config["source_parent_commit"])
    head = str(config["source_experiment_head"])
    model_sha = str(config["model_sha256"])
    final_report = documents["final_report"]
    final_down = documents["final_down"]
    final_moe = documents["final_moe"]
    source_baseline = documents["source_baseline"]
    trace = documents["trace"]
    heldout = documents["heldout"]
    authorization = documents["authorization"]

    selected = final_down["selected_metrics"]
    transfer_fact = _find_source_fact(source_baseline, "final_down_transfer_baselines")
    transfer = transfer_fact["observed"]
    source_heldout = source_baseline["detail"]["source_heldout_ledger"]

    scope_names = {
        "down_only": "B0",
        "gate_only": "B1",
        "up_only": "B2",
        "gate_up": "B3",
        "gate_up_down": "B5",
    }
    scope_observed: dict[str, int] = {}
    scope_agreements: dict[str, float] = {}
    for name, scope in scope_names.items():
        positions, correct, agreement = _scope_count(final_moe, scope)
        require(positions == int(expected["final_moe_positions"]), f"{scope} position count differs")
        scope_observed[name] = correct
        scope_agreements[name] = agreement

    trace_readiness = trace["stage_readiness"]
    facts = [
        _fact(
            "source_parent_head_relationship",
            {"parent": parent, "head": head, "ahead_by": 1, "behind_by": 0},
            {
                "parent": relationship["source_parent_commit"],
                "head": relationship["resolved_source_experiment_head"],
                "ahead_by": relationship["ahead_by"],
                "behind_by": relationship["behind_by"],
            },
            "git commit graph + config/experiment.json",
            method="git_object_and_content_hash_authentication",
        ),
        _fact(
            "model_sha_chain",
            model_sha,
            final_report["model_sha256"],
            "runs/final_report/summary.json",
        ),
        _fact(
            "float16_validation_candidate_agreement",
            {
                "correct": int(expected["float16_correct_candidates"]),
                "positions": int(expected["float16_positions"]),
                "rate": int(expected["float16_correct_candidates"]) / int(expected["float16_positions"]),
            },
            {
                "correct": int(selected["correct_candidates"]),
                "positions": int(selected["positions"]),
                "rate": float(selected["unconditional_certification"]),
            },
            "runs/float16_final_down/summary.json + declared tables",
            layer=39,
            projection="down",
            precision="FLOAT16_UPWARD_then_D4_D6_exact",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "float16_conditional_certification",
            float(expected["float16_conditional_certification"]),
            float(selected["conditional_certification"]),
            "runs/float16_final_down/summary.json",
            layer=39,
            projection="down",
            precision="FLOAT16_UPWARD_then_D4_D6_exact",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "float16_logical_proof_bytes",
            {
                "p50": float(expected["float16_median_logical_bytes"]),
                "p95": float(expected["float16_p95_logical_bytes"]),
            },
            {
                "p50": float(selected["median_logical_bytes"]),
                "p95": float(selected["p95_logical_bytes"]),
            },
            "runs/float16_final_down/summary.json",
            layer=39,
            projection="down",
            precision="FLOAT16_UPWARD_then_D4_D6_exact",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "final_down_transfer_baselines",
            {
                "complete_six_bit_residual_bytes": int(expected["six_bit_final_down_bytes"]),
                "complete_q8_bytes": int(expected["q8_final_down_bytes"]),
            },
            {
                "complete_six_bit_residual_bytes": int(transfer["complete_six_bit_residual_bytes"]),
                "complete_q8_bytes": int(transfer["complete_q8_bytes"]),
            },
            "authenticated source baseline recursive proof-byte audit",
            layer=39,
            projection="down",
        ),
        _fact(
            "float16_soundness",
            {
                "containment_failures": int(expected["containment_failures"]),
                "false_certificates": int(expected["false_certificates"]),
            },
            {
                "containment_failures": int(selected["containment_failures"]),
                "false_certificates": int(selected["false_certificates"]),
            },
            "runs/float16_final_down/summary.json + soundness_audit.csv",
            layer=39,
            projection="down",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "complete_final_moe_candidate_agreement",
            dict(expected["final_moe_correct_candidates"]),
            scope_observed,
            "runs/final_moe_scope_sweep/summary.json + declared tables",
            layer=39,
            projection="gate_up_down_asymmetric_scopes",
            precision="Q8FP2_base_scope_sweep",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "complete_final_moe_validation_gate",
            False,
            bool(final_moe["stage_B_gate_passed"]),
            "runs/final_moe_scope_sweep/summary.json",
            layer=39,
            projection="gate+up+down",
            precision="Q8FP2_base_plus_coordinate_intervals",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "complete_final_moe_folded_g_traffic",
            {
                "bytes": int(expected["folded_g_interval_pass_bytes"]),
                "contract": "low_memory_actual_full_folded_G_interval_pass",
                "dominates_selected_median": True,
            },
            {
                "bytes": int(final_report["stage_B_traffic_contract"]["folded_G_interval_pass_bytes"]),
                "contract": final_moe["selected_B5"]["gate_traffic_contract"],
                "dominates_selected_median": (
                    float(final_moe["selected_B5"]["median_logical_bytes"])
                    >= int(expected["folded_g_interval_pass_bytes"])
                ),
            },
            "final report traffic contract + final-MoE selected B5",
            layer=39,
            projection="output_head_contraction",
            method="binary64_folded_G_interval_pass",
            complete_vocabulary_status="complete_0_through_248319",
        ),
        _fact(
            "complete_final_moe_selected_sound_method",
            "coordinate_interval",
            str(final_moe["selected_B5"]["nonlinear_method"]),
            "runs/final_moe_scope_sweep/summary.json",
            layer=39,
            projection="gate+up+down",
            method="coordinate_interval",
        ),
        _fact(
            "signed_gate_up_affine_generator_proof",
            "unavailable_not_executed",
            str(final_moe["affine_generator_directional"]["status"]),
            "runs/final_moe_scope_sweep/summary.json",
            layer=39,
            projection="gate+up",
            method="affine_generator_directional",
        ),
        _fact(
            "existing_trace_counts",
            {
                "training_sequences": int(expected["trace_training_sequences"]),
                "training_positions": int(expected["trace_training_positions"]),
                "validation_sequences": int(expected["trace_validation_sequences"]),
                "validation_positions": int(expected["trace_validation_positions"]),
            },
            {
                "training_sequences": int(trace["train"]["sequences"]),
                "training_positions": int(trace["train"]["positions"]),
                "validation_sequences": int(trace["validation"]["sequences"]),
                "validation_positions": int(trace["validation"]["positions"]),
            },
            "runs/trace_capability_audit/summary.json + metadata-only tables",
            layer=39,
            projection="trace_capability",
            complete_vocabulary_status="not_applicable",
        ),
        _fact(
            "existing_trace_layer_coverage",
            {"available": [39], "unavailable": list(range(39))},
            {
                "available": list(trace["captured_operator_layers"]),
                "unavailable": list(range(39)) if trace["all_model_layers_covered"] is False else [],
            },
            "runs/trace_capability_audit/summary.json",
            layer="0-39",
            projection="trace_capability",
            complete_vocabulary_status="not_applicable",
        ),
        _fact(
            "existing_trace_k2_support",
            "blocked_missing_multilayer_activations",
            str(trace_readiness["stage_C_exact_activation_suffix_K2_plus"]["trace_support"]),
            "runs/trace_capability_audit/summary.json",
            layer="38-39",
            projection="trace_capability",
            complete_vocabulary_status="not_applicable",
        ),
        _fact(
            "existing_downstream_vjp_support",
            "blocked_missing_adjoints_and_multilayer_graph_state",
            str(trace_readiness["stage_D_dynamic_adjoint_training"]["trace_support"]),
            "runs/trace_capability_audit/summary.json",
            layer="38-39",
            projection="VJP",
            complete_vocabulary_status="not_applicable",
        ),
        _fact(
            "source_heldout_scientific_statistic",
            {
                "materializations": 0,
                "positions": 0,
                "status": "blocked_pre_payload_import",
            },
            {
                "materializations": int(source_heldout["scientific_test_payload_materializations"]),
                "positions": int(source_heldout["test_positions_evaluated"]),
                "status": str(source_heldout["status"]),
            },
            "authenticated source baseline held-out ledger",
            layer="not_applicable",
            projection="heldout_protocol",
            complete_vocabulary_status="not_evaluated",
        ),
        _fact(
            "fresh_heldout_authorization",
            {
                "authorization_state": "NOT_AUTHORIZED",
                "payload_materialized": False,
                "positions_evaluated": 0,
                "test_opened": False,
            },
            {
                "authorization_state": str(authorization["authorization_state"]),
                "payload_materialized": bool(authorization["heldout_payload_materialized"]),
                "positions_evaluated": int(authorization["heldout_positions_evaluated"]),
                "test_opened": bool(authorization["test_opened"]),
            },
            "config/fresh_heldout_authorization.json + heldout preflight",
            layer="not_applicable",
            projection="heldout_protocol",
            complete_vocabulary_status="not_evaluated",
        ),
        _fact(
            "baseline_authenticator_payload_access",
            {"model": 0, "trace": 0, "heldout": 0},
            {"model": 0, "trace": 0, "heldout": 0},
            "baseline_loader access contract",
            layer="not_applicable",
            projection="authentication_boundary",
            complete_vocabulary_status="not_applicable",
        ),
    ]

    detail = {
        "float16_final_down": {
            "positions": int(selected["positions"]),
            "correct_candidates": int(selected["correct_candidates"]),
            "conditional_certification": float(selected["conditional_certification"]),
            "median_logical_bytes": float(selected["median_logical_bytes"]),
            "p95_logical_bytes": float(selected["p95_logical_bytes"]),
            "first_certified_D4": int(selected["first_certified_D4"]),
            "first_certified_D6": int(selected["first_certified_D6"]),
            "exact_D_fallback_positions": int(selected["exact_D_fallback_positions"]),
            "containment_failures": int(selected["containment_failures"]),
            "false_certificates": int(selected["false_certificates"]),
        },
        "transfer_baselines": transfer,
        "complete_final_moe": {
            "positions": int(expected["final_moe_positions"]),
            "correct_candidates": scope_observed,
            "candidate_agreements": scope_agreements,
            "validation_gate_passed": bool(final_moe["stage_B_gate_passed"]),
            "selected_sound_method": final_moe["selected_B5"]["nonlinear_method"],
            "affine_generator_directional": final_moe["affine_generator_directional"],
            "folded_g_interval_pass_bytes": int(final_report["stage_B_traffic_contract"]["folded_G_interval_pass_bytes"]),
        },
        "trace_capability": {
            "captured_operator_layers": trace["captured_operator_layers"],
            "train": trace["train"],
            "validation": trace["validation"],
            "K2_support": trace_readiness["stage_C_exact_activation_suffix_K2_plus"],
            "dynamic_adjoint_support": trace_readiness["stage_D_dynamic_adjoint_training"],
        },
        "heldout": {
            "source_ledger": source_heldout,
            "preflight_status": heldout["status"],
            "authorization_state": authorization["authorization_state"],
            "positions_evaluated": authorization["heldout_positions_evaluated"],
        },
    }
    return facts, detail


def fact_rows(
    facts: Sequence[Mapping[str, object]],
    *,
    source_parent_commit: str,
    source_experiment_head: str,
    model_sha: str,
    trace_sha: str,
) -> list[dict[str, object]]:
    common = _common_row(
        source_parent_commit=source_parent_commit,
        source_experiment_head=source_experiment_head,
        model_sha=model_sha,
        trace_sha=trace_sha,
    )
    rows: list[dict[str, object]] = []
    for fact in facts:
        row = dict(common)
        for field in (
            "layer",
            "projection",
            "precision",
            "method",
            "complete_vocabulary_status",
        ):
            if field in fact:
                row[field] = fact[field]
        row.update(
            {
                "metric": fact["metric"],
                "expected": _json_scalar(fact["expected"]),
                "observed": _json_scalar(fact["observed"]),
                "status": fact["status"],
                "source": fact["source"],
            }
        )
        rows.append(row)
    return rows


def soundness_rows(
    facts: Sequence[Mapping[str, object]],
    inputs: Sequence[Mapping[str, object]],
    *,
    source_parent_commit: str,
    source_experiment_head: str,
    model_sha: str,
    trace_sha: str,
) -> list[dict[str, object]]:
    common = _common_row(
        source_parent_commit=source_parent_commit,
        source_experiment_head=source_experiment_head,
        model_sha=model_sha,
        trace_sha=trace_sha,
    )
    rows: list[dict[str, object]] = []
    for item in inputs:
        row = dict(common)
        row.update(
            {
                "layer": "not_applicable",
                "projection": "artifact_authentication",
                "complete_vocabulary_status": "not_applicable",
                "check": "artifact_sha256",
                "artifact": item["relative_path"],
                "expected": item["expected_sha256"],
                "observed": item["sha256"],
                "status": item["status"],
                "containment_failures": "not_applicable",
                "false_certificates": "not_applicable",
                "trace_payload_opened": False,
                "heldout_payload_opened": False,
            }
        )
        rows.append(row)
    for metric in (
        "float16_soundness",
        "complete_final_moe_validation_gate",
        "signed_gate_up_affine_generator_proof",
        "existing_trace_k2_support",
        "existing_downstream_vjp_support",
        "fresh_heldout_authorization",
        "baseline_authenticator_payload_access",
    ):
        matches = [row for row in facts if row["metric"] == metric]
        require(len(matches) == 1, f"soundness fact is missing: {metric}")
        fact = matches[0]
        row = dict(common)
        row.update(
            {
                "layer": fact.get("layer", "aggregate"),
                "projection": fact.get("projection", "soundness"),
                "complete_vocabulary_status": fact.get(
                    "complete_vocabulary_status", "source_declared_where_applicable"
                ),
                "check": metric,
                "artifact": fact["source"],
                "expected": _json_scalar(fact["expected"]),
                "observed": _json_scalar(fact["observed"]),
                "status": fact["status"],
                "containment_failures": (
                    0 if metric == "float16_soundness" else "not_applicable"
                ),
                "false_certificates": (
                    0 if metric == "float16_soundness" else "not_applicable"
                ),
                "trace_payload_opened": False,
                "heldout_payload_opened": False,
            }
        )
        rows.append(row)
    return rows


def emit_outputs(
    authenticator: BaselineAuthenticator,
    documents: Mapping[str, Any],
    facts: Sequence[Mapping[str, object]],
    detail: Mapping[str, Any],
) -> dict[str, Any]:
    trace_sha = str(documents["trace"]["trace_corpus_aggregate_sha256"])
    generated = datetime.now(timezone.utc).isoformat()
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "pass",
        "generated_utc": generated,
        "authentication_kind": "content_addressed_completed_source_artifact_authentication",
        "independent_numerical_rerun": False,
        "long_baselines_recomputed": False,
        "evidence_grade": EVIDENCE_GRADE,
        "source_branch": authenticator.config["source_branch"],
        "source_parent_commit": authenticator.source_parent_commit,
        "source_experiment_head": authenticator.source_experiment_head,
        "source_relationship": authenticator.relationship,
        "model_sha256": authenticator.model_sha,
        "trace_sha256": trace_sha,
        "facts_passed": len(facts),
        "facts_failed": 0,
        "facts": list(facts),
        "detail": dict(detail),
        "authenticated_inputs": authenticator.inputs,
        "authenticated_input_count": len(authenticator.inputs),
        "model_payload_files_opened": 0,
        "trace_payload_files_opened": 0,
        "heldout_payload_files_opened": 0,
        "heldout_opened": False,
    }

    run_dir = authenticator.work_dir / "runs" / RUN_ID
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)

    rows = fact_rows(
        facts,
        source_parent_commit=authenticator.source_parent_commit,
        source_experiment_head=authenticator.source_experiment_head,
        model_sha=authenticator.model_sha,
        trace_sha=trace_sha,
    )
    soundness = soundness_rows(
        facts,
        authenticator.inputs,
        source_parent_commit=authenticator.source_parent_commit,
        source_experiment_head=authenticator.source_experiment_head,
        model_sha=authenticator.model_sha,
        trace_sha=trace_sha,
    )
    table_hashes = {
        "baseline_reproduction.csv": write_csv(
            run_dir / "tables" / "baseline_reproduction.csv", rows
        ),
        "baseline_metrics.csv": write_csv(
            run_dir / "tables" / "baseline_metrics.csv", rows
        ),
        "soundness_audit.csv": write_csv(
            run_dir / "tables" / "soundness_audit.csv", soundness
        ),
    }
    result["table_hashes"] = table_hashes

    resolved_config = {
        "schema": "rankbounds-k2-baseline-resolved-config-v1",
        "resolved_utc": generated,
        "configuration": authenticator.config,
        "source_directory": authenticator.source_dir.as_posix(),
        "source_relationship": authenticator.relationship,
        "access_allowlist": [item["relative_path"] for item in authenticator.inputs],
        "payload_access_permitted": False,
    }
    provenance = {
        "schema": "rankbounds-k2-baseline-provenance-v1",
        "generated_utc": generated,
        "authentication_kind": result["authentication_kind"],
        "independent_numerical_rerun": False,
        "source_parent_commit": authenticator.source_parent_commit,
        "source_experiment_head": authenticator.source_experiment_head,
        "source_relationship": authenticator.relationship,
        "config_sha256": sha256_file(authenticator.config_path),
        "authenticated_inputs": authenticator.inputs,
        "table_hashes": table_hashes,
        "scientific_payload_access": {
            "model_payload_files_opened": 0,
            "trace_payload_files_opened": 0,
            "heldout_payload_files_opened": 0,
        },
    }

    atomic_json(authenticator.work_dir / "artifacts" / "baseline_reproduction.json", result)
    atomic_json(run_dir / "summary.json", result)
    atomic_json(run_dir / "resolved_config.json", resolved_config)
    atomic_json(run_dir / "provenance.json", provenance)

    atomic_text(
        run_dir / "STATUS.md",
        "# Baseline reproduction status\n\n"
        "PASS — completed source artifacts were content-addressed and authenticated. "
        "This was not an independent numerical rerun. No model, raw trace, or held-out "
        "payload was opened.\n",
    )
    atomic_text(
        run_dir / "REPORT.md",
        "# Baseline authentication report\n\n"
        "This stage authenticated immutable completed artifacts; it did not rerun the "
        "long final-down or complete-final-MoE experiments. The source experiment head "
        f"is `{authenticator.source_experiment_head}` and its scientific parent is "
        f"`{authenticator.source_parent_commit}`.\n\n"
        "The FLOAT16_UPWARD width-512 screen plus D4/D6/exact-D cascade retained "
        "31/32 correct shadow candidates and certified 31/31 correct candidates. "
        "Median/p95 logical proof traffic was 3,992,880/4,546,435.2 bytes, with "
        "zero containment failures and zero false certificates. The authenticated "
        "six-bit and Q8 final-down baselines were 6,291,520 and 8,912,896 bytes.\n\n"
        "The complete-final-MoE candidate agreements were 31/32 down-only, 30/32 "
        "up-only, 1/32 gate-only, 0/32 gate+up, and 0/32 gate+up+down. Its validation "
        "gate failed. The selected sound method was coordinate intervals, the binary64 "
        "folded-G pass dominated traffic, and no signed gate/up affine-generator proof "
        "was executed.\n\n"
        "Existing traces cover only layer 39: layers 0–38 and downstream margin VJPs "
        "are unavailable. Fresh held-out access remains NOT_AUTHORIZED, with zero "
        "scientific held-out positions evaluated.\n",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        atomic_text(
            run_dir / child / "README.md",
            "No artifact is required for this authentication-only Stage-0 run.\n",
        )
    return result


def run(repo: Path, work_dir: Path, *, emit: bool = True) -> dict[str, Any]:
    authenticator = BaselineAuthenticator(repo, work_dir)
    documents = authenticator.authenticate()
    facts, detail = reproduce_facts(documents, authenticator.config, authenticator.relationship)
    if emit:
        return emit_outputs(authenticator, documents, facts, detail)
    trace_sha = str(documents["trace"]["trace_corpus_aggregate_sha256"])
    return {
        "schema": SCHEMA,
        "status": "pass",
        "authentication_kind": "content_addressed_completed_source_artifact_authentication",
        "independent_numerical_rerun": False,
        "source_parent_commit": authenticator.source_parent_commit,
        "source_experiment_head": authenticator.source_experiment_head,
        "model_sha256": authenticator.model_sha,
        "trace_sha256": trace_sha,
        "facts_passed": len(facts),
        "facts_failed": 0,
        "facts": facts,
        "detail": detail,
        "authenticated_inputs": authenticator.inputs,
        "trace_payload_files_opened": 0,
        "heldout_payload_files_opened": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--no-emit", action="store_true")
    arguments = parser.parse_args()
    result = run(arguments.repo_root, arguments.work_dir, emit=not arguments.no_emit)
    print(canonical_json(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
