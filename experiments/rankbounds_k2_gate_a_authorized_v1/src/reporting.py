"""Fail-closed reporting helpers for the K=2 Gate-A experiment.

The reporting layer never turns an absent result into a number.  Missing
required tables receive a single, visibly ``unavailable`` placeholder row,
and existing scientific tables are never overwritten by placeholder output.
Run-directory creation is content-addressed so a resume either reproduces the
same scaffold exactly or fails before changing it.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .common import (
        REQUIRED_ROW_IDENTITY_FIELDS,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        ensure_within,
        read_json,
        scaffold_run,
        scientific_row_defaults,
        sha256_bytes,
        sha256_file,
        write_csv,
        write_json,
        write_text,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (  # type: ignore
        REQUIRED_ROW_IDENTITY_FIELDS,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        ensure_within,
        read_json,
        scaffold_run,
        scientific_row_defaults,
        sha256_bytes,
        sha256_file,
        write_csv,
        write_json,
        write_text,
    )


class ReportingContractError(ContractError):
    """A reporting or resume invariant was violated."""


REQUIRED_DIRECTORIES = (
    "config",
    "provenance",
    "src",
    "tests",
    "scripts",
    "traces",
    "databases",
    "artifacts",
    "runs",
    "plots",
    "tmp",
    "vendor",
)

REQUIRED_TABLES = (
    "baseline_reproduction.csv",
    "gate_a0_structural_checks.csv",
    "gate_a1_threshold_contract.csv",
    "gate_a1_controlled_fixtures.csv",
    "gate_a1_negative_controls.csv",
    "replay_boundary_agreement.csv",
    "cache_forward_alignment.csv",
    "cache_forward_margin_effect.csv",
    "vjp_authorization_summary.csv",
    "vjp_finite_difference_audit.csv",
    "vjp_inventory.csv",
    "pre_gate_a_k2_diagnostic.csv",
    "pre_gate_a_k2_layer_contributions.csv",
    "genuine_oracle_factory_audit.csv",
    "genuine_k2_oracle_records.csv",
    "k2_precision_progression.csv",
    "k2_layer_contributions.csv",
    "k2_cancellation.csv",
    "k2_action_paths.csv",
    "k2_oracle_traffic.csv",
    "four_position_capture_inventory.csv",
    "four_position_k2_results.csv",
    "resource_usage.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)

FINAL_REPORT_QUESTIONS = (
    "Did Gate A0 pass?",
    "Were route IDs, route weights, selected slots and x_down associated correctly?",
    "What operation-aware Gate-A1 envelopes were frozen?",
    "Did every negative semantic control fail?",
    "Did the genuine replay pass Gate A1?",
    "How much discrepancy came from current-row FP16 cache rounding?",
    "How much discrepancy remained after matching cache semantics?",
    "Did Gate A2 pass with thresholds enabled?",
    "How many genuine VJP directions and coordinates were tested?",
    "What were the worst VJP errors and operations?",
    "What did the pre-Gate-A K=2 diagnostic show?",
    "Was the genuine K=2 factory successfully authenticated?",
    "What were layer-38 and layer-39 signed residual contributions?",
    "Did the layers cancel or reinforce?",
    "What fraction of competitors cleared at D4?",
    "What additional fraction cleared at D6?",
    "Was exact directional fallback required?",
    "What was the proof/six-bit residual ratio?",
    "What was the proof/Q8 ratio?",
    "Which layer dominated traffic and uncertainty?",
    "Which layer-refinement order was cheapest?",
    "Did the one-token K=2 geometry justify four-position capture?",
    "What did the four independent positions show, if captured?",
    "Did the K=2 go/no-go gate pass?",
    "Were there any reconstruction or authentication failures?",
    "Were any scientific quantities unavailable?",
    "Was held-out data opened?",
    "What is the single most fruitful next experiment?",
)

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CLOSED_STRINGS = {
    "closed",
    "unopened",
    "not_opened",
    "not-opened",
    "false",
    "prohibited",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportingContractError(message)


def assert_heldout_closed(value: Any, *, location: str = "root") -> None:
    """Recursively reject any evidence that held-out data was allowed/opened."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).lower().replace("-", "_")
            child = f"{location}.{raw_key}"
            if "heldout" in key or "held_out" in key:
                if key.endswith("opened") or key.endswith("allowed"):
                    _require(item is False, f"{child} must be false")
                elif key.endswith("status"):
                    _require(
                        isinstance(item, str) and item.lower() in _CLOSED_STRINGS,
                        f"{child} does not state that held-out data is closed",
                    )
                else:
                    _require(
                        item is False
                        or (isinstance(item, str) and item.lower() in _CLOSED_STRINGS),
                        f"{child} does not prove held-out closure",
                    )
            assert_heldout_closed(item, location=child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_heldout_closed(item, location=f"{location}[{index}]")


def validate_scientific_row(row: Mapping[str, Any]) -> None:
    """Require the complete per-row identity contract and held-out closure."""

    missing = [field for field in REQUIRED_ROW_IDENTITY_FIELDS if field not in row]
    _require(not missing, f"scientific row lacks identity fields: {missing}")
    _require(row["held_out_status"] == "closed", "scientific row held-out status is not closed")
    _require(row["source_commit"] != "", "scientific row source commit is empty")
    _require(row["model_sha"] != "", "scientific row model SHA is empty")
    _require(row["trace_sha"] != "", "scientific row trace SHA is empty")


def unavailable_row(reason: str) -> dict[str, Any]:
    """Construct a placeholder that cannot be mistaken for a measured zero."""

    _require(bool(reason.strip()), "unavailable reason is empty")
    row = scientific_row_defaults()
    row.update(
        {
            "run_id": "unavailable",
            "split_or_diagnostic_status": "unavailable_not_executed",
            "sequence_id": "unavailable",
            "token_position": "unavailable",
            "candidate": "unavailable",
            "competitor": "unavailable",
            "evidence_grade": "unavailable",
            "layer": "unavailable",
            "expert": "unavailable",
            "route_weight": "unavailable",
            "precision_stage": "unavailable",
            "action_path": "unavailable",
            "complete_vocabulary_status": "unavailable",
            "gate_a_status": "not_evaluated",
            "vjp_authorization_status": "not_evaluated",
            "held_out_status": "closed",
            "availability": "unavailable",
            "unavailable_reason": reason,
            "reported_as_zero": "false",
        }
    )
    validate_scientific_row(row)
    return row


def bootstrap_workspace() -> tuple[str, ...]:
    """Create only the declared directories beneath WORK_DIR."""

    created: list[str] = []
    for relative in REQUIRED_DIRECTORIES:
        path = ensure_within(WORK_DIR / relative)
        if not path.exists():
            path.mkdir(parents=True)
            created.append(relative)
        _require(path.is_dir() and not path.is_symlink(), f"workspace path is not a real directory: {path}")
    return tuple(created)


def ensure_required_table_placeholders(
    *, reason: str = "scientific stage not executed or not authorized"
) -> tuple[Path, ...]:
    """Create placeholders for missing tables, preserving every existing table."""

    artifact_dir = ensure_within(WORK_DIR / "artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    row = unavailable_row(reason)
    fields = [*REQUIRED_ROW_IDENTITY_FIELDS, "availability", "unavailable_reason", "reported_as_zero"]
    created: list[Path] = []
    for filename in REQUIRED_TABLES:
        path = artifact_dir / filename
        if path.exists():
            _require(path.is_file() and not path.is_symlink(), f"required table is not a regular file: {path}")
            continue
        write_csv(path, fields, [row])
        created.append(path)
    return tuple(created)


def validate_table_identity(path: Path) -> int:
    """Validate every row in a reporting-produced scientific CSV."""

    path = ensure_within(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames is not None, f"table has no header: {path}")
        missing = [field for field in REQUIRED_ROW_IDENTITY_FIELDS if field not in reader.fieldnames]
        _require(not missing, f"table lacks identity columns {missing}: {path}")
        count = 0
        for row in reader:
            validate_scientific_row(row)
            count += 1
    _require(count > 0, f"table is empty: {path}")
    return count


def _core_payloads(
    *,
    resolved_config: Mapping[str, Any],
    provenance: Mapping[str, Any],
    summary: Mapping[str, Any],
    status_text: str,
    report_text: str,
) -> dict[str, bytes]:
    def encoded_json(value: Mapping[str, Any]) -> bytes:
        return json.dumps(value, indent=2, sort_keys=True).encode("utf-8") + b"\n"

    return {
        "resolved_config.json": encoded_json(resolved_config),
        "provenance.json": encoded_json(provenance),
        "summary.json": encoded_json(summary),
        "STATUS.md": status_text.encode("utf-8"),
        "REPORT.md": report_text.encode("utf-8"),
    }


def initialize_or_resume_run(
    run_dir: Path,
    *,
    resolved_config: Mapping[str, Any],
    provenance: Mapping[str, Any],
    summary: Mapping[str, Any],
    status_text: str,
    report_text: str,
) -> bool:
    """Initialize a deterministic run or verify an exact resume.

    Returns ``False`` for first creation and ``True`` for an exact resume.
    A partial run, changed configuration, or edited core record fails closed.
    """

    run_dir = ensure_within(run_dir)
    assert_heldout_closed(resolved_config, location="resolved_config")
    assert_heldout_closed(provenance, location="provenance")
    assert_heldout_closed(summary, location="summary")
    payloads = _core_payloads(
        resolved_config=resolved_config,
        provenance=provenance,
        summary=summary,
        status_text=status_text,
        report_text=report_text,
    )
    expected_hashes = {name: sha256_bytes(payload) for name, payload in payloads.items()}
    manifest_path = run_dir / "checkpoints" / "run_scaffold_manifest.json"
    if run_dir.exists():
        _require(manifest_path.is_file(), f"existing run has no resume manifest: {run_dir}")
        manifest = read_json(manifest_path)
        _require(
            manifest.get("schema") == "rankbounds-k2-run-scaffold-manifest-v1",
            "resume manifest schema differs",
        )
        _require(manifest.get("core_file_sha256") == expected_hashes, "resume payload differs from frozen run")
        for name, expected in expected_hashes.items():
            path = run_dir / name
            _require(path.is_file(), f"resume core file is absent: {path}")
            _require(sha256_file(path) == expected, f"resume core file changed: {path}")
        scaffold_run(run_dir)
        return True

    scaffold_run(run_dir)
    for name, payload in payloads.items():
        if name.endswith(".json"):
            write_json(run_dir / name, json.loads(payload.decode("utf-8")))
        else:
            write_text(run_dir / name, payload.decode("utf-8"))
    write_json(
        manifest_path,
        {
            "schema": "rankbounds-k2-run-scaffold-manifest-v1",
            "core_file_sha256": expected_hashes,
            "held_out_status": "closed",
        },
    )
    return False


def resume_run(run_dir: Path) -> Mapping[str, Any]:
    """Verify an existing run against its content-addressed resume manifest."""

    run_dir = ensure_within(run_dir)
    manifest_path = run_dir / "checkpoints" / "run_scaffold_manifest.json"
    _require(manifest_path.is_file(), f"resume manifest is absent: {manifest_path}")
    manifest = read_json(manifest_path)
    expected = manifest.get("core_file_sha256")
    _require(isinstance(expected, dict) and expected, "resume manifest contains no core hashes")
    for name, digest in expected.items():
        _require(isinstance(name, str) and isinstance(digest, str), "resume hash entry is malformed")
        path = run_dir / name
        _require(path.is_file(), f"resume core file is absent: {path}")
        _require(sha256_file(path) == digest, f"resume core file changed: {path}")
    for relative in ("tables", "plots", "checkpoints", "logs", "failures"):
        _require((run_dir / relative).is_dir(), f"run subdirectory is absent: {relative}")
    summary = read_json(run_dir / "summary.json")
    assert_heldout_closed(summary, location="summary")
    return {
        "schema": "rankbounds-k2-resume-verification-v1",
        "run_dir": str(run_dir),
        "core_file_sha256": expected,
        "resume_verified": True,
        "held_out_status": "closed",
    }


def _summary_inventory() -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in sorted((WORK_DIR / "runs").glob("**/summary.json")):
        relative = path.relative_to(WORK_DIR)
        # Reporting runs are derived views, not scientific-stage inputs.  If
        # included they would recursively change their own inventory on rerun.
        if len(relative.parts) >= 2 and relative.parts[:2] == ("runs", "reporting"):
            continue
        data = read_json(path)
        _require(isinstance(data, dict), f"summary is not an object: {path}")
        assert_heldout_closed(data, location=str(relative))
        inventory.append(
            {
                "path": str(relative).replace("\\", "/"),
                "sha256": sha256_file(path),
                "schema": data.get("schema", "unavailable"),
                "status": data.get("status", "unavailable"),
                "evidence_grade": data.get("evidence_grade", "unavailable"),
            }
        )
    return inventory


def _unavailable_table_inventory() -> list[Path]:
    result: list[Path] = []
    for filename in REQUIRED_TABLES:
        path = WORK_DIR / "artifacts" / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            first = next(csv.DictReader(handle), None)
        if first is not None and first.get("availability") == "unavailable":
            result.append(path)
    return result


def _render_report(inventory: Sequence[Mapping[str, Any]], placeholders: Sequence[Path]) -> str:
    lines = [
        "# Conservative reporting snapshot",
        "",
        "This reporting snapshot does not promote evidence. Missing scientific quantities are explicitly unavailable and are never represented as zero.",
        "",
        f"Authenticated/local run summaries inventoried: {len(inventory)}.",
        f"Missing required tables represented by unavailable placeholders: {len(placeholders)}.",
        "",
        "## Required final questions",
        "",
    ]
    for index, question in enumerate(FINAL_REPORT_QUESTIONS, start=1):
        if question == "Was held-out data opened?":
            answer = "No. Every inventoried record states that held-out data remained closed."
        elif question == "Were any scientific quantities unavailable?":
            answer = "Yes. Any stage without an authenticated result is marked unavailable, never zero."
        else:
            answer = "Unavailable in this reporting snapshot; consult the authenticated stage report when that stage completes."
        lines.extend((f"{index}. {question}", "", f"   {answer}", ""))
    return "\n".join(lines).rstrip() + "\n"


def generate_reporting_snapshot(*, run_id: str, placeholder_reason: str) -> Mapping[str, Any]:
    _require(_RUN_ID.fullmatch(run_id) is not None, "run ID is unsafe")
    bootstrap_workspace()
    ensure_required_table_placeholders(reason=placeholder_reason)
    placeholders = _unavailable_table_inventory()
    inventory = _summary_inventory()
    summary = {
        "schema": "rankbounds-k2-reporting-snapshot-v1",
        "run_id": run_id,
        "status": "incomplete_where_explicitly_unavailable",
        "scientific_promotion_performed": False,
        "missing_results_reported_as_zero": False,
        "required_table_count": len(REQUIRED_TABLES),
        "placeholder_tables_created": [path.name for path in placeholders],
        "run_summary_inventory": inventory,
        "held_out_opened": False,
        "held_out_status": "closed",
    }
    resolved = {
        "schema": "rankbounds-k2-reporting-config-v1",
        "run_id": run_id,
        "placeholder_reason": placeholder_reason,
        "required_tables": list(REQUIRED_TABLES),
        "held_out_status": "closed",
    }
    provenance = {
        "schema": "rankbounds-k2-reporting-provenance-v1",
        "summary_inventory_sha256": canonical_json_sha256(inventory),
        "placeholder_policy": "explicit_unavailable_never_numeric_zero",
        "held_out_status": "closed",
    }
    report_text = _render_report(inventory, placeholders)
    status_text = (
        "# Status\n\n"
        "Reporting snapshot complete. Scientific stages that have not completed remain explicitly unavailable. "
        "Held-out data remained closed.\n"
    )
    run_dir = WORK_DIR / "runs" / "reporting" / run_id
    initialize_or_resume_run(
        run_dir,
        resolved_config=resolved,
        provenance=provenance,
        summary=summary,
        status_text=status_text,
        report_text=report_text,
    )
    write_json(WORK_DIR / "artifacts" / "summary.json", summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("bootstrap")
    generate = subparsers.add_parser("generate")
    generate.add_argument("--run-id", required=True)
    generate.add_argument(
        "--placeholder-reason",
        default="scientific stage not executed or not authorized",
    )
    resume = subparsers.add_parser("resume")
    resume.add_argument("--run-dir", type=Path, required=True)
    validate = subparsers.add_parser("validate-table")
    validate.add_argument("--path", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "bootstrap":
        result: Any = {"created": list(bootstrap_workspace()), "held_out_status": "closed"}
    elif args.command == "generate":
        result = generate_reporting_snapshot(
            run_id=args.run_id, placeholder_reason=args.placeholder_reason
        )
    elif args.command == "resume":
        result = resume_run(args.run_dir)
    else:
        result = {"rows": validate_table_identity(args.path), "path": str(args.path)}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
