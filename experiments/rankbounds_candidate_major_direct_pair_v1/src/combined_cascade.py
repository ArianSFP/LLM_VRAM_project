"""Authenticate and finalize the fixed validation -> D -> top-two pipeline.

This module never launches scientific work.  The PowerShell orchestrator uses
it before and after each stage so a partial run is never mistaken for a
completed run and test access remains closed throughout.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from genuine_multi_candidate import authenticate_top_one_chain
from genuine_survivor_cascade import authenticate_coarse_run


SCHEMA = "rankbounds-candidate-major-combined-cascade-v1"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
DEFAULT_VALIDATION = "validation"
DEFAULT_CASCADE = "validation_survivor_direct_d"
DEFAULT_TOP_TWO = "multi_candidate"
DEFAULT_OUTPUT = "combined_cascade"


class CombinedCascadeError(RuntimeError):
    """A stage, hash chain, code freeze, or access-state invariant failed."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CombinedCascadeError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise CombinedCascadeError(f"JSON root is not an object: {path}")
    return value


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    values = [dict(row) for row in rows]
    fields: list[str] = []
    for row in values:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def _bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise CombinedCascadeError(f"{name} is not Boolean")


def _sha(value: object, *, name: str) -> str:
    normalized = str(value).strip().casefold()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise CombinedCascadeError(f"{name} is not a SHA-256 digest")
    return normalized


def _safe_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(value)):
        raise CombinedCascadeError("unsafe run ID")
    return str(value)


def assert_test_closed(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    observations: list[dict[str, Any]] = []
    for relative, authorized_key, opened_key, reads_key in (
        ("config/split_manifest.json", "test_authorized", "test_opened", "test_payload_reads"),
        ("config/test_access.json", "test_authorized", "test_opened", "test_payload_files_read"),
        ("provenance/test_access_ledger.json", "authorized", "opened", "payload_reads"),
    ):
        payload = _load_json(work / relative)
        authorized = _bool(payload.get(authorized_key), name=f"{relative}:{authorized_key}")
        opened = _bool(payload.get(opened_key), name=f"{relative}:{opened_key}")
        reads = payload.get(reads_key)
        if not isinstance(reads, int) or isinstance(reads, bool) or reads < 0:
            raise CombinedCascadeError(f"invalid test read counter: {relative}:{reads_key}")
        observations.append(
            {"path": relative, "authorized": authorized, "opened": opened, "payload_reads": reads}
        )
        if authorized or opened or reads:
            raise CombinedCascadeError("combined validation cascade requires pristine closed test access")
    if (work / "provenance" / "single_test_open.claim.json").exists():
        raise CombinedCascadeError("single-test-open claim already exists")
    return {"authorized": False, "opened": False, "payload_reads": 0, "observations": observations}


def hash_code_tree(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    records: list[dict[str, Any]] = []
    for root_name in ("src", "scripts", "tests"):
        root = work / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            records.append(
                {
                    "path": path.relative_to(work).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    digest = hashlib.sha256()
    for record in records:
        digest.update(
            json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        )
        digest.update(b"\n")
    return {"sha256": digest.hexdigest(), "file_count": len(records), "files": records}


def _run_presence(work_dir: Path, run_id: str) -> str:
    run_dir = Path(work_dir) / "runs" / _safe_run_id(run_id)
    checkpoint = run_dir / "checkpoints" / "run_complete.json"
    if checkpoint.is_file():
        return "completion_present"
    if run_dir.is_dir() and any(run_dir.iterdir()):
        return "partial_or_in_progress"
    return "absent"


def authenticate_top_two_run(
    work_dir: Path,
    *,
    validation_run_id: str,
    cascade_run_id: str,
    top_two_run_id: str,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    run_id = _safe_run_id(top_two_run_id)
    run_dir = work / "runs" / run_id
    paths = {
        "summary": run_dir / "summary.json",
        "checkpoint": run_dir / "checkpoints" / "run_complete.json",
        "provenance": run_dir / "provenance.json",
        "resolved": run_dir / "resolved_config.json",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise CombinedCascadeError(f"top-two {label} is missing: {path}")
    summary_sha = sha256_file(paths["summary"])
    summary = _load_json(paths["summary"])
    checkpoint = _load_json(paths["checkpoint"])
    provenance = _load_json(paths["provenance"])
    resolved = _load_json(paths["resolved"])
    if (
        summary.get("schema") != "rankbounds-candidate-major-genuine-top-two-v1"
        or summary.get("status") != "complete"
        or summary.get("run_id") != run_id
        or summary.get("coarse_run_id") != validation_run_id
        or summary.get("top_one_cascade_run_id") != cascade_run_id
        or summary.get("source_commit") != SOURCE_COMMIT
        or summary.get("model_sha256") != MODEL_SHA
        or summary.get("model_content_hash_verified") is not True
        or int(summary.get("positions", -1)) != 32
        or int(summary.get("new_rank2_full_vocabulary_scans", -1)) != 32
        or summary.get("all_rank2_scans_cover_every_vocabulary_id") is not True
        or summary.get("target_routing_used") is not False
        or int(summary.get("containment_failures", -1)) != 0
        or int(summary.get("false_certificates", -1)) != 0
        or int(summary.get("pair_false_certificates", -1)) != 0
        or _bool(summary.get("test_opened"), name="top-two summary test_opened")
    ):
        raise CombinedCascadeError("top-two summary identity, coverage, or soundness differs")
    if (
        checkpoint.get("schema") != "rankbounds-candidate-major-genuine-top-two-checkpoint-v1"
        or checkpoint.get("status") != "complete"
        or checkpoint.get("summary_sha256") != summary_sha
        or _bool(checkpoint.get("test_opened"), name="top-two checkpoint test_opened")
    ):
        raise CombinedCascadeError("top-two checkpoint does not bind the completed summary")
    if (
        resolved.get("schema") != "rankbounds-candidate-major-top-two-config-v1"
        or resolved.get("run_id") != run_id
        or resolved.get("coarse_run_id") != validation_run_id
        or resolved.get("top_one_cascade_run_id") != cascade_run_id
        or _bool(resolved.get("test_opened"), name="top-two resolved test_opened")
    ):
        raise CombinedCascadeError("top-two resolved config differs")
    if (
        provenance.get("schema") != "rankbounds-candidate-major-genuine-top-two-provenance-v1"
        or provenance.get("source_commit") != SOURCE_COMMIT
        or provenance.get("model_sha256") != MODEL_SHA
        or provenance.get("coarse_summary_sha256") != summary.get("coarse_summary_sha256")
        or provenance.get("top_one_cascade_summary_sha256")
        != summary.get("top_one_cascade_summary_sha256")
        or _bool(provenance.get("test_opened"), name="top-two provenance test_opened")
    ):
        raise CombinedCascadeError("top-two provenance differs")
    raw_hashes = summary.get("table_hashes")
    if not isinstance(raw_hashes, Mapping) or not raw_hashes:
        raise CombinedCascadeError("top-two summary has no table hash manifest")
    table_hashes: dict[str, str] = {}
    for name, raw in raw_hashes.items():
        expected = _sha(raw, name=f"top-two table {name}")
        path = run_dir / "tables" / str(name)
        if not path.is_file() or sha256_file(path) != expected:
            raise CombinedCascadeError(f"top-two table hash differs: {name}")
        table_hashes[str(name)] = expected
    if provenance.get("table_hashes") != raw_hashes:
        raise CombinedCascadeError("top-two provenance table manifest differs")
    return {
        "run_id": run_id,
        "summary_sha256": summary_sha,
        "provenance_sha256": sha256_file(paths["provenance"]),
        "resolved_config_sha256": sha256_file(paths["resolved"]),
        "checkpoint_sha256": sha256_file(paths["checkpoint"]),
        "table_hashes": table_hashes,
        "positions": 32,
        "test_opened": False,
    }


def pipeline_status(
    work_dir: Path,
    *,
    validation_run_id: str = DEFAULT_VALIDATION,
    cascade_run_id: str = DEFAULT_CASCADE,
    top_two_run_id: str = DEFAULT_TOP_TWO,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    access = assert_test_closed(work)
    result: dict[str, Any] = {"test_access": access, "stages": {}}
    validation_presence = _run_presence(work, validation_run_id)
    result["stages"]["validation"] = {"state": validation_presence}
    coarse = None
    if validation_presence == "completion_present":
        coarse = authenticate_coarse_run(work, validation_run_id)
        result["stages"]["validation"] = {
            "state": "complete_authenticated",
            "run_id": coarse.run_id,
            "summary_sha256": coarse.summary_sha,
            "positions": len(coarse.tokens),
            "best_block_width": coarse.best_block_width,
        }

    cascade_presence = _run_presence(work, cascade_run_id)
    result["stages"]["survivor_cascade"] = {"state": cascade_presence}
    chain = None
    if cascade_presence == "completion_present":
        if coarse is None:
            raise CombinedCascadeError("cascade completion exists without authenticated validation")
        chain = authenticate_top_one_chain(
            work, coarse_run_id=validation_run_id, cascade_run_id=cascade_run_id
        )
        result["stages"]["survivor_cascade"] = {
            "state": "complete_authenticated",
            "run_id": chain.cascade_run_id,
            "summary_sha256": chain.cascade_summary_sha,
            "positions": len(chain.tokens),
        }

    top_presence = _run_presence(work, top_two_run_id)
    result["stages"]["top_two"] = {"state": top_presence}
    if top_presence == "completion_present":
        if chain is None:
            raise CombinedCascadeError("top-two completion exists without authenticated top-one chain")
        top = authenticate_top_two_run(
            work,
            validation_run_id=validation_run_id,
            cascade_run_id=cascade_run_id,
            top_two_run_id=top_two_run_id,
        )
        result["stages"]["top_two"] = {"state": "complete_authenticated", **top}
    result["code_tree"] = hash_code_tree(work)
    return result


def require_stage(work_dir: Path, stage: str, **run_ids: str) -> dict[str, Any]:
    status = pipeline_status(work_dir, **run_ids)
    if stage == "closed":
        return status
    key = {
        "validation": "validation",
        "cascade": "survivor_cascade",
        "top_two": "top_two",
    }.get(stage)
    if key is None:
        raise CombinedCascadeError(f"unknown required stage: {stage}")
    if status["stages"][key]["state"] != "complete_authenticated":
        raise CombinedCascadeError(
            f"required stage {stage} is not complete and authenticated: {status['stages'][key]['state']}"
        )
    return status


def record_decision(
    work_dir: Path,
    *,
    status: str,
    stage: str,
    message: str,
    validation_run_id: str = DEFAULT_VALIDATION,
    cascade_run_id: str = DEFAULT_CASCADE,
    top_two_run_id: str = DEFAULT_TOP_TWO,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    path = work / "artifacts" / "stage_decisions" / "run_combined_cascade.json"
    previous = _load_json(path) if path.is_file() else {}
    code_tree = hash_code_tree(work)
    started = previous.get("started_utc", now())
    start_hash = previous.get("start_code_tree_sha256", code_tree["sha256"])
    events = previous.get("events", [])
    if not isinstance(events, list):
        events = []
    events = [*events, {"utc": now(), "status": status, "stage": stage, "message": message}]
    value = {
        "schema": SCHEMA + "-stage-decision",
        "status": status,
        "stage": stage,
        "message": message,
        "started_utc": started,
        "updated_utc": now(),
        "start_code_tree_sha256": start_hash,
        "current_code_tree_sha256": code_tree["sha256"],
        "validation_run_id": validation_run_id,
        "cascade_run_id": cascade_run_id,
        "top_two_run_id": top_two_run_id,
        "test_opened": False,
        "events": events,
    }
    _write_json(path, value)
    return value


def finalize(
    work_dir: Path,
    *,
    validation_run_id: str = DEFAULT_VALIDATION,
    cascade_run_id: str = DEFAULT_CASCADE,
    top_two_run_id: str = DEFAULT_TOP_TWO,
    output_run_id: str = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    status = require_stage(
        work,
        "top_two",
        validation_run_id=validation_run_id,
        cascade_run_id=cascade_run_id,
        top_two_run_id=top_two_run_id,
    )
    decision_path = work / "artifacts" / "stage_decisions" / "run_combined_cascade.json"
    if not decision_path.is_file():
        raise CombinedCascadeError("combined cascade has no starting stage-decision record")
    decision = _load_json(decision_path)
    current_hash = status["code_tree"]["sha256"]
    if decision.get("start_code_tree_sha256") != current_hash:
        raise CombinedCascadeError("code tree changed during combined cascade")
    run_id = _safe_run_id(output_run_id)
    run_dir = work / "runs" / run_id
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    stage_rows = [
        {
            "run_id": run_id,
            "stage": name,
            "source_run": row.get("run_id", name),
            "state": row["state"],
            "summary_sha256": row.get("summary_sha256", "not_applicable"),
            "positions": row.get("positions", "not_applicable"),
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "split": "validation",
            "evidence_grade": "stage_authentication_manifest",
            "test_opened": False,
        }
        for name, row in status["stages"].items()
    ]
    stage_table_sha = _write_csv(run_dir / "tables" / "stage_manifest.csv", stage_rows)
    resolved = {
        "schema": SCHEMA + "-resolved-config",
        "run_id": run_id,
        "validation_run_id": validation_run_id,
        "cascade_run_id": cascade_run_id,
        "top_two_run_id": top_two_run_id,
        "fixed_stage_order": ["validation", "survivor_cascade", "top_two"],
        "test_opened": False,
    }
    resolved_sha = _write_json(run_dir / "resolved_config.json", resolved)
    summary = {
        "schema": SCHEMA,
        "status": "complete",
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "stages": status["stages"],
        "code_tree_sha256": current_hash,
        "test_opened": False,
        "table_hashes": {"stage_manifest.csv": stage_table_sha},
        "resolved_config_sha256": resolved_sha,
    }
    summary_sha = _write_json(run_dir / "summary.json", summary)
    provenance_sha = _write_json(
        run_dir / "provenance.json",
        {
            "schema": SCHEMA + "-provenance",
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "start_code_tree_sha256": decision["start_code_tree_sha256"],
            "end_code_tree": status["code_tree"],
            "stage_decision_sha256": sha256_file(decision_path),
            "stage_bindings": status["stages"],
            "table_hashes": {"stage_manifest.csv": stage_table_sha},
            "test_access": status["test_access"],
            "test_opened": False,
        },
    )
    (run_dir / "REPORT.md").write_text(
        "# Combined candidate-major cascade\n\n"
        "Authenticated stage order: complete validation -> signed survivor direct-D -> "
        "runtime-observable top-two. Test access remained closed.\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\ncomplete authenticated orchestration; test unopened.\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {
            "schema": SCHEMA + "-checkpoint",
            "status": "complete",
            "summary_sha256": summary_sha,
            "provenance_sha256": provenance_sha,
            "resolved_config_sha256": resolved_sha,
            "stage_manifest_sha256": stage_table_sha,
            "test_opened": False,
        },
    )
    (run_dir / "plots" / "README.md").write_text(
        "Final cascade plots are generated by scripts/generate_report.ps1.\n", encoding="utf-8"
    )
    (run_dir / "logs" / "README.md").write_text(
        "Stage transitions are recorded in artifacts/stage_decisions/run_combined_cascade.json.\n",
        encoding="utf-8",
    )
    (run_dir / "failures" / "README.md").write_text(
        "No orchestration failure was emitted.\n", encoding="utf-8"
    )
    record_decision(
        work,
        status="complete",
        stage="complete",
        message="all three stages authenticated and code tree remained fixed",
        validation_run_id=validation_run_id,
        cascade_run_id=cascade_run_id,
        top_two_run_id=top_two_run_id,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "require", "record", "finalize"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--validation-run-id", default=DEFAULT_VALIDATION)
    parser.add_argument("--cascade-run-id", default=DEFAULT_CASCADE)
    parser.add_argument("--top-two-run-id", default=DEFAULT_TOP_TWO)
    parser.add_argument("--output-run-id", default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", default="closed")
    parser.add_argument("--status-value", default="in_progress")
    parser.add_argument("--message", default="")
    args = parser.parse_args()
    ids = {
        "validation_run_id": args.validation_run_id,
        "cascade_run_id": args.cascade_run_id,
        "top_two_run_id": args.top_two_run_id,
    }
    if args.command == "status":
        result = pipeline_status(args.work_dir, **ids)
    elif args.command == "require":
        result = require_stage(args.work_dir, args.stage, **ids)
    elif args.command == "record":
        result = record_decision(
            args.work_dir,
            status=args.status_value,
            stage=args.stage,
            message=args.message,
            **ids,
        )
    else:
        result = finalize(args.work_dir, output_run_id=args.output_run_id, **ids)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
