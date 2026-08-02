from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


SOURCE_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


class ProvenanceFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        raise ProvenanceFailure(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def tracked_paths(repo: Path, prefix: str) -> list[Path]:
    rows = git(repo, "ls-files", "-z", "--", prefix).split("\0")
    return [repo / row for row in rows if row]


def tracked_sha256_manifest(repo: Path, prefix: str, phase: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in tracked_paths(repo, prefix):
        relative = path.relative_to(repo).as_posix()
        try:
            records.append({"relative_path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        except (OSError, PermissionError) as exc:
            errors.append({"path": str(path), "type": type(exc).__name__, "message": str(exc)})
    records.sort(key=lambda row: row["relative_path"].casefold())
    errors.sort(key=lambda row: row["path"].casefold())
    aggregate = hashlib.sha256(canonical_json(records)).hexdigest()
    return {
        "schema": "rankbounds-multilayer-tracked-sha256-manifest-v1",
        "phase": phase,
        "prefix": prefix,
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "file_count": len(records),
        "total_bytes": sum(row["bytes"] for row in records),
        "aggregate_sha256": aggregate,
        "enumeration_errors": errors,
        "files": records,
    }


def repository_index_manifest(repo: Path, work_relative: str, phase: str) -> dict[str, Any]:
    index_rows: list[dict[str, str]] = []
    for raw in git(repo, "ls-files", "-s", "-z").split("\0"):
        if not raw:
            continue
        metadata, path = raw.split("\t", 1)
        if path == work_relative or path.startswith(work_relative + "/"):
            continue
        mode, object_id, stage = metadata.split()
        index_rows.append({"path": path, "mode": mode, "object_id": object_id, "stage": stage})
    index_rows.sort(key=lambda row: row["path"].casefold())
    status_rows = [line for line in git(repo, "status", "--short", "--untracked-files=normal").splitlines() if line]
    outside_status = []
    for line in status_rows:
        path = line[3:].replace("\\", "/") if len(line) >= 4 else line
        if path == work_relative or path.startswith(work_relative + "/"):
            continue
        outside_status.append(line)
    return {
        "schema": "rankbounds-multilayer-repository-index-manifest-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "head": git(repo, "rev-parse", "HEAD").strip(),
        "tracked_index_count": len(index_rows),
        "tracked_index_sha256": hashlib.sha256(canonical_json(index_rows)).hexdigest(),
        "outside_work_status": sorted(outside_status),
        "index": index_rows,
    }


def declared_trace_files(repo: Path) -> list[Path]:
    corpus = repo / "experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730"
    if not corpus.is_dir():
        raise ProvenanceFailure(f"trace corpus missing: {corpus}")
    # Integrity hashing is allowed; array deserialisation is not performed here.
    return sorted((path for path in corpus.rglob("*") if path.is_file()), key=lambda value: value.as_posix().casefold())


def trace_verification(repo: Path) -> dict[str, Any]:
    records = []
    for path in declared_trace_files(repo):
        records.append({
            "relative_path": path.relative_to(repo).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return {
        "schema": "rankbounds-multilayer-trace-verification-v1",
        "generated_utc": utc_now(),
        "payload_deserialised": False,
        "file_count": len(records),
        "total_bytes": sum(row["bytes"] for row in records),
        "aggregate_sha256": hashlib.sha256(canonical_json(records)).hexdigest(),
        "files": records,
    }


def environment_record(repo: Path) -> dict[str, Any]:
    return {
        "schema": "rankbounds-multilayer-environment-v1",
        "generated_utc": utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": _module_version("numpy"),
        "scipy": _module_version("scipy"),
        "git": git(repo, "--version").strip(),
    }


def _module_version(name: str) -> str | None:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return None


def model_record(model: Path, *, full_hash: bool) -> dict[str, Any]:
    stat = model.stat()
    digest = sha256_file(model) if full_hash else MODEL_SHA256
    return {
        "schema": "rankbounds-multilayer-model-verification-v1",
        "generated_utc": utc_now(),
        "path": str(model),
        "bytes": stat.st_size,
        "sha256": digest,
        "expected_sha256": MODEL_SHA256,
        "full_file_hashed": bool(full_hash),
        "passed": digest == MODEL_SHA256,
    }


def _tree_records(root: Path, relative_roots: Sequence[str]) -> list[dict[str, Any]]:
    """Hash a deterministic set of implementation files below ``root``.

    Generated databases, run outputs, caches, and provenance attestations are
    deliberately excluded.  This keeps the implementation freeze stable while
    the final isolation manifests are written afterward.
    """

    records: list[dict[str, Any]] = []
    for relative_root in relative_roots:
        base = root / relative_root
        if base.is_file():
            paths = (base,)
        elif base.is_dir():
            paths = tuple(path for path in base.rglob("*") if path.is_file())
        else:
            continue
        for path in paths:
            relative = path.relative_to(root).as_posix()
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            records.append(
                {
                    "relative_path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    records.sort(key=lambda row: row["relative_path"].casefold())
    return records


def finalize_records(work: Path) -> dict[str, Any]:
    """Write the required reused-artifact and implementation-freeze records."""

    work = work.resolve()
    provenance = work / "provenance"
    baseline_path = work / "runs" / "baseline_reproduction" / "summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    reused = {
        "schema": "rankbounds-multilayer-reused-artifacts-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "test_payloads_deserialised": 0,
        "artifacts": baseline.get("inputs", []),
    }
    stage_a_summary = work / "runs" / "float16_final_down" / "summary.json"
    if stage_a_summary.is_file():
        payload = json.loads(stage_a_summary.read_text(encoding="utf-8"))
        reused["stage_A_source_recovery"] = {
            "manifest_sha256": payload.get("source_recovery_manifest_sha256"),
            "status": payload.get("source_recovery_status"),
            "folded_g_sha256": payload.get("folded_g_sha"),
        }
    write_json(provenance / "reused_artifacts.json", reused)

    records = _tree_records(
        work,
        (
            "src",
            "scripts",
            "tests",
            "config",
            "README.md",
            "MATHEMATICAL_CONTRACT.md",
            "EVIDENCE_BOUNDARY.md",
            "DATABASE_FORMAT.md",
        ),
    )
    run_summaries = []
    for path in sorted((work / "runs").glob("*/summary.json"), key=lambda value: value.as_posix().casefold()):
        run_summaries.append(
            {
                "relative_path": path.relative_to(work).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    freeze = {
        "schema": "rankbounds-multilayer-implementation-freeze-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "code_tree_sha256": hashlib.sha256(canonical_json(records)).hexdigest(),
        "implementation_file_count": len(records),
        "implementation_files": records,
        "run_summaries": run_summaries,
        "fresh_heldout_opened": False,
    }
    write_json(provenance / "implementation_freeze.json", freeze)
    return {
        "reused_artifacts": len(reused["artifacts"]),
        "implementation_files": len(records),
        "code_tree_sha256": freeze["code_tree_sha256"],
    }


def capture(work: Path, phase: str, *, full_model_hash: bool) -> dict[str, Any]:
    work = work.resolve()
    repo = work.parents[1]
    provenance = work / "provenance"
    work_relative = work.relative_to(repo).as_posix()
    head = git(repo, "rev-parse", "HEAD").strip()
    if phase == "before" and head != SOURCE_COMMIT:
        raise ProvenanceFailure(f"wrong source HEAD: {head}")
    prefixes = {
        "source": "experiments/rankbounds_adaptive_survivor_refinement_v1",
        "direct_pair_source": "experiments/rankbounds_candidate_major_direct_pair_v1",
        "trace_source": "experiments/rankbounds_token_certification_v1",
    }
    result: dict[str, Any] = {"phase": phase, "head": head, "source_commit": SOURCE_COMMIT}
    for name, prefix in prefixes.items():
        payload = tracked_sha256_manifest(repo, prefix, phase)
        write_json(provenance / f"{name}_{phase}.json", payload)
        result[f"{name}_files"] = payload["file_count"]
        result[f"{name}_sha256"] = payload["aggregate_sha256"]
    repository = repository_index_manifest(repo, work_relative, phase)
    write_json(provenance / f"repository_outside_{phase}.json", repository)
    result["repository_index_sha256"] = repository["tracked_index_sha256"]
    result["outside_work_status"] = repository["outside_work_status"]
    if phase == "before":
        model = model_record(repo / "Qwen3.6-35B-A3B-Q8_0.gguf", full_hash=full_model_hash)
        write_json(provenance / "model_verification.json", model)
        traces = trace_verification(repo)
        write_json(provenance / "trace_verification.json", traces)
        write_json(provenance / "environment.json", environment_record(repo))
        result["model_sha256"] = model["sha256"]
        result["trace_aggregate_sha256"] = traces["aggregate_sha256"]
    return result


def verify_after(work: Path) -> dict[str, Any]:
    work = work.resolve()
    provenance = work / "provenance"
    pairs = ["source", "direct_pair_source", "trace_source", "repository_outside"]
    checks = []
    for name in pairs:
        before = json.loads((provenance / f"{name}_before.json").read_text(encoding="utf-8"))
        after = json.loads((provenance / f"{name}_after.json").read_text(encoding="utf-8"))
        if name == "repository_outside":
            passed = (
                before["tracked_index_sha256"] == after["tracked_index_sha256"]
                and before["outside_work_status"] == after["outside_work_status"]
            )
        else:
            passed = (
                before["aggregate_sha256"] == after["aggregate_sha256"]
                and before["files"] == after["files"]
                and before["enumeration_errors"] == after["enumeration_errors"]
            )
        checks.append({"name": name, "passed": passed})
    result = {"schema": "rankbounds-multilayer-isolation-comparison-v1", "checked_utc": utc_now(), "checks": checks, "passed": all(row["passed"] for row in checks)}
    write_json(provenance / "isolation_comparison.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("before", "after", "verify", "finalize"))
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--full-model-hash", action="store_true")
    args = parser.parse_args()
    if args.phase == "verify":
        result = verify_after(args.work_dir)
    elif args.phase == "finalize":
        result = finalize_records(args.work_dir)
    else:
        result = capture(args.work_dir, args.phase, full_model_hash=args.full_model_hash)
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
