"""Fail-closed Stage-0 provenance for the K=2 signed-directional experiment.

Only read-only access is made to the repository, the three completed source
experiments, and the authoritative GGUF.  Every generated artifact is written
below ``WORK_DIR/provenance``.  Tracked scientific files and explicitly
declared inputs are binding; unrelated untracked work is recorded separately
and never treated as scientific evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence


class VerificationError(RuntimeError):
    """Raised when a provenance or scientific-input check fails closed."""


@dataclass(frozen=True)
class VerificationSpec:
    source_parent_commit: str
    source_experiment_head: str
    expected_branch: str
    model_relative: str
    model_sha256: str
    model_bytes: int
    source_relatives: tuple[tuple[str, str], ...]
    declared_files: tuple[tuple[str, str], ...]
    trace_corpus_relative: str
    allowed_untracked_roots: tuple[str, ...]
    expected_metadata: tuple[tuple[str, int], ...]


DEFAULT_SPEC = VerificationSpec(
    source_parent_commit="f957a5f78faa1cf66cfbec487daf4590e0b1956b",
    source_experiment_head="39206f5afaf96474f6edb5bbb7c2bc831c4e88ac",
    expected_branch="agent/rankbounds-k2-signed-directional-v1",
    model_relative="Qwen3.6-35B-A3B-Q8_0.gguf",
    model_sha256="d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
    model_bytes=36_903_140_320,
    source_relatives=(
        ("source", "experiments/rankbounds_multilayer_dynamic_adjoint_v1"),
        ("final_down_source", "experiments/rankbounds_adaptive_survivor_refinement_v1"),
        ("trace_source", "experiments/rankbounds_token_certification_v1"),
    ),
    declared_files=(
        ("source_experiment_config", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/config/experiment.json"),
        ("source_baseline", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/artifacts/baseline_reproduction.json"),
        ("float16_final_down_summary", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/float16_final_down/summary.json"),
        ("float16_final_down_table", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/float16_final_down/tables/float16_final_down.csv"),
        ("float16_final_down_soundness", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/float16_final_down/tables/soundness_audit.csv"),
        ("final_moe_summary", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/final_moe_scope_sweep/summary.json"),
        ("final_moe_scope_table", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/final_moe_scope_sweep/tables/final_moe_scope_sweep.csv"),
        ("trace_capability_summary", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/trace_capability_audit/summary.json"),
        ("trace_capability_matrix", "experiments/rankbounds_multilayer_dynamic_adjoint_v1/runs/trace_capability_audit/tables/trace_capability_matrix.csv"),
        ("final_down_split", "experiments/rankbounds_adaptive_survivor_refinement_v1/config/split_manifest.json"),
        ("final_down_validation", "experiments/rankbounds_adaptive_survivor_refinement_v1/runs/final_report/validation_summary.json"),
        ("final_down_fixed_width", "experiments/rankbounds_adaptive_survivor_refinement_v1/runs/fixed_widths/summary.json"),
        ("final_down_fixed_width_table", "experiments/rankbounds_adaptive_survivor_refinement_v1/runs/fixed_widths/tables/fixed_width_cascade.csv"),
        ("final_down_transfer_baselines", "experiments/rankbounds_adaptive_survivor_refinement_v1/runs/proof_byte_audit/tables/exact_repair_baselines.csv"),
        ("final_down_float16_pilot", "experiments/rankbounds_adaptive_survivor_refinement_v1/runs/norm_encoding_pilot/summary.json"),
        ("trace_capture_set", "experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730/capture_set.json"),
        ("gguf_parser", "experiments/rankbounds_token_certification_v1/src/rankbounds_nvme/gguf.py"),
    ),
    trace_corpus_relative="experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730",
    allowed_untracked_roots=("infra", "experiments/rankbounds_nvme_sealing_v1"),
    expected_metadata=(
        ("qwen35moe.block_count", 40),
        ("qwen35moe.embedding_length", 2048),
        ("qwen35moe.expert_count", 256),
        ("qwen35moe.expert_used_count", 8),
        ("qwen35moe.expert_feed_forward_length", 512),
    ),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def aggregate_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_bytes(list(rows))).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise VerificationError(f"expected JSON object: {path}")
    return value


def git(
    repo: Path,
    *arguments: str,
    check: bool = True,
    binary: bool = False,
) -> subprocess.CompletedProcess[Any]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *arguments],
        cwd=repo,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
        encoding=None if binary else "utf-8",
        errors=None if binary else "replace",
    )
    if check and result.returncode:
        stderr = result.stderr.decode("utf-8", "replace") if binary else result.stderr
        raise VerificationError(
            f"git {' '.join(arguments)} failed ({result.returncode}): {stderr.strip()}"
        )
    return result


def repository_relative(repo: Path, path: Path) -> str:
    return path.resolve().relative_to(repo.resolve()).as_posix()


def is_under(relative: str, root: str) -> bool:
    normalized = relative.replace("\\", "/").strip("/")
    base = root.replace("\\", "/").strip("/")
    return normalized == base or normalized.startswith(base + "/")


def sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> tuple[str, int]:
    before = path.stat()
    digest = hashlib.sha256()
    total = 0
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
            total += len(block)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise VerificationError(f"file changed while hashing: {path}")
    if total != after.st_size:
        raise VerificationError(
            f"short hash read for {path}: read {total}, expected {after.st_size}"
        )
    return digest.hexdigest(), total


def _tracked_paths(repo: Path, relative_root: str) -> set[str]:
    raw = git(
        repo, "ls-files", "-z", "--", relative_root, binary=True
    ).stdout
    return {
        token.decode("utf-8", "surrogateescape").replace("\\", "/")
        for token in raw.split(b"\0")
        if token
    }


def inventory_tree(
    repo: Path,
    relative_root: str,
    *,
    label: str,
    phase: str,
) -> dict[str, Any]:
    """Hash a tree without following symlinks.

    Tracked rows form the binding scientific aggregate.  Auxiliary untracked
    rows and access errors are retained for audit but cannot silently replace
    or invalidate unchanged tracked scientific evidence.
    """

    root = (repo / relative_root).resolve(strict=True)
    tracked_expected = _tracked_paths(repo, relative_root)
    tracked_rows: list[dict[str, Any]] = []
    auxiliary_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()

    def on_error(error: OSError) -> None:
        filename = getattr(error, "filename", None) or str(root)
        try:
            relative = repository_relative(repo, Path(filename))
        except (OSError, ValueError):
            relative = str(filename)
        errors.append(
            {
                "relative_path": relative,
                "kind": "enumeration_error",
                "error": f"{type(error).__name__}: {error}",
            }
        )

    for current, directories, files in os.walk(
        root, topdown=True, followlinks=False, onerror=on_error
    ):
        directories.sort(key=str.casefold)
        files.sort(key=str.casefold)
        current_path = Path(current)

        retained_directories: list[str] = []
        for name in directories:
            path = current_path / name
            if path.is_symlink():
                relative = repository_relative(repo, path)
                target = os.readlink(path)
                row = {
                    "relative_path": relative,
                    "kind": "symlink",
                    "bytes": len(target.encode("utf-8", "surrogateescape")),
                    "sha256": hashlib.sha256(
                        target.encode("utf-8", "surrogateescape")
                    ).hexdigest(),
                }
                (tracked_rows if relative in tracked_expected else auxiliary_rows).append(row)
                seen.add(relative)
            else:
                retained_directories.append(name)
        directories[:] = retained_directories

        for name in files:
            path = current_path / name
            relative = repository_relative(repo, path)
            try:
                if path.is_symlink():
                    target = os.readlink(path)
                    payload = target.encode("utf-8", "surrogateescape")
                    row = {
                        "relative_path": relative,
                        "kind": "symlink",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                else:
                    digest, size = sha256_file(path)
                    row = {
                        "relative_path": relative,
                        "kind": "file",
                        "bytes": size,
                        "sha256": digest,
                    }
                (tracked_rows if relative in tracked_expected else auxiliary_rows).append(row)
                seen.add(relative)
            except (OSError, VerificationError) as exc:
                errors.append(
                    {
                        "relative_path": relative,
                        "kind": "file_access_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    missing_tracked = sorted(tracked_expected - seen, key=str.casefold)
    for relative in missing_tracked:
        errors.append(
            {
                "relative_path": relative,
                "kind": "tracked_file_missing_or_inaccessible",
                "error": "tracked path was not successfully inventoried",
            }
        )
    tracked_rows.sort(key=lambda row: str(row["relative_path"]).casefold())
    auxiliary_rows.sort(key=lambda row: str(row["relative_path"]).casefold())
    tracked_errors = [
        row for row in errors if str(row.get("relative_path")) in tracked_expected
    ]
    return {
        "schema": "rankbounds-k2-scientific-tree-inventory-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "label": label,
        "prefix": relative_root,
        "access": "read_only",
        "tracked_file_count": len(tracked_rows),
        "tracked_total_bytes": sum(int(row["bytes"]) for row in tracked_rows),
        "tracked_aggregate_sha256": aggregate_sha256(tracked_rows),
        "tracked_files": tracked_rows,
        "auxiliary_file_count": len(auxiliary_rows),
        "auxiliary_total_bytes": sum(int(row["bytes"]) for row in auxiliary_rows),
        "auxiliary_aggregate_sha256": aggregate_sha256(auxiliary_rows),
        "auxiliary_files": auxiliary_rows,
        "enumeration_errors": sorted(
            errors, key=lambda row: str(row.get("relative_path", "")).casefold()
        ),
        "tracked_errors": tracked_errors,
        "scientific_status": "pass" if not tracked_errors else "blocked",
    }


def _load_module(path: Path) -> Any:
    name = "rankbounds_k2_verified_gguf_" + hashlib.sha256(
        str(path).encode("utf-8")
    ).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VerificationError(f"cannot import read-only GGUF parser: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_model(
    repo: Path,
    spec: VerificationSpec = DEFAULT_SPEC,
    *,
    phase: str,
) -> dict[str, Any]:
    model_path = (repo / spec.model_relative).resolve(strict=True)
    parser_path = (
        repo
        / "experiments/rankbounds_token_certification_v1/src/rankbounds_nvme/gguf.py"
    ).resolve(strict=True)
    observed_sha, observed_bytes = sha256_file(model_path)
    failures: list[str] = []
    if observed_sha != spec.model_sha256:
        failures.append(
            f"model SHA-256 {observed_sha} != expected {spec.model_sha256}"
        )
    if observed_bytes != spec.model_bytes:
        failures.append(
            f"model bytes {observed_bytes} != expected {spec.model_bytes}"
        )

    metadata: dict[str, Any] = {}
    routed_rows: list[dict[str, Any]] = []
    output_row: dict[str, Any] = {}
    gguf_version: int | None = None
    tensor_count: int | None = None
    try:
        parser = _load_module(parser_path)
        gguf = parser.read_gguf(model_path, validate=False)
        gguf_version = int(gguf.version)
        tensor_count = len(gguf.tensors)
        expected_metadata = dict(spec.expected_metadata)
        metadata = {key: gguf.metadata.get(key) for key in expected_metadata}
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                failures.append(
                    f"GGUF metadata {key}={metadata.get(key)!r}, expected {expected!r}"
                )

        tensors = {tensor.name: tensor for tensor in gguf.tensors}
        for layer in range(40):
            for projection in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{projection}_exps.weight"
                expected_dimensions = (
                    (2048, 512, 256)
                    if projection in {"gate", "up"}
                    else (512, 2048, 256)
                )
                tensor = tensors.get(name)
                if tensor is None:
                    failures.append(f"missing routed tensor {name}")
                    continue
                type_name = str(tensor.type_name)
                dimensions = tuple(int(value) for value in tensor.dimensions)
                passed = dimensions == expected_dimensions and type_name == "Q8_0"
                if not passed:
                    failures.append(
                        f"{name}: {dimensions}/{type_name}, expected "
                        f"{expected_dimensions}/Q8_0"
                    )
                routed_rows.append(
                    {
                        "layer": layer,
                        "projection": projection,
                        "tensor": name,
                        "ggml_dimensions": list(dimensions),
                        "logical_expert_shape": (
                            [512, 2048] if projection in {"gate", "up"} else [2048, 512]
                        ),
                        "experts": dimensions[-1] if dimensions else None,
                        "ggml_type": type_name,
                        "status": "pass" if passed else "fail",
                    }
                )
        output = tensors.get("output.weight")
        if output is None:
            failures.append("missing output.weight")
        else:
            output_dimensions = tuple(int(value) for value in output.dimensions)
            output_type = str(output.type_name)
            output_passed = (
                output_dimensions == (2048, 248320) and output_type == "Q8_0"
            )
            if not output_passed:
                failures.append(
                    "output.weight: "
                    f"{output_dimensions}/{output_type}, expected (2048, 248320)/Q8_0"
                )
            output_row = {
                "tensor": "output.weight",
                "ggml_dimensions": list(output_dimensions),
                "logical_shape": [248320, 2048],
                "ggml_type": output_type,
                "status": "pass" if output_passed else "fail",
            }
    except Exception as exc:  # evidence must retain parser failures verbatim
        failures.append(f"GGUF parse failed: {type(exc).__name__}: {exc}")

    geometry = {
        "layer_numbering": "zero_based",
        "transformer_moe_layers": 40,
        "routed_experts_per_layer": 256,
        "selected_experts_per_token": 8,
        "hidden_width": 2048,
        "expert_intermediate_width": 512,
        "vocabulary_rows": 248320,
        "projection_shapes": {
            "gate": [512, 2048],
            "up": [512, 2048],
            "down": [2048, 512],
        },
        "routed_tensor_count": len(routed_rows),
    }
    return {
        "schema": "rankbounds-k2-model-verification-v1",
        "phase": phase,
        "verified_utc": utc_now(),
        "status": "verified" if not failures else "blocked",
        "access": "read_only_full_file_hash_and_header_parse",
        "path": spec.model_relative,
        "bytes_expected": spec.model_bytes,
        "bytes_observed": observed_bytes,
        "sha256_expected": spec.model_sha256,
        "sha256_observed": observed_sha,
        "sha256_full_file_hashed": True,
        "gguf_version": gguf_version,
        "tensor_count": tensor_count,
        "metadata": metadata,
        "geometry": geometry,
        "geometry_sha256": hashlib.sha256(canonical_bytes(geometry)).hexdigest(),
        "routed_tensors": routed_rows,
        "output_tensor": output_row,
        "failures": failures,
    }


def _manifest_file_map(manifests: Mapping[str, Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for manifest in manifests.values():
        for collection in ("tracked_files", "auxiliary_files"):
            for row in manifest.get(collection, []):
                relative = str(row["relative_path"])
                if relative in rows:
                    raise VerificationError(f"duplicate inventory path: {relative}")
                rows[relative] = row
    return rows


def declared_inputs_manifest(
    manifests: Mapping[str, Mapping[str, Any]],
    model: Mapping[str, Any],
    spec: VerificationSpec,
    *,
    phase: str,
) -> dict[str, Any]:
    available = _manifest_file_map(manifests)
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for name, relative in spec.declared_files:
        source = available.get(relative)
        if source is None:
            failures.append(f"declared input missing from inventories: {relative}")
            continue
        rows.append(
            {
                "name": name,
                "relative_path": relative,
                "bytes": int(source["bytes"]),
                "sha256": str(source["sha256"]),
                "access": "read_only",
            }
        )
    rows.append(
        {
            "name": "authoritative_model",
            "relative_path": spec.model_relative,
            "bytes": int(model["bytes_observed"]),
            "sha256": str(model["sha256_observed"]),
            "access": "read_only_full_file_hash",
        }
    )
    trace_prefix = spec.trace_corpus_relative.rstrip("/") + "/"
    trace_manifest = manifests.get("trace_source", {})
    trace_rows = sorted(
        (
            {
                "relative_path": str(row["relative_path"]),
                "bytes": int(row["bytes"]),
                "sha256": str(row["sha256"]),
            }
            for row in trace_manifest.get("tracked_files", [])
            if str(row["relative_path"]).startswith(trace_prefix)
        ),
        key=lambda row: str(row["relative_path"]).casefold(),
    )
    if not trace_rows:
        failures.append("declared trace corpus inventory is empty")
    rows.sort(key=lambda row: str(row["name"]).casefold())
    return {
        "schema": "rankbounds-k2-declared-scientific-inputs-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "status": "pass" if not failures else "blocked",
        "inputs": rows,
        "aggregate_sha256": aggregate_sha256(rows),
        "trace_corpus": {
            "relative_path": spec.trace_corpus_relative,
            "file_count": len(trace_rows),
            "total_bytes": sum(int(row["bytes"]) for row in trace_rows),
            "aggregate_sha256": aggregate_sha256(trace_rows),
            "files": trace_rows,
        },
        "failures": failures,
    }


def summarize_untracked(
    paths: Iterable[str], allowed_roots: Sequence[str]
) -> dict[str, Any]:
    normalized = sorted(
        {path.replace("\\", "/").strip("/") for path in paths if path},
        key=str.casefold,
    )
    groups: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for root in allowed_roots:
        selected = [path for path in normalized if is_under(path, root)]
        assigned.update(selected)
        groups.append(
            {
                "root": root,
                "classification": "pre_existing_user_owned_tolerated",
                "file_count": len(selected),
                "path_list_sha256": hashlib.sha256(canonical_bytes(selected)).hexdigest(),
                "sample": selected[:10],
            }
        )
    unexpected = [path for path in normalized if path not in assigned]
    return {
        "allowed_groups": groups,
        "unexpected_file_count": len(unexpected),
        "unexpected_path_list_sha256": hashlib.sha256(
            canonical_bytes(unexpected)
        ).hexdigest(),
        "unexpected_sample": unexpected[:25],
        "all_file_count": len(normalized),
        "all_path_list_sha256": hashlib.sha256(canonical_bytes(normalized)).hexdigest(),
    }


def _tracked_status_outside(repo: Path, work_relative: str) -> list[dict[str, Any]]:
    output = git(
        repo,
        "-c",
        "core.quotepath=false",
        "status",
        "--short",
        "--untracked-files=no",
    ).stdout
    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        if len(line) < 4:
            rows.append({"status": "??", "raw": line, "paths": []})
            continue
        status = line[:2]
        raw_path = line[3:]
        paths = [part.strip() for part in raw_path.split(" -> ")]
        if paths and all(is_under(path, work_relative) for path in paths):
            continue
        rows.append({"status": status, "raw": line, "paths": paths})
    return rows


def repository_snapshot(
    repo: Path,
    work_dir: Path,
    spec: VerificationSpec,
    *,
    phase: str,
) -> dict[str, Any]:
    work_relative = repository_relative(repo, work_dir)
    config = read_json(work_dir / "config/experiment.json")
    current_head = git(repo, "rev-parse", "HEAD").stdout.strip()
    current_branch = git(repo, "branch", "--show-current").stdout.strip()
    resolved_parent = git(repo, "rev-parse", spec.source_parent_commit).stdout.strip()
    resolved_source = git(repo, "rev-parse", spec.source_experiment_head).stdout.strip()
    merge_base = git(
        repo, "merge-base", spec.source_parent_commit, spec.source_experiment_head
    ).stdout.strip()
    counts_raw = git(
        repo,
        "rev-list",
        "--left-right",
        "--count",
        f"{spec.source_parent_commit}...{spec.source_experiment_head}",
    ).stdout.split()
    source_is_ancestor = (
        git(
            repo,
            "merge-base",
            "--is-ancestor",
            spec.source_experiment_head,
            current_head,
            check=False,
        ).returncode
        == 0
    )
    source_tree_checks: dict[str, bool] = {}
    for label, relative in spec.source_relatives:
        source_tree_checks[label] = (
            git(
                repo,
                "diff",
                "--quiet",
                spec.source_experiment_head,
                "--",
                relative,
                check=False,
            ).returncode
            == 0
        )

    raw_untracked = git(
        repo, "ls-files", "--others", "--exclude-standard", "-z", binary=True
    ).stdout
    untracked = [
        token.decode("utf-8", "surrogateescape").replace("\\", "/")
        for token in raw_untracked.split(b"\0")
        if token
    ]
    untracked_outside = [path for path in untracked if not is_under(path, work_relative)]
    tracked_outside = _tracked_status_outside(repo, work_relative)
    checks = {
        "config_source_parent_commit": config.get("source_parent_commit")
        == spec.source_parent_commit,
        "config_source_experiment_head": config.get("source_experiment_head")
        == spec.source_experiment_head,
        "resolved_source_parent_commit": resolved_parent == spec.source_parent_commit,
        "resolved_source_experiment_head": resolved_source == spec.source_experiment_head,
        "source_parent_is_merge_base": merge_base == spec.source_parent_commit,
        "source_relationship_left_count_zero": len(counts_raw) == 2
        and counts_raw[0] == "0",
        "source_relationship_right_count_one": len(counts_raw) == 2
        and counts_raw[1] == "1",
        "source_experiment_is_ancestor_of_new_head": source_is_ancestor,
        "expected_new_experiment_branch": current_branch == spec.expected_branch,
        "tracked_status_outside_work_dir_clean": not tracked_outside,
        **{
            f"{label}_tracked_tree_matches_source_experiment_head": passed
            for label, passed in source_tree_checks.items()
        },
    }
    return {
        "schema": "rankbounds-k2-repository-outside-snapshot-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "work_dir": work_relative,
        "source_parent_commit": resolved_parent,
        "source_experiment_head": resolved_source,
        "new_experiment_head": current_head,
        "new_experiment_branch": current_branch,
        "merge_base": merge_base,
        "ahead_behind": {
            "source_parent_only": int(counts_raw[0]) if len(counts_raw) == 2 else None,
            "source_experiment_only": int(counts_raw[1]) if len(counts_raw) == 2 else None,
        },
        "tracked_status_outside_work_dir": tracked_outside,
        "untracked_outside_work_dir": summarize_untracked(
            untracked_outside, spec.allowed_untracked_roots
        ),
        "checks": checks,
        "status": "pass" if all(checks.values()) else "blocked",
    }


def environment_snapshot(work_dir: Path, *, phase: str) -> dict[str, Any]:
    work = work_dir.resolve()
    names = ("PYTHONPYCACHEPREFIX", "TEMP", "TMP", "TMPDIR")
    paths: dict[str, str | None] = {name: os.environ.get(name) for name in names}
    path_checks: dict[str, bool] = {}
    for name, raw in paths.items():
        if not raw:
            path_checks[name] = False
            continue
        try:
            Path(raw).resolve().relative_to(work)
            path_checks[name] = True
        except (OSError, ValueError):
            path_checks[name] = False
    checks = {
        "python_B_flag": bool(sys.dont_write_bytecode),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE") == "1",
        **{f"{name}_below_work_dir": passed for name, passed in path_checks.items()},
    }
    return {
        "schema": "rankbounds-k2-environment-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "sys_dont_write_bytecode": sys.dont_write_bytecode,
        "environment_paths": paths,
        "checks": checks,
        "status": "pass" if all(checks.values()) else "blocked",
    }


def _capture_paths(work_dir: Path, phase: str) -> dict[str, Path]:
    provenance = work_dir / "provenance"
    suffix = "before" if phase == "before" else "after"
    return {
        "source": provenance / f"source_{suffix}.json",
        "final_down_source": provenance / f"final_down_source_{suffix}.json",
        "trace_source": provenance / f"trace_source_{suffix}.json",
        "repository": provenance / f"repository_outside_{suffix}.json",
        "model": provenance
        / ("model_verification.json" if phase == "before" else "model_verification_after.json"),
        "declared": provenance / f"declared_inputs_{suffix}.json",
        "environment": provenance
        / ("environment.json" if phase == "before" else "environment_after.json"),
        "summary": provenance / f"input_verification_{suffix}.json",
    }


def capture_phase(
    work_dir: Path,
    *,
    phase: str,
    spec: VerificationSpec = DEFAULT_SPEC,
) -> dict[str, Any]:
    if phase not in {"before", "after"}:
        raise ValueError(f"unsupported phase: {phase}")
    work_dir = work_dir.resolve(strict=True)
    repo = work_dir.parents[1].resolve(strict=True)
    expected_work = repo / "experiments/rankbounds_k2_signed_directional_v1"
    if work_dir != expected_work.resolve():
        raise VerificationError(
            f"WORK_DIR mismatch: {work_dir} != {expected_work.resolve()}"
        )

    environment = environment_snapshot(work_dir, phase=phase)
    repository = repository_snapshot(repo, work_dir, spec, phase=phase)
    manifests = {
        label: inventory_tree(repo, relative, label=label, phase=phase)
        for label, relative in spec.source_relatives
    }
    model = verify_model(repo, spec, phase=phase)
    declared = declared_inputs_manifest(manifests, model, spec, phase=phase)
    failures: list[str] = []
    if environment["status"] != "pass":
        failures.append("runtime environment is not confined below WORK_DIR")
    if repository["status"] != "pass":
        failed = [name for name, passed in repository["checks"].items() if not passed]
        failures.append(f"repository checks failed: {failed}")
    for label, manifest in manifests.items():
        if manifest["scientific_status"] != "pass":
            failures.append(f"tracked {label} inventory is incomplete")
    if model["status"] != "verified":
        failures.extend(str(item) for item in model["failures"])
    if declared["status"] != "pass":
        failures.extend(str(item) for item in declared["failures"])

    paths = _capture_paths(work_dir, phase)
    for label in ("source", "final_down_source", "trace_source"):
        write_json(paths[label], manifests[label])
    write_json(paths["repository"], repository)
    write_json(paths["model"], model)
    write_json(paths["declared"], declared)
    write_json(paths["environment"], environment)
    if phase == "before":
        write_json(
            work_dir / "provenance/reused_artifacts.json",
            {
                "schema": "rankbounds-k2-reused-artifacts-v1",
                "generated_utc": utc_now(),
                "source_parent_commit": repository["source_parent_commit"],
                "source_experiment_head": repository["source_experiment_head"],
                "new_experiment_head": repository["new_experiment_head"],
                "declared_inputs_aggregate_sha256": declared["aggregate_sha256"],
                "trace_corpus": declared["trace_corpus"],
                "artifacts": declared["inputs"],
                "access": "read_only",
            },
        )
    summary = {
        "schema": "rankbounds-k2-input-verification-stage0-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "status": "pass" if not failures else "blocked",
        "source_parent_commit": repository["source_parent_commit"],
        "source_experiment_head": repository["source_experiment_head"],
        "new_experiment_head": repository["new_experiment_head"],
        "model_sha256": model["sha256_observed"],
        "declared_inputs_aggregate_sha256": declared["aggregate_sha256"],
        "trace_corpus_aggregate_sha256": declared["trace_corpus"]["aggregate_sha256"],
        "failures": failures,
    }
    write_json(paths["summary"], summary)
    if failures:
        raise VerificationError("; ".join(failures))
    return summary


def compare_tree_manifests(
    before: Mapping[str, Any], after: Mapping[str, Any], label: str
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []
    for key in ("prefix", "tracked_file_count", "tracked_total_bytes", "tracked_aggregate_sha256"):
        if before.get(key) != after.get(key):
            failures.append(
                f"{label} {key} changed: {before.get(key)!r} -> {after.get(key)!r}"
            )
    for key in ("auxiliary_file_count", "auxiliary_total_bytes", "auxiliary_aggregate_sha256", "enumeration_errors"):
        if before.get(key) != after.get(key):
            warnings.append(f"{label} non-scientific {key} changed")
    return failures, warnings


def _committed_paths_between(repo: Path, before_head: str, after_head: str) -> list[str]:
    if before_head == after_head:
        return []
    raw = git(
        repo, "diff", "--name-only", "-z", before_head, after_head, binary=True
    ).stdout
    return sorted(
        {
            token.decode("utf-8", "surrogateescape").replace("\\", "/")
            for token in raw.split(b"\0")
            if token
        },
        key=str.casefold,
    )


def verify_isolation(
    work_dir: Path, spec: VerificationSpec = DEFAULT_SPEC
) -> dict[str, Any]:
    work_dir = work_dir.resolve(strict=True)
    repo = work_dir.parents[1].resolve(strict=True)
    paths_before = _capture_paths(work_dir, "before")
    paths_after = _capture_paths(work_dir, "after")
    before = {key: read_json(path) for key, path in paths_before.items()}
    after = {key: read_json(path) for key, path in paths_after.items()}
    failures: list[str] = []
    warnings: list[str] = []

    for label in ("source", "final_down_source", "trace_source"):
        failed, warned = compare_tree_manifests(before[label], after[label], label)
        failures.extend(failed)
        warnings.extend(warned)

    for key in ("bytes_observed", "sha256_observed", "geometry_sha256"):
        if before["model"].get(key) != after["model"].get(key):
            failures.append(f"model {key} changed")
    for key in ("aggregate_sha256", "trace_corpus"):
        before_value = before["declared"].get(key)
        after_value = after["declared"].get(key)
        if key == "trace_corpus":
            before_value = before_value.get("aggregate_sha256") if isinstance(before_value, dict) else None
            after_value = after_value.get("aggregate_sha256") if isinstance(after_value, dict) else None
        if before_value != after_value:
            failures.append(f"declared scientific input {key} changed")

    before_repo = before["repository"]
    after_repo = after["repository"]
    for key in ("source_parent_commit", "source_experiment_head", "merge_base"):
        if before_repo.get(key) != after_repo.get(key):
            failures.append(f"repository identity {key} changed")
    if before_repo.get("tracked_status_outside_work_dir") != after_repo.get(
        "tracked_status_outside_work_dir"
    ):
        failures.append("tracked Git status outside WORK_DIR changed")
    if after_repo.get("tracked_status_outside_work_dir"):
        failures.append("tracked Git status outside WORK_DIR is not clean")
    if before_repo.get("untracked_outside_work_dir") != after_repo.get(
        "untracked_outside_work_dir"
    ):
        warnings.append(
            "untracked paths outside WORK_DIR changed; recorded as user-owned non-scientific state"
        )

    committed_paths = _committed_paths_between(
        repo,
        str(before_repo["new_experiment_head"]),
        str(after_repo["new_experiment_head"]),
    )
    work_relative = repository_relative(repo, work_dir)
    committed_outside = [path for path in committed_paths if not is_under(path, work_relative)]
    if committed_outside:
        failures.append(
            f"new commits changed paths outside WORK_DIR: {committed_outside[:25]}"
        )
    if after["model"].get("status") != "verified":
        failures.append("after-model verification is blocked")
    if after["declared"].get("status") != "pass":
        failures.append("after declared-input verification is blocked")

    result = {
        "schema": "rankbounds-k2-isolation-comparison-v1",
        "generated_utc": utc_now(),
        "status": "pass" if not failures else "blocked",
        "source_parent_commit": after_repo.get("source_parent_commit"),
        "source_experiment_head": after_repo.get("source_experiment_head"),
        "new_experiment_head_before": before_repo.get("new_experiment_head"),
        "new_experiment_head_after": after_repo.get("new_experiment_head"),
        "committed_paths_between_heads": committed_paths,
        "committed_paths_outside_work_dir": committed_outside,
        "model_sha256": after["model"].get("sha256_observed"),
        "declared_inputs_aggregate_sha256": after["declared"].get("aggregate_sha256"),
        "failures": failures,
        "warnings": warnings,
    }
    write_json(work_dir / "provenance/isolation_comparison.json", result)
    write_json(
        work_dir / "provenance/integrity_incidents.json",
        {
            "schema": "rankbounds-k2-integrity-incidents-v1",
            "generated_utc": utc_now(),
            "blocking_incidents": [
                {"kind": "scientific_integrity_failure", "detail": item}
                for item in failures
            ],
            "recorded_nonblocking_incidents": [
                {"kind": "non_scientific_external_state", "detail": item}
                for item in warnings
            ],
        },
    )
    if failures:
        raise VerificationError("; ".join(failures))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture = subparsers.add_parser("capture")
    capture.add_argument("--phase", choices=("before", "after"), required=True)
    capture.add_argument("--work-dir", type=Path, required=True)
    compare = subparsers.add_parser("compare")
    compare.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            result = capture_phase(args.work_dir, phase=args.phase)
        else:
            result = verify_isolation(args.work_dir)
    except (OSError, ValueError, KeyError, VerificationError) as exc:
        print(
            json.dumps(
                {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
