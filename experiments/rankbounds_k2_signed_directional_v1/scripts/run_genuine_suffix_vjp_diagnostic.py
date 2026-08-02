#!/usr/bin/env python3
"""Run the sealed genuine suffix-VJP factory as a pre-Gate-A diagnostic.

This entrypoint deliberately cannot authorize science.  It binds one
candidate/competitor margin to the authenticated smoke capture, authoritative
GGUF, a clean committed implementation freeze, and a strict descendant Git
commit.  Finite-difference thresholds remain disabled, so numerical results
are emitted only as a diagnostic and never as a pass, certificate, or stage
gate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Final, Mapping, Sequence

import numpy as np


SCHEMA: Final[str] = "rankbounds-k2-genuine-suffix-vjp-diagnostic-v1"
SUMMARY_SCHEMA: Final[str] = "rankbounds-k2-genuine-suffix-vjp-diagnostic-summary-v1"
FREEZE_SCHEMA: Final[str] = "rankbounds-k2-implementation-freeze-v1"
SOURCE_PARENT_COMMIT: Final[str] = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
SOURCE_EXPERIMENT_HEAD: Final[str] = "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
MODEL_SHA256: Final[str] = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
CAPTURE_MANIFEST_SHA256: Final[str] = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
GRAPH_SHA256: Final[str] = "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
CAPTURE_MAP_SHA256: Final[str] = "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
LLAMA_CPP_COMMIT: Final[str] = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
WORK_DIRECTORY_NAME: Final[str] = "rankbounds_k2_signed_directional_v1"
GENUINE_FACTORY_KIND: Final[str] = "sealed_authenticated_factory"
PINNED_EVIDENCE_GRADE: Final[str] = (
    "not_applicable_pre_gate_a_nominal_vjp_diagnostic"
)
PINNED_BLOCKER: Final[str] = (
    "external authenticated Gate-A replay evidence has not passed; the "
    "unrounded-current VJP cache forward has no dedicated matching artifact "
    "to the empirical float16-cache replay; VJP pass thresholds remain disabled"
)
FINAL_LOGITS_ORDINAL: Final[int] = 3776
VOCABULARY_ROWS: Final[int] = 248_320
DETERMINISTIC_SEED: Final[int] = 20260730
SUCCESS_STATUS: Final[str] = "pre_gate_a_diagnostic_complete_science_blocked"
BLOCKED_STATUS: Final[str] = "pre_gate_a_diagnostic_blocked"
FALSE_FREEZE_FLAGS: Final[tuple[str, ...]] = (
    "operating_point_frozen",
    "heldout_authorized",
    "heldout_opened",
    "gate_a_replay_agreement_passed",
    "scientific_use_authorized",
)


class DiagnosticError(RuntimeError):
    """The diagnostic cannot proceed without weakening an evidence boundary."""


@dataclass(frozen=True)
class DiagnosticConfig:
    work_dir: Path
    capture_directory: Path
    manifest_sha256: str
    model: Path
    implementation_freeze: Path
    output_directory: Path
    token_position: int = 0
    expected_candidate: int = 11
    expected_competitor: int = 1528
    random_direction_count: int = 1
    sampled_coordinate_count: int = 1
    steps: tuple[float, ...] = (1.0e-4, 3.0e-5, 1.0e-5)
    new_experiment_head: str | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticError(message)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _hex_sha256(value: object, *, name: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value),
        f"{name} is not a lowercase SHA-256",
    )
    return value


def _commit(value: object, *, name: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdef" for character in value),
        f"{name} is not a lowercase Git commit",
    )
    return value


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_config(config: DiagnosticConfig) -> DiagnosticConfig:
    work = config.work_dir.resolve(strict=True)
    _require(work.name == WORK_DIRECTORY_NAME, f"unexpected WORK_DIR name: {work}")
    capture = config.capture_directory.resolve(strict=True)
    model = config.model.resolve(strict=True)
    freeze = config.implementation_freeze.resolve(strict=True)
    _require(capture.is_dir() and not capture.is_symlink(), "capture must be a real directory")
    _require(model.is_file() and not model.is_symlink(), "model must be a regular non-symlink file")
    _require(freeze.is_file() and not freeze.is_symlink(), "freeze must be a regular non-symlink file")
    expected_freeze = (work / "provenance" / "implementation_freeze.json").resolve(
        strict=False
    )
    _require(freeze == expected_freeze, f"freeze must be exactly {expected_freeze}")
    run_root = (work / "runs" / "k2_vjp").resolve(strict=False)
    output = config.output_directory.resolve(strict=False)
    _require(output != run_root and _inside(output, run_root), "output escaped WORK_DIR/runs/k2_vjp")
    _require(not output.exists(), f"refusing to overwrite diagnostic run: {output}")
    _hex_sha256(config.manifest_sha256, name="manifest_sha256")
    _require(config.manifest_sha256 == CAPTURE_MANIFEST_SHA256, "capture manifest trust anchor differs")
    _require(
        isinstance(config.token_position, int)
        and not isinstance(config.token_position, bool)
        and config.token_position == 0,
        "only authenticated smoke token position 0 is allowed",
    )
    for name, value in (
        ("expected_candidate", config.expected_candidate),
        ("expected_competitor", config.expected_competitor),
    ):
        _require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 0 <= value < VOCABULARY_ROWS,
            f"{name} is outside the vocabulary",
        )
    _require(config.expected_candidate != config.expected_competitor, "top-two IDs must differ")
    for name, value in (
        ("random_direction_count", config.random_direction_count),
        ("sampled_coordinate_count", config.sampled_coordinate_count),
    ):
        _require(isinstance(value, int) and not isinstance(value, bool) and value > 0, f"{name} must be positive")
    _require(
        bool(config.steps)
        and all(np.isfinite(step) and float(step) > 0.0 for step in config.steps),
        "finite-difference steps must be finite and positive",
    )
    return DiagnosticConfig(
        **{
            **asdict(config),
            "work_dir": work,
            "capture_directory": capture,
            "model": model,
            "implementation_freeze": freeze,
            "output_directory": output,
            "steps": tuple(float(item) for item in config.steps),
        }
    )


def _run_git(repository: Path, arguments: Sequence[str], *, binary: bool = False) -> bytes | str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=not binary,
            encoding=None if binary else "utf-8",
            errors=None if binary else "replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise DiagnosticError(f"git {' '.join(arguments)} could not run: {error}") from error
    if completed.returncode:
        stderr = completed.stderr.decode("utf-8", "replace") if binary else completed.stderr
        raise DiagnosticError(
            f"git {' '.join(arguments)} failed ({completed.returncode}): {stderr.strip()}"
        )
    return completed.stdout


def _git_text(repository: Path, *arguments: str) -> str:
    result = _run_git(repository, arguments)
    assert isinstance(result, str)
    return result.strip()


def _git_bytes(repository: Path, *arguments: str) -> bytes:
    result = _run_git(repository, arguments, binary=True)
    assert isinstance(result, bytes)
    return result


def _safe_relative_path(value: object) -> PurePosixPath:
    _require(isinstance(value, str) and value, "freeze file path is missing")
    relative = PurePosixPath(value)
    _require(
        not relative.is_absolute()
        and ".." not in relative.parts
        and relative.as_posix() == value,
        f"unsafe freeze file path: {value!r}",
    )
    return relative


def _revalidate_freeze_repository(
    work_dir: Path, freeze: Mapping[str, Any]
) -> tuple[Path, str]:
    """Prove that every frozen implementation byte is still its HEAD blob."""

    repository_text = _git_text(work_dir, "rev-parse", "--show-toplevel")
    repository = Path(repository_text).resolve(strict=True)
    expected = (repository / "experiments" / WORK_DIRECTORY_NAME).resolve(strict=True)
    _require(expected == work_dir, "WORK_DIR is not the pinned repository experiment path")
    head = _commit(_git_text(repository, "rev-parse", "HEAD"), name="checked-out HEAD")
    _require(head == freeze.get("new_experiment_head"), "checked-out HEAD differs from freeze")
    records = freeze.get("implementation_files")
    _require(isinstance(records, list) and bool(records), "freeze implementation inventory is empty")
    prefix = work_dir.relative_to(repository).as_posix()
    seen: set[str] = set()
    top_level_files: list[str] = []
    for raw in records:
        _require(isinstance(raw, Mapping), "freeze implementation record is not an object")
        relative = _safe_relative_path(raw.get("relative_path"))
        relative_text = relative.as_posix()
        _require(relative_text not in seen, "freeze implementation paths are duplicated")
        seen.add(relative_text)
        expected_sha = _hex_sha256(raw.get("sha256"), name=f"sha256[{relative_text}]")
        disk_path = work_dir.joinpath(*relative.parts)
        _require(disk_path.is_file() and not disk_path.is_symlink(), f"frozen file is missing or unsafe: {relative_text}")
        disk = disk_path.read_bytes()
        repository_relative = f"{prefix}/{relative_text}"
        # HEAD was authenticated immediately above; using its symbolic name
        # also avoids legacy Win32 path expansion around a 40-byte object ID.
        committed = _git_bytes(repository, "show", f"HEAD:{repository_relative}")
        _require(disk == committed, f"working file is not its committed blob: {relative_text}")
        _require(_sha256_bytes(committed) == expected_sha, f"frozen SHA-256 changed: {relative_text}")
        _require(len(committed) == raw.get("bytes"), f"frozen byte count changed: {relative_text}")
        if len(relative.parts) == 1:
            top_level_files.append(repository_relative)
    status_paths = [
        f"{prefix}/src",
        f"{prefix}/scripts",
        f"{prefix}/tests",
        f"{prefix}/config",
        *top_level_files,
    ]
    status = _git_bytes(
        repository,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--",
        *status_paths,
    )
    _require(not status, "implementation tree changed after the freeze")
    return repository, head


def _load_freeze(config: DiagnosticConfig) -> tuple[dict[str, Any], str, Path]:
    raw = config.implementation_freeze.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DiagnosticError(f"implementation freeze is not valid UTF-8 JSON: {error}") from error
    _require(isinstance(payload, dict), "implementation freeze is not an object")
    _require(payload.get("schema") == FREEZE_SCHEMA, "implementation freeze schema differs")
    _require(
        payload.get("status") == "implementation_frozen_only_no_operating_point",
        "implementation freeze status is not the non-operating-point status",
    )
    _require(payload.get("source_parent_commit") == SOURCE_PARENT_COMMIT, "freeze parent source differs")
    _require(payload.get("source_experiment_head") == SOURCE_EXPERIMENT_HEAD, "freeze source head differs")
    head = _commit(payload.get("new_experiment_head"), name="freeze new experiment head")
    if config.new_experiment_head is not None:
        _require(head == _commit(config.new_experiment_head, name="requested new experiment head"), "requested head differs from freeze")
    _require(payload.get("model_sha256") == MODEL_SHA256, "freeze model SHA-256 differs")
    _require(payload.get("capture_manifest_sha256") == CAPTURE_MANIFEST_SHA256, "freeze capture SHA-256 differs")
    for flag in FALSE_FREEZE_FLAGS:
        _require(payload.get(flag) is False, f"freeze attempted to authorize {flag}")
    dependency_map = payload.get("sealed_vjp_dependency_sha256")
    _require(isinstance(dependency_map, dict) and bool(dependency_map), "freeze sealed dependency map is empty")
    for relative, digest in dependency_map.items():
        _safe_relative_path(relative)
        _hex_sha256(digest, name=f"sealed dependency {relative}")
    repository, actual_head = _revalidate_freeze_repository(config.work_dir, payload)
    _require(actual_head == head, "repository head differs after freeze revalidation")
    return payload, _sha256_bytes(raw), repository


def _load_science_api(work_dir: Path) -> SimpleNamespace:
    """Import the sealed implementation only after freeze authentication."""

    source = work_dir / "src"
    for value in (str(source), str(work_dir)):
        if value not in sys.path:
            sys.path.insert(0, value)
    from src import genuine_suffix_vjp as vjp
    from src import genuine_two_layer_replay as replay
    from src.gguf_tensor_reader import ReadOnlyGGUFTensorReader, read_gguf_index
    from src.raw_capture_assembler import assemble_raw_capture

    return SimpleNamespace(
        authenticate_commit_triad=vjp._authenticate_commit_triad,
        transitive_dependencies=vjp._transitive_local_dependency_hashes,
        validate_committed_dependencies=vjp._validate_committed_dependencies,
        assemble_raw_capture=assemble_raw_capture,
        read_gguf_index=read_gguf_index,
        reader_class=ReadOnlyGGUFTensorReader,
        authenticate_model_reader=replay.authenticate_model_reader,
        build_harness=vjp.build_genuine_suffix_vjp_harness,
        reverse_margin=vjp.reverse_margin,
        audit_vjp=vjp.audit_bound_margin_vjp,
        genuine_factory_kind=vjp.GENUINE_FACTORY_KIND,
        evidence_grade=vjp.PINNED_EVIDENCE_GRADE,
        blocker=vjp.PINNED_BLOCKER,
        model_sha256=vjp.EXPECTED_MODEL_SHA256,
        graph_sha256=vjp.PINNED_GRAPH_SHA256,
        capture_map_sha256=vjp.PINNED_CAPTURE_MAP_SHA256,
        llama_cpp_commit=vjp.PINNED_LLAMA_CPP_COMMIT,
        final_logits_ordinal=replay.ORDINAL_ROLES["final_logits"].ordinal,
        vocabulary_rows=VOCABULARY_ROWS,
    )


def _mapping(value: object, *, name: str) -> dict[str, Any]:
    if hasattr(value, "to_mapping"):
        result = value.to_mapping()
    elif is_dataclass(value):
        result = asdict(value)
    elif isinstance(value, Mapping):
        result = dict(value)
    else:
        raise DiagnosticError(f"{name} has no serializable mapping")
    _require(isinstance(result, dict), f"{name} mapping is not an object")
    return result


def _dependency_records(dependencies: Sequence[object]) -> tuple[dict[str, str], ...]:
    records: list[dict[str, str]] = []
    for dependency in dependencies:
        raw = _mapping(dependency, name="dependency") if isinstance(dependency, Mapping) else {
            "relative_path": getattr(dependency, "relative_path", None),
            "content_sha256": getattr(dependency, "content_sha256", None),
        }
        path = raw.get("relative_path")
        digest = raw.get("content_sha256")
        _require(isinstance(path, str), "dependency relative path is missing")
        _hex_sha256(digest, name=f"dependency {path}")
        records.append({"relative_path": path, "content_sha256": digest})
    _require(records and len({item["relative_path"] for item in records}) == len(records), "dependencies are empty or duplicated")
    return tuple(records)


def _work_relative_dependency(path: str, work_dir: Path, repository: Path) -> str:
    prefix = work_dir.relative_to(repository).as_posix() + "/"
    _require(path.startswith(prefix), f"sealed dependency escaped WORK_DIR: {path}")
    relative = path[len(prefix) :]
    _safe_relative_path(relative)
    return relative


def _preflight_sealed_dependencies(
    api: SimpleNamespace,
    freeze: Mapping[str, Any],
    work_dir: Path,
    repository: Path,
) -> tuple[dict[str, Any], tuple[dict[str, str], ...]]:
    head = freeze["new_experiment_head"]
    triad = api.authenticate_commit_triad(head)
    dependencies = tuple(api.transitive_dependencies())
    api.validate_committed_dependencies(dependencies, triad)
    records = _dependency_records(dependencies)
    frozen = freeze["sealed_vjp_dependency_sha256"]
    observed: dict[str, str] = {}
    for record in records:
        relative = _work_relative_dependency(record["relative_path"], work_dir, repository)
        observed[relative] = record["content_sha256"]
    _require(observed == frozen, "runtime sealed dependencies differ from implementation freeze")
    triad_map = _mapping(triad, name="commit triad")
    _require(triad_map.get("source_parent_commit") == SOURCE_PARENT_COMMIT, "runtime parent source differs")
    _require(triad_map.get("source_experiment_head") == SOURCE_EXPERIMENT_HEAD, "runtime source head differs")
    _require(triad_map.get("new_experiment_head") == head, "runtime new experiment head differs")
    return triad_map, records


def _top_two(capture: object, api: SimpleNamespace, config: DiagnosticConfig) -> tuple[int, int]:
    _require(api.final_logits_ordinal == FINAL_LOGITS_ORDINAL, "final-logits ordinal changed")
    raw = np.asarray(capture.load_ordinal(config.token_position, api.final_logits_ordinal))
    _require(raw.dtype == np.dtype(np.float32), "authenticated final logits are not float32")
    logits = raw.reshape(-1)
    _require(logits.size == api.vocabulary_rows, "authenticated final logits do not cover the vocabulary")
    _require(np.all(np.isfinite(logits)), "authenticated final logits contain non-finite values")
    ids = np.arange(logits.size, dtype=np.int64)
    order = np.lexsort((ids, -logits.astype(np.float64, copy=False)))
    candidate, competitor = int(order[0]), int(order[1])
    _require(candidate == config.expected_candidate, "authenticated candidate differs from the pinned expectation")
    _require(competitor == config.expected_competitor, "authenticated competitor differs from the pinned expectation")
    return candidate, competitor


def _assert_false(mapping: Mapping[str, Any], key: str, *, owner: str) -> None:
    _require(mapping.get(key) is False, f"{owner} attempted to authorize {key}")


def _validate_non_scientific_result(
    harness: object,
    margin: object,
    audit: object,
    api: SimpleNamespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    harness_map = _mapping(harness, name="harness")
    margin_map = _mapping(margin, name="margin VJP")
    audit_map = _mapping(audit, name="VJP audit")
    for owner, value in (("harness", harness_map), ("margin", margin_map), ("audit", audit_map)):
        _assert_false(value, "scientific_use_authorized", owner=owner)
        _assert_false(value, "gate_a_replay_agreement_passed", owner=owner)
        _require(value.get("evidence_grade") == PINNED_EVIDENCE_GRADE, f"{owner} evidence grade changed")
    _assert_false(harness_map, "vjp_validation_thresholds_enabled", owner="harness")
    _assert_false(harness_map, "empirical_gate_a_reuse_authorized", owner="harness")
    _require(harness_map.get("factory_kind") == GENUINE_FACTORY_KIND, "unsealed harness factory")
    validation = harness_map.get("validation_thresholds")
    _require(isinstance(validation, Mapping) and validation.get("enabled") is False, "harness thresholds were enabled")
    _require(harness_map.get("blocker") == PINNED_BLOCKER, "harness blocker changed")
    _require(margin_map.get("harness_factory_kind") == GENUINE_FACTORY_KIND, "margin is not sealed-factory bound")
    _require(margin_map.get("blocker") == PINNED_BLOCKER, "margin blocker changed")
    _assert_false(audit_map, "thresholds_enabled", owner="audit")
    _require(audit_map.get("pass_status") == "not_evaluated_thresholds_disabled", "audit made a pass decision")
    _require(api.genuine_factory_kind == GENUINE_FACTORY_KIND, "imported sealed factory constant changed")
    _require(api.evidence_grade == PINNED_EVIDENCE_GRADE, "imported evidence grade changed")
    _require(api.blocker == PINNED_BLOCKER, "imported blocker changed")
    return harness_map, margin_map, audit_map


def _write_text(path: Path, value: str) -> None:
    _require(not path.exists(), f"refusing to overwrite run artifact: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    _require(not temporary.exists(), f"stale temporary artifact exists: {temporary}")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _create_run_tree(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (output / name).mkdir()


def _write_audit_csv(path: Path, audit: Mapping[str, Any], context: Mapping[str, Any]) -> None:
    records = audit.get("step_records")
    _require(
        isinstance(records, (list, tuple)) and bool(records),
        "audit has no finite-difference records",
    )
    fields = (
        "run_id", "token_position", "candidate", "competitor", "evidence_grade",
        "scientific_use_authorized", "gate_a_replay_agreement_passed", "thresholds_enabled",
        "pass_status", "operation", "check_kind", "sample_index", "coordinate", "step",
        "numeric_derivative", "analytic_derivative", "absolute_error", "true_relative_error",
        "true_relative_defined", "selected_best_step", "selected_worst_step",
        "step_sensitivity_absolute",
    )
    _require(not path.exists(), f"refusing to overwrite run artifact: {path}")
    native_path: str | Path = path
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        # Deep deterministic pytest/run IDs can cross the legacy Win32 path
        # boundary even though every component is valid and inside WORK_DIR.
        native_path = "\\\\?\\" + str(path.resolve(strict=False))
    with open(native_path, "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for record in records:
            _require(isinstance(record, Mapping), "audit step record is not an object")
            writer.writerow({
                **context,
                "evidence_grade": PINNED_EVIDENCE_GRADE,
                "scientific_use_authorized": False,
                "gate_a_replay_agreement_passed": False,
                "thresholds_enabled": False,
                "pass_status": "not_evaluated_thresholds_disabled",
                **record,
            })


def _resolved_config(config: DiagnosticConfig, run_id: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "work_dir": str(config.work_dir),
        "capture_directory": str(config.capture_directory),
        "manifest_sha256": config.manifest_sha256,
        "model": str(config.model),
        "implementation_freeze": str(config.implementation_freeze),
        "output_directory": str(config.output_directory),
        "token_position": config.token_position,
        "expected_candidate": config.expected_candidate,
        "expected_competitor": config.expected_competitor,
        "random_direction_count": config.random_direction_count,
        "sampled_coordinate_count": config.sampled_coordinate_count,
        "steps": list(config.steps),
        "seed": DETERMINISTIC_SEED,
        "evidence_grade": PINNED_EVIDENCE_GRADE,
        "scientific_use_authorized": False,
        "gate_a_replay_agreement_passed": False,
        "thresholds_enabled": False,
    }


def execute_diagnostic(config: DiagnosticConfig, *, api: SimpleNamespace | None = None) -> dict[str, Any]:
    """Execute one bounded diagnostic and write a non-scientific run bundle."""

    config = _validate_config(config)
    freeze, freeze_sha256, repository = _load_freeze(config)
    science_api = _load_science_api(config.work_dir) if api is None else api
    triad, dependencies = _preflight_sealed_dependencies(
        science_api, freeze, config.work_dir, repository
    )
    _require(science_api.model_sha256 == MODEL_SHA256, "imported model SHA-256 changed")
    _require(science_api.graph_sha256 == GRAPH_SHA256, "imported graph SHA-256 changed")
    _require(science_api.capture_map_sha256 == CAPTURE_MAP_SHA256, "imported capture-map SHA-256 changed")
    _require(science_api.llama_cpp_commit == LLAMA_CPP_COMMIT, "imported llama.cpp commit changed")

    _create_run_tree(config.output_directory)
    run_id = config.output_directory.name
    capture = science_api.assemble_raw_capture(
        config.capture_directory,
        expected_manifest_sha256=config.manifest_sha256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    _require(getattr(capture, "manifest_sha256", None) == CAPTURE_MANIFEST_SHA256, "assembled capture SHA-256 differs")
    _require(getattr(capture, "replay_readiness", None) == "ready", "assembled capture is not replay-ready")
    candidate, competitor = _top_two(capture, science_api, config)
    index = science_api.read_gguf_index(config.model)
    reader = science_api.reader_class(index)
    model_binding = science_api.authenticate_model_reader(reader)
    _require(getattr(model_binding, "sha256", None) == MODEL_SHA256, "authenticated model SHA-256 differs")
    harness = science_api.build_harness(
        capture,
        reader,
        model_binding=model_binding,
        expected_capture_manifest_sha256=config.manifest_sha256,
        token_position=config.token_position,
        requested_output_rows=(candidate, competitor),
        new_experiment_head=freeze["new_experiment_head"],
    )
    margin = science_api.reverse_margin(harness, candidate=candidate, competitor=competitor)
    audit = science_api.audit_vjp(
        harness,
        margin,
        random_direction_count=config.random_direction_count,
        sampled_coordinate_count=config.sampled_coordinate_count,
        steps=config.steps,
        seed=DETERMINISTIC_SEED,
    )
    harness_map, margin_map, audit_map = _validate_non_scientific_result(
        harness, margin, audit, science_api
    )
    provenance = {
        "schema": "rankbounds-k2-genuine-suffix-vjp-diagnostic-provenance-v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "source_parent_commit": SOURCE_PARENT_COMMIT,
        "source_experiment_head": SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": freeze["new_experiment_head"],
        "commit_triad": triad,
        "implementation_freeze_sha256": freeze_sha256,
        "sealed_dependencies": list(dependencies),
        "model_sha256": MODEL_SHA256,
        "capture_manifest_sha256": CAPTURE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "token_position": config.token_position,
        "candidate_selection": "authenticated_full_logits_descending_then_lowest_token_id",
        "candidate": candidate,
        "competitor": competitor,
        "evidence_grade": PINNED_EVIDENCE_GRADE,
        "scientific_use_authorized": False,
        "gate_a_replay_agreement_passed": False,
        "thresholds_enabled": False,
        "heldout_opened": False,
    }
    summary = {
        "schema": SUMMARY_SCHEMA,
        "run_id": run_id,
        "status": SUCCESS_STATUS,
        "candidate": candidate,
        "competitor": competitor,
        "token_position": config.token_position,
        "factory_kind": GENUINE_FACTORY_KIND,
        "evidence_grade": PINNED_EVIDENCE_GRADE,
        "blocker": PINNED_BLOCKER,
        "scientific_use_authorized": False,
        "gate_a_replay_agreement_passed": False,
        "thresholds_enabled": False,
        "pass_status": "not_evaluated_thresholds_disabled",
        "empirical_gate_a_reuse_authorized": False,
        "heldout_opened": False,
        "certificate_claimed": False,
        "stage_gate_claimed": False,
        "operating_point_frozen": False,
        "model_sha256": MODEL_SHA256,
        "capture_manifest_sha256": CAPTURE_MANIFEST_SHA256,
        "new_experiment_head": freeze["new_experiment_head"],
        "harness_binding_sha256": margin_map.get("harness_binding_sha256"),
        "audit_pass_decision": None,
    }
    _write_json(config.output_directory / "resolved_config.json", _resolved_config(config, run_id))
    _write_json(config.output_directory / "provenance.json", provenance)
    _write_json(config.output_directory / "harness.json", harness_map)
    _write_json(config.output_directory / "margin_vjp.json", margin_map)
    _write_json(config.output_directory / "audit.json", audit_map)
    _write_audit_csv(
        config.output_directory / "tables" / "vjp_finite_difference_audit.csv",
        audit_map,
        {
            "run_id": run_id,
            "token_position": config.token_position,
            "candidate": candidate,
            "competitor": competitor,
        },
    )
    status_text = (
        "# Status\n\n"
        f"Status: `{SUCCESS_STATUS}`\n\n"
        "The sealed authenticated factory ran, but Gate A and finite-difference "
        "thresholds remain disabled. These outputs are pre-Gate-A diagnostics, "
        "not scientific evidence, a pass, or a certificate.\n\n"
        f"Blocker: {PINNED_BLOCKER}.\n"
    )
    report_text = (
        "# Genuine suffix VJP diagnostic\n\n"
        f"Token {config.token_position}; authenticated full-logit top two: "
        f"candidate `{candidate}`, competitor `{competitor}` (strict lowest-ID ties).\n\n"
        "The harness was produced by the sealed authenticated factory and bound "
        "to the committed implementation, model, capture, and commit triad. "
        "Numerical finite-difference measurements were recorded with all pass "
        "thresholds disabled. No Gate-A, scientific, certification, held-out, or "
        "operating-point claim is authorized.\n\n"
        f"Hard blocker: {PINNED_BLOCKER}.\n"
    )
    _write_text(config.output_directory / "STATUS.md", status_text)
    _write_text(config.output_directory / "REPORT.md", report_text)
    _write_json(config.output_directory / "summary.json", summary)
    return summary


def _safe_failure_output(config: DiagnosticConfig, error: BaseException) -> None:
    try:
        work = config.work_dir.resolve(strict=True)
        run_root = (work / "runs" / "k2_vjp").resolve(strict=False)
        output = config.output_directory.resolve(strict=False)
        if not output.is_dir() or output == run_root or not _inside(output, run_root):
            return
        failure_dir = output / "failures"
        failure_dir.mkdir(exist_ok=True)
        failure = {
            "schema": "rankbounds-k2-genuine-suffix-vjp-diagnostic-failure-v1",
            "generated_utc": utc_now(),
            "status": BLOCKED_STATUS,
            "error_type": type(error).__name__,
            "reason": str(error),
            "evidence_grade": PINNED_EVIDENCE_GRADE,
            "scientific_use_authorized": False,
            "gate_a_replay_agreement_passed": False,
            "thresholds_enabled": False,
            "heldout_opened": False,
        }
        failure_path = failure_dir / "failure.json"
        if not failure_path.exists():
            _write_json(failure_path, failure)
        summary_path = output / "summary.json"
        if not summary_path.exists():
            _write_json(summary_path, {**failure, "schema": SUMMARY_SCHEMA})
    except Exception:
        # Never mask the original fail-closed condition with best-effort logging.
        return


def run_entrypoint(config: DiagnosticConfig, *, api: SimpleNamespace | None = None) -> tuple[int, dict[str, Any]]:
    try:
        summary = execute_diagnostic(config, api=api)
    except Exception as error:
        _safe_failure_output(config, error)
        return 2, {
            "status": BLOCKED_STATUS,
            "error_type": type(error).__name__,
            "reason": str(error),
            "scientific_use_authorized": False,
            "gate_a_replay_agreement_passed": False,
        }
    return 0, summary


def _parse_steps(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid finite-difference steps: {error}") from error


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--capture-directory", type=Path, required=True)
    parser.add_argument("--manifest-sha256", default=CAPTURE_MANIFEST_SHA256)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--implementation-freeze", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--token-position", type=int, default=0)
    parser.add_argument("--expected-candidate", type=int, default=11)
    parser.add_argument("--expected-competitor", type=int, default=1528)
    parser.add_argument("--random-direction-count", type=int, default=1)
    parser.add_argument("--sampled-coordinate-count", type=int, default=1)
    parser.add_argument("--steps", type=_parse_steps, default=(1.0e-4, 3.0e-5, 1.0e-5))
    parser.add_argument("--new-experiment-head")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = DiagnosticConfig(**vars(args))
    code, result = run_entrypoint(config)
    stream = sys.stdout if code == 0 else sys.stderr
    print(json.dumps(result, sort_keys=True), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
