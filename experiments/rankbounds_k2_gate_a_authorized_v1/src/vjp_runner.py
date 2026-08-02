"""Authenticated, resumable runner for the genuine Gate-A2 VJP audit.

This module deliberately separates orchestration from the derivative
implementation in :mod:`src.vjp_authorization`.  Scientific prerequisites are
opened and authenticated before either the trace payloads or the GGUF are
opened.  Each completed derivative boundary is written atomically to a
content-addressed checkpoint.  Resume accepts a checkpoint only when its
prerequisite, sealed-harness, problem, and frozen-threshold bindings all match
the current run; a malformed or stale checkpoint is a hard failure.

The controlled API is used by tests and cannot authorize Gate A2.  The genuine
CLI is the only path in this module that constructs the sealed source harness.
It never launches remote compute and never reads held-out data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import marshal
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .common import (
    CAPTURE_MAP_SHA256,
    GRAPH_SHA256,
    LLAMA_CPP_COMMIT,
    MODEL_PATH,
    MODEL_SHA256,
    REPO_ROOT,
    RESOLVED_SOURCE_COMMIT,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    canonical_json_sha256,
    ensure_within,
    read_json,
    run_git,
    scaffold_run,
    sha256_file,
    atomic_write_bytes,
    write_json,
    write_text,
)
from .vjp_authorization import (
    BEST_STEP_RULE,
    CANDIDATE,
    COMPETITOR,
    FINITE_DIFFERENCE_STEPS,
    RANDOM_DIRECTION_COUNT,
    REQUIRED_BOUNDARIES,
    SAMPLED_COORDINATE_COUNT,
    THRESHOLD_CONTRACT,
    BoundaryProblem,
    BoundarySummary,
    CapturedRouteWeightBinding,
    DirectIdentityRecord,
    FiniteDifferenceRecord,
    PrerequisiteBinding,
    TorchAuditRecord,
    VJPAuthorizationError,
    VJPAuthorizationResult,
    _array_sha256,
    _source_module,
    audit_boundary,
    audit_torch_reference,
    authenticate_captured_route_weights,
    authenticate_prerequisite_paths,
    build_genuine_boundary_problems,
    require_runtime_f0_harness_binding,
    validate_threshold_contract,
    write_vjp_authorization_run,
)


RUNNER_SCHEMA = "rankbounds-k2-genuine-vjp-resumable-runner-v1"
CHECKPOINT_SCHEMA = "rankbounds-k2-vjp-boundary-checkpoint-v1"
CHECKPOINT_BINDING_SCHEMA = "rankbounds-k2-vjp-checkpoint-bindings-v1"
CHECKPOINT_MANIFEST_SCHEMA = "rankbounds-k2-vjp-checkpoint-manifest-v1"
GENUINE_RUN_ID_DEFAULT = "genuine-vjp-authorization-20260802-01"


class VJPRunnerError(VJPAuthorizationError):
    """A runner, checkpoint, or genuine-orchestration invariant failed."""


class PlannedAuditInterruption(RuntimeError):
    """Test-only interruption raised immediately after an atomic checkpoint."""


def _fail(code: str, message: str) -> None:
    raise VJPRunnerError(code, message)


def _authenticate_committed_runner(expected_head: str) -> dict[str, str]:
    """Require the runner, audit engine, and threshold config at ``HEAD``."""

    observed_head = run_git("rev-parse", "HEAD").stdout.strip()
    if observed_head != expected_head:
        _fail(
            "implementation_commit",
            f"repository HEAD {observed_head} differs from prerequisite {expected_head}",
        )
    bindings: dict[str, str] = {}
    for path in (
        Path(__file__),
        WORK_DIR / "src" / "vjp_authorization.py",
        WORK_DIR / "config" / "vjp_authorization.json",
    ):
        relative = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        tracked_blob = run_git("rev-parse", f"{expected_head}:{relative}", check=False)
        if tracked_blob.returncode != 0:
            _fail("implementation_commit", f"required implementation is not committed: {relative}")
        worktree_blob = run_git(
            "hash-object", "--path", relative, str(path.resolve()), check=False
        )
        if worktree_blob.returncode != 0:
            _fail("implementation_commit", f"cannot hash required implementation: {relative}")
        if tracked_blob.stdout.strip() != worktree_blob.stdout.strip():
            _fail("implementation_commit", f"worktree implementation differs from HEAD: {relative}")
        bindings[relative] = sha256_file(path)
    return bindings


def _require_hex(value: Any, *, name: str, length: int = 64) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail("checkpoint_identity", f"{name} is not a lowercase {length}-hex value")
    return value


def _stable_json(path: Path) -> tuple[Mapping[str, Any], str]:
    resolved = ensure_within(path)
    if not resolved.is_file():
        _fail("checkpoint_missing", f"checkpoint is absent: {resolved}")
    before = sha256_file(resolved)
    try:
        payload = read_json(resolved)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("checkpoint_corrupt", f"cannot decode {resolved.name}: {exc}")
    after = sha256_file(resolved)
    if before != after:
        _fail("checkpoint_race", f"checkpoint changed while being read: {resolved}")
    if not isinstance(payload, Mapping):
        _fail("checkpoint_corrupt", f"checkpoint is not a JSON object: {resolved}")
    return payload, before


def _assert_json_finite(value: Any, *, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail("checkpoint_nonfinite", f"nonfinite JSON number at {path}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _assert_json_finite(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_json_finite(item, path=f"{path}[{index}]")


def _callable_record(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    code = getattr(value, "__code__", None)
    code_hash = None
    if code is not None:
        # ``repr(code.co_consts)`` can contain process-specific addresses for
        # nested code objects.  Marshal gives a deterministic byte record of
        # the complete callable code object instead.
        code_hash = hashlib.sha256(marshal.dumps(code)).hexdigest()
    return {
        "module": getattr(value, "__module__", None),
        "qualname": getattr(value, "__qualname__", None),
        "bytecode_sha256": code_hash,
    }


def problem_binding(problem: BoundaryProblem) -> dict[str, Any]:
    """Return the deterministic content binding for one derivative problem."""

    point = np.asarray(problem.point)
    adjoint = np.asarray(problem.analytic_adjoint)
    reference = (
        None
        if problem.reference_adjoint is None
        else _array_sha256(problem.reference_adjoint)
    )
    payload = {
        "schema": "rankbounds-k2-vjp-boundary-problem-binding-v1",
        "boundary_id": problem.boundary_id,
        "layer": problem.layer,
        "point_dtype": point.dtype.str,
        "point_shape": list(point.shape),
        "point_sha256": _array_sha256(point),
        "analytic_adjoint_dtype": adjoint.dtype.str,
        "analytic_adjoint_shape": list(adjoint.shape),
        "analytic_adjoint_sha256": _array_sha256(adjoint),
        "reference_kind": problem.reference_kind,
        "reference_adjoint_sha256": reference,
        "scalar_callable": _callable_record(problem.scalar_function),
        "torch_scalar_callable": _callable_record(problem.torch_scalar_function),
        "vjp_authorization_implementation_sha256": sha256_file(
            WORK_DIR / "src" / "vjp_authorization.py"
        ),
        "runner_implementation_sha256": sha256_file(Path(__file__)),
    }
    payload["binding_sha256"] = canonical_json_sha256(payload)
    return payload


def _identities_sha256(records: Sequence[DirectIdentityRecord]) -> str:
    return canonical_json_sha256([asdict(item) for item in records])


def _q_bindings_sha256(value: Mapping[str, Any]) -> str:
    return canonical_json_sha256(dict(value))


def _runtime_audit_environment() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        torch_available = False
        torch_version = None
    else:
        torch_available = True
        torch_version = str(torch.__version__)
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "numpy": np.__version__,
        "torch_available": torch_available,
        "torch_version": torch_version,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "numeric_thread_controls": {
            variable: os.environ.get(variable)
            for variable in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }


def checkpoint_bindings(
    *,
    prerequisites: PrerequisiteBinding,
    source_harness_binding_sha256: str,
    problem: BoundaryProblem,
    threshold_config_sha256: str,
    direct_identities: Sequence[DirectIdentityRecord],
    q_selected_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    prerequisites.validate(require_scientific=prerequisites.scientific)
    payload = {
        "schema": CHECKPOINT_BINDING_SCHEMA,
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": prerequisites.implementation_commit,
        "prerequisite_binding_sha256": prerequisites.binding_sha256,
        "source_harness_binding_sha256": _require_hex(
            source_harness_binding_sha256,
            name="source_harness_binding_sha256",
        ),
        "problem_binding": problem_binding(problem),
        "threshold_config_sha256": _require_hex(
            threshold_config_sha256,
            name="threshold_config_sha256",
        ),
        "threshold_contract_sha256": canonical_json_sha256(dict(THRESHOLD_CONTRACT)),
        "direct_identities_sha256": _identities_sha256(direct_identities),
        "q_selected_bindings_sha256": _q_bindings_sha256(q_selected_bindings),
        "runtime_audit_environment": _runtime_audit_environment(),
        "candidate": CANDIDATE,
        "competitor": COMPETITOR,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "model_sha256": MODEL_SHA256,
        "held_out_status": "closed",
    }
    payload["binding_sha256"] = canonical_json_sha256(payload)
    return payload


def _checkpoint_filename(boundary_index: int, boundary_id: str) -> str:
    return f"{boundary_index + 1:02d}-{boundary_id}.json"


def _checkpoint_payload(
    *,
    boundary_index: int,
    bindings: Mapping[str, Any],
    summary: BoundarySummary,
    records: Sequence[FiniteDifferenceRecord],
    torch_record: TorchAuditRecord,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "boundary_index": boundary_index,
        "boundary_id": summary.boundary_id,
        "bindings": dict(bindings),
        "summary": asdict(summary),
        "finite_difference_records": [asdict(item) for item in records],
        "torch_record": asdict(torch_record),
        "complete": True,
        "held_out_status": "closed",
    }
    _assert_json_finite(payload)
    payload["checkpoint_content_sha256"] = canonical_json_sha256(payload)
    return payload


def _write_boundary_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    write_json(ensure_within(path), dict(payload))


def _rehydrate_checkpoint(
    *,
    path: Path,
    boundary_index: int,
    boundary_id: str,
    expected_bindings: Mapping[str, Any],
) -> tuple[BoundarySummary, tuple[FiniteDifferenceRecord, ...], TorchAuditRecord]:
    payload, _ = _stable_json(path)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        _fail("checkpoint_corrupt", f"{path.name} schema differs")
    declared = payload.get("checkpoint_content_sha256")
    _require_hex(declared, name=f"{path.name} checkpoint_content_sha256")
    content = dict(payload)
    content.pop("checkpoint_content_sha256", None)
    if canonical_json_sha256(content) != declared:
        _fail("checkpoint_corrupt", f"{path.name} content hash differs")
    _assert_json_finite(content)
    if (
        content.get("boundary_index") != boundary_index
        or content.get("boundary_id") != boundary_id
        or content.get("complete") is not True
        or content.get("held_out_status") != "closed"
    ):
        _fail("checkpoint_corrupt", f"{path.name} boundary/completion identity differs")
    if content.get("bindings") != dict(expected_bindings):
        _fail("checkpoint_stale", f"{path.name} prerequisite/harness/problem/threshold binding differs")
    try:
        summary = BoundarySummary(**content["summary"])
        records = tuple(
            FiniteDifferenceRecord(**item)
            for item in content["finite_difference_records"]
        )
        torch_record = TorchAuditRecord(**content["torch_record"])
    except (KeyError, TypeError, ValueError) as exc:
        _fail("checkpoint_corrupt", f"{path.name} record structure differs: {exc}")
    _validate_checkpoint_records(
        boundary_id=boundary_id,
        summary=summary,
        records=records,
        torch_record=torch_record,
    )
    return summary, records, torch_record


def _validate_checkpoint_records(
    *,
    boundary_id: str,
    summary: BoundarySummary,
    records: Sequence[FiniteDifferenceRecord],
    torch_record: TorchAuditRecord,
) -> None:
    if summary.boundary_id != boundary_id or torch_record.boundary_id != boundary_id:
        _fail("checkpoint_corrupt", f"{boundary_id} record boundary differs")
    expected_count = (
        (RANDOM_DIRECTION_COUNT + SAMPLED_COORDINATE_COUNT)
        * len(FINITE_DIFFERENCE_STEPS)
    )
    if (
        summary.random_direction_count != RANDOM_DIRECTION_COUNT
        or summary.sampled_coordinate_count != SAMPLED_COORDINATE_COUNT
        or summary.finite_difference_record_count != expected_count
        or len(records) != expected_count
    ):
        _fail("checkpoint_corrupt", f"{boundary_id} finite-difference inventory differs")
    groups: dict[tuple[str, int], list[FiniteDifferenceRecord]] = {}
    for record in records:
        if record.boundary_id != boundary_id or record.best_step_rule != BEST_STEP_RULE:
            _fail("checkpoint_corrupt", f"{boundary_id} finite-difference identity differs")
        if record.check_kind not in ("random_direction", "sampled_coordinate"):
            _fail("checkpoint_corrupt", f"{boundary_id} check kind differs")
        groups.setdefault((record.check_kind, record.sample_index), []).append(record)
    expected_groups = {
        *(("random_direction", index) for index in range(RANDOM_DIRECTION_COUNT)),
        *(("sampled_coordinate", index) for index in range(SAMPLED_COORDINATE_COUNT)),
    }
    if set(groups) != expected_groups:
        _fail("checkpoint_corrupt", f"{boundary_id} sample inventory differs")
    for group in groups.values():
        if tuple(item.step for item in group) != FINITE_DIFFERENCE_STEPS:
            _fail("checkpoint_corrupt", f"{boundary_id} step sweep differs")
        if sum(bool(item.selected_step) for item in group) != 1:
            _fail("checkpoint_corrupt", f"{boundary_id} best-step selection differs")


def _validate_existing_manifest(
    *,
    path: Path,
    checkpoint_dir: Path,
    prerequisite_binding_sha256: str,
    source_harness_binding_sha256: str,
    threshold_config_sha256: str,
) -> None:
    payload, _ = _stable_json(path)
    if payload.get("schema") != CHECKPOINT_MANIFEST_SCHEMA:
        _fail("checkpoint_corrupt", "checkpoint manifest schema differs")
    declared = payload.get("manifest_content_sha256")
    _require_hex(declared, name="manifest_content_sha256")
    content = dict(payload)
    content.pop("manifest_content_sha256", None)
    if canonical_json_sha256(content) != declared:
        _fail("checkpoint_corrupt", "checkpoint manifest content hash differs")
    if (
        content.get("boundary_order") != list(REQUIRED_BOUNDARIES)
        or content.get("prerequisite_binding_sha256")
        != prerequisite_binding_sha256
        or content.get("source_harness_binding_sha256")
        != source_harness_binding_sha256
        or content.get("threshold_config_sha256") != threshold_config_sha256
        or content.get("held_out_status") != "closed"
    ):
        _fail("checkpoint_stale", "checkpoint manifest binding differs")
    records = content.get("checkpoints")
    if not isinstance(records, list) or len(records) != len(REQUIRED_BOUNDARIES):
        _fail("checkpoint_corrupt", "checkpoint manifest inventory differs")
    expected_names = [
        _checkpoint_filename(index, boundary)
        for index, boundary in enumerate(REQUIRED_BOUNDARIES)
    ]
    if [item.get("filename") for item in records if isinstance(item, Mapping)] != expected_names:
        _fail("checkpoint_corrupt", "checkpoint manifest filenames differ")
    for item in records:
        if not isinstance(item, Mapping):
            _fail("checkpoint_corrupt", "checkpoint manifest row is not an object")
        filename = item.get("filename")
        digest = _require_hex(item.get("sha256"), name=f"{filename} sha256")
        checkpoint = checkpoint_dir / str(filename)
        if (
            not checkpoint.is_file()
            or checkpoint.stat().st_size != item.get("bytes")
            or sha256_file(checkpoint) != digest
        ):
            _fail("checkpoint_corrupt", f"manifest-bound checkpoint differs: {filename}")


def _assemble_result(
    *,
    prerequisites: PrerequisiteBinding,
    source_harness_binding_sha256: str,
    threshold_config_sha256: str,
    summaries: Sequence[BoundarySummary],
    records: Sequence[FiniteDifferenceRecord],
    torch_records: Sequence[TorchAuditRecord],
    direct_identities: Sequence[DirectIdentityRecord],
    q_selected_bindings: Mapping[str, Any],
) -> VJPAuthorizationResult:
    prerequisites.validate(require_scientific=prerequisites.scientific)
    ids = tuple(item.boundary_id for item in summaries)
    missing = tuple(item for item in REQUIRED_BOUNDARIES if item not in ids)
    unexpected = tuple(item for item in ids if item not in REQUIRED_BOUNDARIES)
    duplicate = len(ids) != len(set(ids))
    nonfinite_count = sum(item.nonfinite_count for item in summaries) + sum(
        item.nonfinite_count for item in torch_records
    )
    validation_pass = (
        not missing
        and not unexpected
        and not duplicate
        and ids == REQUIRED_BOUNDARIES
        and all(item.passed for item in summaries)
        and tuple(item.boundary_id for item in torch_records) == REQUIRED_BOUNDARIES
        and all(item.passed_or_unavailable for item in torch_records)
        and bool(direct_identities)
        and all(item.passed for item in direct_identities)
        and nonfinite_count == 0
    )
    gate_a2_pass = validation_pass and prerequisites.scientific
    status = "pass" if gate_a2_pass else (
        "controlled_pass_not_authorized" if validation_pass else "fail"
    )
    return VJPAuthorizationResult(
        prerequisite_binding_sha256=prerequisites.binding_sha256,
        threshold_config_sha256=threshold_config_sha256,
        source_harness_binding_sha256=source_harness_binding_sha256,
        scientific_prerequisites=prerequisites.scientific,
        boundary_summaries=tuple(summaries),
        finite_difference_records=tuple(records),
        torch_records=tuple(torch_records),
        direct_identity_records=tuple(direct_identities),
        inventory_missing=missing,
        inventory_unexpected=(unexpected + (("duplicate_boundary",) if duplicate else ())),
        nonfinite_count=nonfinite_count,
        status=status,
        gate_a2_pass=gate_a2_pass,
        q_selected_bindings=dict(q_selected_bindings),
    )


def run_resumable_boundary_audits(
    *,
    prerequisites: PrerequisiteBinding,
    source_harness_binding_sha256: str,
    problems: Sequence[BoundaryProblem],
    direct_identities: Sequence[DirectIdentityRecord],
    q_selected_bindings: Mapping[str, Any],
    checkpoint_dir: Path,
    resume: bool,
    interrupt_after_new_boundaries: int | None = None,
) -> VJPAuthorizationResult:
    """Audit the frozen six-boundary inventory with atomic deterministic resume.

    ``interrupt_after_new_boundaries`` exists only for controlled interruption
    tests.  The genuine CLI never sets it.
    """

    prerequisites.validate(require_scientific=prerequisites.scientific)
    threshold_config_sha256 = validate_threshold_contract()
    checkpoint_dir = ensure_within(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    problem_ids = tuple(item.boundary_id for item in problems)
    if problem_ids != REQUIRED_BOUNDARIES:
        _fail("boundary_inventory", f"frozen boundary order differs: {problem_ids!r}")
    if interrupt_after_new_boundaries is not None and interrupt_after_new_boundaries < 1:
        _fail("test_interrupt", "interruption count must be positive")
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.exists():
        if not resume:
            _fail("checkpoint_exists", "checkpoint manifest exists without --resume")
        _validate_existing_manifest(
            path=manifest_path,
            checkpoint_dir=checkpoint_dir,
            prerequisite_binding_sha256=prerequisites.binding_sha256,
            source_harness_binding_sha256=source_harness_binding_sha256,
            threshold_config_sha256=threshold_config_sha256,
        )

    frozen_names = {
        _checkpoint_filename(index, boundary)
        for index, boundary in enumerate(REQUIRED_BOUNDARIES)
    }
    unexpected_before = sorted(
        item.name
        for item in checkpoint_dir.glob("*.json")
        if item.name not in frozen_names and item.name != "manifest.json"
    )
    if unexpected_before:
        _fail(
            "checkpoint_inventory",
            f"unexpected checkpoint files: {unexpected_before!r}",
        )

    summaries: list[BoundarySummary] = []
    records: list[FiniteDifferenceRecord] = []
    torch_records: list[TorchAuditRecord] = []
    newly_completed = 0
    expected_names: list[str] = []
    for boundary_index, problem in enumerate(problems):
        filename = _checkpoint_filename(boundary_index, problem.boundary_id)
        expected_names.append(filename)
        path = checkpoint_dir / filename
        bindings = checkpoint_bindings(
            prerequisites=prerequisites,
            source_harness_binding_sha256=source_harness_binding_sha256,
            problem=problem,
            threshold_config_sha256=threshold_config_sha256,
            direct_identities=direct_identities,
            q_selected_bindings=q_selected_bindings,
        )
        if path.exists():
            if not resume:
                _fail("checkpoint_exists", f"checkpoint exists without --resume: {path}")
            summary, boundary_records, torch_record = _rehydrate_checkpoint(
                path=path,
                boundary_index=boundary_index,
                boundary_id=problem.boundary_id,
                expected_bindings=bindings,
            )
        else:
            summary, boundary_records = audit_boundary(problem)
            torch_record = audit_torch_reference(problem)
            payload = _checkpoint_payload(
                boundary_index=boundary_index,
                bindings=bindings,
                summary=summary,
                records=boundary_records,
                torch_record=torch_record,
            )
            _write_boundary_checkpoint(path, payload)
            # Reopen what was written before treating the boundary as complete.
            summary, boundary_records, torch_record = _rehydrate_checkpoint(
                path=path,
                boundary_index=boundary_index,
                boundary_id=problem.boundary_id,
                expected_bindings=bindings,
            )
            newly_completed += 1
        summaries.append(summary)
        records.extend(boundary_records)
        torch_records.append(torch_record)
        if (
            interrupt_after_new_boundaries is not None
            and newly_completed == interrupt_after_new_boundaries
        ):
            raise PlannedAuditInterruption(
                f"planned interruption after {newly_completed} new boundaries"
            )

    unexpected_files = sorted(
        item.name
        for item in checkpoint_dir.glob("*.json")
        if item.name not in set(expected_names) and item.name != "manifest.json"
    )
    if unexpected_files:
        _fail("checkpoint_inventory", f"unexpected checkpoint files: {unexpected_files!r}")
    checkpoint_records = []
    for filename in expected_names:
        path = checkpoint_dir / filename
        checkpoint_records.append(
            {"filename": filename, "sha256": sha256_file(path), "bytes": path.stat().st_size}
        )
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "boundary_order": list(REQUIRED_BOUNDARIES),
        "checkpoints": checkpoint_records,
        "prerequisite_binding_sha256": prerequisites.binding_sha256,
        "source_harness_binding_sha256": source_harness_binding_sha256,
        "threshold_config_sha256": threshold_config_sha256,
        "held_out_status": "closed",
    }
    manifest["manifest_content_sha256"] = canonical_json_sha256(manifest)
    write_json(checkpoint_dir / "manifest.json", manifest)
    return _assemble_result(
        prerequisites=prerequisites,
        source_harness_binding_sha256=source_harness_binding_sha256,
        threshold_config_sha256=threshold_config_sha256,
        summaries=summaries,
        records=records,
        torch_records=torch_records,
        direct_identities=direct_identities,
        q_selected_bindings=q_selected_bindings,
    )


def _assemble_genuine_inputs(
    prerequisites: PrerequisiteBinding,
) -> tuple[
    Any,
    Any,
    Any,
    CapturedRouteWeightBinding,
    CapturedRouteWeightBinding,
    tuple[BoundaryProblem, ...],
    tuple[DirectIdentityRecord, ...],
    dict[str, Any],
]:
    """Open the authenticated trace/GGUF and build the sealed F0 harness."""

    prerequisites.validate(require_scientific=True)
    for variable in ("TMP", "TEMP"):
        raw = os.environ.get(variable)
        if not raw:
            _fail("environment", f"{variable} must be set below WORK_DIR/tmp")
        try:
            Path(raw).resolve().relative_to((WORK_DIR / "tmp").resolve())
        except ValueError:
            _fail("environment", f"{variable} must resolve below WORK_DIR/tmp")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        _fail("environment", "PYTHONDONTWRITEBYTECODE must equal 1")
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(variable) != "1":
            _fail("environment", f"{variable} must equal 1")

    raw_capture = _source_module("raw_capture_assembler")
    replay = _source_module("genuine_two_layer_replay")
    gguf = _source_module("gguf_tensor_reader")
    source_vjp = _source_module("genuine_suffix_vjp")
    capture = raw_capture.assemble_raw_capture(
        TRACE_DIR,
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    index = gguf.read_gguf_index(MODEL_PATH)
    reader = gguf.ReadOnlyGGUFTensorReader(index)
    model_binding = replay.authenticate_model_reader(reader)
    harness = source_vjp.build_genuine_suffix_vjp_harness(
        capture,
        reader,
        model_binding=model_binding,
        expected_capture_manifest_sha256=TRACE_MANIFEST_SHA256,
        token_position=0,
        requested_output_rows=(CANDIDATE, COMPETITOR),
        new_experiment_head=prerequisites.implementation_commit,
    )
    require_runtime_f0_harness_binding(
        prerequisites, harness.evidence_binding.binding_sha256
    )
    margin = source_vjp.reverse_margin(
        harness, candidate=CANDIDATE, competitor=COMPETITOR
    )
    layer38_weights = authenticate_captured_route_weights(capture=capture, layer=38)
    layer39_weights = authenticate_captured_route_weights(capture=capture, layer=39)
    problems, identities, q_bindings = build_genuine_boundary_problems(
        harness=harness,
        result=margin,
        layer38_route_weights=layer38_weights,
        layer39_route_weights=layer39_weights,
    )
    return (
        capture,
        model_binding,
        harness,
        layer38_weights,
        layer39_weights,
        problems,
        identities,
        q_bindings,
    )


def _copy_table(source: Path, destination: Path) -> None:
    ensure_within(source)
    ensure_within(destination)
    atomic_write_bytes(destination, source.read_bytes())


def _write_top_level_outputs(
    *, run_dir: Path, result: VJPAuthorizationResult, run_id: str
) -> None:
    # Preserve one authenticated summary byte-for-byte. Calling to_mapping()
    # again would generate a second timestamp and break the factory's direct
    # binding between the run result and the exported prerequisite.
    summary = read_json(run_dir / "summary.json")
    if summary.get("run_id") != run_id:
        _fail("run_summary_binding", "run summary ID differs before export")
    write_json(WORK_DIR / "artifacts" / "genuine_vjp_authorization.json", summary)
    for name in (
        "genuine_vjp_authorization.csv",
        "vjp_authorization_summary.csv",
        "vjp_finite_difference_audit.csv",
        "vjp_inventory.csv",
    ):
        source = (
            run_dir / name
            if name == "genuine_vjp_authorization.csv"
            else run_dir / "tables" / name
        )
        _copy_table(source, WORK_DIR / "artifacts" / name)
    worst = result._worst_operation()
    write_text(
        WORK_DIR / "VJP_AUTHORIZATION.md",
        "# VJP authorization\n\n"
        f"- Gate A2: `{'PASS' if result.gate_a2_pass else 'FAIL'}`\n"
        f"- Status: `{result.status}`\n"
        f"- Boundaries: `{len(result.boundary_summaries)}`\n"
        f"- Deterministic random directions: `{len(result.boundary_summaries) * RANDOM_DIRECTION_COUNT}`\n"
        f"- Deterministic sampled coordinates: `{len(result.boundary_summaries) * SAMPLED_COORDINATE_COUNT}`\n"
        f"- Eight-step finite-difference records: `{len(result.finite_difference_records)}`\n"
        f"- Worst operation: `{worst if worst is not None else 'unavailable'}`\n"
        f"- Nonfinite count: `{result.nonfinite_count}`\n"
        "- Derivative contract: `F0 continuous-current only`\n"
        "- Literal FP16-cast derivative: `not claimed`\n"
        "- Straight-through estimator: `not used`\n"
        "- Held-out data: `closed`\n\n"
        "Every completed boundary has an atomic checkpoint bound to the "
        "authenticated prerequisites, sealed harness, exact problem arrays, "
        "and frozen threshold contract.\n",
    )


def execute_genuine_run(
    *,
    gate_a0_path: Path,
    gate_a1_path: Path,
    cache_alignment_path: Path,
    cache_authorization_path: Path,
    run_dir: Path,
    run_id: str,
    resume: bool,
) -> VJPAuthorizationResult:
    """Execute the genuine sealed A2 run after all prerequisites pass."""

    run_dir = ensure_within(run_dir)
    scaffold_run(run_dir)
    # This is deliberately first: no trace tensor or GGUF payload is opened
    # before every A0/A1/cache artifact has authenticated and passed.
    prerequisites = authenticate_prerequisite_paths(
        gate_a0_path=gate_a0_path,
        gate_a1_path=gate_a1_path,
        cache_alignment_path=cache_alignment_path,
        cache_authorization_path=cache_authorization_path,
    )
    committed_runner_bindings = _authenticate_committed_runner(
        prerequisites.implementation_commit
    )
    (
        _capture,
        model_binding,
        harness,
        _layer38_weights,
        _layer39_weights,
        problems,
        identities,
        q_bindings,
    ) = _assemble_genuine_inputs(prerequisites)
    result = run_resumable_boundary_audits(
        prerequisites=prerequisites,
        source_harness_binding_sha256=harness.evidence_binding.binding_sha256,
        problems=problems,
        direct_identities=identities,
        q_selected_bindings=q_bindings,
        checkpoint_dir=run_dir / "checkpoints",
        resume=resume,
    )
    # Detect model replacement/mutation after the derivative sweep.  This is a
    # second full digest, not merely a stat comparison.
    model_post_sha256 = sha256_file(MODEL_PATH)
    if model_post_sha256 != MODEL_SHA256:
        _fail("model_reverification", "authoritative GGUF changed during A2")
    current_stat = MODEL_PATH.stat()
    if (
        current_stat.st_size != model_binding.file_size
        or int(current_stat.st_dev) != model_binding.stat_device
        or int(current_stat.st_ino) != model_binding.stat_inode
        or int(current_stat.st_mtime_ns) != model_binding.stat_mtime_ns
    ):
        _fail("model_reverification", "authoritative GGUF stat identity changed during A2")
    if run_git("rev-parse", "HEAD").stdout.strip() != prerequisites.implementation_commit:
        _fail("implementation_commit", "repository HEAD changed during A2")
    write_vjp_authorization_run(run_dir=run_dir, result=result, run_id=run_id)
    provenance = read_json(run_dir / "provenance.json")
    provenance.update(
        {
            "runner_schema": RUNNER_SCHEMA,
            "runner_implementation_sha256": sha256_file(Path(__file__)),
            "implementation_commit": prerequisites.implementation_commit,
            "committed_runner_bindings": committed_runner_bindings,
            "model_post_sha256": model_post_sha256,
            "checkpoint_manifest_sha256": sha256_file(
                run_dir / "checkpoints" / "manifest.json"
            ),
            "resume_requested": resume,
            "held_out_status": "closed",
        }
    )
    write_json(run_dir / "provenance.json", provenance)
    _write_top_level_outputs(run_dir=run_dir, result=result, run_id=run_id)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-a0-artifact", required=True, type=Path)
    parser.add_argument("--gate-a1-artifact", required=True, type=Path)
    parser.add_argument("--cache-alignment-artifact", required=True, type=Path)
    parser.add_argument("--cache-authorization-artifact", required=True, type=Path)
    parser.add_argument("--run-directory", required=True, type=Path)
    parser.add_argument("--run-id", default=GENUINE_RUN_ID_DEFAULT)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = execute_genuine_run(
        gate_a0_path=args.gate_a0_artifact,
        gate_a1_path=args.gate_a1_artifact,
        cache_alignment_path=args.cache_alignment_artifact,
        cache_authorization_path=args.cache_authorization_artifact,
        run_dir=args.run_directory,
        run_id=args.run_id,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "schema": RUNNER_SCHEMA,
                "status": result.status,
                "gate_a2_pass": result.gate_a2_pass,
                "boundary_count": len(result.boundary_summaries),
                "finite_difference_record_count": len(result.finite_difference_records),
                "held_out_status": "closed",
            },
            sort_keys=True,
        )
    )
    return 0 if result.gate_a2_pass else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CHECKPOINT_BINDING_SCHEMA",
    "CHECKPOINT_MANIFEST_SCHEMA",
    "CHECKPOINT_SCHEMA",
    "PlannedAuditInterruption",
    "RUNNER_SCHEMA",
    "VJPRunnerError",
    "checkpoint_bindings",
    "execute_genuine_run",
    "problem_binding",
    "run_resumable_boundary_audits",
]
