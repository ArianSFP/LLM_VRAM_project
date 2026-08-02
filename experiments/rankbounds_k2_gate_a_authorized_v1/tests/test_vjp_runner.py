from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.common import WORK_DIR, sha256_file
from src.vjp_authorization import (
    REQUIRED_BOUNDARIES,
    bind_controlled_prerequisites,
    make_controlled_boundary_problems,
    make_controlled_prerequisite_payloads,
)
from src.vjp_runner import (
    PlannedAuditInterruption,
    VJPRunnerError,
    run_resumable_boundary_audits,
)


IMPLEMENTATION_COMMIT = "1" * 40
HARNESS_BINDING_SHA256 = "9" * 64


def _fixture():
    a0, a1, cache, decision = make_controlled_prerequisite_payloads(
        implementation_commit=IMPLEMENTATION_COMMIT
    )
    prerequisites = bind_controlled_prerequisites(
        gate_a0=a0,
        gate_a1=a1,
        cache_alignment=cache,
        cache_authorization=decision,
        implementation_commit=IMPLEMENTATION_COMMIT,
    )
    problems, identities = make_controlled_boundary_problems()
    q_bindings = {
        "layer38": {"q_selected_sha256": "a" * 64},
        "layer39": {"q_selected_sha256": "b" * 64},
    }
    return prerequisites, problems, identities, q_bindings


def _run(checkpoints: Path, *, resume: bool, interrupt: int | None = None):
    prerequisites, problems, identities, q_bindings = _fixture()
    return run_resumable_boundary_audits(
        prerequisites=prerequisites,
        source_harness_binding_sha256=HARNESS_BINDING_SHA256,
        problems=problems,
        direct_identities=identities,
        q_selected_bindings=q_bindings,
        checkpoint_dir=checkpoints,
        resume=resume,
        interrupt_after_new_boundaries=interrupt,
    )


def _checkpoint_bytes(directory: Path) -> dict[str, bytes]:
    return {
        item.name: item.read_bytes()
        for item in sorted(directory.glob("*.json"))
        if item.name != "manifest.json"
    }


def test_interrupted_resume_is_checkpoint_byte_and_result_deterministic() -> None:
    tmp_root = WORK_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vjp-resume-", dir=tmp_root) as raw:
        root = Path(raw)
        resumed_dir = root / "resumed"
        clean_dir = root / "clean"
        with pytest.raises(PlannedAuditInterruption):
            _run(resumed_dir, resume=False, interrupt=2)
        assert sorted(item.name for item in resumed_dir.glob("*.json")) == [
            f"01-{REQUIRED_BOUNDARIES[0]}.json",
            f"02-{REQUIRED_BOUNDARIES[1]}.json",
        ]
        preserved = {
            item.name: sha256_file(item) for item in resumed_dir.glob("*.json")
        }
        resumed = _run(resumed_dir, resume=True)
        assert all(
            sha256_file(resumed_dir / name) == digest
            for name, digest in preserved.items()
        )
        clean = _run(clean_dir, resume=False)
        assert resumed == clean
        assert _checkpoint_bytes(resumed_dir) == _checkpoint_bytes(clean_dir)
        assert (resumed_dir / "manifest.json").read_bytes() == (
            clean_dir / "manifest.json"
        ).read_bytes()


def test_corrupt_checkpoint_is_rejected_not_silently_recomputed() -> None:
    tmp_root = WORK_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vjp-corrupt-", dir=tmp_root) as raw:
        checkpoint_dir = Path(raw) / "checkpoints"
        with pytest.raises(PlannedAuditInterruption):
            _run(checkpoint_dir, resume=False, interrupt=1)
        checkpoint = next(checkpoint_dir.glob("*.json"))
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        payload["summary"]["pass_status"] = "fail"
        checkpoint.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        corrupt_bytes = checkpoint.read_bytes()
        with pytest.raises(VJPRunnerError) as caught:
            _run(checkpoint_dir, resume=True)
        assert caught.value.code == "checkpoint_corrupt"
        assert checkpoint.read_bytes() == corrupt_bytes
        assert len(tuple(checkpoint_dir.glob("*.json"))) == 1


def test_stale_problem_binding_is_rejected() -> None:
    tmp_root = WORK_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vjp-stale-", dir=tmp_root) as raw:
        checkpoint_dir = Path(raw) / "checkpoints"
        with pytest.raises(PlannedAuditInterruption):
            _run(checkpoint_dir, resume=False, interrupt=1)
        prerequisites, problems, identities, q_bindings = _fixture()
        changed = list(problems)
        first = changed[0]
        changed[0] = type(first)(
            boundary_id=first.boundary_id,
            layer=first.layer,
            point=first.point.copy(),
            analytic_adjoint=first.analytic_adjoint.copy(),
            scalar_function=first.scalar_function,
            torch_scalar_function=first.torch_scalar_function,
            reference_adjoint=first.reference_adjoint.copy(),
            reference_kind=first.reference_kind,
        )
        changed[0].point.setflags(write=True)
        changed[0].point.reshape(-1)[0] += 1.0e-12
        with pytest.raises(VJPRunnerError) as caught:
            run_resumable_boundary_audits(
                prerequisites=prerequisites,
                source_harness_binding_sha256=HARNESS_BINDING_SHA256,
                problems=changed,
                direct_identities=identities,
                q_selected_bindings=q_bindings,
                checkpoint_dir=checkpoint_dir,
                resume=True,
            )
        assert caught.value.code == "checkpoint_stale"


def test_existing_checkpoint_requires_explicit_resume() -> None:
    tmp_root = WORK_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vjp-explicit-resume-", dir=tmp_root) as raw:
        checkpoint_dir = Path(raw) / "checkpoints"
        with pytest.raises(PlannedAuditInterruption):
            _run(checkpoint_dir, resume=False, interrupt=1)
        with pytest.raises(VJPRunnerError) as caught:
            _run(checkpoint_dir, resume=False)
        assert caught.value.code == "checkpoint_exists"
