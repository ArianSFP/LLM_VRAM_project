from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORK_DIR / "scripts"

REQUIRED_NEW_SCRIPTS = (
    "bootstrap_workspace.ps1",
    "capture_k2_calibration.ps1",
    "audit_k2_vjp.ps1",
    "run_asymmetric_final_moe.ps1",
    "run_signed_swiglu.ps1",
    "capture_adjoint_training.ps1",
    "train_adjoint_bases.ps1",
    "train_adjoint_landmarks.ps1",
    "run_k2_fixed_route.ps1",
    "run_router_stability.ps1",
    "run_storage_comparison.ps1",
    "freeze_operating_point.ps1",
    "run_new_heldout.ps1",
    "generate_report.ps1",
    "resume_experiment.ps1",
)

ALWAYS_BLOCKED_SCRIPTS = tuple(
    name
    for name in REQUIRED_NEW_SCRIPTS
    if name not in {
        "bootstrap_workspace.ps1",
        "run_asymmetric_final_moe.ps1",
        "generate_report.ps1",
    }
)


def test_required_new_scripts_have_strict_common_contract() -> None:
    for name in REQUIRED_NEW_SCRIPTS:
        source = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        assert "Set-StrictMode -Version Latest" in source, name
        assert "$ErrorActionPreference = 'Stop'" in source, name
        assert "_stage_wrapper_common.ps1" in source, name
        assert "Get-StageWrapperContext" in source, name


def test_common_runner_pins_python_and_all_writable_runtime_paths() -> None:
    source = (SCRIPTS_DIR / "_stage_wrapper_common.ps1").read_text(encoding="utf-8")
    assert "& $Context.Python -B @Arguments" in source
    assert "$env:PYTHONDONTWRITEBYTECODE = '1'" in source
    for name in (
        "PYTHONPYCACHEPREFIX",
        "XDG_CACHE_HOME",
        "NUMBA_CACHE_DIR",
        "HF_HOME",
        "TORCH_HOME",
        "MPLCONFIGDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
    ):
        assert f"$env:{name}" in source
    assert "tmp\\stage_wrappers" in source
    assert "OutputDirectory must be a new directory below WORK_DIR\\runs." in source


def test_unimplemented_stages_stop_through_fail_closed_helper() -> None:
    for name in ALWAYS_BLOCKED_SCRIPTS:
        source = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        assert "Stop-BlockedStage" in source, name
        assert "numeric_value" not in source, name


def test_asymmetric_wrapper_requires_authenticated_genuine_gate_b() -> None:
    source = (SCRIPTS_DIR / "run_asymmetric_final_moe.ps1").read_text(
        encoding="utf-8"
    )
    assert "Assert-AuthenticatedK2GatePassed" in source
    assert "authenticated_genuine_layer39" in source
    assert "GRADE_A_empirical_shadow_agreement" in source
    assert "summary.json" in source


def test_report_wrapper_calls_only_fail_closed_report_driver() -> None:
    source = (SCRIPTS_DIR / "generate_report.ps1").read_text(encoding="utf-8")
    assert "src\\finalize_blocked_report.py" in source
    assert "Invoke-StagePython" in source
    assert "'--work-dir', $context.WorkDir" in source
    assert "SCIENTIFICALLY BLOCKED" in (
        WORK_DIR / "src" / "finalize_blocked_report.py"
    ).read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="PowerShell unavailable")
def test_gate_b_consumer_is_hard_disabled_until_sealed_factory_exists(
    tmp_path: Path,
) -> None:
    common = SCRIPTS_DIR / "_stage_wrapper_common.ps1"
    common_literal = str(common).replace("'", "''")
    probe = tmp_path / "probe-gate-b.ps1"
    probe.write_text(
        ". '" + common_literal + "'\n"
        "Assert-AuthenticatedK2GatePassed -Path 'caller-forged.json' "
        "-Sha256 ('0' * 64)\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            shutil.which("powershell.exe") or "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(probe),
        ],
        cwd=WORK_DIR,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert "K=2 Gate-B consumption is disabled" in (
        completed.stdout + completed.stderr
    )


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="PowerShell unavailable")
def test_blocked_wrapper_exits_nonzero_without_creating_a_run() -> None:
    runs_before = sorted(path.name for path in (WORK_DIR / "runs").iterdir())
    completed = subprocess.run(
        [
            shutil.which("powershell.exe") or "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPTS_DIR / "run_signed_swiglu.ps1"),
        ],
        cwd=WORK_DIR,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "signed directional SwiGLU experiment is blocked" in combined
    assert sorted(path.name for path in (WORK_DIR / "runs").iterdir()) == runs_before
