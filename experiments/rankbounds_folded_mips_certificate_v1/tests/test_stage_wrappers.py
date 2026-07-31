from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT_NAMES = (
    "build_pair_norms.ps1",
    "train_metric_library.ps1",
    "run_multi_view_screen.ps1",
    "run_sparse_direct_d.ps1",
    "run_combined_cascade.ps1",
)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_stage_wrapper_is_fail_closed_and_test_gated(name: str) -> None:
    path = WORK_DIR / "scripts" / name
    source = path.read_text(encoding="utf-8")
    required_fragments = (
        "genuine_factor_validation\\summary.json",
        "rankbounds-genuine-factor-validation-v1",
        "rank128_conditional_below_50_percent",
        "stop_before_complex_search_indices",
        "containment_failures",
        "false_certificates",
        "test_positions_opened",
        "test_opened",
        '"not_run"',
        "mathematical_stop_rule_rank128_below_50_percent",
        "tables_written = @()",
        "stage_decisions",
        "no:cacheprovider",
        "PYTHONDONTWRITEBYTECODE",
    )
    for fragment in required_fragments:
        assert fragment in source
    forbidden_fragments = (
        "run_frozen_test.ps1",
        "test_sequences.txt",
        "pilot_128_q8_contract_20260730\\code_test",
        "pilot_128_q8_contract_20260730\\technical_test",
        "pilot_128_q8_contract_20260730\\dialogue_test",
        "pilot_128_q8_contract_20260730\\long_context_test",
    )
    for fragment in forbidden_fragments:
        assert fragment not in source


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_stage_wrapper_parses_as_powershell(name: str) -> None:
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is unavailable")
    path = WORK_DIR / "scripts" / name
    escaped = str(path).replace("'", "''")
    command = (
        "$tokens=$null;$errors=$null;"
        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}',"
        "[ref]$tokens,[ref]$errors)|Out-Null;"
        "if($errors.Count -ne 0){"
        "$errors|ForEach-Object{Write-Error $_.Message};exit 1}"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
