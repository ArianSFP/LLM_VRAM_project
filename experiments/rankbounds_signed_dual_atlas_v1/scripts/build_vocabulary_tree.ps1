[CmdletBinding()]
param(
    [string]$RunId = "vocabulary_tree",
    [string]$DualRunId = "dual_pilot_k8",
    [ValidateRange(0, 7200)]
    [int]$WaitSeconds = 1800
)

$ErrorActionPreference = "Stop"
$workDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$repoRoot = (Resolve-Path (Join-Path $workDir "..\..")).Path
$sourceDir = Join-Path $repoRoot "experiments\rankbounds_token_certification_v1"
$modelPath = Join-Path $repoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
$pythonPath = Join-Path $repoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$tempRoot = Join-Path $workDir "tmp"
$dualSummary = Join-Path $workDir "runs\$DualRunId\summary.json"

New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$deadline = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
$dualReady = $false
while (-not $dualReady) {
    if (Test-Path -LiteralPath $dualSummary -PathType Leaf) {
        try {
            $dualStatus = (
                Get-Content -LiteralPath $dualSummary -Raw |
                    ConvertFrom-Json
            ).status
            $dualReady = $dualStatus -eq "pass"
        }
        catch {
            $dualReady = $false
        }
    }
    if ($dualReady) {
        break
    }
    if ([DateTime]::UtcNow -ge $deadline) {
        throw "Timed out waiting for PASS dual prerequisite: $dualSummary"
    }
    Start-Sleep -Seconds 5
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $tempRoot "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $workDir "src"
$env:TEMP = $tempRoot
$env:TMP = $tempRoot
$env:TMPDIR = $tempRoot
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

& $pythonPath -B (Join-Path $workDir "src\vocabulary_tree_pilot.py") `
    --work-dir $workDir `
    --source-dir $sourceDir `
    --model $modelPath `
    --run-id $RunId `
    --dual-run-id $DualRunId `
    --block-size 32 `
    --leaf-size 256

if ($LASTEXITCODE -ne 0) {
    throw "Vocabulary-tree pilot failed with exit code $LASTEXITCODE"
}
