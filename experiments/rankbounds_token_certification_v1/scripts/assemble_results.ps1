[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,

    [Parameter(Mandatory = $true)]
    [string]$Manifest,

    [ValidateSet("replace", "append")]
    [string]$Mode = "replace",

    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Repository = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PythonCandidates = @(
    (Join-Path $WorkDir ".venv\Scripts\python.exe"),
    (Join-Path $Repository "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe")
)
$Python = $null
foreach ($Candidate in $PythonCandidates) {
    if (Test-Path -LiteralPath $Candidate -PathType Leaf) {
        $Python = $Candidate
        break
    }
}
if ($null -eq $Python) {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $PythonCommand) {
        throw "No Python interpreter with NumPy was found."
    }
    $Python = $PythonCommand.Source
}

$Arguments = @(
    (Join-Path $WorkDir "src\result_assembly.py"),
    "assemble",
    "--work-dir", $WorkDir,
    "--run-dir", $RunDir,
    "--manifest", $Manifest,
    "--mode", $Mode
)
if ($DryRun) {
    $Arguments += "--dry-run"
}

& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "Result assembly failed with exit code $LASTEXITCODE"
}
