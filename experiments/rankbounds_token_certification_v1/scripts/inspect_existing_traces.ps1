<#
.SYNOPSIS
Inventories earlier genuine traces without modifying their source directory.

.DESCRIPTION
The wrapper recursively reads manifest.json files under one or more trace
roots, checks model identity and declared coverage, and optionally verifies
every declared payload SHA-256.  It never writes to a trace root.  All output
must be a brand-new directory below this experiment's artifacts directory.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\scripts\inspect_existing_traces.ps1 `
  -OutputDir artifacts\existing_trace_inspection `
  -VerifyPayloadHashes
#>
[CmdletBinding()]
param(
    [string[]]$TraceRoots = @(
        'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1\traces'
    ),

    [string]$OutputDir = 'artifacts\existing_trace_inspection',

    [switch]$VerifyPayloadHashes,

    [string]$PythonExecutable =
        'C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$ArtifactRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $WorkDir 'artifacts')
)
$Helper = [System.IO.Path]::GetFullPath(
    (Join-Path $ScriptDir 'inspect_existing_traces.py')
)

function Resolve-ExistingDirectory {
    param([string]$Path, [string]$Description)
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        throw "$Description does not exist: $Path"
    }
    $Resolved = [System.IO.Path]::GetFullPath(
        (Resolve-Path -LiteralPath $Path).Path
    )
    $Item = Get-Item -LiteralPath $Resolved -Force
    if (($Item.Attributes -band
        [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "$Description may not be a reparse point: $Resolved"
    }
    return $Resolved
}

function Resolve-WorkRelativePath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $WorkDir $Path))
}

if (-not (Test-Path -LiteralPath $Helper -PathType Leaf)) {
    throw "Inspection helper is missing: $Helper"
}
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "Pinned Python interpreter is missing: $PythonExecutable"
}
$ResolvedRoots = @()
foreach ($Root in $TraceRoots) {
    $ResolvedRoots += Resolve-ExistingDirectory $Root 'trace root'
}
if ($ResolvedRoots.Count -eq 0) {
    throw 'At least one trace root is required.'
}
$ResolvedOutput = Resolve-WorkRelativePath $OutputDir
$ArtifactPrefix = $ArtifactRoot.TrimEnd('\') + '\'
if (-not $ResolvedOutput.StartsWith(
    $ArtifactPrefix,
    [System.StringComparison]::OrdinalIgnoreCase
)) {
    throw "Inspection output must be below $ArtifactRoot, got $ResolvedOutput"
}
if (Test-Path -LiteralPath $ResolvedOutput) {
    throw (
        'Inspection outputs are immutable; choose a new -OutputDir because ' +
        "this path already exists: $ResolvedOutput"
    )
}
foreach ($Root in $ResolvedRoots) {
    if ($ResolvedOutput.StartsWith(
        $Root.TrimEnd('\') + '\',
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Output may not be placed below an inspected trace root: $Root"
    }
}

$Arguments = @($Helper)
foreach ($Root in $ResolvedRoots) {
    $Arguments += @('--trace-root', $Root)
}
$Arguments += @('--output-dir', $ResolvedOutput)
if ($VerifyPayloadHashes) {
    $Arguments += '--verify-payload-hashes'
}

& $PythonExecutable @Arguments |
    ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) {
    throw "Existing trace inspection failed with exit code $LASTEXITCODE."
}
Write-Host "Read-only existing-trace inventory committed: $ResolvedOutput"
