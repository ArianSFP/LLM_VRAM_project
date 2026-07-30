[CmdletBinding()]
param(
    [string]$ModelPath,
    [string]$ExpectedSha256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
    [ValidateRange(1, 256)]
    [int]$HashChunkMiB = 32,
    [switch]$SkipHash
)

$ErrorActionPreference = "Stop"
$WorkDir = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$RepoRoot = [IO.Path]::GetFullPath((Join-Path $WorkDir "..\.."))

if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $ModelPath = Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
}
$ModelPath = [IO.Path]::GetFullPath($ModelPath)
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Authoritative GGUF not found: $ModelPath"
}

$OutputJson = [IO.Path]::GetFullPath(
    (Join-Path $WorkDir "provenance\model_verification.json")
)
$TensorInventory = [IO.Path]::GetFullPath(
    (Join-Path $WorkDir "artifacts\model_tensor_inventory.csv")
)
$RoutedInventory = [IO.Path]::GetFullPath(
    (Join-Path $WorkDir "artifacts\routed_expert_tensor_inventory.csv")
)
$TempDir = [IO.Path]::GetFullPath((Join-Path $WorkDir "tmp"))

$WorkDirPrefix = $WorkDir.TrimEnd(
    [IO.Path]::DirectorySeparatorChar,
    [IO.Path]::AltDirectorySeparatorChar
) + [IO.Path]::DirectorySeparatorChar
foreach ($OutputPath in @($OutputJson, $TensorInventory, $RoutedInventory, $TempDir)) {
    if (-not $OutputPath.StartsWith(
        $WorkDirPrefix,
        [StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Refusing output outside WORK_DIR: $OutputPath"
    }
}

New-Item -ItemType Directory -Force -Path (Split-Path $OutputJson) | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path $TensorInventory) | Out-Null
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

$PythonCandidates = @()
if (-not [string]::IsNullOrWhiteSpace($env:RANKBOUNDS_PYTHON)) {
    $PythonCandidates += $env:RANKBOUNDS_PYTHON
}
$PythonCandidates += (Join-Path $WorkDir ".venv\Scripts\python.exe")
$PythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -ne $PythonCommand) {
    $PythonCandidates += $PythonCommand.Source
}
# Read-only interpreter fallback already present on this machine.  -B and
# PYTHONDONTWRITEBYTECODE prevent cache writes into that upstream directory.
$PythonCandidates += (
    Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

$PythonExe = $null
foreach ($Candidate in $PythonCandidates) {
    if (-not [string]::IsNullOrWhiteSpace($Candidate) -and
        (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
        $PythonExe = [IO.Path]::GetFullPath($Candidate)
        break
    }
}
if ($null -eq $PythonExe) {
    throw "No Python interpreter found. Set RANKBOUNDS_PYTHON to a Python 3.10+ executable."
}

$Verifier = Join-Path $WorkDir "src\model_verification\gguf_model_verifier.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:TEMP = $TempDir
$env:TMP = $TempDir

$Arguments = @(
    "-B",
    $Verifier,
    "--model", $ModelPath,
    "--expected-sha256", $ExpectedSha256,
    "--output-json", $OutputJson,
    "--tensor-inventory-csv", $TensorInventory,
    "--routed-inventory-csv", $RoutedInventory,
    "--hash-chunk-mib", $HashChunkMiB
)
if ($SkipHash) {
    $Arguments += "--skip-hash"
}

Write-Host "WORK_DIR: $WorkDir"
Write-Host "Model opened read-only: $ModelPath"
Write-Host "Python: $PythonExe"
Write-Host "Command: `"$PythonExe`" $($Arguments -join ' ')"
& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "Model verifier exited with code $LASTEXITCODE"
}
