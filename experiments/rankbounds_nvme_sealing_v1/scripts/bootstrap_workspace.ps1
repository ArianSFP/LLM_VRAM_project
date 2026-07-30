[CmdletBinding()]
param(
    [switch]$RunTests,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$WorkDir = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..")
).TrimEnd("\")
$Expected = [System.IO.Path]::GetFullPath(
    "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1"
).TrimEnd("\")
if (-not $WorkDir.Equals($Expected, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Unexpected WORK_DIR: $WorkDir"
}

$Directories = @(
    "artifacts", "build", "config", "corpus", "patches", "provenance",
    "runs", "src", "tests", "tmp", "tools", "traces", "vendor"
)
foreach ($Name in $Directories) {
    New-Item -ItemType Directory -Path (Join-Path $WorkDir $Name) -Force |
        Out-Null
}

$ReparsePoints = @(
    Get-ChildItem -LiteralPath $WorkDir -Recurse -Force -ErrorAction Stop |
        Where-Object {
            ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
        }
)
if ($ReparsePoints.Count -ne 0) {
    throw "Reparse points are forbidden: $($ReparsePoints.FullName -join ', ')"
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    $Candidates = @(
        (Join-Path $WorkDir ".venv\Scripts\python.exe"),
        "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
    )
    $Python = $Candidates |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($Python)) {
        $Command = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($null -eq $Command) {
            $Command = Get-Command python -ErrorAction SilentlyContinue
        }
        if ($null -ne $Command) {
            $Python = $Command.Source
        }
    }
}
if ([string]::IsNullOrWhiteSpace($Python) -or
    -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python was not found; pass -Python with an existing executable."
}
$Python = [System.IO.Path]::GetFullPath(
    (Resolve-Path -LiteralPath $Python).Path
)

$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP

[pscustomobject]@{
    work_dir = $WorkDir
    python = $Python
    pythonpath = $env:PYTHONPATH
    temporary_directory = $env:TEMP
    reparse_points = $ReparsePoints.Count
} | Format-List

if ($RunTests) {
    & $Python -B -m unittest discover -s (Join-Path $WorkDir "tests") -v
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
