[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$VerifyModel
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$WorkDir = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..")
).TrimEnd("\")
$RepoRoot = [System.IO.Path]::GetFullPath(
    "C:\Users\arian\LLM_VRAM_project"
).TrimEnd("\")
$ModelPath =
    "C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf"
$ExpectedModelSha256 =
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
$LlamaRoot = Join-Path $WorkDir "vendor\llama.cpp"
$TraceExecutable = Join-Path $WorkDir (
    "build\llama-ranktrace\bin\llama-ranktrace.exe"
)

function Resolve-Python {
    param([string]$Candidate)
    if (-not [string]::IsNullOrWhiteSpace($Candidate)) {
        if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
            throw "Python executable does not exist: $Candidate"
        }
        return [System.IO.Path]::GetFullPath(
            (Resolve-Path -LiteralPath $Candidate).Path
        )
    }
    $Candidates = @(
        (Join-Path $WorkDir ".venv\Scripts\python.exe"),
        (
            "C:\Users\arian\LLM_VRAM_project\" +
            "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
        )
    )
    foreach ($Item in $Candidates) {
        if (Test-Path -LiteralPath $Item -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($Item)
        }
    }
    $Command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($null -eq $Command) {
        $Command = Get-Command python -ErrorAction SilentlyContinue
    }
    if ($null -eq $Command) {
        throw "Python was not found; pass -Python explicitly."
    }
    return [System.IO.Path]::GetFullPath($Command.Source)
}

function Get-RelativePath {
    param([string]$Path)
    return $Path.Substring($WorkDir.Length).TrimStart("\").Replace("\", "/")
}

function Write-JsonAtomic {
    param([string]$Path, [object]$Value)
    $Temporary = "$Path.tmp.$PID"
    $Backup = "$Path.bak.$PID"
    $Value | ConvertTo-Json -Depth 12 |
        Set-Content -LiteralPath $Temporary -Encoding utf8
    try {
        if (Test-Path -LiteralPath $Path -PathType Leaf) {
            # Windows PowerShell/.NET Framework can reject a null backup path
            # for File.Replace even though newer runtimes accept it.  Keep the
            # replacement atomic and use an explicit same-directory backup.
            [System.IO.File]::Replace($Temporary, $Path, $Backup)
        } else {
            [System.IO.File]::Move($Temporary, $Path)
        }
    } finally {
        if (Test-Path -LiteralPath $Backup -PathType Leaf) {
            Remove-Item -LiteralPath $Backup -Force
        }
        if (Test-Path -LiteralPath $Temporary -PathType Leaf) {
            Remove-Item -LiteralPath $Temporary -Force
        }
    }
}

$ResolvedPython = Resolve-Python $Python
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP

$IncludedDirectories = @(
    "baseline_snapshot",
    "config",
    "corpus",
    "patches",
    "scripts",
    "src",
    "tests",
    "tools",
    "vendor"
)
$Files = New-Object System.Collections.Generic.List[System.IO.FileInfo]
foreach ($Directory in $IncludedDirectories) {
    $Root = Join-Path $WorkDir $Directory
    if (Test-Path -LiteralPath $Root -PathType Container) {
        Get-ChildItem -LiteralPath $Root -File -Recurse -Force |
            Where-Object {
                -not $_.FullName.StartsWith(
                    (Join-Path $LlamaRoot ".git") + "\",
                    [System.StringComparison]::OrdinalIgnoreCase
                )
            } |
            ForEach-Object { $Files.Add($_) }
    }
}
Get-ChildItem -LiteralPath $WorkDir -File -Force |
    Where-Object {
        $_.Name -eq ".gitignore" -or
        $_.Name -eq "pyproject.toml" -or
        $_.Extension -eq ".md"
    } |
    ForEach-Object { $Files.Add($_) }

$Entries = @(
    $Files |
        Sort-Object FullName -Unique |
        ForEach-Object {
            [pscustomobject][ordered]@{
                path = Get-RelativePath $_.FullName
                bytes = [int64]$_.Length
                mtime_utc = $_.LastWriteTimeUtc.ToString("o")
                sha256 = (
                    Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
                ).Hash.ToLowerInvariant()
            }
        }
)

$RepositoryCommit = (
    git -c "safe.directory=$RepoRoot" -C $RepoRoot rev-parse HEAD
).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($RepositoryCommit)) {
    $RepositoryCommit = $null
}
$LlamaCommit = (
    git -c "safe.directory=$LlamaRoot" -C $LlamaRoot rev-parse HEAD
).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Could not identify the pinned llama.cpp commit."
}

$PythonVersion = (& $ResolvedPython -B --version 2>&1 | Out-String).Trim()
$Packages = @(
    & $ResolvedPython -B -m pip list --format json |
        ConvertFrom-Json |
        Sort-Object name
)
if ($LASTEXITCODE -ne 0) {
    throw "Could not inventory Python packages."
}

$Computer = Get-CimInstance Win32_ComputerSystem
$OperatingSystem = Get-CimInstance Win32_OperatingSystem
$Processor = Get-CimInstance Win32_Processor | Select-Object -First 1
$Gpu = if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
    (
        nvidia-smi.exe --query-gpu=name,driver_version,memory.total,pci.bus_id `
            --format=csv,noheader,nounits 2>$null |
            Out-String
    ).Trim()
} else {
    "unavailable"
}

$ActualModelSha256 = (
    Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256
).Hash.ToLowerInvariant()
if ($ActualModelSha256 -ne $ExpectedModelSha256) {
    throw "Authoritative model SHA-256 mismatch: $ActualModelSha256"
}
$ModelInfo = Get-Item -LiteralPath $ModelPath
$ExecutableHash = if (
    Test-Path -LiteralPath $TraceExecutable -PathType Leaf
) {
    (
        Get-FileHash -LiteralPath $TraceExecutable -Algorithm SHA256
    ).Hash.ToLowerInvariant()
} else {
    $null
}

$GeneratedUtc = [DateTime]::UtcNow.ToString("o")
$Environment = [pscustomobject][ordered]@{
    schema = "rankbounds-environment-v2"
    generated_utc = $GeneratedUtc
    machine = [pscustomobject][ordered]@{
        computer_name = $Computer.Name
        cpu = $Processor.Name.Trim()
        physical_cores = [int]$Processor.NumberOfCores
        logical_processors = [int]$Processor.NumberOfLogicalProcessors
        physical_ram_bytes = [int64]$Computer.TotalPhysicalMemory
        available_ram_bytes = [int64]$OperatingSystem.FreePhysicalMemory * 1KB
        os_caption = $OperatingSystem.Caption
        os_version = $OperatingSystem.Version
        os_build = $OperatingSystem.BuildNumber
        architecture = $OperatingSystem.OSArchitecture
        timezone = (Get-TimeZone).Id
        gpu = $Gpu
        pcie = "generation 3 x16 (user-supplied machine fact)"
        storage = "NVMe (user-supplied machine fact)"
    }
    python = [pscustomobject][ordered]@{
        executable = $ResolvedPython
        version = $PythonVersion
        packages = $Packages
    }
    source_repository = [pscustomobject][ordered]@{
        root = $RepoRoot
        commit = $RepositoryCommit
        snapshot_versioning = if ($null -eq $RepositoryCommit) {
            "unversioned"
        } else {
            "repository_commit_recorded"
        }
    }
    trace_backend = [pscustomobject][ordered]@{
        llama_cpp_commit = $LlamaCommit
        executable = $TraceExecutable
        executable_sha256 = $ExecutableHash
    }
}

$SourceSnapshot = [pscustomobject][ordered]@{
    schema = "rankbounds-source-snapshot-v2"
    generated_utc = $GeneratedUtc
    work_dir = $WorkDir
    source_repository = $Environment.source_repository
    llama_cpp_commit = $LlamaCommit
    python = $Environment.python
    machine = $Environment.machine
    model = [pscustomobject][ordered]@{
        path = $ModelPath
        bytes = [int64]$ModelInfo.Length
        expected_sha256 = $ExpectedModelSha256
        verified_sha256 = $ActualModelSha256
        verification_performed = $true
        opened_read_only = $true
        copied_into_work_dir = $false
    }
    file_count = $Entries.Count
    files = $Entries
}

Write-JsonAtomic (Join-Path $WorkDir "provenance\environment.json") `
    $Environment
Write-JsonAtomic (Join-Path $WorkDir "provenance\SOURCE_SNAPSHOT.json") `
    $SourceSnapshot

[pscustomobject]@{
    source_files = $Entries.Count
    repository_commit = $RepositoryCommit
    llama_cpp_commit = $LlamaCommit
    model_sha256 = $ActualModelSha256
    environment = Join-Path $WorkDir "provenance\environment.json"
    source_snapshot = Join-Path $WorkDir "provenance\SOURCE_SNAPSHOT.json"
} | ConvertTo-Json
