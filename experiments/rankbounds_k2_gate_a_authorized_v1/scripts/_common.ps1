Set-StrictMode -Version Latest

$script:WorkDir = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$script:RepoRoot = [IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $script:WorkDir)))
$script:ExperimentPython = Join-Path $script:RepoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'

function Set-ExperimentEnvironment {
    if (-not (Test-Path -LiteralPath $script:ExperimentPython -PathType Leaf)) {
        throw "Pinned experiment Python is absent: $script:ExperimentPython"
    }
    $cacheRoot = Join-Path $script:WorkDir 'tmp\runtime-cache'
    $paths = @(
        $cacheRoot,
        (Join-Path $cacheRoot 'temp'),
        (Join-Path $cacheRoot 'xdg'),
        (Join-Path $cacheRoot 'hf'),
        (Join-Path $cacheRoot 'torch'),
        (Join-Path $cacheRoot 'matplotlib'),
        (Join-Path $cacheRoot 'numba'),
        (Join-Path $cacheRoot 'pip'),
        (Join-Path $cacheRoot 'triton'),
        (Join-Path $cacheRoot 'cuda'),
        (Join-Path $cacheRoot 'pycache')
    )
    foreach ($path in $paths) {
        New-Item -ItemType Directory -Force -Path $path | Out-Null
    }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONHASHSEED = '0'
    $env:PYTHONNOUSERSITE = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:NUMEXPR_NUM_THREADS = '1'
    $env:PYTHONPATH = $script:WorkDir + [IO.Path]::PathSeparator + (Join-Path $script:WorkDir 'src')
    $env:TEMP = Join-Path $cacheRoot 'temp'
    $env:TMP = $env:TEMP
    $env:XDG_CACHE_HOME = Join-Path $cacheRoot 'xdg'
    $env:HF_HOME = Join-Path $cacheRoot 'hf'
    $env:TRANSFORMERS_CACHE = Join-Path $cacheRoot 'hf'
    $env:TORCH_HOME = Join-Path $cacheRoot 'torch'
    $env:MPLCONFIGDIR = Join-Path $cacheRoot 'matplotlib'
    $env:NUMBA_CACHE_DIR = Join-Path $cacheRoot 'numba'
    $env:PIP_CACHE_DIR = Join-Path $cacheRoot 'pip'
    $env:TRITON_CACHE_DIR = Join-Path $cacheRoot 'triton'
    $env:CUDA_CACHE_PATH = Join-Path $cacheRoot 'cuda'
    $env:PYTHONPYCACHEPREFIX = Join-Path $cacheRoot 'pycache'
}

function Assert-UnderWorkDir {
    param([Parameter(Mandatory = $true)][string]$Path)
    $full = [IO.Path]::GetFullPath($Path)
    $prefix = $script:WorkDir.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path escapes WORK_DIR: $full"
    }
    return $full
}

function Invoke-ExperimentPython {
    param(
        [Parameter(Mandatory = $true)][string[]]$PythonArguments,
        [string]$ExpectedOutput = ''
    )
    & $script:ExperimentPython -B @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment Python failed with exit code $LASTEXITCODE"
    }
    if ($ExpectedOutput) {
        $safeOutput = Assert-UnderWorkDir -Path $ExpectedOutput
        if (-not (Test-Path -LiteralPath $safeOutput -PathType Leaf)) {
            throw "Stage returned without its required output: $safeOutput"
        }
    }
}
