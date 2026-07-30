[CmdletBinding()]
param(
    [ValidateRange(1, 64)]
    [int]$Jobs = 4
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$PinnedCommit = '0e4a0362239713ea95a6864a17a8de4b0ad90d62'
$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$VendorDir = Join-Path $WorkDir 'vendor\llama.cpp'
$SourceDir = Join-Path $WorkDir 'src\llama_ranktrace'
$PatchPath = Join-Path $WorkDir 'patches\llama_ranktrace.patch'
$BuildDir = Join-Path $WorkDir 'build\llama-ranktrace'
$ToolBin = Join-Path $WorkDir 'tools\w64devkit\bin'

$CMake = Join-Path $ToolBin 'cmake.exe'
$Ninja = Join-Path $ToolBin 'ninja.exe'
$Gcc = Join-Path $ToolBin 'gcc.exe'
$Gxx = Join-Path $ToolBin 'g++.exe'

foreach ($RequiredPath in @(
    $VendorDir,
    $SourceDir,
    $PatchPath,
    $CMake,
    $Ninja,
    $Gcc,
    $Gxx
)) {
    if (-not (Test-Path -LiteralPath $RequiredPath)) {
        throw "Required isolated build input is missing: $RequiredPath"
    }
}

$GitCommand = Get-Command git.exe -ErrorAction Stop
$Git = $GitCommand.Source
$SafeDirectoryArgument = "safe.directory=$($VendorDir.Replace('\', '/'))"

$Head = (& $Git -c $SafeDirectoryArgument -C $VendorDir rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) {
    throw 'Unable to inspect the pinned llama.cpp checkout.'
}
if ($Head -ne $PinnedCommit) {
    throw "Refusing build: llama.cpp HEAD is $Head, expected $PinnedCommit"
}

$DirtyPaths = @(
    & $Git -c $SafeDirectoryArgument -C $VendorDir status --short |
        ForEach-Object {
            if ($_.Length -ge 4) {
                $_.Substring(3).Trim()
            }
        } |
        Where-Object { $_ }
)
$UnexpectedDirtyPaths = @(
    $DirtyPaths | Where-Object { $_ -ne 'examples/CMakeLists.txt' }
)
if ($UnexpectedDirtyPaths.Count -ne 0) {
    throw (
        'Refusing to build with unrelated llama.cpp changes: ' +
        ($UnexpectedDirtyPaths -join ', ')
    )
}

$SavedErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Git -c $SafeDirectoryArgument -C $VendorDir apply --check $PatchPath 2>$null
$PatchCanApply = $LASTEXITCODE -eq 0
$ErrorActionPreference = $SavedErrorActionPreference
if ($PatchCanApply) {
    & $Git -c $SafeDirectoryArgument -C $VendorDir apply $PatchPath
    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to apply patches\llama_ranktrace.patch'
    }
} else {
    $ErrorActionPreference = 'Continue'
    & $Git -c $SafeDirectoryArgument -C $VendorDir apply --reverse --check $PatchPath 2>$null
    $PatchAlreadyApplied = $LASTEXITCODE -eq 0
    $ErrorActionPreference = $SavedErrorActionPreference
    if (-not $PatchAlreadyApplied) {
        throw (
            'llama.cpp integration is neither clean nor exactly the recorded ' +
            'llama_ranktrace.patch'
        )
    }
}

& $Git -c $SafeDirectoryArgument -C $VendorDir diff --check
if ($LASTEXITCODE -ne 0) {
    throw 'The llama.cpp integration patch fails git diff --check.'
}

if (-not (Test-Path -LiteralPath $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}

# Limit PATH changes to this PowerShell process. Nothing is installed
# system-wide and the global/user PATH is not modified.
$OriginalPath = $env:PATH
$OriginalGitConfigCount = $env:GIT_CONFIG_COUNT
$OriginalGitConfigKey = $env:GIT_CONFIG_KEY_0
$OriginalGitConfigValue = $env:GIT_CONFIG_VALUE_0
try {
    $env:PATH = "$ToolBin;$OriginalPath"
    # Allow CMake's read-only build-info probe without modifying global git
    # configuration. This environment change is scoped to this process.
    $env:GIT_CONFIG_COUNT = '1'
    $env:GIT_CONFIG_KEY_0 = 'safe.directory'
    $env:GIT_CONFIG_VALUE_0 = $VendorDir.Replace('\', '/')

    $ConfigureArguments = @(
        '-S', $VendorDir,
        '-B', $BuildDir,
        '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=$Ninja",
        "-DCMAKE_C_COMPILER:FILEPATH=$Gcc",
        "-DCMAKE_CXX_COMPILER:FILEPATH=$Gxx",
        '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=OFF',
        '-DLLAMA_BUILD_COMMON=ON',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_TOOLS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=ON',
        '-DLLAMA_BUILD_SERVER=OFF',
        '-DLLAMA_BUILD_APP=OFF',
        '-DLLAMA_BUILD_UI=OFF',
        '-DLLAMA_BUILD_MTMD=OFF',
        '-DLLAMA_OPENSSL=OFF',
        '-DLLAMA_SUBPROCESS=OFF',
        "-DLLAMA_BUILD_COMMIT=$PinnedCommit",
        "-DLLAMA_RANKTRACE_SOURCE_DIR:PATH=$($SourceDir.Replace('\', '/'))",
        '-DGGML_CPU=ON',
        '-DGGML_NATIVE=OFF',
        '-DGGML_SSE42=ON',
        '-DGGML_AVX=ON',
        '-DGGML_AVX2=ON',
        '-DGGML_BMI2=ON',
        '-DGGML_FMA=ON',
        '-DGGML_F16C=ON',
        '-DGGML_AVX_VNNI=OFF',
        '-DGGML_AVX512=OFF',
        '-DGGML_CPU_REPACK=OFF',
        '-DGGML_OPENMP=ON',
        '-DGGML_BLAS=OFF',
        '-DGGML_CUDA=OFF',
        '-DGGML_HIP=OFF',
        '-DGGML_MUSA=OFF',
        '-DGGML_VULKAN=OFF',
        '-DGGML_WEBGPU=OFF',
        '-DGGML_SYCL=OFF',
        '-DGGML_OPENCL=OFF',
        '-DGGML_RPC=OFF',
        '-DGGML_METAL=OFF',
        '-DGGML_BACKEND_DL=OFF',
        '-DGGML_CCACHE=OFF'
    )

    Write-Host "Configuring pinned CPU-only trace backend in $BuildDir"
    & $CMake @ConfigureArguments
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure failed with exit code $LASTEXITCODE"
    }

    Write-Host "Building llama-ranktrace with $Jobs jobs"
    & $CMake --build $BuildDir --target llama-ranktrace --parallel $Jobs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake build failed with exit code $LASTEXITCODE"
    }

    $Executable = Get-ChildItem -LiteralPath $BuildDir -Recurse -File |
        Where-Object { $_.Name -eq 'llama-ranktrace.exe' } |
        Select-Object -First 1
    if ($null -eq $Executable) {
        throw 'Build reported success but llama-ranktrace.exe was not found.'
    }

    Write-Host "Running internal no-model self-test"
    & $Executable.FullName --self-test
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace --self-test failed with exit code $LASTEXITCODE"
    }

    Write-Host "Built executable: $($Executable.FullName)"
    Write-Host 'Authoritative runtime flags:'
    & $Executable.FullName --help
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace --help failed with exit code $LASTEXITCODE"
    }
} finally {
    $env:PATH = $OriginalPath
    if ($null -eq $OriginalGitConfigCount) {
        Remove-Item Env:\GIT_CONFIG_COUNT -ErrorAction SilentlyContinue
    } else {
        $env:GIT_CONFIG_COUNT = $OriginalGitConfigCount
    }
    if ($null -eq $OriginalGitConfigKey) {
        Remove-Item Env:\GIT_CONFIG_KEY_0 -ErrorAction SilentlyContinue
    } else {
        $env:GIT_CONFIG_KEY_0 = $OriginalGitConfigKey
    }
    if ($null -eq $OriginalGitConfigValue) {
        Remove-Item Env:\GIT_CONFIG_VALUE_0 -ErrorAction SilentlyContinue
    } else {
        $env:GIT_CONFIG_VALUE_0 = $OriginalGitConfigValue
    }
}
