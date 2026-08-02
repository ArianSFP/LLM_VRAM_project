$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$ToolBin = Join-Path $RepoRoot "experiments\rankbounds_nvme_sealing_v1\tools\w64devkit\bin"
$CMake = Join-Path $ToolBin "cmake.exe"
$Ninja = Join-Path $ToolBin "ninja.exe"
$Gcc = Join-Path $ToolBin "gcc.exe"
$Gxx = Join-Path $ToolBin "g++.exe"
$BuildDir = Join-Path $WorkDir "build\q8_row_backend"

foreach ($Tool in @($CMake, $Ninja, $Gcc, $Gxx)) {
    if (-not (Test-Path -LiteralPath $Tool)) {
        throw "Required pinned build tool is missing: $Tool"
    }
}

$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:CCACHE_DIR = Join-Path $WorkDir "build\ccache"
$env:CCACHE_TEMPDIR = Join-Path $WorkDir "tmp\ccache"
$env:PATH = "$ToolBin;$env:PATH"

& $CMake -S (Join-Path $WorkDir "src\native") -B $BuildDir -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$Ninja" `
    "-DCMAKE_C_COMPILER=$Gcc" `
    "-DCMAKE_CXX_COMPILER=$Gxx" `
    "-DGGML_CCACHE=OFF" `
    "-DCMAKE_BUILD_TYPE=Release"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& $CMake --build $BuildDir --target q8_row_backend --clean-first --parallel
if ($LASTEXITCODE -ne 0) { throw "Q8 row backend build failed" }
