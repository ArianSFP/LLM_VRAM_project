[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Get-StageWrapperContext {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [ValidatePattern('^[A-Za-z0-9._-]+$')]
        [string]$ScriptName,

        [string]$Python
    )

    $scriptsDir = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
    $workDir = (Resolve-Path -LiteralPath (Split-Path -Parent $scriptsDir)).ProviderPath
    $repoRoot = (Resolve-Path -LiteralPath (Join-Path $workDir '..\..')).ProviderPath

    if (-not $Python) {
        $preferred = Join-Path $repoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $preferred -PathType Leaf) {
            $Python = (Resolve-Path -LiteralPath $preferred).ProviderPath
        }
        else {
            $command = Get-Command python -CommandType Application -ErrorAction SilentlyContinue
            if (-not $command) {
                throw 'Python was not found. Pass -Python with an explicit interpreter path.'
            }
            $Python = $command.Source
        }
    }
    elseif (Test-Path -LiteralPath $Python -PathType Leaf) {
        $Python = (Resolve-Path -LiteralPath $Python).ProviderPath
    }
    else {
        $command = Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue
        if (-not $command) {
            throw "Python interpreter was not found: $Python"
        }
        $Python = $command.Source
    }

    $tempRoot = Join-Path $workDir (Join-Path 'tmp\stage_wrappers' $ScriptName)
    $cacheRoot = Join-Path $tempRoot 'cache'
    New-Item -ItemType Directory -Force -Path $tempRoot, $cacheRoot | Out-Null

    return [PSCustomObject]@{
        WorkDir = $workDir
        RepoRoot = $repoRoot
        Python = $Python
        TempRoot = $tempRoot
        CacheRoot = $cacheRoot
    }
}

function Invoke-StagePython {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [PSCustomObject]$Context,

        [Parameter(Mandatory = $true)]
        [AllowEmptyCollection()]
        [string[]]$Arguments
    )

    $environmentNames = @(
        'PYTHONDONTWRITEBYTECODE',
        'PYTHONPYCACHEPREFIX',
        'PYTHONHASHSEED',
        'XDG_CACHE_HOME',
        'NUMBA_CACHE_DIR',
        'HF_HOME',
        'TORCH_HOME',
        'MPLCONFIGDIR',
        'TEMP',
        'TMP',
        'TMPDIR'
    )
    $savedEnvironment = @{}
    foreach ($name in $environmentNames) {
        $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    $savedLocation = Get-Location

    try {
        $env:PYTHONDONTWRITEBYTECODE = '1'
        $env:PYTHONPYCACHEPREFIX = Join-Path $Context.CacheRoot 'pycache'
        $env:PYTHONHASHSEED = '0'
        $env:XDG_CACHE_HOME = Join-Path $Context.CacheRoot 'xdg'
        $env:NUMBA_CACHE_DIR = Join-Path $Context.CacheRoot 'numba'
        $env:HF_HOME = Join-Path $Context.CacheRoot 'huggingface'
        $env:TORCH_HOME = Join-Path $Context.CacheRoot 'torch'
        $env:MPLCONFIGDIR = Join-Path $Context.CacheRoot 'matplotlib'
        $env:TEMP = $Context.TempRoot
        $env:TMP = $Context.TempRoot
        $env:TMPDIR = $Context.TempRoot
        Set-Location -LiteralPath $Context.WorkDir

        $output = @(& $Context.Python -B @Arguments)
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            throw "Python stage driver failed closed with exit code $exitCode."
        }
        return $output
    }
    finally {
        Set-Location -LiteralPath $savedLocation
        foreach ($name in $environmentNames) {
            $value = $savedEnvironment[$name]
            if ($null -eq $value) {
                Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
            }
            else {
                Set-Item -Path "Env:$name" -Value $value
            }
        }
    }
}

function Stop-BlockedStage {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [PSCustomObject]$Context,

        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$StageName,

        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$Reason
    )

    $probe = Join-Path $Context.WorkDir 'scripts\_stage_wrapper_probe.py'
    if (-not (Test-Path -LiteralPath $probe -PathType Leaf)) {
        throw "Stage-wrapper containment probe was not found: $probe"
    }
    Invoke-StagePython -Context $Context -Arguments @(
        $probe, 'containment',
        '--work-dir', $Context.WorkDir,
        '--temp-dir', $Context.TempRoot
    ) | Out-Null
    throw "$StageName is blocked: $Reason"
}

function Assert-NewRunDirectory {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [PSCustomObject]$Context,

        [Parameter(Mandatory = $true)]
        [string]$OutputDirectory
    )

    $runsRoot = (Resolve-Path -LiteralPath (Join-Path $Context.WorkDir 'runs')).ProviderPath.TrimEnd('\', '/')
    $candidate = [System.IO.Path]::GetFullPath($OutputDirectory).TrimEnd('\', '/')
    $prefix = $runsRoot + [System.IO.Path]::DirectorySeparatorChar
    if (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'OutputDirectory must be a new directory below WORK_DIR\runs.'
    }
    if (Test-Path -LiteralPath $candidate) {
        throw "OutputDirectory already exists; refusing overwrite: $candidate"
    }

    $parentLexical = Split-Path -Parent $candidate
    if (-not (Test-Path -LiteralPath $parentLexical -PathType Container)) {
        throw "OutputDirectory parent must already exist: $parentLexical"
    }
    $parent = (Resolve-Path -LiteralPath $parentLexical).ProviderPath.TrimEnd('\', '/')
    if (($parent -ne $runsRoot) -and
        (-not $parent.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
        throw 'Resolved OutputDirectory parent escaped WORK_DIR\runs.'
    }

    $cursor = $parent
    while ($true) {
        $item = Get-Item -LiteralPath $cursor -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "OutputDirectory ancestry contains a reparse point: $cursor"
        }
        if ($cursor.Equals($runsRoot, [StringComparison]::OrdinalIgnoreCase)) {
            break
        }
        $next = Split-Path -Parent $cursor
        if ([string]::IsNullOrWhiteSpace($next) -or $next -eq $cursor) {
            throw 'Could not prove OutputDirectory ancestry is below WORK_DIR\runs.'
        }
        $cursor = $next.TrimEnd('\', '/')
    }
    return $candidate
}

function Read-AuthenticatedJson {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,

        [Parameter(Mandatory = $true)]
        [ValidatePattern('^[0-9a-fA-F]{64}$')]
        [string]$Sha256,

        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description was not found: $Path"
    }
    $resolved = (Resolve-Path -LiteralPath $Path).ProviderPath
    $observed = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($observed -ne $Sha256.ToLowerInvariant()) {
        throw "$Description SHA-256 mismatch."
    }
    try {
        $document = Get-Content -LiteralPath $resolved -Raw | ConvertFrom-Json
    }
    catch {
        throw "$Description is not valid JSON: $($_.Exception.Message)"
    }
    if ($null -eq $document -or $document -isnot [PSCustomObject]) {
        throw "$Description must be a JSON object."
    }
    return [PSCustomObject]@{
        Path = $resolved
        Sha256 = $observed
        Document = $document
    }
}

function Get-RequiredJsonProperty {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [PSCustomObject]$Object,

        [Parameter(Mandatory = $true)]
        [string]$Name,

        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    if ($Object.PSObject.Properties.Name -notcontains $Name) {
        throw "$Description is missing required property '$Name'."
    }
    return $Object.$Name
}

function Assert-AuthenticatedK2GatePassed {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,

        [Parameter(Mandatory = $true)]
        [ValidatePattern('^[0-9a-fA-F]{64}$')]
        [string]$Sha256
    )

    # Oracle v2 deliberately has no genuine scientific-result factory or
    # non-forgeable authorization token.  A caller-supplied JSON file plus a
    # caller-supplied digest authenticates bytes only; it cannot authenticate
    # their scientific origin.  Keep every downstream stage blocked until the
    # oracle exposes a sealed, independently verifiable genuine result.
    throw 'K=2 Gate-B consumption is disabled: no sealed genuine oracle result factory exists yet.'
}

function Write-NewUtf8File {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,

        [Parameter(Mandatory = $true)]
        [AllowEmptyString()]
        [string]$Content
    )

    if (Test-Path -LiteralPath $Path) {
        throw "Refusing to overwrite an existing run artifact: $Path"
    }
    [System.IO.File]::WriteAllText($Path, $Content, [System.Text.UTF8Encoding]::new($false))
}
