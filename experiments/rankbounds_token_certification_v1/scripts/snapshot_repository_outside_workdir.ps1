param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("before", "after")]
    [string]$Label
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepositoryRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$WorkRelative = "experiments/rankbounds_token_certification_v1/"

Push-Location $RepositoryRoot
try {
    $Status = @(
        git status --porcelain=v1 --untracked-files=all |
            Where-Object {
                $PathPart = if ($_.Length -ge 4) { $_.Substring(3) } else { "" }
                -not $PathPart.Replace("\", "/").StartsWith(
                    $WorkRelative,
                    [System.StringComparison]::OrdinalIgnoreCase
                )
            } |
            Sort-Object -CaseSensitive
    )
    if ($LASTEXITCODE -ne 0) {
        throw "git status failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

$Canonical = ($Status -join "`n") + "`n"
$Bytes = [System.Text.Encoding]::UTF8.GetBytes($Canonical)
$Hasher = [System.Security.Cryptography.SHA256]::Create()
try {
    $Digest = ([BitConverter]::ToString(
        $Hasher.ComputeHash($Bytes)
    )).Replace("-", "").ToLowerInvariant()
}
finally {
    $Hasher.Dispose()
}

$Payload = [ordered]@{
    schema = "rankbounds_repository_outside_workdir_status_v1"
    label = $Label
    repository_root = $RepositoryRoot
    excluded_work_dir = $WorkDir
    status_line_count = $Status.Count
    canonical_status_sha256 = $Digest
    status_lines = $Status
}
$Output = Join-Path $WorkDir "provenance\repository_outside_workdir_$Label.json"
if (Test-Path -LiteralPath $Output) {
    throw "Refusing to overwrite repository snapshot: $Output"
}
[System.IO.File]::WriteAllText(
    $Output,
    (($Payload | ConvertTo-Json -Depth 4) + [Environment]::NewLine),
    [System.Text.UTF8Encoding]::new($false)
)
([pscustomobject]$Payload) |
    Select-Object label,status_line_count,canonical_status_sha256 |
    ConvertTo-Json
