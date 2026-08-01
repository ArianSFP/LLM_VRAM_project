param(
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot)
)
# The width-512 proof-row union is shared by all fixed-width replays.  Running
# the authenticated all-width driver avoids constructing identical D rows five
# times while still emitting an independent width-512 result.
& (Join-Path $PSScriptRoot "run_all_fixed_widths.ps1") -WorkDir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "width-512 cascade failed: $LASTEXITCODE" }

