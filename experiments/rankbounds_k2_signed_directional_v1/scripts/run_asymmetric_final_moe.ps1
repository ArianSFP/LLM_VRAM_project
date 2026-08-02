[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Payload,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$PayloadSha256,

    [Parameter(Mandatory = $true)]
    [string]$K2GateEvidence,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$K2GateEvidenceSha256,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,

    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')

$context = Get-StageWrapperContext -ScriptName 'run_asymmetric_final_moe' -Python $Python
$resolvedOutput = Assert-NewRunDirectory -Context $context -OutputDirectory $OutputDirectory
$gateEvidence = Assert-AuthenticatedK2GatePassed -Path $K2GateEvidence -Sha256 $K2GateEvidenceSha256

if (-not (Test-Path -LiteralPath $Payload -PathType Leaf)) {
    throw "Authenticated layer-39 asymmetric payload was not found: $Payload"
}
$resolvedPayload = (Resolve-Path -LiteralPath $Payload).ProviderPath
$program = Join-Path $context.WorkDir 'src\asymmetric_precision.py'
$config = Join-Path $context.WorkDir 'config\asymmetric_precision.json'
foreach ($required in @($program, $config)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required asymmetric-precision file was not found: $required"
    }
}

$outputLines = @(Invoke-StagePython -Context $context -Arguments @(
    $program,
    '--config', $config,
    '--payload', $resolvedPayload,
    '--payload-sha256', $PayloadSha256.ToLowerInvariant()
))
$resultText = ($outputLines -join "`n") + "`n"
try {
    $resultDocument = $resultText | ConvertFrom-Json
}
catch {
    throw "Asymmetric-precision driver returned invalid JSON: $($_.Exception.Message)"
}
if ($null -eq $resultDocument -or $resultDocument -isnot [PSCustomObject]) {
    throw 'Asymmetric-precision driver result must be a JSON object.'
}
if ((Get-RequiredJsonProperty $resultDocument 'schema' 'asymmetric-precision result') -ne 'rankbounds-layer39-asymmetric-evaluation-v1') {
    throw 'Asymmetric-precision result schema differs.'
}
if ((Get-RequiredJsonProperty $resultDocument 'status' 'asymmetric-precision result') -ne 'complete_from_authenticated_nonempty_payload') {
    throw 'Asymmetric-precision result is incomplete.'
}
if ((Get-RequiredJsonProperty $resultDocument 'data_class' 'asymmetric-precision result') -ne 'authenticated_genuine_layer39') {
    throw 'Asymmetric-precision result is not based on authenticated genuine layer-39 data.'
}
if ((Get-RequiredJsonProperty $resultDocument 'evidence_grade' 'asymmetric-precision result') -ne 'GRADE_A_empirical_shadow_agreement') {
    throw 'Asymmetric-precision result has an unexpected evidence grade.'
}

New-Item -ItemType Directory -Path $resolvedOutput | Out-Null
foreach ($child in @('tables', 'plots', 'checkpoints', 'logs', 'failures')) {
    New-Item -ItemType Directory -Path (Join-Path $resolvedOutput $child) | Out-Null
}
$resolvedConfig = [ordered]@{
    stage = 'projection_asymmetric_final_moe'
    payload = $resolvedPayload
    payload_sha256 = $PayloadSha256.ToLowerInvariant()
    k2_gate_evidence = $gateEvidence.Path
    k2_gate_evidence_sha256 = $gateEvidence.Sha256
    config = (Resolve-Path -LiteralPath $config).ProviderPath
    config_sha256 = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
    implementation = (Resolve-Path -LiteralPath $program).ProviderPath
    implementation_sha256 = (Get-FileHash -LiteralPath $program -Algorithm SHA256).Hash.ToLowerInvariant()
}
$provenance = [ordered]@{
    execution = 'local_codex_orchestrated'
    python = $context.Python
    python_flags = @('-B')
    python_dont_write_bytecode = $true
    output_boundary = 'WORK_DIR/runs'
    heldout_opened = $false
}
Write-NewUtf8File -Path (Join-Path $resolvedOutput 'resolved_config.json') -Content (($resolvedConfig | ConvertTo-Json -Depth 8) + "`n")
Write-NewUtf8File -Path (Join-Path $resolvedOutput 'provenance.json') -Content (($provenance | ConvertTo-Json -Depth 8) + "`n")
Write-NewUtf8File -Path (Join-Path $resolvedOutput 'summary.json') -Content $resultText
Write-NewUtf8File -Path (Join-Path $resolvedOutput 'STATUS.md') -Content "# Status`n`nAuthenticated Grade-A asymmetric final-MoE evaluation completed. This is empirical agreement, not a certificate.`n"
Write-NewUtf8File -Path (Join-Path $resolvedOutput 'REPORT.md') -Content "# Report`n`nSee summary.json for the authenticated Grade-A asymmetric-precision evaluation. No rigorous certificate is claimed.`n"
Write-Host "Authenticated asymmetric final-MoE result written below $resolvedOutput."
