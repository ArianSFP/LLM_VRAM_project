[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9._-]+$')][string]$RunId,
    [string]$Alias = 'runpod-llm-vram',
    [ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteWorkDir = '/workspace/projects/rankbounds_k2_signed_directional_v1',
    [AllowEmptyString()][ValidatePattern('^$|^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteGraphJsonl = '',
    [AllowEmptyString()][ValidatePattern('^$|^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteCaptureMapJson = '',
    [AllowEmptyString()][ValidatePattern('^$|^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteCaptureMapTsv = '',
    [ValidateRange(4194304, 1073741824)][long]$MaxTensorBytes = 8388608
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Alias -notmatch '^[A-Za-z0-9._-]+$') { throw 'Unsafe SSH alias.' }
if ($RemoteWorkDir -notmatch '^/workspace/projects/[A-Za-z0-9._/-]+$') { throw 'Unsafe remote work path.' }

$runRoot = "$RemoteWorkDir/runs/graph_enumeration/$RunId"
if ([string]::IsNullOrEmpty($RemoteGraphJsonl)) {
    $RemoteGraphJsonl = "$RemoteWorkDir/traces/graph_enumeration/$RunId/graph.jsonl"
}
if ([string]::IsNullOrEmpty($RemoteCaptureMapJson)) {
    $RemoteCaptureMapJson = "$runRoot/tables/k2_suffix_capture_map.json"
}
if ([string]::IsNullOrEmpty($RemoteCaptureMapTsv)) {
    $RemoteCaptureMapTsv = "$runRoot/tables/k2_suffix_capture_map.tsv"
}
foreach ($path in @($RemoteGraphJsonl, $RemoteCaptureMapJson, $RemoteCaptureMapTsv)) {
    if ($path -notmatch '^/workspace/projects/[A-Za-z0-9._/-]+$' -or
        -not $path.StartsWith($RemoteWorkDir + '/', [StringComparison]::Ordinal)) {
        throw "Graph and map paths must remain below RemoteWorkDir: $path"
    }
}

$template = @'
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
work='__WORK__'
graph='__GRAPH__'
map_json='__MAPJSON__'
map_tsv='__MAPTSV__'
summary='__SUMMARY__'
test -f "$graph"
test ! -L "$graph"
test ! -e "$map_json"
test ! -e "$map_tsv"
test ! -e "$summary"
mkdir -p "$(dirname "$map_json")" "$(dirname "$map_tsv")" "$(dirname "$summary")"
python3 -B "$work/src/graph_enumeration.py" freeze-k2-suffix \
  --graph "$graph" \
  --output-json "$map_json" \
  --output-tsv "$map_tsv" \
  --max-tensor-bytes __MAX__ > "$summary"
python3 -B "$work/src/graph_enumeration.py" validate-map \
  --graph "$graph" --capture-map "$map_json" --backend-tsv "$map_tsv"
'@
$summaryPath = "$runRoot/tables/k2_suffix_map_freeze_summary.json"
$script = $template.Replace('__WORK__', $RemoteWorkDir).Replace('__GRAPH__', $RemoteGraphJsonl).Replace('__MAPJSON__', $RemoteCaptureMapJson).Replace('__MAPTSV__', $RemoteCaptureMapTsv).Replace('__SUMMARY__', $summaryPath).Replace('__MAX__', [string]$MaxTensorBytes)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& ssh.exe -- $Alias "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "K=2 suffix-map freeze failed: $LASTEXITCODE" }
Write-Host "Frozen and validated the complete K=2 suffix map without launching capture: $RemoteCaptureMapJson"
