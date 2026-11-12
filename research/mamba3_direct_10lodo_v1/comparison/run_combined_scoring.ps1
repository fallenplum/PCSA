param(
    [Parameter(Mandatory = $true)][string] $ScoringRoot,
    [Parameter(Mandatory = $true)][string] $BaseManifest,
    [Parameter(Mandatory = $true)][string] $DirectProject,
    [Parameter(Mandatory = $true)][string] $PublicRoot,
    [Parameter(Mandatory = $true)][string] $PrivateRoot,
    [Parameter(Mandatory = $true)][string] $CellMetadata,
    [Parameter(Mandatory = $true)][string] $DomainMetadata,
    [string] $Python = "python"
)

$ErrorActionPreference = "Stop"
$CombinedManifest = Join-Path (Split-Path -Parent $PrivateRoot) "FINAL_390_MANIFEST_PRIVATE.json"

function Invoke-CheckedPython {
    param([string] $Script, [string[]] $Arguments)
    & $Python -B $Script @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Combined scoring stopped at $Script with exit code $LASTEXITCODE"
    }
}

Invoke-CheckedPython (Join-Path $PSScriptRoot "assemble_manifest.py") @(
    "--base-manifest", $BaseManifest,
    "--direct-project", $DirectProject,
    "--output", $CombinedManifest
)

Invoke-CheckedPython (Join-Path $PSScriptRoot "run_visualization_extension.py") @(
    "--scoring-root", $ScoringRoot,
    "--manifest", $CombinedManifest,
    "--public-root", $PublicRoot,
    "--private-root", $PrivateRoot,
    "--metadata-summary", $DomainMetadata,
    "--cell-metadata", $CellMetadata
)

Invoke-CheckedPython (Join-Path $ScoringRoot "qa_visualization.py") @(
    "--public-root", $PublicRoot,
    "--private-root", $PrivateRoot,
    "--output", (Join-Path $PublicRoot "FINAL_VISUALIZATION_QA.json")
)

Write-Output "DIRECT_EXTENSION_390_UNIFIED_SCORING_COMPLETE"
