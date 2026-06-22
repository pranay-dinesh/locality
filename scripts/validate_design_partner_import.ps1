param(
    [Parameter(Mandatory = $true)]
    [string]$Source,
    [string]$OutDir = "reports/design_partner_import",
    [string]$TelemetryDb = "",
    [string]$TelemetryRunId = "latest",
    [string]$CurrentPolicy = "",
    [string]$RiskMode = "balanced",
    [double]$SloMs = 0,
    [switch]$StrictReadiness
)

$ErrorActionPreference = "Stop"

$Tcs = ".venv\Scripts\locality.exe"
if (-not (Test-Path $Tcs)) {
    $Tcs = "locality"
}

if (-not (Test-Path $Source)) {
    throw "Source path does not exist: $Source"
}

$CommonArgs = @(
    "--source", $Source,
    "--risk-mode", $RiskMode
)

if ($CurrentPolicy -ne "") {
    $CommonArgs += @("--current-policy", $CurrentPolicy)
}

if ($SloMs -gt 0) {
    $CommonArgs += @("--slo-ms", [string]$SloMs)
}

if ($StrictReadiness) {
    $CommonArgs += @("--strict-readiness")
}

if ($TelemetryDb -ne "") {
    if (-not (Test-Path $TelemetryDb)) {
        throw "Telemetry DB does not exist: $TelemetryDb"
    }
    $CommonArgs += @("--telemetry-db", $TelemetryDb, "--telemetry-run-id", $TelemetryRunId)
}

Write-Host "Running design-partner import check..."
& $Tcs advisor import-check @CommonArgs --out $OutDir

Write-Host ""
Write-Host "Import validation complete."
$ReportDir = Join-Path $OutDir "advisor_report"
Write-Host "Advisor summary: $(Join-Path $ReportDir "advisor_summary.md")"
Write-Host "Suitability matrix: $(Join-Path $ReportDir "suitability_matrix.csv")"
Write-Host "Evidence bundle: $(Join-Path $OutDir "evidence_bundle.md")"
