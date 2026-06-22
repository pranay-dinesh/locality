param(
    [string]$OutDir = "reports/advisor_joined_context_example",
    [string]$TelemetryDb = "runs/agent_trace_joined_context_telemetry.sqlite",
    [string]$TelemetryRunId = "latest"
)

$ErrorActionPreference = "Stop"

$Python = ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$Tcs = ".venv\Scripts\locality.exe"
if (-not (Test-Path $Tcs)) {
    $Tcs = "locality"
}

$GeneratedRunId = "agent-trace-joined-context-telemetry"
if ($TelemetryRunId -ne "latest") {
    $GeneratedRunId = $TelemetryRunId
}

Write-Host "Creating joined-context telemetry DB..."
& $Python "scripts/create_joined_context_telemetry_db.py" `
    --out-db $TelemetryDb `
    --run-id $GeneratedRunId

Write-Host "Generating agent-aware advisor report..."
& $Tcs advisor report `
    --source "data/agent_trace_examples/joined_context" `
    --telemetry-db $TelemetryDb `
    --telemetry-run-id $TelemetryRunId `
    --out $OutDir

Write-Host ""
Write-Host "Demo complete."
$SummaryPath = Join-Path $OutDir "advisor_summary.md"
$MatrixPath = Join-Path $OutDir "suitability_matrix.csv"
Write-Host "Advisor summary: $SummaryPath"
Write-Host "Suitability matrix: $MatrixPath"
