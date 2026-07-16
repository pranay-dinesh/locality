param(
    [string]$Source = "data/agent_trace_examples/joined_context",
    [string]$TelemetryDb = "runs/agent_trace_joined_context_telemetry.sqlite",
    [string]$TelemetryRunId = "agent-trace-joined-context-telemetry",
    [string]$BundleOutDir = "reports/design_partner_import",
    [string]$PacketOutDir = "reports/public_demo_packet"
)

$ErrorActionPreference = "Stop"

$Python = ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

& $Python "scripts/create_public_demo_packet.py" `
    --source $Source `
    --telemetry-db $TelemetryDb `
    --telemetry-run-id $TelemetryRunId `
    --bundle-out-dir $BundleOutDir `
    --packet-out-dir $PacketOutDir
