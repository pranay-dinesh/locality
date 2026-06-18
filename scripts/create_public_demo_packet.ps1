param(
    [string]$Source = "data/agent_trace_examples/joined_context",
    [string]$TelemetryDb = "runs/agent_trace_joined_context_telemetry.sqlite",
    [string]$TelemetryRunId = "latest",
    [string]$BundleOutDir = "reports/design_partner_import",
    [string]$PacketOutDir = "reports/public_demo_packet"
)

$ErrorActionPreference = "Stop"

$Python = ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

Write-Host "Creating joined-context telemetry DB..."
& $Python "scripts/create_joined_context_telemetry_db.py" `
    --out-db $TelemetryDb `
    --run-id "agent-trace-joined-context-telemetry"

Write-Host "Generating strict design-partner evidence bundle..."
powershell -ExecutionPolicy Bypass -File "scripts/validate_design_partner_import.ps1" `
    -Source $Source `
    -TelemetryDb $TelemetryDb `
    -TelemetryRunId $TelemetryRunId `
    -OutDir $BundleOutDir `
    -StrictReadiness

$BundlePath = Join-Path $BundleOutDir "evidence_bundle.json"

Write-Host "Generating public demo packet..."
& $Python "scripts/generate_public_demo_packet.py" `
    --bundle $BundlePath `
    --out $PacketOutDir

Write-Host "Rendering public demo PNG cards..."
& $Python "scripts/render_public_demo_assets.py" `
    --packet-dir $PacketOutDir

Write-Host "Checking public posting readiness..."
& $Python "scripts/check_public_readiness.py" `
    --packet-dir $PacketOutDir `
    --repo-root "."

Write-Host ""
Write-Host "Public demo packet complete."
Write-Host "Packet: $(Join-Path $PacketOutDir "public_demo_packet.md")"
Write-Host "LinkedIn draft: $(Join-Path $PacketOutDir "linkedin_post_draft.md")"
Write-Host "Tables: $(Join-Path $PacketOutDir "tables")"
Write-Host "Assets: $(Join-Path $PacketOutDir "assets")"
Write-Host "Readiness: $(Join-Path $PacketOutDir "public_readiness_check.md")"
