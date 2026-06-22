$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = ".\.venv\Scripts\python.exe"
$Config = "configs\experiment.llm_serving_overnight.yaml"
$OutDir = "reports\llm_serving_overnight"
$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$LogPath = Join-Path $OutDir "overnight-$Timestamp.log"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "Running LLM-serving overnight matrix..."
Write-Host "Config: $Config"
Write-Host "Log: $LogPath"

& $Python -m locality.cli experiment llm-serving-matrix --config $Config 2>&1 |
    Tee-Object -FilePath $LogPath

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

@'
import json
from pathlib import Path

summary_path = Path("reports/llm_serving_overnight/matrix_summary.json")
if not summary_path.exists():
    raise SystemExit(f"Missing summary: {summary_path}")

summary = json.loads(summary_path.read_text(encoding="utf-8"))
overall = summary["overall"]
print()
print("Final verdict:", overall["verdict"])
print("Reason:", overall["reason"])
print("Scenarios:", overall["scenario_count"])
print("Support rate:", f"{overall['support_rate']:.3f}")
print("Hard-baseline win rate:", f"{overall['hard_baseline_win_rate']:.3f}")
print()
print("Policy averages:")
for row in summary["aggregate"]:
    print(
        row["policy_name"],
        "goodput=", f"{row['goodput_requests_per_sec_mean']:.3f}",
        "debt=", f"{row['thermal_debt_c_s_mean']:.3f}",
        "p95=", f"{row['p95_latency_ms_mean']:.3f}",
        "avg_prefill_chunk=", f"{row['avg_prefill_chunk_tokens_mean'] or 0.0:.3f}",
        "avg_decode_batch=", f"{row['avg_decode_batch_size_mean'] or 0.0:.3f}",
    )
'@ | & $Python -
