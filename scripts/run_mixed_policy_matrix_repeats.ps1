param(
    [string]$Python = "python",
    [string]$Config = "configs/experiment.mixed_control_120s.yaml",
    [int]$Repeats = 3,
    [int]$CoolTempC = 45,
    [int]$CoolPollSec = 10,
    [string]$Prefix = "mixed_control_120s_repeat",
    [string]$ReferenceLabel = "reactive60"
)

$ErrorActionPreference = "Stop"

function Invoke-Python {
    param([string[]]$PythonArgs)

    $output = & $Python @PythonArgs 2>&1
    $exitCode = $LASTEXITCODE
    foreach ($line in $output) {
        Write-Host "$line"
    }
    if ($exitCode -ne 0) {
        throw "Command failed with exit code ${exitCode}: $Python $($PythonArgs -join ' ')"
    }
}

function Get-GpuTempC {
    $value = & nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits
    return [int]($value | Select-Object -First 1)
}

function Wait-GpuCool {
    while ($true) {
        $temp = Get-GpuTempC
        Write-Host "GPU temp: $temp C"
        if ($temp -le $CoolTempC) {
            return
        }
        Start-Sleep -Seconds $CoolPollSec
    }
}

function Run-Baseline {
    param([int]$Repeat)

    $db = "runs/${Prefix}_baseline_${Repeat}.sqlite"
    $report = "reports/${Prefix}_baseline_${Repeat}"
    $debtReport = "reports/${Prefix}_baseline_${Repeat}_debt60"
    Invoke-Python -PythonArgs @(
        "-m", "locality.cli", "experiment", "synthetic",
        "--config", $Config,
        "--db", $db,
        "--run-name", "${Prefix}_baseline_${Repeat}",
        "--out", $report
    )
    Invoke-Python -PythonArgs @(
        "-m", "locality.cli", "analyze",
        "--db", $db,
        "--run-id", "latest",
        "--out", $debtReport,
        "--debt-threshold-c", "60"
    )
    return "baseline=${debtReport}/summary.json"
}

function Run-Controlled {
    param(
        [int]$Repeat,
        [string]$Label,
        [string]$PolicyConfig
    )

    $db = "runs/${Prefix}_${Label}_${Repeat}.sqlite"
    $report = "reports/${Prefix}_${Label}_${Repeat}"
    $debtReport = "reports/${Prefix}_${Label}_${Repeat}_debt60"
    $policy = if ($Label -eq "reactive60") { "reactive-threshold" } else { "thermal-credit" }
    Invoke-Python -PythonArgs @(
        "-m", "locality.cli", "experiment", "controlled-synthetic",
        "--config", $Config,
        "--policy", $policy,
        "--policy-config", $PolicyConfig,
        "--db", $db,
        "--run-name", "${Prefix}_${Label}_${Repeat}",
        "--out", $report
    )
    Invoke-Python -PythonArgs @(
        "-m", "locality.cli", "analyze",
        "--db", $db,
        "--run-id", "latest",
        "--out", $debtReport,
        "--debt-threshold-c", "60"
    )
    return "${Label}=${debtReport}/summary.json"
}

$summaryArgs = @()

for ($i = 1; $i -le $Repeats; $i++) {
    Write-Host "=== Repeat ${i} / ${Repeats}: baseline ==="
    Wait-GpuCool
    $summaryArgs += "--run"; $summaryArgs += Run-Baseline -Repeat $i

    Write-Host "=== Repeat ${i} / ${Repeats}: reactive60 ==="
    Wait-GpuCool
    $summaryArgs += "--run"; $summaryArgs += Run-Controlled `
        -Repeat $i `
        -Label "reactive60" `
        -PolicyConfig "configs/controller.thermal_credit_60_mild.yaml"

    Write-Host "=== Repeat ${i} / ${Repeats}: tc_mixed150 ==="
    Wait-GpuCool
    $summaryArgs += "--run"; $summaryArgs += Run-Controlled `
        -Repeat $i `
        -Label "tc_mixed150" `
        -PolicyConfig "configs/controller.thermal_credit_60_mixed_cost.yaml"

    Write-Host "=== Repeat ${i} / ${Repeats}: tc_class_guard ==="
    Wait-GpuCool
    $summaryArgs += "--run"; $summaryArgs += Run-Controlled `
        -Repeat $i `
        -Label "tc_class_guard" `
        -PolicyConfig "configs/controller.thermal_credit_60_mixed_class_guard.yaml"
}

$compareArgs = @("-m", "locality.cli", "compare-runs") + $summaryArgs
if ($ReferenceLabel) {
    $compareArgs += @("--reference-label", $ReferenceLabel)
}
$compareArgs += @("--out", "reports/${Prefix}_compare")
Invoke-Python -PythonArgs $compareArgs
