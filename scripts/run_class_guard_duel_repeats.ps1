param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Config = "configs/experiment.mixed_control_120s.yaml",
    [int]$Repeats = 5,
    [int]$CoolTempC = 45,
    [int]$CoolPollSec = 10,
    [string]$Prefix = "mixed_class_guard_duel",
    [string]$ReferencePolicyConfig = "configs/controller.thermal_credit_60_mild.yaml",
    [string]$CandidatePolicyConfig = "configs/controller.thermal_credit_60_mixed_class_guard.yaml",
    [switch]$SkipCompleted,
    [switch]$CandidateFirst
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

function Run-Controlled {
    param(
        [int]$Repeat,
        [string]$Label,
        [string]$Policy,
        [string]$PolicyConfig
    )

    $db = "runs/${Prefix}_${Label}_${Repeat}.sqlite"
    $report = "reports/${Prefix}_${Label}_${Repeat}"
    $debtReport = "reports/${Prefix}_${Label}_${Repeat}_debt60"
    $summary = "${debtReport}/summary.json"
    if ($SkipCompleted -and (Test-Path -LiteralPath $summary)) {
        Write-Host "Skipping completed ${Label} repeat ${Repeat}: $summary"
        return "${Label}=${summary}"
    }
    Invoke-Python -PythonArgs @(
        "-m", "locality.cli", "experiment", "controlled-synthetic",
        "--config", $Config,
        "--policy", $Policy,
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
    return "${Label}=${summary}"
}

$summaryArgs = @()

function Run-Reactive {
    param([int]$Repeat)

    Write-Host "=== Repeat ${Repeat} / ${Repeats}: reactive60 ==="
    Wait-GpuCool
    $script:summaryArgs += "--run"
    $script:summaryArgs += Run-Controlled `
        -Repeat $Repeat `
        -Label "reactive60" `
        -Policy "reactive-threshold" `
        -PolicyConfig $ReferencePolicyConfig
}

function Run-Candidate {
    param([int]$Repeat)

    Write-Host "=== Repeat ${Repeat} / ${Repeats}: tc_class_guard ==="
    Wait-GpuCool
    $script:summaryArgs += "--run"
    $script:summaryArgs += Run-Controlled `
        -Repeat $Repeat `
        -Label "tc_class_guard" `
        -Policy "thermal-credit" `
        -PolicyConfig $CandidatePolicyConfig
}

for ($i = 1; $i -le $Repeats; $i++) {
    if ($CandidateFirst) {
        Run-Candidate -Repeat $i
        Run-Reactive -Repeat $i
    } else {
        Run-Reactive -Repeat $i
        Run-Candidate -Repeat $i
    }
}

$compareArgs = @("-m", "locality.cli", "compare-runs") + $summaryArgs + @(
    "--reference-label", "reactive60",
    "--out", "reports/${Prefix}_compare"
)
Invoke-Python -PythonArgs $compareArgs
