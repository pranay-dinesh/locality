param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [int]$Repeats = 2,
    [int]$ExternalRepeatCount = 6,
    [double]$JobDurationSec = 1.5,
    [int]$MatrixSize = 2048,
    [string]$Precision = "fp16",
    [ValidateSet("matmul", "memory")]
    [string]$Mode = "matmul",
    [string]$Plan = "",
    [string]$PlanWorkloadClass = "external-plan",
    [double]$IntervalSec = 0.25,
    [double]$TimeoutSec = 60,
    [double]$DebtThresholdC = 60,
    [int]$CoolTempC = 48,
    [int]$CoolPollSec = 10,
    [int]$WarmupTargetTempC = 0,
    [double]$WarmupDurationSec = 1.0,
    [int]$WarmupMaxCycles = 20,
    [int]$StartTempTargetC = 0,
    [int]$StartTempToleranceC = 1,
    [double]$StartTempWarmupPulseSec = 0.25,
    [double]$StartTempPollSec = 2,
    [int]$StartTempMaxCycles = 90,
    [string]$Prefix = "external_cuda_matmul_duel",
    [string]$ReferencePolicyConfig = "configs/controller.thermal_credit_60_mixed_class_guard_light.yaml",
    [string]$CandidatePolicyConfig = "configs/controller.thermal_credit_60_mixed_class_guard_light.yaml",
    [string]$ReferenceLabel = "reactive60",
    [string]$CandidateLabel = "tc_light",
    [switch]$CandidateFirst,
    [switch]$NoAlternateOrder,
    [switch]$SkipCompleted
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

function Warm-Gpu {
    if ($WarmupTargetTempC -le 0) {
        return
    }

    for ($cycle = 1; $cycle -le $WarmupMaxCycles; $cycle++) {
        $temp = Get-GpuTempC
        Write-Host "GPU warmup temp: $temp C"
        if ($temp -ge $WarmupTargetTempC) {
            return
        }
        Invoke-Python -PythonArgs @(
            ".\scripts\external_cuda_job.py",
            "--mode", $Mode,
            "--duration-sec", "$WarmupDurationSec",
            "--matrix-size", "$MatrixSize",
            "--precision", $Precision
        )
    }

    $finalTemp = Get-GpuTempC
    if ($finalTemp -lt $WarmupTargetTempC) {
        throw "Warmup failed to reach ${WarmupTargetTempC} C after ${WarmupMaxCycles} cycles; final temp ${finalTemp} C"
    }
}

function Invoke-WarmupPulse {
    Invoke-Python -PythonArgs @(
        ".\scripts\external_cuda_job.py",
        "--mode", $Mode,
        "--duration-sec", "$StartTempWarmupPulseSec",
        "--matrix-size", "$MatrixSize",
        "--precision", $Precision
    )
}

function Wait-GpuStartCondition {
    if ($StartTempTargetC -le 0) {
        Wait-GpuCool
        Warm-Gpu
        return
    }

    $lowTempC = $StartTempTargetC - $StartTempToleranceC
    $highTempC = $StartTempTargetC + $StartTempToleranceC
    for ($cycle = 1; $cycle -le $StartTempMaxCycles; $cycle++) {
        $temp = Get-GpuTempC
        Write-Host "GPU start temp: $temp C (target ${StartTempTargetC} +/- ${StartTempToleranceC} C)"
        if (($temp -ge $lowTempC) -and ($temp -le $highTempC)) {
            return
        }
        if ($temp -lt $lowTempC) {
            Invoke-WarmupPulse
        } else {
            Start-Sleep -Seconds $StartTempPollSec
        }
    }

    $finalTemp = Get-GpuTempC
    if (($finalTemp -ge $lowTempC) -and ($finalTemp -le $highTempC)) {
        Write-Host "GPU start temp: $finalTemp C (target ${StartTempTargetC} +/- ${StartTempToleranceC} C)"
        return
    }
    throw "GPU did not reach start band ${lowTempC}-${highTempC} C after ${StartTempMaxCycles} cycles; final temp ${finalTemp} C"
}

function Get-StartGateArgs {
    if ($StartTempTargetC -le 0) {
        return @()
    }

    $warmupCommand = "$Python .\scripts\external_cuda_job.py --mode $Mode --duration-sec $StartTempWarmupPulseSec --matrix-size $MatrixSize --precision $Precision"
    return @(
        "--start-temp-target-c", "$StartTempTargetC",
        "--start-temp-tolerance-c", "$StartTempToleranceC",
        "--start-temp-warmup-command", $warmupCommand,
        "--start-temp-poll-sec", "$StartTempPollSec",
        "--start-temp-max-cycles", "$StartTempMaxCycles",
        "--start-temp-warmup-timeout-sec", "$TimeoutSec"
    )
}

function Test-CompletedRun {
    param(
        [int]$Repeat,
        [string]$Label
    )

    $summary = "reports/${Prefix}_${Label}_${Repeat}/summary.json"
    return $SkipCompleted -and (Test-Path -LiteralPath $summary)
}

function Run-ExternalControlled {
    param(
        [int]$Repeat,
        [string]$Label,
        [string]$Policy,
        [string]$PolicyConfig
    )

    $db = "runs/${Prefix}_${Label}_${Repeat}.sqlite"
    $report = "reports/${Prefix}_${Label}_${Repeat}"
    $summary = "${report}/summary.json"
    if ($SkipCompleted -and (Test-Path -LiteralPath $summary)) {
        Write-Host "Skipping completed ${Label} repeat ${Repeat}: $summary"
        return "${Label}=${summary}"
    }

    $startGateArgs = Get-StartGateArgs
    if ($Plan) {
        $pythonArgs = @(
            "-m", "locality.cli", "experiment", "controlled-external-plan",
            "--plan", $Plan,
            "--policy", $Policy,
            "--policy-config", $PolicyConfig,
            "--workload-class", $PlanWorkloadClass,
            "--provider", "nvidia-smi",
            "--repeat-count", "$ExternalRepeatCount",
            "--interval-sec", "$IntervalSec",
            "--timeout-sec", "$TimeoutSec",
            "--db", $db,
            "--run-name", "${Prefix}_${Label}_${Repeat}",
            "--out", $report,
            "--debt-threshold-c", "$DebtThresholdC"
        ) + $startGateArgs
        Invoke-Python -PythonArgs $pythonArgs
    } else {
        $jobCommand = "$Python .\scripts\external_cuda_job.py --mode $Mode --duration-sec $JobDurationSec --matrix-size $MatrixSize --precision $Precision"
        $pythonArgs = @(
            "-m", "locality.cli", "experiment", "controlled-external",
            "--command", $jobCommand,
            "--policy", $Policy,
            "--policy-config", $PolicyConfig,
            "--workload-class", $Mode,
            "--provider", "nvidia-smi",
            "--repeat-count", "$ExternalRepeatCount",
            "--interval-sec", "$IntervalSec",
            "--timeout-sec", "$TimeoutSec",
            "--db", $db,
            "--run-name", "${Prefix}_${Label}_${Repeat}",
            "--out", $report,
            "--debt-threshold-c", "$DebtThresholdC"
        ) + $startGateArgs
        Invoke-Python -PythonArgs $pythonArgs
    }
    return "${Label}=${summary}"
}

$summaryArgs = @()

function Run-Reference {
    param([int]$Repeat)

    Write-Host "=== Repeat ${Repeat} / ${Repeats}: ${ReferenceLabel} ==="
    if (-not (Test-CompletedRun -Repeat $Repeat -Label $ReferenceLabel)) {
        if ($StartTempTargetC -le 0) {
            Wait-GpuStartCondition
        }
    }
    $script:summaryArgs += "--run"
    $script:summaryArgs += Run-ExternalControlled `
        -Repeat $Repeat `
        -Label $ReferenceLabel `
        -Policy "reactive-threshold" `
        -PolicyConfig $ReferencePolicyConfig
}

function Run-Candidate {
    param([int]$Repeat)

    Write-Host "=== Repeat ${Repeat} / ${Repeats}: ${CandidateLabel} ==="
    if (-not (Test-CompletedRun -Repeat $Repeat -Label $CandidateLabel)) {
        if ($StartTempTargetC -le 0) {
            Wait-GpuStartCondition
        }
    }
    $script:summaryArgs += "--run"
    $script:summaryArgs += Run-ExternalControlled `
        -Repeat $Repeat `
        -Label $CandidateLabel `
        -Policy "thermal-credit" `
        -PolicyConfig $CandidatePolicyConfig
}

for ($i = 1; $i -le $Repeats; $i++) {
    if ($NoAlternateOrder) {
        $candidateFirstThisRepeat = [bool]$CandidateFirst
    } elseif ($CandidateFirst) {
        $candidateFirstThisRepeat = (($i % 2) -eq 1)
    } else {
        $candidateFirstThisRepeat = (($i % 2) -eq 0)
    }

    if ($candidateFirstThisRepeat) {
        Run-Candidate -Repeat $i
        Run-Reference -Repeat $i
    } else {
        Run-Reference -Repeat $i
        Run-Candidate -Repeat $i
    }
}

$compareArgs = @("-m", "locality.cli", "compare-runs") + $summaryArgs + @(
    "--reference-label", $ReferenceLabel,
    "--out", "reports/${Prefix}_compare"
)
Invoke-Python -PythonArgs $compareArgs
