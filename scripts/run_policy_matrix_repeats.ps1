param(
    [string]$Python = "python",
    [string]$Config = "configs/experiment.matmul_control_30s.yaml",
    [int]$Repeats = 3,
    [int]$CoolTempC = 45,
    [int]$CoolPollSec = 10,
    [string]$Prefix = "matmul_control_30s_repeat"
)

$ErrorActionPreference = "Stop"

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

$summaryArgs = @()

for ($i = 1; $i -le $Repeats; $i++) {
    Write-Host "=== Repeat ${i} / ${Repeats}: baseline ==="
    Wait-GpuCool
    $baselineDb = "runs/${Prefix}_baseline_${i}.sqlite"
    $baselineReport = "reports/${Prefix}_baseline_${i}"
    $baselineDebtReport = "reports/${Prefix}_baseline_${i}_debt60"
    & $Python -m locality.cli experiment synthetic `
        --config $Config `
        --db $baselineDb `
        --run-name "${Prefix}_baseline_${i}" `
        --out $baselineReport
    & $Python -m locality.cli analyze --db $baselineDb --run-id latest --out $baselineDebtReport --debt-threshold-c 60
    $summaryArgs += "--run"; $summaryArgs += "baseline=${baselineDebtReport}/summary.json"

    Write-Host "=== Repeat ${i} / ${Repeats}: reactive60 ==="
    Wait-GpuCool
    $reactiveDb = "runs/${Prefix}_reactive60_${i}.sqlite"
    $reactiveReport = "reports/${Prefix}_reactive60_${i}"
    $reactiveDebtReport = "reports/${Prefix}_reactive60_${i}_debt60"
    & $Python -m locality.cli experiment controlled-synthetic `
        --config $Config `
        --policy reactive-threshold `
        --policy-config configs/controller.thermal_credit_60_mild.yaml `
        --db $reactiveDb `
        --run-name "${Prefix}_reactive60_${i}" `
        --out $reactiveReport
    & $Python -m locality.cli analyze --db $reactiveDb --run-id latest --out $reactiveDebtReport --debt-threshold-c 60
    $summaryArgs += "--run"; $summaryArgs += "reactive60=${reactiveDebtReport}/summary.json"

    Write-Host "=== Repeat ${i} / ${Repeats}: tc_fast ==="
    Wait-GpuCool
    $tcDb = "runs/${Prefix}_tc_fast_${i}.sqlite"
    $tcReport = "reports/${Prefix}_tc_fast_${i}"
    $tcDebtReport = "reports/${Prefix}_tc_fast_${i}_debt60"
    & $Python -m locality.cli experiment controlled-synthetic `
        --config $Config `
        --policy thermal-credit `
        --policy-config configs/controller.thermal_credit_60_fast.yaml `
        --db $tcDb `
        --run-name "${Prefix}_tc_fast_${i}" `
        --out $tcReport
    & $Python -m locality.cli analyze --db $tcDb --run-id latest --out $tcDebtReport --debt-threshold-c 60
    $summaryArgs += "--run"; $summaryArgs += "tc_fast=${tcDebtReport}/summary.json"

    Write-Host "=== Repeat ${i} / ${Repeats}: tc_guarded ==="
    Wait-GpuCool
    $tcGuardedDb = "runs/${Prefix}_tc_guarded_${i}.sqlite"
    $tcGuardedReport = "reports/${Prefix}_tc_guarded_${i}"
    $tcGuardedDebtReport = "reports/${Prefix}_tc_guarded_${i}_debt60"
    & $Python -m locality.cli experiment controlled-synthetic `
        --config $Config `
        --policy thermal-credit `
        --policy-config configs/controller.thermal_credit_60_guarded.yaml `
        --db $tcGuardedDb `
        --run-name "${Prefix}_tc_guarded_${i}" `
        --out $tcGuardedReport
    & $Python -m locality.cli analyze --db $tcGuardedDb --run-id latest --out $tcGuardedDebtReport --debt-threshold-c 60
    $summaryArgs += "--run"; $summaryArgs += "tc_guarded=${tcGuardedDebtReport}/summary.json"
}

& $Python -m locality.cli compare-runs @summaryArgs --out "reports/${Prefix}_compare"
