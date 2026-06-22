param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

& $Python -m locality.cli experiment synthetic `
  --config configs/experiment.matmul_control_30s.yaml

& $Python -m locality.cli analyze `
  --db runs/matmul_control_30s_baseline.sqlite `
  --run-id latest `
  --out reports/matmul_control_30s_baseline_debt60 `
  --debt-threshold-c 60

& $Python -m locality.cli experiment controlled-synthetic `
  --config configs/experiment.matmul_control_30s.yaml `
  --policy reactive-threshold `
  --policy-config configs/controller.thermal_credit_60_mild.yaml `
  --db runs/matmul_control_30s_reactive60.sqlite `
  --run-name matmul_control_30s_reactive60 `
  --out reports/matmul_control_30s_reactive60

& $Python -m locality.cli analyze `
  --db runs/matmul_control_30s_reactive60.sqlite `
  --run-id latest `
  --out reports/matmul_control_30s_reactive60_debt60 `
  --debt-threshold-c 60

& $Python -m locality.cli experiment controlled-synthetic `
  --config configs/experiment.matmul_control_30s.yaml `
  --policy thermal-credit `
  --policy-config configs/controller.thermal_credit_60_fast.yaml `
  --db runs/matmul_control_30s_thermal_credit60_fast.sqlite `
  --run-name matmul_control_30s_thermal_credit60_fast `
  --out reports/matmul_control_30s_thermal_credit60_fast

& $Python -m locality.cli analyze `
  --db runs/matmul_control_30s_thermal_credit60_fast.sqlite `
  --run-id latest `
  --out reports/matmul_control_30s_thermal_credit60_fast_debt60 `
  --debt-threshold-c 60

& $Python -m locality.cli compare-runs `
  --run baseline=reports/matmul_control_30s_baseline_debt60/summary.json `
  --run reactive60=reports/matmul_control_30s_reactive60_debt60/summary.json `
  --run tc_fast=reports/matmul_control_30s_thermal_credit60_fast_debt60/summary.json `
  --out reports/compare_matmul_control_30s_debt60_matrix
