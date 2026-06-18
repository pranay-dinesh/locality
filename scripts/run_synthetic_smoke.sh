#!/usr/bin/env bash
set -euo pipefail

# Mock-safe smoke path: telemetry, idle workload events, analysis, tests.
tcs doctor
tcs collect --provider mock --duration-sec 5 --interval-sec 1 --db runs/mock.sqlite
tcs workload synthetic --duration-sec 5 --mode idle --db runs/mock_workload.sqlite
tcs analyze --db runs/mock.sqlite --run-id latest --out reports/mock
pytest
