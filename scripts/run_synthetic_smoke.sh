#!/usr/bin/env bash
set -euo pipefail

# Mock-safe smoke path: telemetry, idle workload events, analysis, tests.
locality doctor
locality collect --provider mock --duration-sec 5 --interval-sec 1 --db runs/mock.sqlite
locality workload synthetic --duration-sec 5 --mode idle --db runs/mock_workload.sqlite
locality analyze --db runs/mock.sqlite --run-id latest --out reports/mock
pytest
