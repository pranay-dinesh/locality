from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from locality.cli import app


def test_demo_writes_policy_pack(tmp_path) -> None:
    out = tmp_path / "demo"

    result = CliRunner().invoke(app, ["demo", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "Locality No-GPU Demo" in result.output
    assert "Recommended policy" in result.output

    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    replay_csv = (out / "replay_results.csv").read_text(encoding="utf-8")
    report = (out / "report.md").read_text(encoding="utf-8")

    assert profile["schema"] == "locality-agent-performance-profile-v1"
    assert profile["workload"]["request_count"] > 0
    assert policy["schema"] == "locality-runtime-policy-pack-v1"
    assert policy["mode"] == "report-only"
    assert policy["routing"]["policy"] == "phase-locality-lease"
    assert "prefix-aware-load-fallback" in replay_csv
    assert "agent-locality-lease" in replay_csv
    assert "# Locality Demo Report" in report
    assert "Checked-In Live Proof" in report


def test_policy_pack_writes_trace_policy_pack(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"

    result = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--lease-ms",
            "500",
            "--min-prefix-tokens",
            "1200",
            "--min-prefix-tokens",
            "1600",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Policy Pack" in result.output
    assert "Recommended policy: phase-locality-lease@250ms/min_prefix=1600" in result.output

    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    replay_csv = (out / "replay_results.csv").read_text(encoding="utf-8")
    report = (out / "report.md").read_text(encoding="utf-8")

    assert profile["schema"] == "locality-agent-performance-profile-v1"
    assert profile["workload"]["kind"] == "sanitized-trace"
    assert policy["schema"] == "locality-runtime-policy-pack-v1"
    assert policy["mode"] == "report-only"
    assert policy["routing"] == {
        "policy": "phase-locality-lease",
        "lease_ms": 250,
        "min_prefix_tokens": 1600,
    }
    assert "prefix-aware-load-fallback" in replay_csv
    assert "agent-locality-lease" in replay_csv
    assert "# Locality Policy Pack Report" in report
    assert "This pack is offline evidence" in report

