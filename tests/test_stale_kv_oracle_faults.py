from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_oracle_faults import run_stale_kv_oracle_fault_injection

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_oracle_fault_injection_passes_contract(tmp_path: Path) -> None:
    report = run_stale_kv_oracle_fault_injection(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "faults-out",
    )
    payload = json.loads(
        (
            tmp_path
            / "faults-out"
            / "stale_kv_oracle_fault_injection_report.json"
        ).read_text(encoding="utf-8")
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["case_count"] == 27
    assert summary["allow_control_case_count"] == 1
    assert summary["source_version_fault_count"] == 1
    assert summary["namespace_drift_case_count"] == 11
    assert summary["missing_namespace_case_count"] == 11
    assert summary["incomplete_request_case_count"] == 3
    assert summary["failed_case_count"] == 0
    assert summary["correct_action_count"] == summary["case_count"]
    assert summary["correct_enforcement_count"] == summary["case_count"]
    assert summary["diagnostic_match_count"] == summary["case_count"]


def test_oracle_fault_injection_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-oracle-faults",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Fault Cases" in result.output
    assert (out / "stale_kv_oracle_fault_injection_report.json").exists()
    assert (out / "stale_kv_oracle_fault_injection_report.md").exists()
    assert (out / "stale_kv_oracle_fault_requests.jsonl").exists()


def test_oracle_fault_injection_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_oracle_fault_injection(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_oracle_fault_injection_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_oracle_fault_injection_report.md").read_text(
                encoding="utf-8"
            ),
            report.outputs["requests_jsonl"].read_text(encoding="utf-8"),
        ]
    )

    assert "C:\\Users\\" not in serialized
    assert "private-repo" not in serialized
    assert "secret.py" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    for forbidden_key in (
        "prompt",
        "prompt_text",
        "completion",
        "source_text",
        "tool_output",
        "raw_text",
        "messages",
    ):
        assert f'"{forbidden_key}"' not in serialized
