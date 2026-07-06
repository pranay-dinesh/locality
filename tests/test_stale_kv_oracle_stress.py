from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_oracle_stress import run_stale_kv_oracle_stress

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_oracle_stress_passes_generated_suite(tmp_path: Path) -> None:
    report = run_stale_kv_oracle_stress(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "stress-out",
        cases=8,
    )
    payload = json.loads(
        (tmp_path / "stress-out" / "stale_kv_oracle_stress_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "pass"
    assert payload["summary"]["scenario_count"] == 8
    assert payload["summary"]["stale_case_count"] == 4
    assert payload["summary"]["fresh_case_count"] == 4
    assert payload["summary"]["expected_denied_answer_count"] == 4
    assert payload["summary"]["oracle_denied_answer_count"] == 4
    assert payload["summary"]["missed_stale_denial_count"] == 0
    assert payload["summary"]["false_positive_denial_count"] == 0
    assert payload["summary"]["original_stale_answer_rate_percent"] == 50.0
    assert payload["summary"]["enforced_stale_answer_rate_percent"] == 0.0
    assert (tmp_path / "stress-out" / "enforcement_replay").exists()
    assert report.generated_scenario_root.exists()


def test_oracle_stress_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-oracle-stress",
            "--cases",
            "6",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Oracle Stress" in result.output
    assert (out / "stale_kv_oracle_stress_report.json").exists()
    assert (out / "stale_kv_oracle_stress_report.md").exists()
    assert (out / "generated_scenarios" / "cases_0006").exists()


def test_oracle_stress_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_oracle_stress(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
        cases=4,
    )
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_oracle_stress_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_oracle_stress_report.md").read_text(
                encoding="utf-8"
            ),
            *[
                path.read_text(encoding="utf-8")
                for path in report.generated_scenario_root.rglob("*.jsonl")
            ],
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
