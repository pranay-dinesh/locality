from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_adversary import (
    run_stale_kv_capability_adversary_suite,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_adversary_suite_catches_expected_failures(tmp_path: Path) -> None:
    report = run_stale_kv_capability_adversary_suite(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "adversary-out",
    )
    payload = json.loads(
        (tmp_path / "adversary-out" / "stale_kv_capability_adversary_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["case_count"] == 7
    assert summary["expected_pass_count"] == 1
    assert summary["expected_fail_count"] == 6
    assert summary["observed_pass_count"] == 1
    assert summary["observed_fail_count"] == 6
    assert summary["passed_case_count"] == 7
    assert summary["failed_case_count"] == 0
    assert summary["false_allow_count"] == 0
    assert summary["false_block_count"] == 0
    assert {result["name"] for result in payload["results"]} == {
        "full_contract_control",
        "missing_pre_read_check",
        "denied_read_violation",
        "missing_revocation",
        "read_after_revocation",
        "invalid_write_capability",
        "mutation_between_check_and_read",
    }
    assert (tmp_path / "adversary-out" / "case_proofs" / "full_contract_control").exists()


def test_capability_adversary_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-adversary-suite",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "False Allows" in result.output
    assert (out / "stale_kv_capability_adversary_report.json").exists()
    assert (out / "stale_kv_capability_adversary_results.jsonl").exists()
    assert (out / "generated_traces" / "missing_pre_read_check.jsonl").exists()


def test_capability_adversary_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_capability_adversary_suite(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        [
            report.outputs["json"].read_text(encoding="utf-8"),
            report.outputs["markdown"].read_text(encoding="utf-8"),
            report.outputs["results_jsonl"].read_text(encoding="utf-8"),
            *[
                path.read_text(encoding="utf-8")
                for path in report.generated_trace_dir.rglob("*.jsonl")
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
