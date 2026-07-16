from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_workflow import run_stale_kv_workflow

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_stale_kv_workflow_produces_decision_packet(tmp_path: Path) -> None:
    scenarios = _write_contract_ready_suite(tmp_path)

    report = run_stale_kv_workflow(
        scenarios_path=scenarios,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "workflow-out",
    )
    payload = json.loads(
        (tmp_path / "workflow-out" / "stale_kv_workflow_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "fail"
    assert payload["evidence"]["evidence_status"] == "pass"
    assert payload["evidence"]["contract_status"] == "pass"
    assert payload["evidence"]["suite_status"] == "fail"
    assert payload["decision"]["action"] == "prototype_fail_closed_runtime_contract"
    assert payload["suite_metrics"]["suite_stale_answer_rate_percent"]["value"] == 50.0
    assert payload["suite_metrics"]["suite_conditional_false_hit_rate_percent"]["value"] == 100.0
    assert (tmp_path / "workflow-out" / "evidence" / "stale_kv_evidence_check.json").exists()
    assert (
        tmp_path
        / "workflow-out"
        / "contract"
        / "stale_kv_freshness_contract_check.json"
    ).exists()
    assert (tmp_path / "workflow-out" / "suite" / "stale_kv_bench_suite_report.json").exists()


def test_stale_kv_workflow_cli_writes_report(tmp_path: Path) -> None:
    scenarios = _write_contract_ready_suite(tmp_path)
    out = tmp_path / "workflow-cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-workflow",
            "--scenarios",
            str(scenarios),
            "--contract",
            str(DEFAULT_CONTRACT),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Workflow" in result.output
    assert (out / "stale_kv_workflow_report.json").exists()
    assert (out / "stale_kv_workflow_report.md").exists()
    payload = json.loads((out / "stale_kv_workflow_report.json").read_text(encoding="utf-8"))
    assert payload["decision"]["action"] == "prototype_fail_closed_runtime_contract"


def test_stale_kv_workflow_report_does_not_leak_raw_payloads(tmp_path: Path) -> None:
    scenarios = _write_contract_ready_suite(tmp_path)
    out = tmp_path / "workflow-privacy-out"

    run_stale_kv_workflow(
        scenarios_path=scenarios.resolve(),
        contract_path=DEFAULT_CONTRACT,
        out_dir=out.resolve(),
    )
    serialized = "\n".join(
        [
            (out / "stale_kv_workflow_report.json").read_text(encoding="utf-8"),
            (out / "stale_kv_workflow_report.md").read_text(encoding="utf-8"),
        ]
    )

    assert str(tmp_path) not in serialized
    assert "raw prompt should stay inside trace" not in serialized
    assert "<redacted-trace-source>" in serialized


def _write_contract_ready_suite(tmp_path: Path) -> Path:
    suite = tmp_path / "contract-ready-suite"
    stale_case = suite / "stale"
    safe_case = suite / "safe"
    stale_case.mkdir(parents=True)
    safe_case.mkdir(parents=True)
    _write_jsonl(
        stale_case / "scenario.jsonl",
        [
            {
                "event_type": "source_version",
                "source_id": "repo-file-routing",
                "source_kind": "repo_file",
                "version": "old",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-repo-file-routing-old",
                "tokens": 1000,
                "source_refs": [
                    {
                        "source_id": "repo-file-routing",
                        "source_kind": "repo_file",
                        "version": "old",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "repo-file-routing",
                "source_kind": "repo_file",
                "version": "new",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-stale",
                "used_kv_blocks": ["kv-repo-file-routing-old"],
                "expected_source_refs": [
                    {
                        "source_id": "repo-file-routing",
                        "source_kind": "repo_file",
                        "version": "new",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "repo-file-routing",
                        "source_kind": "repo_file",
                        "version": "old",
                    }
                ],
                "full_recompute_tokens": 1000,
                "ttft_ms": 91.0,
                "prefill_ms": 80.0,
                "prompt_text": "raw prompt should stay inside trace",
            },
        ],
    )
    _write_jsonl(
        safe_case / "scenario.jsonl",
        [
            {
                "event_type": "source_version",
                "source_id": "tool-unit-test",
                "source_kind": "tool",
                "version": "run-1",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-tool-unit-test-run-1",
                "tokens": 300,
                "source_refs": [
                    {
                        "source_id": "tool-unit-test",
                        "source_kind": "tool",
                        "version": "run-1",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "tool-unit-test",
                "source_kind": "tool",
                "version": "run-2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-safe",
                "expected_source_refs": [
                    {
                        "source_id": "tool-unit-test",
                        "source_kind": "tool",
                        "version": "run-2",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "tool-unit-test",
                        "source_kind": "tool",
                        "version": "run-2",
                    }
                ],
                "runtime_outcome": "recomputed",
                "recompute_tokens": 120,
                "full_recompute_tokens": 300,
                "ttft_ms": 36.0,
                "prefill_ms": 25.0,
            },
        ],
    )
    return suite


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
