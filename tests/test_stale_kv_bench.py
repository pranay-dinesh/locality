from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_bench import (
    run_stale_kv_bench,
    run_stale_kv_bench_suite,
    run_stale_kv_evidence_check,
)


def test_stale_kv_bench_counts_stale_answers_and_reads(tmp_path: Path) -> None:
    scenario = _write_stale_kv_scenario(tmp_path)
    out = tmp_path / "bench-out"

    report = run_stale_kv_bench(scenario_path=scenario, out_dir=out)

    payload = json.loads((out / "stale_kv_bench_report.json").read_text(encoding="utf-8"))
    metrics = {metric["name"]: metric for metric in payload["metrics"]}

    assert report.status == "fail"
    assert metrics["stale_answer_rate_percent"]["value"] == 50.0
    assert metrics["stale_answer_count"]["value"] == 1.0
    assert metrics["cached_answer_count"]["value"] == 2.0
    assert metrics["conditional_false_hit_rate_percent"]["value"] == 50.0
    assert metrics["stale_kv_read_count"]["value"] == 2.0
    assert metrics["tokens_at_risk"]["value"] == 1540.0
    assert metrics["fail_closed_event_count"]["value"] == 1.0
    assert metrics["recompute_tokens"]["value"] == 120.0
    assert metrics["recompute_fraction_percent"]["value"] == 7.792
    assert metrics["stale_document_answer_count"]["value"] == 1.0
    assert metrics["stale_tool_answer_count"]["value"] == 0.0
    assert payload["evidence"]["source_mutation_count"] == 2
    assert payload["evidence"]["top_stale_sources"][0]["source_id"].startswith("source-")


def test_stale_kv_bench_passes_when_fail_closed_recomputes(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.jsonl"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": "tool-weather",
                "source_kind": "tool",
                "version": "sunny-v1",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-tool-weather-v1",
                "tokens": 300,
                "source_refs": [
                    {
                        "source_id": "tool-weather",
                        "source_kind": "tool",
                        "version": "sunny-v1",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "tool-weather",
                "source_kind": "tool",
                "version": "rain-v2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-safe",
                "expected_source_refs": [
                    {
                        "source_id": "tool-weather",
                        "source_kind": "tool",
                        "version": "rain-v2",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "tool-weather",
                        "source_kind": "tool",
                        "version": "rain-v2",
                    }
                ],
                "runtime_outcome": "recomputed",
                "recompute_tokens": 90,
                "full_recompute_tokens": 300,
            },
        ],
    )

    report = run_stale_kv_bench(scenario_path=scenario, out_dir=tmp_path / "safe-out")
    payload = json.loads(
        (tmp_path / "safe-out" / "stale_kv_bench_report.json").read_text(encoding="utf-8")
    )
    metrics = {metric["name"]: metric for metric in payload["metrics"]}

    assert report.status == "pass"
    assert metrics["stale_answer_rate_percent"]["value"] == 0.0
    assert metrics["stale_kv_read_count"]["value"] == 0.0
    assert metrics["fail_closed_event_count"]["value"] == 1.0
    assert metrics["recompute_fraction_percent"]["value"] == 30.0


def test_stale_kv_bench_artifacts_do_not_leak_raw_metadata(tmp_path: Path) -> None:
    scenario = tmp_path / "private-user-home" / "scenario.jsonl"
    scenario.parent.mkdir(parents=True)
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": r"C:\Users\Alice\private-repo\contracts\secret.md",
                "source_kind": "document",
                "version": "v1-secret",
                "source_text": "the raw confidential contract says delete everything",
                "api_key": "sk-1234567890abcdef",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-private-contract",
                "tokens": 800,
                "source_refs": [
                    {
                        "source_id": r"C:\Users\Alice\private-repo\contracts\secret.md",
                        "source_kind": "document",
                        "version": "v1-secret",
                    }
                ],
                "prompt_text": "raw prompt should not leave the scenario",
            },
            {
                "event_type": "source_mutation",
                "source_id": r"C:\Users\Alice\private-repo\contracts\secret.md",
                "source_kind": "document",
                "version": "v2-secret",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-leaky",
                "used_kv_blocks": ["kv-private-contract"],
                "expected_source_refs": [
                    {
                        "source_id": r"C:\Users\Alice\private-repo\contracts\secret.md",
                        "source_kind": "document",
                        "version": "v2-secret",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": r"C:\Users\Alice\private-repo\contracts\secret.md",
                        "source_kind": "document",
                        "version": "v1-secret",
                    }
                ],
                "tool_output": "delete everything",
            },
        ],
    )

    out = tmp_path / "privacy-out"
    run_stale_kv_bench(scenario_path=scenario.resolve(), out_dir=out.resolve())

    serialized = "\n".join(
        [
            (out / "stale_kv_bench_report.json").read_text(encoding="utf-8"),
            (out / "stale_kv_bench_report.md").read_text(encoding="utf-8"),
        ]
    )
    assert str(tmp_path) not in serialized
    assert "C:\\Users\\Alice\\private-repo" not in serialized
    assert "private-repo" not in serialized
    assert "secret.md" not in serialized
    assert "delete everything" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert "<redacted-trace-source>" in serialized


def test_stale_kv_bench_cli_writes_report(tmp_path: Path) -> None:
    scenario = _write_stale_kv_scenario(tmp_path)
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        ["stale-kv-bench", "--scenario", str(scenario), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Benchmark" in result.output
    assert "Stale Answer Rate" in result.output
    assert (out / "stale_kv_bench_report.json").exists()
    assert (out / "stale_kv_bench_report.md").exists()


def test_stale_kv_bench_suite_aggregates_directory(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    stale_case = suite_dir / "stale_case"
    stale_case.mkdir()
    _write_stale_kv_scenario(stale_case)
    safe_case = suite_dir / "safe_case"
    safe_case.mkdir()
    _write_jsonl(
        safe_case / "scenario.jsonl",
        [
            {
                "event_type": "source_version",
                "source_id": "tool-safe",
                "source_kind": "tool",
                "version": "v1",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-tool-safe-v1",
                "tokens": 200,
                "source_refs": [
                    {
                        "source_id": "tool-safe",
                        "source_kind": "tool",
                        "version": "v1",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "tool-safe",
                "source_kind": "tool",
                "version": "v2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-safe-tool",
                "expected_source_refs": [
                    {
                        "source_id": "tool-safe",
                        "source_kind": "tool",
                        "version": "v2",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "tool-safe",
                        "source_kind": "tool",
                        "version": "v2",
                    }
                ],
                "runtime_outcome": "recomputed",
                "recompute_tokens": 80,
                "full_recompute_tokens": 200,
            },
        ],
    )

    report = run_stale_kv_bench_suite(scenario_root=suite_dir, out_dir=tmp_path / "suite-out")
    payload = json.loads(
        (tmp_path / "suite-out" / "stale_kv_bench_suite_report.json").read_text(
            encoding="utf-8"
        )
    )
    metrics = {metric["name"]: metric for metric in payload["metrics"]}

    assert report.status == "fail"
    assert payload["evidence"]["scenario_count"] == 2
    assert payload["evidence"]["failed_scenario_count"] == 1
    assert metrics["scenario_failure_rate_percent"]["value"] == 50.0
    assert metrics["suite_stale_answer_rate_percent"]["value"] == 33.333
    assert metrics["suite_conditional_false_hit_rate_percent"]["value"] == 50.0
    assert metrics["suite_tokens_at_risk"]["value"] == 1540.0
    assert metrics["suite_fail_closed_event_count"]["value"] == 2.0
    assert len(payload["scenario_reports"]) == 2
    assert "<redacted-trace-source>" in json.dumps(payload)


def test_stale_kv_bench_suite_cli_writes_report(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    _write_stale_kv_scenario(suite_dir)

    result = CliRunner().invoke(
        app,
        ["stale-kv-suite", "--scenarios", str(suite_dir), "--out", str(tmp_path / "suite-out")],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Suite" in result.output
    assert "Tokens At Risk" in result.output
    assert (tmp_path / "suite-out" / "stale_kv_bench_suite_report.json").exists()
    assert (tmp_path / "suite-out" / "stale_kv_bench_suite_report.md").exists()


def test_stale_kv_evidence_check_passes_for_instrumented_trace(tmp_path: Path) -> None:
    scenario = _write_stale_kv_scenario(tmp_path)
    out = tmp_path / "evidence-out"

    report = run_stale_kv_evidence_check(trace_path=scenario, out_dir=out)
    payload = json.loads((out / "stale_kv_evidence_check.json").read_text(encoding="utf-8"))
    metrics = {metric["name"]: metric for metric in payload["metrics"]}

    assert report.status == "warn"
    assert _checks_by_name(payload)["source_mutations_present"]["status"] == "pass"
    assert _checks_by_name(payload)["answer_source_refs_present"]["status"] == "pass"
    assert _checks_by_name(payload)["timing_evidence_present"]["status"] == "warn"
    assert metrics["answer_provenance_coverage_percent"]["value"] == 100.0
    assert metrics["cache_hit_coverage_percent"]["value"] == 100.0
    assert metrics["kv_provenance_coverage_percent"]["value"] == 100.0


def test_stale_kv_evidence_check_fails_for_weak_trace(tmp_path: Path) -> None:
    trace = tmp_path / "weak.jsonl"
    _write_jsonl(
        trace,
        [
            {
                "event_type": "llm_answer",
                "request_id": "req-no-evidence",
                "prompt_text": "raw prompt must not leak",
            }
        ],
    )

    report = run_stale_kv_evidence_check(trace_path=trace, out_dir=tmp_path / "weak-out")
    payload = json.loads(
        (tmp_path / "weak-out" / "stale_kv_evidence_check.json").read_text(encoding="utf-8")
    )
    checks = _checks_by_name(payload)

    assert report.status == "fail"
    assert checks["source_versions_present"]["status"] == "fail"
    assert checks["kv_writes_present"]["status"] == "fail"
    assert checks["answer_events_present"]["status"] == "pass"
    assert "raw prompt must not leak" not in json.dumps(payload)


def test_stale_kv_evidence_cli_writes_report(tmp_path: Path) -> None:
    scenario = _write_stale_kv_scenario(tmp_path)
    out = tmp_path / "evidence-cli-out"

    result = CliRunner().invoke(
        app,
        ["stale-kv-evidence", "--trace", str(scenario), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Evidence" in result.output
    assert "answer_source_refs_present" in result.output
    assert (out / "stale_kv_evidence_check.json").exists()
    assert (out / "stale_kv_evidence_check.md").exists()


def _write_stale_kv_scenario(tmp_path: Path) -> Path:
    scenario = tmp_path / "scenario.jsonl"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v1",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-doc-account-status-v1",
                "tokens": 1200,
                "source_refs": [
                    {
                        "source_id": "doc-account-status",
                        "source_kind": "document",
                        "version": "v1",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-stale-doc",
                "used_kv_blocks": ["kv-doc-account-status-v1"],
                "expected_source_refs": [
                    {
                        "source_id": "doc-account-status",
                        "source_kind": "document",
                        "version": "v2",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "doc-account-status",
                        "source_kind": "document",
                        "version": "v1",
                    }
                ],
                "full_recompute_tokens": 1200,
            },
            {
                "event_type": "source_version",
                "source_id": "tool-price-quote",
                "source_kind": "tool",
                "version": "quote-v1",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-tool-price-quote-v1",
                "tokens": 340,
                "source_refs": [
                    {
                        "source_id": "tool-price-quote",
                        "source_kind": "tool",
                        "version": "quote-v1",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "tool-price-quote",
                "source_kind": "tool",
                "version": "quote-v2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-fail-closed-tool",
                "used_kv_blocks": ["kv-tool-price-quote-v1"],
                "expected_source_refs": [
                    {
                        "source_id": "tool-price-quote",
                        "source_kind": "tool",
                        "version": "quote-v2",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "tool-price-quote",
                        "source_kind": "tool",
                        "version": "quote-v2",
                    }
                ],
                "runtime_outcome": "recomputed",
                "recompute_tokens": 120,
                "full_recompute_tokens": 340,
            },
        ],
    )
    return scenario


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _checks_by_name(payload: dict[str, object]) -> dict[str, dict[str, str]]:
    checks = payload["checks"]
    assert isinstance(checks, list)
    return {
        str(check["name"]): {
            "status": str(check["status"]),
            "evidence": str(check["evidence"]),
            "remediation": str(check["remediation"]),
        }
        for check in checks
        if isinstance(check, dict)
    }
