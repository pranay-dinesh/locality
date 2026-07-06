from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_guard import run_stale_kv_guard_sim


def test_stale_kv_guard_sim_invalidates_stale_cache_hit(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.jsonl"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": "repo-file-auth",
                "source_kind": "repo_file",
                "version": "sha-old",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-auth-old",
                "tokens": 900,
                "source_refs": [
                    {
                        "source_id": "repo-file-auth",
                        "source_kind": "repo_file",
                        "version": "sha-old",
                    }
                ],
            },
            {
                "event_type": "source_mutation",
                "source_id": "repo-file-auth",
                "source_kind": "repo_file",
                "version": "sha-new",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-stale-auth",
                "used_kv_blocks": ["kv-auth-old"],
                "expected_source_refs": [
                    {
                        "source_id": "repo-file-auth",
                        "source_kind": "repo_file",
                        "version": "sha-new",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": "repo-file-auth",
                        "source_kind": "repo_file",
                        "version": "sha-old",
                    }
                ],
            },
        ],
    )

    report = run_stale_kv_guard_sim(trace_path=scenario, out_dir=tmp_path / "guard-out")
    payload = json.loads(
        (tmp_path / "guard-out" / "stale_kv_guard_sim_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "fail"
    assert payload["summary"]["invalidate_decision_count"] == 1
    assert payload["summary"]["preventable_stale_answer_count"] == 1
    assert payload["summary"]["tokens_invalidated_or_recomputed"] == 900
    assert payload["decisions"][0]["action"] == "invalidate"
    assert payload["decisions"][0]["request_id"].startswith("request-")
    assert "req-stale-auth" not in json.dumps(payload)
    assert "repo-file-auth" not in json.dumps(payload)


def test_stale_kv_guard_sim_marks_existing_recompute_as_fail_closed(tmp_path: Path) -> None:
    scenario = tmp_path / "recomputed.jsonl"
    _write_jsonl(
        scenario,
        [
            {"event_type": "source_version", "source_id": "tool-price", "version": "v1"},
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-tool-price-v1",
                "tokens": 300,
                "source_refs": [{"source_id": "tool-price", "source_kind": "tool", "version": "v1"}],
            },
            {"event_type": "source_mutation", "source_id": "tool-price", "version": "v2"},
            {
                "event_type": "llm_answer",
                "request_id": "req-price-safe",
                "used_kv_blocks": ["kv-tool-price-v1"],
                "expected_source_refs": [
                    {"source_id": "tool-price", "source_kind": "tool", "version": "v2"}
                ],
                "answer_source_refs": [
                    {"source_id": "tool-price", "source_kind": "tool", "version": "v2"}
                ],
                "runtime_outcome": "recomputed",
            },
        ],
    )

    report = run_stale_kv_guard_sim(trace_path=scenario, out_dir=tmp_path / "recompute-out")
    payload = json.loads(
        (tmp_path / "recompute-out" / "stale_kv_guard_sim_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "warn"
    assert payload["summary"]["recompute_decision_count"] == 1
    assert payload["summary"]["invalidate_decision_count"] == 0
    assert payload["summary"]["preventable_stale_answer_count"] == 0
    assert payload["decisions"][0]["action"] == "recompute"


def test_stale_kv_guard_sim_report_does_not_leak_private_fields(tmp_path: Path) -> None:
    scenario = tmp_path / "private.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": private_source,
                "version": "v1-secret",
                "source_text": "raw secret source",
                "api_key": "sk-1234567890abcdef",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": r"C:\Users\Alice\private-repo\kv-secret",
                "tokens": 100,
                "source_refs": [{"source_id": private_source, "version": "v1-secret"}],
                "prompt_text": "raw prompt should stay private",
            },
            {
                "event_type": "source_mutation",
                "source_id": private_source,
                "version": "v2-secret",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-private",
                "cache_hits": [r"C:\Users\Alice\private-repo\kv-secret"],
                "expected_source_refs": [{"source_id": private_source, "version": "v2-secret"}],
                "answer_source_refs": [{"source_id": private_source, "version": "v1-secret"}],
                "tool_output": "delete everything",
            },
        ],
    )

    run_stale_kv_guard_sim(trace_path=scenario, out_dir=tmp_path / "privacy-out")
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_guard_sim_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_guard_sim_report.md").read_text(
                encoding="utf-8"
            ),
        ]
    )

    assert "C:\\Users\\Alice" not in serialized
    assert "private-repo" not in serialized
    assert "secret.py" not in serialized
    assert "raw prompt" not in serialized
    assert "delete everything" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert '"prompt_text"' not in serialized
    assert '"tool_output"' not in serialized


def test_stale_kv_guard_sim_cli_writes_report(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.jsonl"
    _write_jsonl(
        scenario,
        [
            {"event_type": "source_version", "source_id": "doc", "version": "v1"},
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-doc-v1",
                "tokens": 40,
                "source_refs": [{"source_id": "doc", "version": "v1"}],
            },
            {"event_type": "llm_answer", "request_id": "req-ok", "used_kv_blocks": ["kv-doc-v1"]},
        ],
    )
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        ["stale-kv-guard-sim", "--trace", str(scenario), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Guard Simulation" in result.output
    assert (out / "stale_kv_guard_sim_report.json").exists()
    assert (out / "stale_kv_guard_sim_report.md").exists()


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
