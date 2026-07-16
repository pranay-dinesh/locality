from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_native import run_stale_kv_native_merge

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_stale_kv_native_merge_upgrades_answer_with_direct_cache_hit(
    tmp_path: Path,
) -> None:
    scenario = _write_native_merge_scenario(tmp_path)
    native_events = tmp_path / "native_events.jsonl"
    _write_jsonl(
        native_events,
        [
            {
                "event_type": "kv_store",
                "request_id": "req-warm",
                "kv_block_id": "kv-doc-v1",
                "tokens": 500,
                "runtime": "vllm",
                "source_refs": [
                    {
                        "source_id": "doc-account-status",
                        "source_kind": "document",
                        "version": "v1",
                    }
                ],
            },
            {
                "event_type": "kv_hit",
                "request_id": "req-stale",
                "kv_block_id": "kv-doc-v1",
                "matched_tokens": 500,
                "runtime": "vllm",
            },
        ],
    )

    report = run_stale_kv_native_merge(
        scenarios_path=scenario,
        native_events_path=native_events,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "native-out",
    )
    payload = json.loads(
        (tmp_path / "native-out" / "stale_kv_native_merge_report.json").read_text(
            encoding="utf-8"
        )
    )
    merged_text = report.stats.merged_scenario_paths[0].read_text(encoding="utf-8")

    assert report.status == "fail"
    assert payload["summary"]["native_hit_count"] == 1
    assert payload["summary"]["native_store_count"] == 1
    assert payload["summary"]["upgraded_answer_count"] == 1
    assert payload["summary"]["direct_cache_hit_count"] == 1
    assert payload["evidence"]["workflow_decision"] == "prototype_fail_closed_runtime_contract"
    assert "direct_runtime_cache_event" in merged_text
    assert "native_cache_hit" in merged_text
    assert "kv-doc-v1" not in merged_text
    assert "doc-account-status" not in merged_text


def test_stale_kv_native_merge_artifacts_do_not_leak_runtime_private_fields(
    tmp_path: Path,
) -> None:
    scenario = tmp_path / "private_scenario.jsonl"
    private_source = r"C:\Users\Alice\private-repo\contracts\secret.md"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": private_source,
                "source_kind": "document",
                "version": "v1-secret",
                "source_text": "raw confidential context",
            },
            {
                "event_type": "source_mutation",
                "source_id": private_source,
                "source_kind": "document",
                "version": "v2-secret",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-private",
                "expected_source_refs": [
                    {
                        "source_id": private_source,
                        "source_kind": "document",
                        "version": "v2-secret",
                    }
                ],
                "answer_source_refs": [
                    {
                        "source_id": private_source,
                        "source_kind": "document",
                        "version": "v1-secret",
                    }
                ],
                "prompt_text": "raw prompt should not be copied",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )
    native_events = tmp_path / "native_private.jsonl"
    _write_jsonl(
        native_events,
        [
            {
                "event_type": "kv_store",
                "request_id": "req-warm-private",
                "kv_block_id": r"C:\Users\Alice\private-repo\kv-doc-v1",
                "tokens": 700,
                "source_refs": [
                    {
                        "source_id": private_source,
                        "source_kind": "document",
                        "version": "v1-secret",
                    }
                ],
                "messages": [{"role": "user", "content": "raw text"}],
                "authorization": "Bearer sk-1234567890abcdef",
            },
            {
                "event_type": "kv_hit",
                "request_id": "req-private",
                "kv_block_id": r"C:\Users\Alice\private-repo\kv-doc-v1",
                "completion_text": "raw completion",
            },
        ],
    )

    report = run_stale_kv_native_merge(
        scenarios_path=scenario,
        native_events_path=native_events,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_native_merge_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_native_merge_report.md").read_text(
                encoding="utf-8"
            ),
            report.stats.merged_scenario_paths[0].read_text(encoding="utf-8"),
        ]
    )

    assert "C:\\Users\\Alice" not in serialized
    assert "private-repo" not in serialized
    assert "secret.md" not in serialized
    assert "raw prompt" not in serialized
    assert "raw completion" not in serialized
    assert "delete everything" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert '"prompt_text"' not in serialized
    assert '"messages"' not in serialized
    assert report.stats.upgraded_answer_count == 1


def test_stale_kv_native_merge_cli_writes_report(tmp_path: Path) -> None:
    scenario = _write_native_merge_scenario(tmp_path)
    native_events = tmp_path / "native_events.jsonl"
    _write_jsonl(
        native_events,
        [
            {
                "event_type": "kv_store",
                "request_id": "req-warm",
                "kv_block_id": "kv-doc-v1",
                "tokens": 500,
                "source_refs": [
                    {
                        "source_id": "doc-account-status",
                        "source_kind": "document",
                        "version": "v1",
                    }
                ],
            },
            {"event_type": "kv_hit", "request_id": "req-stale", "kv_block_id": "kv-doc-v1"},
        ],
    )
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-native-merge",
            "--scenarios",
            str(scenario),
            "--native-events",
            str(native_events),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Native Cache Merge" in result.output
    assert (out / "stale_kv_native_merge_report.json").exists()
    assert (out / "workflow" / "stale_kv_workflow_report.json").exists()


def _write_native_merge_scenario(tmp_path: Path) -> Path:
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
                "event_type": "source_mutation",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v2",
            },
            {
                "event_type": "llm_answer",
                "request_id": "req-stale",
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
                "full_recompute_tokens": 500,
                "ttft_ms": 64.0,
            },
        ],
    )
    return scenario


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
