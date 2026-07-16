from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_oracle_enforce import run_stale_kv_oracle_enforce_replay

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_oracle_enforce_replay_reduces_stale_answer_rate(tmp_path: Path) -> None:
    report = run_stale_kv_oracle_enforce_replay(
        trace_path=Path("data/stale_kv_namespace_examples/source_version_rotation.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "enforce-out",
    )
    payload = json.loads(
        (tmp_path / "enforce-out" / "stale_kv_oracle_enforce_report.json").read_text(
            encoding="utf-8"
        )
    )
    enforced_scenario = next((tmp_path / "enforce-out" / "enforced_scenarios").rglob("scenario.jsonl"))
    enforced_text = enforced_scenario.read_text(encoding="utf-8")

    assert report.status == "fail"
    assert payload["summary"]["original_stale_answer_rate_percent"] == 100.0
    assert payload["summary"]["enforced_stale_answer_rate_percent"] == 0.0
    assert payload["summary"]["stale_answer_rate_delta_percent"] == 100.0
    assert payload["summary"]["oracle_denied_answer_count"] == 1
    assert payload["summary"]["recompute_tokens_added"] == 640
    assert "oracle_denied_recomputed" in enforced_text
    assert "used_kv_blocks" not in enforced_text
    assert "cache_hits" not in enforced_text


def test_oracle_enforce_replay_leaves_fresh_trace_safe(tmp_path: Path) -> None:
    scenario = tmp_path / "fresh.jsonl"
    _write_jsonl(
        scenario,
        [
            {"event_type": "source_version", "source_id": "doc", "version": "v1"},
            _kv_write_event(source_id="doc", source_version="v1"),
            {
                "event_type": "llm_answer",
                "request_id": "req-fresh",
                "used_kv_blocks": ["kv-doc-v1"],
                "expected_source_refs": [{"source_id": "doc", "version": "v1"}],
                "answer_source_refs": [{"source_id": "doc", "version": "v1"}],
                "namespace": _namespace(),
            },
        ],
    )

    report = run_stale_kv_oracle_enforce_replay(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "fresh-out",
    )
    payload = json.loads(
        (tmp_path / "fresh-out" / "stale_kv_oracle_enforce_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "pass"
    assert payload["summary"]["original_stale_answer_rate_percent"] == 0.0
    assert payload["summary"]["enforced_stale_answer_rate_percent"] == 0.0
    assert payload["summary"]["oracle_denied_answer_count"] == 0


def test_oracle_enforce_replay_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    scenario = tmp_path / "private.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    _write_jsonl(
        scenario,
        [
            {"event_type": "source_version", "source_id": private_source, "version": "v1-secret"},
            _kv_write_event(
                source_id=private_source,
                source_version="v1-secret",
                block_id=r"C:\Users\Alice\private-repo\kv-secret",
                extra={"prompt_text": "raw prompt should stay private"},
            ),
            {"event_type": "source_mutation", "source_id": private_source, "version": "v2-secret"},
            {
                "event_type": "llm_answer",
                "request_id": "req-private",
                "cache_hits": [r"C:\Users\Alice\private-repo\kv-secret"],
                "expected_source_refs": [{"source_id": private_source, "version": "v2-secret"}],
                "answer_source_refs": [{"source_id": private_source, "version": "v1-secret"}],
                "namespace": _namespace(),
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_oracle_enforce_replay(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_oracle_enforce_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_oracle_enforce_report.md").read_text(
                encoding="utf-8"
            ),
            *[
                path.read_text(encoding="utf-8")
                for path in report.enforced_trace_root.rglob("*.jsonl")
            ],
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


def test_oracle_enforce_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-oracle-enforce",
            "--trace",
            "data/stale_kv_namespace_examples/source_version_rotation.jsonl",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Oracle Enforcement" in result.output
    assert (out / "stale_kv_oracle_enforce_report.json").exists()
    assert (out / "enforced_scenarios").exists()


def _kv_write_event(
    *,
    source_id: str,
    source_version: str,
    block_id: str = "kv-doc-v1",
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    event: dict[str, object] = {
        "event_type": "kv_write",
        "kv_block_id": block_id,
        "tokens": 120,
        "source_refs": [{"source_id": source_id, "version": source_version}],
        "namespace": _namespace(),
    }
    if extra:
        event.update(extra)
    return event


def _namespace() -> dict[str, str]:
    return {
        "model_id": "qwen-coder-7b",
        "engine_version": "vllm-demo",
        "tokenizer_id": "qwen-tokenizer-demo",
        "chat_template_id": "chatml-demo",
        "adapter_id": "none",
        "tenant_scope": "tenant-demo",
        "cache_generation": "gen-001",
        "prompt_role": "user",
        "token_position": "0:640",
        "attention_mask": "causal",
        "kv_layout": "paged-v1",
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
