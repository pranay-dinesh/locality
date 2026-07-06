from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_namespace import run_stale_kv_namespace_audit

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_namespace_audit_denies_stale_hit_when_source_version_rotates(
    tmp_path: Path,
) -> None:
    scenario = tmp_path / "rotation.jsonl"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v1",
            },
            _kv_write_event(source_version="v1"),
            {
                "event_type": "source_mutation",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v2",
            },
            _answer_event(expected_version="v2", observed_version="v1"),
        ],
    )

    report = run_stale_kv_namespace_audit(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "namespace-out",
    )
    payload = json.loads(
        (tmp_path / "namespace-out" / "stale_kv_namespace_audit_report.json").read_text(
            encoding="utf-8"
        )
    )
    decision = payload["decisions"][0]

    assert report.status == "fail"
    assert payload["summary"]["deny_reuse_count"] == 1
    assert payload["summary"]["namespace_rotation_count"] == 1
    assert payload["summary"]["stale_hit_denied_count"] == 1
    assert payload["summary"]["tokens_denied"] == 640
    assert decision["action"] == "deny_reuse"
    assert decision["stored_namespace_key"].startswith("nsd-")
    assert decision["stored_namespace_key"] != decision["expected_namespace_key"]
    assert "source_version" in decision["mismatch_fields"]
    serialized = json.dumps(payload)
    assert "doc-account-status" not in serialized
    assert "req-stale-doc" not in serialized
    assert "qwen-coder-7b" not in serialized


def test_namespace_audit_allows_complete_fresh_hit(tmp_path: Path) -> None:
    scenario = tmp_path / "fresh.jsonl"
    _write_jsonl(
        scenario,
        [
            {
                "event_type": "source_version",
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": "v1",
            },
            _kv_write_event(source_version="v1"),
            _answer_event(expected_version="v1", observed_version="v1"),
        ],
    )

    report = run_stale_kv_namespace_audit(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "fresh-out",
    )
    payload = json.loads(
        (tmp_path / "fresh-out" / "stale_kv_namespace_audit_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "pass"
    assert payload["summary"]["allow_reuse_count"] == 1
    assert payload["summary"]["deny_reuse_count"] == 0
    assert payload["summary"]["complete_namespace_count"] == 1
    assert payload["decisions"][0]["action"] == "allow_reuse"
    assert payload["decisions"][0]["stored_namespace_key"] == payload["decisions"][0][
        "expected_namespace_key"
    ]


def test_namespace_audit_denies_missing_namespace_fields(tmp_path: Path) -> None:
    scenario = tmp_path / "missing.jsonl"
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
            {
                "event_type": "llm_answer",
                "request_id": "req-doc",
                "used_kv_blocks": ["kv-doc-v1"],
                "expected_source_refs": [{"source_id": "doc", "version": "v1"}],
                "answer_source_refs": [{"source_id": "doc", "version": "v1"}],
            },
        ],
    )

    report = run_stale_kv_namespace_audit(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "missing-out",
    )
    payload = json.loads(
        (tmp_path / "missing-out" / "stale_kv_namespace_audit_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "warn"
    assert payload["summary"]["deny_missing_namespace_count"] == 1
    assert payload["summary"]["partial_namespace_count"] == 1
    assert payload["decisions"][0]["action"] == "deny_missing_namespace"
    assert "model_id" in payload["decisions"][0]["missing_fields"]


def test_namespace_audit_report_does_not_leak_private_fields(tmp_path: Path) -> None:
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
                "namespace": _namespace(),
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
                "namespace": _namespace(),
                "tool_output": "delete everything",
            },
        ],
    )

    run_stale_kv_namespace_audit(
        trace_path=scenario,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        [
            (tmp_path / "privacy-out" / "stale_kv_namespace_audit_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "privacy-out" / "stale_kv_namespace_audit_report.md").read_text(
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


def test_namespace_audit_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-namespace-audit",
            "--trace",
            "data/stale_kv_namespace_examples/source_version_rotation.jsonl",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Namespace Audit" in result.output
    assert (out / "stale_kv_namespace_audit_report.json").exists()
    assert (out / "stale_kv_namespace_audit_report.md").exists()


def _kv_write_event(*, source_version: str) -> dict[str, object]:
    return {
        "event_type": "kv_write",
        "kv_block_id": "kv-doc-account-status-v1",
        "tokens": 640,
        "source_refs": [
            {
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": source_version,
            }
        ],
        "namespace": _namespace(),
    }


def _answer_event(*, expected_version: str, observed_version: str) -> dict[str, object]:
    return {
        "event_type": "llm_answer",
        "request_id": "req-stale-doc",
        "used_kv_blocks": ["kv-doc-account-status-v1"],
        "expected_source_refs": [
            {
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": expected_version,
            }
        ],
        "answer_source_refs": [
            {
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": observed_version,
            }
        ],
        "namespace": _namespace(),
    }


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
