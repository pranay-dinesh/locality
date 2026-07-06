from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability import run_stale_kv_capability_check

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_check_distinguishes_fresh_and_stale_reuse(tmp_path: Path) -> None:
    out = tmp_path / "capability-out"

    report = run_stale_kv_capability_check(
        request_path=Path("data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=out,
    )
    payload = json.loads((out / "stale_kv_capability_report.json").read_text(encoding="utf-8"))
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["request_count"] == 2
    assert summary["capability_match_count"] == 1
    assert summary["capability_mismatch_count"] == 1
    assert summary["reuse_allowed_count"] == 1
    assert summary["reuse_denied_count"] == 1
    assert summary["false_allow_count"] == 0
    assert summary["oracle_disagreement_count"] == 0
    assert summary["tokens_allowed"] == 256
    assert summary["tokens_denied"] == 640
    assert payload["decisions"][0]["stored_capability"].startswith("kvc-v1-")
    assert payload["decisions"][0]["stored_capability"] == payload["decisions"][0]["expected_capability"]
    assert payload["decisions"][1]["stored_capability"] != payload["decisions"][1]["expected_capability"]


def test_capability_check_fails_on_tampered_stored_capability(tmp_path: Path) -> None:
    requests = tmp_path / "tampered_capability.jsonl"
    row = _oracle_request(request_id="req-tamper", tokens=128)
    row["stored_capability"] = "kvc-v1-000000000000000000000000"
    _write_jsonl(requests, [row])

    report = run_stale_kv_capability_check(
        request_path=requests,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "tamper-out",
    )

    assert report.status == "fail"
    assert report.stats.invalid_stored_capability_count == 1
    assert report.decisions[0].capability_action == "deny_reuse"
    assert report.decisions[0].stored_capability_valid is False


def test_capability_check_warns_on_missing_evidence(tmp_path: Path) -> None:
    requests = tmp_path / "missing_evidence.jsonl"
    row = _oracle_request(request_id="req-missing", tokens=128)
    row.pop("expected_source_refs")
    _write_jsonl(requests, [row])

    report = run_stale_kv_capability_check(
        request_path=requests,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "missing-out",
    )

    assert report.status == "warn"
    assert report.stats.missing_evidence_count == 1
    assert report.decisions[0].capability_action == "deny_missing_namespace"


def test_capability_check_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-check",
            "--request",
            "data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Stale KV Capability" in result.output
    assert "Capability Mismatches" in result.output
    assert (out / "stale_kv_capability_report.json").exists()
    assert (out / "stale_kv_capability_decisions.jsonl").exists()


def test_capability_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    requests = tmp_path / "private_capability.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    row = _oracle_request(
        request_id="req-private",
        source_id=private_source,
        kv_block_id=r"C:\Users\Alice\private-repo\kv-secret",
        stored_version="v1-secret",
        expected_version="v2-secret",
        tokens=200,
    )
    row["prompt_text"] = "raw prompt should stay private"
    row["tool_output"] = "delete everything"
    row["api_key"] = "sk-1234567890abcdef"
    row["stored_capability"] = r"C:\Users\Alice\private-repo\fake-capability"
    _write_jsonl(requests, [row])

    report = run_stale_kv_capability_check(
        request_path=requests,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )

    for text in (
        "C:\\Users\\Alice",
        "private-repo",
        "secret.py",
        "kv-secret",
        "raw prompt",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
        "fake-capability",
    ):
        assert text not in serialized
    assert report.status == "fail"


def _oracle_request(
    *,
    request_id: str,
    source_id: str = "source-capability-demo",
    kv_block_id: str | None = None,
    stored_version: str = "v1",
    expected_version: str = "v1",
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kv_block_id": kv_block_id or f"kv-{request_id}",
        "tokens": tokens,
        "stored_namespace": _namespace(),
        "expected_namespace": _namespace(),
        "stored_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": stored_version,
            }
        ],
        "expected_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": expected_version,
            }
        ],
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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
