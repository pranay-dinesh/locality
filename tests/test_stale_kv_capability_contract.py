from __future__ import annotations

import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_contract import (
    run_stale_kv_capability_contract_packet,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_contract_packet_writes_shareable_artifacts(tmp_path: Path) -> None:
    report = run_stale_kv_capability_contract_packet(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "packet-out",
    )
    packet = json.loads(
        (tmp_path / "packet-out" / "stale_kv_capability_contract_packet.json").read_text(
            encoding="utf-8"
        )
    )
    contract = json.loads(
        (tmp_path / "packet-out" / "capability_contract.json").read_text(encoding="utf-8")
    )
    openapi = json.loads(
        (tmp_path / "packet-out" / "capability_openapi.json").read_text(encoding="utf-8")
    )
    examples = [
        json.loads(line)
        for line in (tmp_path / "packet-out" / "capability_examples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    manifest = json.loads((tmp_path / "packet-out" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert packet["summary"]["capability_check_endpoint"] == "/v1/stale-kv/capability/check"
    assert packet["summary"]["source_mutation_endpoint"] == "/v1/stale-kv/capability/revoke"
    assert packet["summary"]["example_count"] == 5
    assert contract["schema"] == "locality-stale-kv-capability-runtime-contract-v1"
    assert "source_version" in contract["required_namespace_fields"]
    assert openapi["paths"]["/v1/stale-kv/capability/check"]["post"]["responses"]["200"]
    assert openapi["paths"]["/v1/stale-kv/capability/revoke"]["post"]["responses"]["200"]
    assert {example["name"] for example in examples} == {
        "fresh_capability_allow",
        "stale_capability_mismatch",
        "tampered_stored_capability",
        "missing_source_evidence",
        "source_mutation_revocation",
    }
    assert set(manifest["artifacts"]) == {
        "capability_contract.json",
        "capability_openapi.json",
        "capability_examples.jsonl",
        "stale_kv_capability_contract_packet.md",
    }
    for name, metadata in manifest["artifacts"].items():
        payload = (tmp_path / "packet-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()
        assert metadata["size_bytes"] == len(payload)


def test_capability_contract_defines_required_runtime_obligations(tmp_path: Path) -> None:
    run_stale_kv_capability_contract_packet(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "contract-out",
    )
    contract = json.loads(
        (tmp_path / "contract-out" / "capability_contract.json").read_text(encoding="utf-8")
    )
    obligations = {item["id"] for item in contract["runtime_obligations"]}

    assert {
        "store_capability_on_kv_write",
        "check_capability_before_kv_read",
        "fail_closed_on_missing_or_invalid_evidence",
        "revoke_on_source_mutation",
        "emit_proof_events",
    } <= obligations
    assert contract["runtime_actions"]["deny"] == ["recompute", "reject", "invalidate"]
    assert "direct" in contract["evidence_classes"]
    assert "runtime_proof" in contract["verification"]


def test_capability_contract_examples_cover_decision_and_revocation_cases(tmp_path: Path) -> None:
    run_stale_kv_capability_contract_packet(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "examples-out",
    )
    examples = [
        json.loads(line)
        for line in (tmp_path / "examples-out" / "capability_examples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_name = {example["name"]: example for example in examples}

    assert by_name["fresh_capability_allow"]["expected_decision"]["runtime_action"] == "reuse"
    assert by_name["fresh_capability_allow"]["expected_decision"]["cache_read_allowed"] is True
    assert by_name["stale_capability_mismatch"]["expected_decision"]["runtime_action"] == "recompute"
    assert by_name["stale_capability_mismatch"]["expected_decision"]["fail_closed"] is True
    assert by_name["tampered_stored_capability"]["kind"] == "tampered_capability_deny"
    assert by_name["tampered_stored_capability"]["expected_decision"]["runtime_action"] == "reject"
    assert by_name["missing_source_evidence"]["kind"] == "missing_evidence_deny"
    assert by_name["source_mutation_revocation"]["expected_decision"]["runtime_action"] == "invalidate"
    assert by_name["source_mutation_revocation"]["expected_decision"][
        "post_revocation_cache_reads_allowed"
    ] == 0


def test_capability_contract_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-contract",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Capability Contract" in result.output
    assert "Runtime Obligations" in result.output
    assert (out / "capability_contract.json").exists()
    assert (out / "capability_openapi.json").exists()
    assert (out / "manifest.json").exists()


def test_capability_contract_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_capability_contract_packet(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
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
