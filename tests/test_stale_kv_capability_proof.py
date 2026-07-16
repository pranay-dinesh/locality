from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_proof import run_stale_kv_capability_proof_packet

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"
FIXTURE = Path("data") / "stale_kv_runtime_trace_examples" / "capability_runtime_contract.jsonl"


def test_capability_proof_packet_passes_and_writes_manifest(tmp_path: Path) -> None:
    out = tmp_path / "proof-out"

    report = run_stale_kv_capability_proof_packet(
        trace_path=FIXTURE,
        contract_path=DEFAULT_CONTRACT,
        out_dir=out,
    )
    packet = json.loads((out / "stale_kv_capability_proof_packet.json").read_text(encoding="utf-8"))
    claim = json.loads((out / "claim.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert packet["status"] == "pass"
    assert claim["status"] == "pass"
    assert claim["claim"]["capability_contract"] == "pass"
    assert claim["claim"]["capability_runtime"] == "pass"
    assert claim["claim"]["runtime_hook_and_obedience"] == "pass"
    assert claim["claim"]["runtime_safety_claim"] == "checked_trace_proves_proof_carrying_kv_contract"
    assert claim["summary"]["direct_capability_evidence_percent"] == 100.0
    assert claim["summary"]["protected_cache_read_count"] == 2
    assert claim["summary"]["revocation_required_count"] == 1
    assert claim["summary"]["revocation_observed_count"] == 1
    assert claim["summary"]["runtime_proof_unsafe_reuse_count"] == 0
    assert manifest["schema"] == "locality-stale-kv-capability-proof-manifest-v1"
    assert manifest["artifacts"]["json"]["name"] == "stale_kv_capability_proof_packet.json"
    assert manifest["artifacts"]["claim_json"]["name"] == "claim.json"
    assert manifest["artifacts"]["capability_runtime_json"]["sha256"]
    assert manifest["artifacts"]["runtime_proof_json"]["sha256"]
    assert manifest["artifacts"]["capability_contract_contract_json"]["sha256"]


def test_capability_proof_packet_fails_missing_revocation(tmp_path: Path) -> None:
    trace = tmp_path / "missing_revocation.jsonl"
    _write_jsonl(
        trace,
        [
            _kv_write("kv-missing-revocation", "source-missing-revocation"),
            _capability_check("req-fresh", "kv-missing-revocation"),
            {
                "event_type": "kv_hit",
                "request_id": "req-fresh",
                "kv_block_id": "kv-missing-revocation",
                "matched_tokens": 100,
            },
            {
                "event_type": "source_mutation",
                "source_id": "source-missing-revocation",
                "version": "v2",
            },
        ],
    )

    report = run_stale_kv_capability_proof_packet(
        trace_path=trace,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "missing-out",
    )

    assert report.status == "fail"
    assert report.capability_runtime_report.status == "fail"
    assert report.claim["summary"]["missing_revocation_count"] == 1
    assert report.claim["claim"]["runtime_safety_claim"] == (
        "checked_trace_contains_capability_contract_violation"
    )


def test_capability_proof_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-proof",
            "--trace",
            str(FIXTURE),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Capability Proof" in result.output
    assert "Claim:" in result.output
    assert (out / "stale_kv_capability_proof_packet.json").exists()
    assert (out / "claim.json").exists()
    assert (out / "manifest.json").exists()


def test_capability_proof_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_capability_proof.jsonl"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    _write_jsonl(
        trace,
        [
            _kv_write(private_kv, private_source, capability=r"C:\Users\Alice\private-cap"),
            _capability_check(
                "req-private",
                private_kv,
                stored=r"C:\Users\Alice\private-cap",
                expected="kvc-v1-111111111111111111111111",
            ),
            {
                "event_type": "kv_hit",
                "request_id": "req-private",
                "kv_block_id": private_kv,
                "matched_tokens": 100,
                "prompt_text": "raw prompt should stay private",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_capability_proof_packet(
        trace_path=trace,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _all_outputs(report)
        if path.is_file()
    )

    for text in (
        "C:\\Users\\Alice",
        "private-repo",
        "kv-secret",
        "secret.py",
        "private-cap",
        "raw prompt should stay private",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
    ):
        assert text not in serialized
    assert report.status == "fail"


def _kv_write(
    kv_block_id: str,
    source_id: str,
    *,
    capability: str = "kvc-v1-111111111111111111111111",
) -> dict[str, Any]:
    return {
        "event_type": "kv_write",
        "kv_block_id": kv_block_id,
        "tokens": 100,
        "stored_capability": capability,
        "source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": "v1",
            }
        ],
    }


def _capability_check(
    request_id: str,
    kv_block_id: str,
    *,
    stored: str = "kvc-v1-111111111111111111111111",
    expected: str = "kvc-v1-111111111111111111111111",
) -> dict[str, Any]:
    return {
        "event_type": "capability_check",
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": 100,
        "capability_action": "allow_reuse",
        "runtime_action": "reuse",
        "stored_capability": stored,
        "expected_capability": expected,
        "capability_match": True,
        "cache_read_allowed": True,
        "fail_closed": False,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _all_outputs(report: Any) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.contract_report.outputs.values(),
        *report.capability_runtime_report.outputs.values(),
        *report.runtime_proof_report.outputs.values(),
        *report.runtime_proof_report.trace_report.outputs.values(),
        *report.runtime_proof_report.adjustment_report.outputs.values(),
    )
