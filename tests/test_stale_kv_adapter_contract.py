from __future__ import annotations

import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_adapter_contract import run_stale_kv_adapter_contract_packet

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_adapter_contract_packet_writes_shareable_artifacts(tmp_path: Path) -> None:
    report = run_stale_kv_adapter_contract_packet(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "packet-out",
    )
    packet = json.loads(
        (tmp_path / "packet-out" / "stale_kv_adapter_contract_packet.json").read_text(
            encoding="utf-8"
        )
    )
    contract = json.loads((tmp_path / "packet-out" / "adapter_contract.json").read_text(encoding="utf-8"))
    openapi = json.loads((tmp_path / "packet-out" / "adapter_openapi.json").read_text(encoding="utf-8"))
    examples = [
        json.loads(line)
        for line in (tmp_path / "packet-out" / "adapter_conformance_examples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    manifest = json.loads((tmp_path / "packet-out" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert packet["summary"]["endpoint"] == "/v1/stale-kv/adapt"
    assert packet["summary"]["example_count"] == 27
    assert contract["schema"] == "locality-stale-kv-adapter-contract-v1"
    assert contract["endpoint"]["path"] == "/v1/stale-kv/adapt"
    assert "source_version" in contract["required_namespace_fields"]
    assert openapi["paths"]["/v1/stale-kv/adapt"]["post"]["responses"]["200"]
    assert len(examples) == 27
    assert examples[0]["payload"]["request_id"] == "fault-allow-clean"
    assert set(manifest["artifacts"]) == {
        "adapter_contract.json",
        "adapter_openapi.json",
        "adapter_conformance_examples.jsonl",
        "stale_kv_adapter_contract_packet.md",
    }
    for name, metadata in manifest["artifacts"].items():
        payload = (tmp_path / "packet-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()
        assert metadata["size_bytes"] == len(payload)


def test_adapter_contract_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-adapter-contract",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Adapter Contract" in result.output
    assert (out / "adapter_contract.json").exists()
    assert (out / "adapter_openapi.json").exists()
    assert (out / "manifest.json").exists()


def test_adapter_contract_packet_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_adapter_contract_packet(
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
