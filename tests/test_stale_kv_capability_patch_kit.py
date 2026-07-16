from __future__ import annotations

import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_patch_kit import run_stale_kv_capability_patch_kit

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_patch_kit_writes_shareable_artifacts(tmp_path: Path) -> None:
    report = run_stale_kv_capability_patch_kit(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "kit-out",
    )
    packet = json.loads(
        (tmp_path / "kit-out" / "stale_kv_capability_patch_kit.json").read_text(
            encoding="utf-8"
        )
    )
    schema = json.loads(
        (tmp_path / "kit-out" / "runtime_event_schema.json").read_text(encoding="utf-8")
    )
    manifest = json.loads((tmp_path / "kit-out" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert packet["schema"] == "locality-stale-kv-capability-patch-kit-v1"
    assert packet["summary"]["runtime_targets"] == ["vLLM", "SGLang", "LMCache"]
    assert packet["summary"]["hook_count"] == 4
    assert packet["summary"]["required_event_count"] == 7
    assert "source_version" in packet["required_namespace_fields"]
    assert set(schema["$defs"]) >= {
        "kv_write",
        "capability_check",
        "kv_hit",
        "runtime_outcome",
        "llm_answer",
        "source_mutation",
        "kv_evict",
    }
    assert set(manifest["artifacts"]) == {
        "stale_kv_capability_patch_kit.json",
        "stale_kv_capability_patch_kit.md",
        "runtime_hook_interface.py",
        "runtime_event_schema.json",
        "vllm_patch_outline.md",
        "sglang_patch_outline.md",
        "lmcache_patch_outline.md",
    }
    for name, metadata in manifest["artifacts"].items():
        payload = (tmp_path / "kit-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()
        assert metadata["size_bytes"] == len(payload)


def test_capability_patch_kit_runtime_interface_compiles(tmp_path: Path) -> None:
    run_stale_kv_capability_patch_kit(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "interface-out",
    )
    interface_path = tmp_path / "interface-out" / "runtime_hook_interface.py"
    interface_text = interface_path.read_text(encoding="utf-8")

    compile(interface_text, str(interface_path), "exec")
    for required in (
        "class LocalityKvCapabilityHook",
        "def on_kv_write",
        "def before_kv_read",
        "def on_source_mutation",
        "def emit_event",
        'ALLOW_REUSE: RuntimeAction = "reuse"',
        'RECOMPUTE: RuntimeAction = "recompute"',
        'REJECT: RuntimeAction = "reject"',
        'INVALIDATE: RuntimeAction = "invalidate"',
    ):
        assert required in interface_text


def test_capability_patch_kit_schema_and_outlines_define_runtime_work(
    tmp_path: Path,
) -> None:
    run_stale_kv_capability_patch_kit(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "content-out",
    )
    packet = json.loads(
        (tmp_path / "content-out" / "stale_kv_capability_patch_kit.json").read_text(
            encoding="utf-8"
        )
    )
    hook_names = {hook["name"] for hook in packet["runtime_hooks"]}
    commands = packet["summary"]["verification_commands"]
    outlines = "\n".join(
        (tmp_path / "content-out" / name).read_text(encoding="utf-8")
        for name in (
            "vllm_patch_outline.md",
            "sglang_patch_outline.md",
            "lmcache_patch_outline.md",
        )
    )

    assert {"on_kv_write", "before_kv_read", "on_source_mutation", "emit_event"} <= hook_names
    assert packet["summary"]["required_actions"] == [
        "reuse",
        "recompute",
        "reject",
        "invalidate",
    ]
    assert any("stale-kv-capability-native-bridge" in command for command in commands)
    assert any("stale-kv-capability-proof" in command for command in commands)
    assert any("stale-kv-capability-adversary-suite" in command for command in commands)
    for required in (
        "vLLM",
        "SGLang",
        "LMCache",
        "before KV reuse",
        "capability_check",
        "kv_write",
        "kv_hit",
        "source_mutation",
        "kv_evict",
    ):
        assert required in outlines


def test_capability_patch_kit_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-patch-kit",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Capability Patch Kit" in result.output
    assert "Runtime Targets" in result.output
    assert (out / "runtime_hook_interface.py").exists()
    assert (out / "runtime_event_schema.json").exists()
    assert (out / "manifest.json").exists()


def test_capability_patch_kit_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    report = run_stale_kv_capability_patch_kit(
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
