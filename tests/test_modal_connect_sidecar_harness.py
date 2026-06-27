from __future__ import annotations

from pathlib import Path

from locality.live_connect_modal_harness import (
    MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA,
    build_modal_connector_sidecar_harness_manifest,
    render_modal_connector_sidecar_harness_markdown,
)


def test_modal_connector_sidecar_harness_manifest_is_evidence_only() -> None:
    manifest = build_modal_connector_sidecar_harness_manifest(
        run_label="modal_vllm_connect_sidecar_20260101T000000Z",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        calls=12,
        max_tokens=96,
        static_context_repetitions=48,
        poll_samples=2,
        sidecar_iterations=2,
        command_steps=[
            {
                "name": "connect_sidecar",
                "command": (
                    "python -m locality.cli connect-sidecar --poll-dir "
                    "reports/example_poll --out reports/example_sidecar --dry-run"
                ),
            }
        ],
        artifacts={
            "connect_dir": "runs/example/connect",
            "poll_dir": "reports/example_poll",
            "sidecar_dir": "reports/example_sidecar",
        },
    )

    assert manifest["schema"] == MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA
    assert manifest["dry_run_only"] is True
    assert manifest["runtime_mutation_allowed"] is False
    assert manifest["provider_mutation_allowed"] is False
    assert manifest["sidecar_execute_mode"] == "dry-run"
    assert manifest["provider_context"] == {
        "provider_label": "modal",
        "accelerator_label": "l4",
        "deployment_label": "modal-vllm-connect-sidecar",
    }
    assert manifest["privacy"]["stored_prompt_text"] is False
    assert "does not mutate provider runtime state" in manifest["control_boundary"]
    assert "automatic production optimizer" in manifest["evidence_boundary"]

    markdown = render_modal_connector_sidecar_harness_markdown(manifest)
    assert "Modal Connector Sidecar Harness" in markdown
    assert "Runtime mutation allowed: `False`" in markdown
    assert "connect-sidecar" in markdown


def test_modal_connect_sidecar_script_uses_dry_run_sidecar_loop() -> None:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "modal_vllm_connect_sidecar_harness.py"
    )
    script = script_path.read_text(encoding="utf-8")

    assert "APP_NAME = \"locality-vllm-connect-sidecar-harness\"" in script
    assert "\"connect\"" in script
    assert "\"connect-poll\"" in script
    assert "\"connect-poll-check\"" in script
    assert "\"connect-sidecar\"" in script
    assert "\"connect-sidecar-check\"" in script
    assert "\"--dry-run\"" in script
    assert "\"--execute\"" not in script
    assert "\"--provider-label\",\n            \"modal\"" in script
    assert "build_modal_connector_sidecar_harness_manifest" in script
