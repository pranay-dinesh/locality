from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA = (
    "locality-modal-connector-sidecar-harness-manifest-v1"
)


def build_modal_connector_sidecar_harness_manifest(
    *,
    run_label: str,
    model: str,
    calls: int,
    max_tokens: int,
    static_context_repetitions: int,
    poll_samples: int,
    sidecar_iterations: int,
    command_steps: list[dict[str, str]],
    artifacts: dict[str, str],
) -> dict[str, Any]:
    """Build the evidence manifest for the Modal connector-sidecar harness."""

    return {
        "schema": MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "run_label": run_label,
        "mode": "modal-vllm-connect-sidecar-harness",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_mutation_allowed": False,
        "sidecar_execute_mode": "dry-run",
        "provider_context": {
            "provider_label": "modal",
            "accelerator_label": "l4",
            "deployment_label": "modal-vllm-connect-sidecar",
        },
        "workload": {
            "model": model,
            "calls": calls,
            "max_tokens": max_tokens,
            "static_context_repetitions": static_context_repetitions,
            "source": "sanitized Locality packet probe through Locality Connect",
        },
        "polling": {
            "poll_samples": poll_samples,
            "sidecar_iterations": sidecar_iterations,
            "dedupe_key": "decision_fingerprint",
        },
        "command_steps": command_steps,
        "artifacts": artifacts,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "This Modal harness starts a temporary vLLM sandbox, routes sanitized "
            "probe traffic through Locality Connect, polls Locality advisory "
            "artifacts, and runs the connector sidecar in dry-run mode. It does "
            "not mutate provider runtime state, KV cache state, production "
            "routing, GPU allocation, or any external deployment policy."
        ),
        "evidence_boundary": (
            "Harness output is external sandbox evidence for the Locality connector "
            "loop. It is not an automatic production optimizer and does not prove "
            "a policy claim without the connector checks, sidecar checks, and any "
            "separate validation/archive packet required by the action plan."
        ),
    }


def render_modal_connector_sidecar_harness_markdown(manifest: dict[str, Any]) -> str:
    provider = _dict_value(manifest.get("provider_context"))
    workload = _dict_value(manifest.get("workload"))
    polling = _dict_value(manifest.get("polling"))
    lines = [
        "# Modal Connector Sidecar Harness",
        "",
        f"Run: `{manifest['run_label']}`",
        f"Mode: `{manifest['mode']}`",
        f"Dry-run only: `{manifest['dry_run_only']}`",
        f"Runtime mutation allowed: `{manifest['runtime_mutation_allowed']}`",
        f"Provider mutation allowed: `{manifest['provider_mutation_allowed']}`",
        "",
        "## Provider",
        "",
        f"Provider: `{_format_text(provider.get('provider_label'))}`",
        f"Accelerator: `{_format_text(provider.get('accelerator_label'))}`",
        f"Deployment: `{_format_text(provider.get('deployment_label'))}`",
        "",
        "## Workload",
        "",
        f"Model: `{_format_text(workload.get('model'))}`",
        f"Calls: `{_format_text(workload.get('calls'))}`",
        f"Max tokens: `{_format_text(workload.get('max_tokens'))}`",
        (
            "Static context repetitions: `"
            + _format_text(workload.get("static_context_repetitions"))
            + "`"
        ),
        "",
        "## Poll And Sidecar",
        "",
        f"Poll samples: `{_format_text(polling.get('poll_samples'))}`",
        f"Sidecar iterations: `{_format_text(polling.get('sidecar_iterations'))}`",
        f"Dedupe key: `{_format_text(polling.get('dedupe_key'))}`",
        "",
        "## Commands",
        "",
    ]
    for step in _list_value(manifest.get("command_steps")):
        if isinstance(step, dict):
            lines.append(f"- `{_format_text(step.get('name'))}`: `{_format_text(step.get('command'))}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(manifest["control_boundary"]),
            "",
            str(manifest["evidence_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def write_modal_connector_sidecar_harness_manifest(
    *,
    out_dir: Path,
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "modal_connector_sidecar_harness_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "modal_connector_sidecar_harness_manifest.md").write_text(
        render_modal_connector_sidecar_harness_markdown(manifest),
        encoding="utf-8",
    )


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _format_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value).replace("|", "\\|")
