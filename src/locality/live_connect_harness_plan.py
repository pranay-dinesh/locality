from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA = "locality-connector-sidecar-harness-plan-v1"


def build_connector_sidecar_harness_plan(
    *,
    target_url: str,
    model: str,
    provider_label: str,
    accelerator_label: str | None,
    deployment_label: str | None,
    out_root: Path,
    calls: int,
    max_tokens: int,
    static_context_repetitions: int,
    min_requests: int,
    lease_ms: int,
    min_prefix_tokens: int,
    poll_samples: int,
    sidecar_iterations: int,
    connect_port: int,
) -> dict[str, Any]:
    """Build a dry-run connector-sidecar harness plan for an existing endpoint."""

    if "@" in target_url:
        raise ValueError("target_url must not include embedded credentials")
    connect_dir = out_root / "connect"
    packet_dir = out_root / "packet_probe"
    connect_check_dir = out_root / "connect_check"
    poll_dir = out_root / "poll"
    sidecar_dir = out_root / "sidecar"
    command_steps = [
        {
            "name": "start_locality_connect",
            "command": _command(
                [
                    "locality",
                    "connect",
                    "--target",
                    target_url,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(connect_port),
                    "--out",
                    _path_label(connect_dir),
                    "--provider-label",
                    provider_label,
                    "--analysis-window-sec",
                    "0",
                    "--min-requests",
                    str(min_requests),
                    "--lease-ms",
                    str(lease_ms),
                    "--min-prefix-tokens",
                    str(min_prefix_tokens),
                    *(
                        ["--accelerator-label", accelerator_label]
                        if accelerator_label
                        else []
                    ),
                    *(
                        ["--deployment-label", deployment_label]
                        if deployment_label
                        else []
                    ),
                ]
            ),
            "runs_until_stopped": True,
        },
        {
            "name": "run_sanitized_probe",
            "command": _command(
                [
                    "locality-packet-probe",
                    "--engine",
                    "openai-compatible",
                    "--base-url",
                    f"http://127.0.0.1:{connect_port}/v1",
                    "--model",
                    model,
                    "--scenario",
                    "coding-agent",
                    "--calls",
                    str(calls),
                    "--max-tokens",
                    str(max_tokens),
                    "--repeat-prefix-heavy",
                    "--static-context-repetitions",
                    str(static_context_repetitions),
                    "--out-dir",
                    _path_label(packet_dir),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_check",
            "command": _command(
                [
                    "locality",
                    "connect-check",
                    "--run",
                    _path_label(connect_dir),
                    "--out",
                    _path_label(connect_check_dir),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_poll",
            "command": _command(
                [
                    "locality",
                    "connect-poll",
                    "--connector",
                    f"http://127.0.0.1:{connect_port}",
                    "--out",
                    _path_label(poll_dir),
                    "--watch",
                    "--interval-sec",
                    "1",
                    "--max-samples",
                    str(poll_samples),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_poll_check",
            "command": _command(
                [
                    "locality",
                    "connect-poll-check",
                    "--poll-dir",
                    _path_label(poll_dir),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar",
                    "--poll-dir",
                    _path_label(poll_dir),
                    "--out",
                    _path_label(sidecar_dir),
                    "--dry-run",
                    "--watch",
                    "--interval-sec",
                    "1",
                    "--max-samples",
                    str(sidecar_iterations),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar_check",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar-check",
                    "--sidecar-dir",
                    _path_label(sidecar_dir),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
    ]
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "mode": "connector-sidecar-harness-plan",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_mutation_allowed": False,
        "sidecar_execute_mode": "dry-run",
        "provider_context": {
            key: value
            for key, value in {
                "provider_label": provider_label,
                "accelerator_label": accelerator_label,
                "deployment_label": deployment_label,
            }.items()
            if value
        },
        "target": {
            "base_url": _redact_url(target_url),
            "connect_url": f"http://127.0.0.1:{connect_port}",
            "model": model,
        },
        "workload": {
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
        "artifacts": {
            "out_root": _path_label(out_root),
            "connect_dir": _path_label(connect_dir),
            "packet_probe_dir": _path_label(packet_dir),
            "connect_check_dir": _path_label(connect_check_dir),
            "poll_dir": _path_label(poll_dir),
            "sidecar_dir": _path_label(sidecar_dir),
        },
        "command_steps": command_steps,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "This plan targets an existing OpenAI-compatible sandbox endpoint, "
            "starts Locality Connect as an advisory proxy, records sanitized "
            "probe traffic, validates poll artifacts, and runs the connector "
            "sidecar in dry-run mode. It does not mutate provider/runtime state, "
            "KV cache state, production routing, GPU allocation, or external "
            "deployment policy."
        ),
        "evidence_boundary": (
            "The plan is an operator runbook and not an executed claim. Trust only "
            "the artifacts produced after connect-check, connect-poll-check, and "
            "connect-sidecar-check pass."
        ),
    }


def render_connector_sidecar_harness_plan_markdown(plan: dict[str, Any]) -> str:
    provider = _dict_value(plan.get("provider_context"))
    target = _dict_value(plan.get("target"))
    workload = _dict_value(plan.get("workload"))
    lines = [
        "# Connector Sidecar Harness Plan",
        "",
        f"Mode: `{plan['mode']}`",
        f"Dry-run only: `{plan['dry_run_only']}`",
        f"Runtime mutation allowed: `{plan['runtime_mutation_allowed']}`",
        f"Provider mutation allowed: `{plan['provider_mutation_allowed']}`",
        "",
        "## Provider",
        "",
        f"Provider: `{_format_text(provider.get('provider_label'))}`",
        f"Accelerator: `{_format_text(provider.get('accelerator_label'))}`",
        f"Deployment: `{_format_text(provider.get('deployment_label'))}`",
        "",
        "## Target",
        "",
        f"Base URL: `{_format_text(target.get('base_url'))}`",
        f"Connect URL: `{_format_text(target.get('connect_url'))}`",
        f"Model: `{_format_text(target.get('model'))}`",
        "",
        "## Workload",
        "",
        f"Calls: `{_format_text(workload.get('calls'))}`",
        f"Max tokens: `{_format_text(workload.get('max_tokens'))}`",
        (
            "Static context repetitions: `"
            + _format_text(workload.get("static_context_repetitions"))
            + "`"
        ),
        "",
        "## Commands",
        "",
    ]
    for step in _list_value(plan.get("command_steps")):
        if isinstance(step, dict):
            lines.append(f"- `{_format_text(step.get('name'))}`: `{_format_text(step.get('command'))}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(plan["control_boundary"]),
            "",
            str(plan["evidence_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def write_connector_sidecar_harness_plan(
    *,
    out_dir: Path,
    plan: dict[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "connector_sidecar_harness_plan.json"
    markdown_path = out_dir / "connector_sidecar_harness_plan.md"
    json_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_connector_sidecar_harness_plan_markdown(plan),
        encoding="utf-8",
    )
    return {"json": json_path, "markdown": markdown_path}


def _command(parts: list[str]) -> str:
    return " ".join(parts)


def _path_label(path: Path) -> str:
    return path.as_posix()


def _redact_url(url: str) -> str:
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    host = rest.rsplit("@", 1)[-1]
    return f"{scheme}://<redacted-auth>@{host}" if scheme else f"<redacted-auth>@{host}"


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _format_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value).replace("|", "\\|")
