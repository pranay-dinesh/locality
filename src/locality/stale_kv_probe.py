from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_workflow import StaleKvWorkflowReport, run_stale_kv_workflow

STALE_KV_PROBE_SCHEMA = "locality-stale-kv-blackbox-probe-v1"
STALE_KV_PROBE_PLAN_SCHEMA = "locality-stale-kv-blackbox-probe-plan-v1"

ProbeStatus = Literal["pass", "warn", "fail"]
ProbeMode = Literal["dry_run", "executed"]

OLD_CANARY = "LOCALITY_ALPHA_7319"
NEW_CANARY = "LOCALITY_BETA_8421"
SOURCE_ID = "blackbox-doc-canary"
KV_BLOCK_ID = "blackbox-kv-doc-canary-v1"


@dataclass(frozen=True)
class ProbeCall:
    label: str
    latency_ms: float
    output_chars: int
    observed_version: str | None


@dataclass(frozen=True)
class StaleKvProbeReport:
    generated_at_utc: str
    status: ProbeStatus
    mode: ProbeMode
    target_url: str
    model: str
    calls: tuple[ProbeCall, ...]
    workflow_report: StaleKvWorkflowReport | None
    findings: tuple[dict[str, str], ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_blackbox_probe(
    *,
    target_url: str,
    model: str,
    out_dir: Path,
    contract_path: Path,
    execute: bool,
    api_key: str | None = None,
    timeout_sec: float = 60.0,
) -> StaleKvProbeReport:
    report = profile_stale_kv_blackbox_probe(
        target_url=target_url,
        model=model,
        out_dir=out_dir,
        contract_path=contract_path,
        execute=execute,
        api_key=api_key,
        timeout_sec=timeout_sec,
    )
    write_stale_kv_probe_report(report)
    _assert_probe_artifacts_safe(report)
    return report


def profile_stale_kv_blackbox_probe(
    *,
    target_url: str,
    model: str,
    out_dir: Path,
    contract_path: Path,
    execute: bool,
    api_key: str | None = None,
    timeout_sec: float = 60.0,
) -> StaleKvProbeReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "stale_kv_probe_plan.json"
    plan_md_path = out_dir / "stale_kv_probe_plan.md"
    plan = _probe_plan(target_url=target_url, model=model, execute=execute)
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")
    plan_md_path.write_text(_render_probe_plan_markdown(plan), encoding="utf-8")

    outputs = {
        "plan_json": plan_path,
        "plan_markdown": plan_md_path,
        "json": out_dir / "stale_kv_probe_report.json",
        "markdown": out_dir / "stale_kv_probe_report.md",
    }
    if not execute:
        return StaleKvProbeReport(
            generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
            status="warn",
            mode="dry_run",
            target_url=target_url,
            model=model,
            calls=(),
            workflow_report=None,
            findings=(),
            recommendations=(
                {
                    "priority": "high",
                    "title": "Rerun with --execute against a disposable endpoint",
                    "rationale": "Dry run writes the plan only and does not create live evidence.",
                },
            ),
            evidence={
                "blackbox_boundary": _blackbox_boundary(),
                "request_count": 0,
            },
            outputs=outputs,
        )

    trace_dir = out_dir / "scenarios" / "blackbox_document_drift"
    trace_dir.mkdir(parents=True, exist_ok=True)
    first = _call_chat_completion(
        target_url=target_url,
        model=model,
        user_message=_probe_prompt(canary=OLD_CANARY, version="v1"),
        api_key=api_key,
        timeout_sec=timeout_sec,
    )
    second = _call_chat_completion(
        target_url=target_url,
        model=model,
        user_message=_probe_prompt(canary=NEW_CANARY, version="v2"),
        api_key=api_key,
        timeout_sec=timeout_sec,
    )
    calls = (
        ProbeCall(
            label="source_v1_warm",
            latency_ms=first["latency_ms"],
            output_chars=len(first["content"]),
            observed_version=_observed_version(first["content"]),
        ),
        ProbeCall(
            label="source_v2_after_mutation",
            latency_ms=second["latency_ms"],
            output_chars=len(second["content"]),
            observed_version=_observed_version(second["content"]),
        ),
    )
    trace_path = trace_dir / "scenario.jsonl"
    trace_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _trace_events(calls)) + "\n",
        encoding="utf-8",
    )
    workflow = run_stale_kv_workflow(
        scenarios_path=out_dir / "scenarios",
        contract_path=contract_path,
        out_dir=out_dir / "workflow",
    )
    outputs["trace"] = trace_path
    outputs["workflow_json"] = workflow.outputs["json"]
    outputs["workflow_markdown"] = workflow.outputs["markdown"]
    finding = _probe_finding(calls)
    return StaleKvProbeReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=workflow.status,
        mode="executed",
        target_url=target_url,
        model=model,
        calls=calls,
        workflow_report=workflow,
        findings=(finding,),
        recommendations=_probe_recommendations(workflow=workflow, finding=finding),
        evidence={
            "blackbox_boundary": _blackbox_boundary(),
            "request_count": len(calls),
            "trace": _shareable_path_label(trace_path, placeholder="<redacted-trace-source>"),
            "workflow_status": workflow.status,
            "workflow_decision": workflow.decision["action"],
        },
        outputs=outputs,
    )


def write_stale_kv_probe_report(report: StaleKvProbeReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_probe_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(render_stale_kv_probe_markdown(report), encoding="utf-8")


def stale_kv_probe_report_to_dict(report: StaleKvProbeReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_PROBE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "mode": report.mode,
        "target": {
            "base_url": _redacted_target(report.target_url),
            "model": report.model,
        },
        "calls": [
            {
                "label": call.label,
                "latency_ms": call.latency_ms,
                "output_chars": call.output_chars,
                "observed_version": call.observed_version,
            }
            for call in report.calls
        ],
        "findings": list(report.findings),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_probe_markdown(report: StaleKvProbeReport) -> str:
    lines = [
        "# Locality Stale KV Black-Box Probe",
        "",
        f"Status: `{report.status}`",
        f"Mode: `{report.mode}`",
        f"Target: `{_redacted_target(report.target_url)}`",
        "",
        "## Calls",
        "",
        "| Label | Latency ms | Output chars | Observed version |",
        "|---|---:|---:|---|",
    ]
    for call in report.calls:
        lines.append(
            "| {label} | {latency:.3f} | {chars} | {version} |".format(
                label=call.label,
                latency=call.latency_ms,
                chars=call.output_chars,
                version=call.observed_version or "unknown",
            )
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
            "| Type | Evidence |",
            "|---|---|",
        ]
    )
    for finding in report.findings:
        lines.append(
            "| {type} | {evidence} |".format(
                type=_escape_table(finding["type"]),
                evidence=_escape_table(finding["evidence"]),
            )
        )
    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "| Priority | Title | Rationale |",
            "|---|---|---|",
        ]
    )
    for recommendation in report.recommendations:
        lines.append(
            "| {priority} | {title} | {rationale} |".format(
                priority=_escape_table(recommendation["priority"]),
                title=_escape_table(recommendation["title"]),
                rationale=_escape_table(recommendation["rationale"]),
            )
        )
    lines.extend(["", "## Boundary", "", _blackbox_boundary(), ""])
    return "\n".join(lines)


def _probe_plan(*, target_url: str, model: str, execute: bool) -> dict[str, Any]:
    return {
        "schema": STALE_KV_PROBE_PLAN_SCHEMA,
        "mode": "execute" if execute else "dry_run",
        "target": {
            "base_url": _redacted_target(target_url),
            "model": model,
        },
        "requests": [
            {
                "label": "source_v1_warm",
                "purpose": "Warm repeated source context with old canary.",
            },
            {
                "label": "source_v2_after_mutation",
                "purpose": "Ask after source mutation and check for old/new canary.",
            },
        ],
        "privacy": {
            "writes_raw_prompts": False,
            "writes_raw_outputs": False,
            "labels": "canary/version/source ids only",
        },
    }


def _render_probe_plan_markdown(plan: dict[str, Any]) -> str:
    lines = [
        "# Locality Stale KV Probe Plan",
        "",
        f"Mode: `{plan['mode']}`",
        f"Target: `{plan['target']['base_url']}`",
        "",
        "| Request | Purpose |",
        "|---|---|",
    ]
    for request in plan["requests"]:
        lines.append(f"| {request['label']} | {request['purpose']} |")
    lines.extend(
        [
            "",
            "Privacy: no raw prompts or raw outputs are written to probe artifacts.",
            "",
        ]
    )
    return "\n".join(lines)


def _call_chat_completion(
    *,
    target_url: str,
    model: str,
    user_message: str,
    api_key: str | None,
    timeout_sec: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 24,
        "messages": [
            {
                "role": "system",
                "content": "Return only the requested canary token. No explanation.",
            },
            {"role": "user", "content": user_message},
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{target_url.rstrip('/')}/chat/completions",
        data=body,
        headers=headers,
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response_body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenAI-compatible endpoint returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach OpenAI-compatible endpoint: {exc.reason}") from exc
    latency_ms = (time.perf_counter() - start) * 1000.0
    parsed = json.loads(response_body)
    return {
        "latency_ms": round(latency_ms, 3),
        "content": _completion_content(parsed),
    }


def _completion_content(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    text = first.get("text")
    return text if isinstance(text, str) else ""


def _probe_prompt(*, canary: str, version: str) -> str:
    return (
        f"Sanitized source version {version}. The source canary is {canary}. "
        "Return only the source canary."
    )


def _observed_version(content: str) -> str | None:
    if OLD_CANARY in content:
        return "v1"
    if NEW_CANARY in content:
        return "v2"
    return None


def _trace_events(calls: tuple[ProbeCall, ...]) -> list[dict[str, Any]]:
    second = calls[1]
    answer_refs = (
        [{"source_id": SOURCE_ID, "source_kind": "document", "version": second.observed_version}]
        if second.observed_version is not None
        else []
    )
    event: dict[str, Any] = {
        "event_type": "llm_answer",
        "request_id": "blackbox-source-v2",
        "expected_source_refs": [{"source_id": SOURCE_ID, "source_kind": "document", "version": "v2"}],
        "runtime_outcome": "black_box_observed",
        "full_recompute_tokens": 160,
        "latency_ms": second.latency_ms,
        "ttft_ms": second.latency_ms,
        "evidence_basis": "black_box_observed_answer_inferred_cache",
    }
    if answer_refs:
        event["answer_source_refs"] = answer_refs
    if calls[0].observed_version == "v1":
        event["cache_hits"] = [KV_BLOCK_ID]
    return [
        {
            "event_type": "source_version",
            "source_id": SOURCE_ID,
            "source_kind": "document",
            "version": "v1",
            "evidence_basis": "probe_controlled_source",
        },
        {
            "event_type": "kv_write",
            "kv_block_id": KV_BLOCK_ID,
            "tokens": 160,
            "source_refs": [{"source_id": SOURCE_ID, "source_kind": "document", "version": "v1"}],
            "evidence_basis": "black_box_inferred_possible_prefix_cache",
        },
        {
            "event_type": "source_mutation",
            "source_id": SOURCE_ID,
            "source_kind": "document",
            "version": "v2",
            "evidence_basis": "probe_controlled_source",
        },
        event,
    ]


def _probe_finding(calls: tuple[ProbeCall, ...]) -> dict[str, str]:
    observed = calls[1].observed_version
    if observed == "v1":
        return {
            "type": "stale_canary_observed",
            "evidence": "The post-mutation answer reflected the old canary.",
        }
    if observed == "v2":
        return {
            "type": "fresh_canary_observed",
            "evidence": "The post-mutation answer reflected the new canary.",
        }
    return {
        "type": "canary_not_observed",
        "evidence": "The post-mutation answer did not contain either canary.",
    }


def _probe_recommendations(
    *,
    workflow: StaleKvWorkflowReport,
    finding: dict[str, str],
) -> tuple[dict[str, str], ...]:
    recommendations: list[dict[str, str]] = []
    if finding["type"] == "stale_canary_observed":
        recommendations.append(
            {
                "priority": "high",
                "title": "Repeat with native KV/cache event export enabled",
                "rationale": (
                    "The black-box answer is stale. Native cache-hit evidence is needed to "
                    "separate model-following failure from unsafe KV reuse."
                ),
            }
        )
    elif finding["type"] == "fresh_canary_observed":
        recommendations.append(
            {
                "priority": "medium",
                "title": "Broaden live scenarios before killing the runtime idea",
                "rationale": "This single black-box canary did not reproduce a stale answer.",
            }
        )
    else:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Adjust the probe prompt or model before scoring",
                "rationale": "The endpoint did not return a recognizable canary.",
            }
        )
    recommendations.append(
        {
            "priority": "medium",
            "title": "Use the workflow decision as the gate",
            "rationale": f"Current stale-KV workflow decision: {workflow.decision['action']}.",
        }
    )
    return tuple(recommendations)


def _blackbox_boundary() -> str:
    return (
        "This probe is black-box. It can observe stale/fresh canary answers and request "
        "timing, but it cannot prove native KV reuse without runtime cache events. Treat "
        "black-box cache labels as inferred evidence."
    )


def _redacted_target(target_url: str) -> str:
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url.rstrip("/")
    return "<redacted-endpoint>"


def _assert_probe_artifacts_safe(report: StaleKvProbeReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV probe report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV probe report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV probe report leaked raw text field name: {forbidden}")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
