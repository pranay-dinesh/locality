from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import (
    AdapterDenyPolicy,
    AdapterMode,
    AdapterReplayEvent,
    AdapterReplayStats,
    AdapterReplayStatus,
    AdapterRuntimeAction,
    adapt_stale_kv_reuse,
    _adapter_event_to_dict,
    _stats_from_events,
    _validate_adapter_options,
)
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _source_refs_from_value,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields, _safe_label
from locality.stale_kv_oracle import OracleAction

STALE_KV_ADAPTER_CLIENT_CHECK_SCHEMA = "locality-stale-kv-adapter-client-check-v1"

_RUNTIME_ACTIONS = {"observe_reuse", "reuse", "recompute", "reject", "invalidate"}
_ORACLE_ACTIONS = {"allow_reuse", "deny_reuse", "deny_missing_namespace"}
_FIELD_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")

_IDENTITY_KEYS = ("request_id", "step_id", "span_id", "kv_block_id", "block_id", "cache_key", "prefix_hash")
_TOKEN_KEYS = ("tokens", "kv_tokens", "cacheable_prefix_tokens")
_NAMESPACE_KEYS = (
    "namespace",
    "stored_namespace",
    "expected_namespace",
    "stored_cache_namespace",
    "expected_cache_namespace",
    "stored_kv_namespace",
    "expected_kv_namespace",
)
_SOURCE_REF_KEYS = (
    "source_refs",
    "stored_source_refs",
    "expected_source_refs",
    "fresh_source_refs",
    "stored_refs",
    "expected_refs",
)


@dataclass(frozen=True)
class AdapterClientCheckStats:
    request_count: int
    remote_request_count: int
    local_decision_count: int
    fail_closed_transport_count: int
    malformed_response_count: int


@dataclass(frozen=True)
class StaleKvAdapterClientCheckReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    target_url: str | None
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    timeout_seconds: float
    client_stats: AdapterClientCheckStats
    action_stats: AdapterReplayStats
    events: tuple[AdapterReplayEvent, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class AdapterClientActionResult:
    event: AdapterReplayEvent
    fail_closed_transport: bool = False
    malformed_response: bool = False


def stale_kv_adapter_client_action(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> AdapterReplayEvent:
    """Return the action a runtime hook should take before reusing a KV block.

    The client strips raw prompt/tool fields and hashes namespace/source identity
    before any HTTP call. If the adapter endpoint is unavailable or malformed,
    enforce mode returns a fail-closed action instead of allowing reuse.
    """

    return stale_kv_adapter_client_call(
        payload,
        required_fields=required_fields,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    ).event


def stale_kv_adapter_client_call(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> AdapterClientActionResult:
    """Return a runtime action plus client-side fallback diagnostics."""

    endpoint = _adapter_endpoint(target_url) if target_url and target_url.strip() else None
    return _stale_kv_adapter_client_call(
        payload,
        required_fields=required_fields,
        target_url=endpoint,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )


def run_stale_kv_adapter_client_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvAdapterClientCheckReport:
    """Run the reference adapter client over sanitized runtime cache-hit requests."""

    report = profile_stale_kv_adapter_client_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    write_stale_kv_adapter_client_check_report(report)
    _assert_adapter_client_check_artifacts_safe(report)
    return report


def profile_stale_kv_adapter_client_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvAdapterClientCheckReport:
    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    if timeout_seconds <= 0:
        raise ValueError("adapter client timeout must be positive")
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV adapter client request path does not contain JSON/JSONL requests")
    required_fields = _load_required_namespace_fields(contract_path)
    endpoint = _adapter_endpoint(target_url) if target_url and target_url.strip() else None
    results = tuple(
        _stale_kv_adapter_client_call(
            row,
            required_fields=required_fields,
            target_url=endpoint,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
        for row in rows
    )
    events = tuple(result.event for result in results)
    action_stats = _stats_from_events(events)
    client_stats = AdapterClientCheckStats(
        request_count=len(rows),
        remote_request_count=len(rows) if endpoint is not None else 0,
        local_decision_count=len(rows) if endpoint is None else 0,
        fail_closed_transport_count=sum(1 for result in results if result.fail_closed_transport),
        malformed_response_count=sum(1 for result in results if result.malformed_response),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvAdapterClientCheckReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_client_check_status(mode=mode, client_stats=client_stats, action_stats=action_stats),
        request_path=request_path,
        contract_path=contract_path,
        target_url=endpoint,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
        client_stats=client_stats,
        action_stats=action_stats,
        events=events[:500],
        recommendations=_client_check_recommendations(
            mode=mode,
            client_stats=client_stats,
            action_stats=action_stats,
        ),
        evidence={
            "client_boundary": (
                "This command exercises the reference runtime-hook client. It sanitizes "
                "the cache-hit payload, calls the adapter endpoint when supplied, and "
                "fails closed locally when the endpoint cannot return a usable action."
            ),
            "mutation_boundary": (
                "The client returns a runtime action only. It does not patch vLLM, "
                "SGLang, LMCache, Ollama, or a hosted endpoint by itself."
            ),
            "privacy_boundary": (
                "Outbound adapter payloads are reduced to hashed request/KV labels, "
                "hashed namespace/source identity, source versions, source kinds, and "
                "token counts. Reports include sanitized action events only."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_adapter_client_check_report.json",
            "markdown": out_dir / "stale_kv_adapter_client_check_report.md",
            "events_jsonl": out_dir / "stale_kv_adapter_client_events.jsonl",
        },
    )


def write_stale_kv_adapter_client_check_report(
    report: StaleKvAdapterClientCheckReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_adapter_client_check_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_adapter_client_check_markdown(report),
        encoding="utf-8",
    )
    report.outputs["events_jsonl"].write_text(
        "\n".join(json.dumps(_adapter_event_to_dict(event), sort_keys=True) for event in report.events)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_adapter_client_check_report_to_dict(
    report: StaleKvAdapterClientCheckReport,
) -> dict[str, Any]:
    action_stats = report.action_stats
    client_stats = report.client_stats
    return {
        "schema": STALE_KV_ADAPTER_CLIENT_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "target_url": _redacted_target_url(report.target_url),
        "mode": report.mode,
        "deny_policy": report.deny_policy,
        "timeout_seconds": report.timeout_seconds,
        "summary": {
            "request_count": client_stats.request_count,
            "remote_request_count": client_stats.remote_request_count,
            "local_decision_count": client_stats.local_decision_count,
            "fail_closed_transport_count": client_stats.fail_closed_transport_count,
            "malformed_response_count": client_stats.malformed_response_count,
            "allow_reuse_count": action_stats.allow_reuse_count,
            "deny_reuse_count": action_stats.deny_reuse_count,
            "deny_missing_namespace_count": action_stats.deny_missing_namespace_count,
            "oracle_enforced_count": action_stats.oracle_enforced_count,
            "adapter_observe_reuse_count": action_stats.adapter_observe_reuse_count,
            "adapter_reuse_count": action_stats.adapter_reuse_count,
            "adapter_recompute_count": action_stats.adapter_recompute_count,
            "adapter_reject_count": action_stats.adapter_reject_count,
            "adapter_invalidate_count": action_stats.adapter_invalidate_count,
            "fail_closed_action_count": action_stats.fail_closed_action_count,
            "would_recompute_count": action_stats.would_recompute_count,
            "adapter_violation_count": action_stats.adapter_violation_count,
            "tokens_reused": action_stats.tokens_reused,
            "tokens_recomputed": action_stats.tokens_recomputed,
            "tokens_rejected": action_stats.tokens_rejected,
            "tokens_invalidated": action_stats.tokens_invalidated,
        },
        "events": [_adapter_event_to_dict(event) for event in report.events],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_adapter_client_check_markdown(
    report: StaleKvAdapterClientCheckReport,
) -> str:
    action_stats = report.action_stats
    client_stats = report.client_stats
    lines = [
        "# Locality Stale KV Adapter Client Check",
        "",
        f"Status: `{report.status}`",
        f"Mode: `{report.mode}`",
        f"Deny policy: `{report.deny_policy}`",
        f"Target: `{_redacted_target_url(report.target_url)}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {client_stats.request_count} |",
        f"| Remote adapter calls | {client_stats.remote_request_count} |",
        f"| Local in-process decisions | {client_stats.local_decision_count} |",
        f"| Fail-closed transport fallbacks | {client_stats.fail_closed_transport_count} |",
        f"| Malformed response fallbacks | {client_stats.malformed_response_count} |",
        f"| Adapter reuse actions | {action_stats.adapter_reuse_count} |",
        f"| Adapter observe-only actions | {action_stats.adapter_observe_reuse_count} |",
        f"| Adapter recompute actions | {action_stats.adapter_recompute_count} |",
        f"| Adapter reject actions | {action_stats.adapter_reject_count} |",
        f"| Adapter invalidate actions | {action_stats.adapter_invalidate_count} |",
        f"| Fail-closed actions | {action_stats.fail_closed_action_count} |",
        f"| Contract violations | {action_stats.adapter_violation_count} |",
        f"| Tokens recomputed | {action_stats.tokens_recomputed} |",
        f"| Tokens rejected | {action_stats.tokens_rejected} |",
        f"| Tokens invalidated | {action_stats.tokens_invalidated} |",
        "",
        "## Adapter Events",
        "",
        "| Request | KV | Oracle | Runtime action | Tokens | Diagnostics |",
        "|---|---|---|---|---:|---|",
    ]
    for event in report.events[:50]:
        diagnostics = ",".join((*event.mismatch_fields, *event.missing_fields))
        lines.append(
            "| {request} | {kv} | `{oracle}` | `{runtime}` | {tokens} | {diagnostics} |".format(
                request=_escape_table(event.request_id),
                kv=_escape_table(event.kv_block_id),
                oracle=_escape_table(event.oracle_action),
                runtime=_escape_table(event.runtime_action),
                tokens=event.tokens,
                diagnostics=_escape_table(diagnostics),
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
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(report.evidence["client_boundary"]),
            "",
            str(report.evidence["mutation_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _stale_kv_adapter_client_call(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    target_url: str | None,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
    timeout_seconds: float,
) -> AdapterClientActionResult:
    sanitized_payload = _adapter_request_payload(payload, required_fields=required_fields)
    if target_url is None:
        return AdapterClientActionResult(
            adapt_stale_kv_reuse(
                sanitized_payload,
                required_fields=required_fields,
                mode=mode,
                deny_policy=deny_policy,
            )
        )
    try:
        response = _post_json(target_url, sanitized_payload, timeout_seconds=timeout_seconds)
    except (OSError, urllib.error.URLError):
        return AdapterClientActionResult(
            _fail_closed_event(
                sanitized_payload,
                mode=mode,
                deny_policy=deny_policy,
                reason="Adapter endpoint unavailable; fail closed before KV reuse.",
                diagnostic_field="adapter_endpoint",
            ),
            fail_closed_transport=True,
        )
    try:
        event = _adapter_event_from_response(
            response,
            fallback_payload=sanitized_payload,
            expected_mode=mode,
        )
    except (json.JSONDecodeError, ValueError):
        return AdapterClientActionResult(
            _fail_closed_event(
                sanitized_payload,
                mode=mode,
                deny_policy=deny_policy,
                reason="Adapter endpoint returned malformed action; fail closed before KV reuse.",
                diagnostic_field="adapter_response",
            ),
            malformed_response=True,
        )
    return AdapterClientActionResult(event)


def _adapter_request_payload(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in _IDENTITY_KEYS:
        value = _first_value(payload, (key,))
        if value is None:
            continue
        prefix = "kv" if key in {"kv_block_id", "block_id", "cache_key", "prefix_hash"} else "request"
        sanitized[key] = _safe_label(prefix, str(value))
    for key in _TOKEN_KEYS:
        value = _first_value(payload, (key,))
        if value is not None:
            sanitized[key] = _safe_int(value)
    for key in _NAMESPACE_KEYS:
        value = payload.get(key)
        if isinstance(value, dict):
            sanitized[key] = _sanitized_namespace(value)
    for key in _SOURCE_REF_KEYS:
        refs = _sanitized_source_refs(payload.get(key))
        if refs:
            sanitized[key] = refs
    for key in ("stored", "expected"):
        value = payload.get(key)
        if isinstance(value, dict):
            container = _sanitized_container(value, required_fields=required_fields)
            if container:
                sanitized[key] = container
    return sanitized


def _sanitized_container(
    container: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in ("namespace", "cache_namespace", "kv_namespace"):
        value = container.get(key)
        if isinstance(value, dict):
            sanitized[key] = _sanitized_namespace(value)
    refs = _sanitized_source_refs(container.get("source_refs"))
    if refs:
        sanitized["source_refs"] = refs
    for field in required_fields:
        if field in container and field not in sanitized:
            sanitized[field] = _sanitized_namespace_value(container[field])
    return sanitized


def _sanitized_namespace(namespace: dict[str, Any]) -> dict[str, Any]:
    return {
        _safe_field_name(str(key)): _sanitized_namespace_value(value)
        for key, value in sorted(namespace.items())
        if _safe_field_name(str(key)) != "redacted_field"
    }


def _sanitized_namespace_value(value: Any) -> Any:
    if isinstance(value, str):
        return _hashed_value("value", value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_sanitized_namespace_value(item) for item in value]
    if isinstance(value, dict):
        return _sanitized_namespace(value)
    return _hashed_value("value", str(value))


def _sanitized_source_refs(value: Any) -> list[dict[str, str]]:
    refs = _source_refs_from_value(value)
    return [
        {
            "source_id": _hashed_value("source", ref.source_id),
            "source_kind": _safe_source_kind(ref.kind),
            "version": _hashed_value("version", ref.version),
        }
        for ref in refs
    ]


def _adapter_event_from_response(
    response: dict[str, Any],
    *,
    fallback_payload: dict[str, Any],
    expected_mode: AdapterMode,
) -> AdapterReplayEvent:
    observed_mode = _response_mode(response)
    runtime_action = _response_runtime_action(response)
    oracle_action = _response_oracle_action(response)
    oracle_enforce = _response_bool(response, "oracle_enforce")
    fail_closed = _response_bool(response, "fail_closed")
    would_recompute = _response_bool(response, "would_recompute")
    if (oracle_action == "allow_reuse") is oracle_enforce:
        raise ValueError("adapter response oracle_action and oracle_enforce disagree")
    tokens = _safe_int(response.get("tokens"))
    if tokens == 0:
        tokens = _safe_int(_first_value(fallback_payload, _TOKEN_KEYS))
    mismatch_fields = _safe_field_tuple(response.get("mismatch_fields"))
    if observed_mode != expected_mode:
        mismatch_fields = tuple(sorted({*mismatch_fields, "adapter_response.mode"}))
    missing_fields = _safe_field_tuple(response.get("missing_fields"))
    return AdapterReplayEvent(
        request_id=_safe_label(
            "request",
            _first_string(response, ("request_id",))
            or _first_string(fallback_payload, ("request_id", "step_id", "span_id")),
        ),
        kv_block_id=_safe_label(
            "kv",
            _first_string(response, ("kv_block_id",))
            or _first_string(fallback_payload, ("kv_block_id", "block_id", "cache_key", "prefix_hash")),
        ),
        mode=expected_mode,
        oracle_action=oracle_action,
        oracle_enforce=oracle_enforce,
        runtime_action=runtime_action,
        would_recompute=would_recompute,
        fail_closed=fail_closed,
        tokens=tokens,
        tokens_reused=tokens if runtime_action in {"reuse", "observe_reuse"} else 0,
        tokens_recomputed=tokens if runtime_action == "recompute" else 0,
        tokens_rejected=tokens if runtime_action == "reject" else 0,
        tokens_invalidated=tokens if runtime_action == "invalidate" else 0,
        mismatch_fields=mismatch_fields,
        missing_fields=missing_fields,
        reason="Adapter endpoint returned a sanitized runtime action.",
    )


def _fail_closed_event(
    payload: dict[str, Any],
    *,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
    reason: str,
    diagnostic_field: str,
) -> AdapterReplayEvent:
    runtime_action: AdapterRuntimeAction = deny_policy if mode == "enforce" else "observe_reuse"
    tokens = _safe_int(_first_value(payload, _TOKEN_KEYS))
    return AdapterReplayEvent(
        request_id=_safe_label("request", _first_string(payload, ("request_id", "step_id", "span_id"))),
        kv_block_id=_safe_label(
            "kv",
            _first_string(payload, ("kv_block_id", "block_id", "cache_key", "prefix_hash")),
        ),
        mode=mode,
        oracle_action="deny_missing_namespace",
        oracle_enforce=True,
        runtime_action=runtime_action,
        would_recompute=mode == "observe",
        fail_closed=mode == "enforce",
        tokens=tokens,
        tokens_reused=tokens if runtime_action == "observe_reuse" else 0,
        tokens_recomputed=tokens if runtime_action == "recompute" else 0,
        tokens_rejected=tokens if runtime_action == "reject" else 0,
        tokens_invalidated=tokens if runtime_action == "invalidate" else 0,
        mismatch_fields=(),
        missing_fields=(diagnostic_field,),
        reason=reason,
    )


def _post_json(url: str, payload: dict[str, Any], *, timeout_seconds: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("adapter client response was not a JSON object")
    return parsed


def _client_check_status(
    *,
    mode: AdapterMode,
    client_stats: AdapterClientCheckStats,
    action_stats: AdapterReplayStats,
) -> AdapterReplayStatus:
    if action_stats.adapter_violation_count > 0:
        return "fail"
    if client_stats.fail_closed_transport_count > 0 or client_stats.malformed_response_count > 0:
        return "warn"
    if mode == "observe" and action_stats.oracle_enforced_count > 0:
        return "warn"
    return "pass"


def _client_check_recommendations(
    *,
    mode: AdapterMode,
    client_stats: AdapterClientCheckStats,
    action_stats: AdapterReplayStats,
) -> tuple[dict[str, str], ...]:
    if action_stats.adapter_violation_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix adapter action mapping",
                "rationale": (
                    f"{action_stats.adapter_violation_count} adapter actions violated the "
                    "expected stale-KV fail-closed contract."
                ),
            },
        )
    if client_stats.fail_closed_transport_count > 0 or client_stats.malformed_response_count > 0:
        return (
            {
                "priority": "high",
                "title": "Keep the fail-closed fallback in the runtime hook",
                "rationale": (
                    f"{client_stats.fail_closed_transport_count} transport failures and "
                    f"{client_stats.malformed_response_count} malformed responses were "
                    "converted to non-reuse actions."
                ),
            },
        )
    if mode == "observe" and action_stats.oracle_enforced_count > 0:
        return (
            {
                "priority": "high",
                "title": "Test enforce mode on a disposable runtime",
                "rationale": (
                    f"{action_stats.oracle_enforced_count} cache hits would have been "
                    "recomputed, rejected, or invalidated by the client."
                ),
            },
        )
    if action_stats.fail_closed_action_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Wire the client into the cache-hit path",
                "rationale": (
                    f"{action_stats.fail_closed_action_count} cache hits returned concrete "
                    "non-reuse runtime actions."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Run the client check against a live adapter build",
            "rationale": "All checked cache hits were safe to reuse.",
        },
    )


def _adapter_endpoint(target_url: str | None) -> str:
    if target_url is None:
        raise ValueError("adapter client target URL is required")
    stripped = target_url.strip().rstrip("/")
    if not stripped:
        raise ValueError("adapter client target URL is required")
    if stripped.endswith("/v1/stale-kv/adapt"):
        return stripped
    return stripped + "/v1/stale-kv/adapt"


def _redacted_target_url(target_url: str | None) -> str:
    if target_url is None:
        return "in_process"
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url
    return "<redacted-adapter-endpoint>"


def _response_mode(response: dict[str, Any]) -> AdapterMode:
    value = response.get("mode")
    if value in {"observe", "enforce"}:
        return cast(AdapterMode, value)
    raise ValueError("adapter response omitted valid mode")


def _response_runtime_action(response: dict[str, Any]) -> AdapterRuntimeAction:
    value = response.get("runtime_action")
    if value in _RUNTIME_ACTIONS:
        return cast(AdapterRuntimeAction, value)
    raise ValueError("adapter response omitted valid runtime_action")


def _response_oracle_action(response: dict[str, Any]) -> OracleAction:
    value = response.get("oracle_action")
    if value in _ORACLE_ACTIONS:
        return cast(OracleAction, value)
    raise ValueError("adapter response omitted valid oracle_action")


def _response_bool(response: dict[str, Any], key: str) -> bool:
    value = response.get(key)
    if isinstance(value, bool):
        return value
    raise ValueError(f"adapter response omitted boolean {key}")


def _safe_field_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    fields = [_safe_field_name(item) for item in value if isinstance(item, str)]
    return tuple(sorted({field for field in fields if field != "redacted_field"}))


def _safe_field_name(value: str) -> str:
    raw = value.strip()
    if RAW_PATH_PATTERN.search(raw) or SECRET_PATTERN.search(raw):
        return "redacted_field"
    if _FIELD_NAME_PATTERN.fullmatch(raw):
        return raw
    return "redacted_field"


def _safe_source_kind(value: str) -> str:
    raw = value.strip().lower()
    if _FIELD_NAME_PATTERN.fullmatch(raw):
        return raw
    return "unknown"


def _hashed_value(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.strip().encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}" if value.strip() else f"{prefix}-unknown"


def _assert_adapter_client_check_artifacts_safe(
    report: StaleKvAdapterClientCheckReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV adapter client check artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV adapter client check artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV adapter client check artifact leaked raw text field name: {forbidden}"
            )
