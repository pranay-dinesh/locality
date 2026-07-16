from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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
from locality.stale_kv_adapter_client import (
    AdapterClientActionResult,
    stale_kv_adapter_client_call,
)
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS, _read_json_events
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle import OracleAction

STALE_KV_RUNTIME_HOOK_CHECK_SCHEMA = "locality-stale-kv-runtime-hook-check-v1"

RuntimeHookOutcome = Literal["reuse_allowed", "reuse_blocked", "observe_only"]

_BLOCKING_ACTIONS = {"recompute", "reject", "invalidate"}


@dataclass(frozen=True)
class RuntimeHookDecision:
    request_id: str
    kv_block_id: str
    mode: AdapterMode
    expected_oracle_action: OracleAction
    observed_oracle_action: OracleAction
    expected_runtime_action: AdapterRuntimeAction
    observed_runtime_action: AdapterRuntimeAction
    hook_outcome: RuntimeHookOutcome
    contract_match: bool
    reuse_allowed: bool
    reuse_blocked: bool
    stale_reuse_prevented: bool
    observed_risky_reuse: bool
    unsafe_reuse: bool
    transport_fallback: bool
    malformed_response_fallback: bool
    fail_closed: bool
    tokens: int
    mismatch_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class RuntimeHookStats:
    request_count: int
    remote_request_count: int
    local_decision_count: int
    fail_closed_transport_count: int
    malformed_response_count: int
    reuse_allowed_count: int
    reuse_blocked_count: int
    observe_only_count: int
    stale_reuse_prevented_count: int
    observed_risky_reuse_count: int
    unsafe_reuse_count: int
    contract_match_count: int
    contract_mismatch_count: int
    fresh_reuse_blocked_count: int


@dataclass(frozen=True)
class StaleKvRuntimeHookCheckReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    target_url: str | None
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    timeout_seconds: float
    hook_stats: RuntimeHookStats
    adapter_stats: AdapterReplayStats
    decisions: tuple[RuntimeHookDecision, ...]
    events: tuple[AdapterReplayEvent, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def locality_kv_reuse_guard_decide(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> RuntimeHookDecision:
    """Return the decision a KV cache hook should obey before reusing a block."""

    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    expected = adapt_stale_kv_reuse(
        payload,
        required_fields=required_fields,
        mode=mode,
        deny_policy=deny_policy,
    )
    result = stale_kv_adapter_client_call(
        payload,
        required_fields=required_fields,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    return _runtime_hook_decision_from_result(
        expected=expected,
        result=result,
        mode=mode,
    )


def run_stale_kv_runtime_hook_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeHookCheckReport:
    """Check that a runtime hook would block stale or ambiguous KV reuse."""

    report = profile_stale_kv_runtime_hook_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    write_stale_kv_runtime_hook_check_report(report)
    _assert_runtime_hook_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_hook_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeHookCheckReport:
    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    if timeout_seconds <= 0:
        raise ValueError("runtime hook timeout must be positive")
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV runtime hook request path does not contain JSON/JSONL requests")
    required_fields = _load_required_namespace_fields(contract_path)
    results = tuple(
        _runtime_hook_decision_and_event(
            row,
            required_fields=required_fields,
            target_url=target_url,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
        for row in rows
    )
    decisions = tuple(decision for decision, _event in results)
    events = tuple(event for _decision, event in results)
    hook_stats = _hook_stats_from_decisions(
        decisions,
        target_url=target_url,
    )
    adapter_stats = _stats_from_events(events)
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvRuntimeHookCheckReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_runtime_hook_status(hook_stats),
        request_path=request_path,
        contract_path=contract_path,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
        hook_stats=hook_stats,
        adapter_stats=adapter_stats,
        decisions=decisions[:500],
        events=events[:500],
        recommendations=_runtime_hook_recommendations(hook_stats),
        evidence={
            "runtime_hook_boundary": (
                "This check exercises the smallest runtime-hook contract: call the "
                "adapter client before KV reuse, allow safe hits, and turn stale or "
                "ambiguous hits into recompute, reject, or invalidate actions."
            ),
            "reference_check": (
                "For validation, Locality computes a local reference action for each "
                "request and compares it with the observed hook action. This catches "
                "endpoints that would accidentally allow stale reuse."
            ),
            "claim_boundary": (
                "Passing means this hook decision path is fail-closed for the checked "
                "requests. It does not prove an unmodified serving runtime actually "
                "invokes the hook before every KV reuse."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV labels, action names, diagnostics, "
                "and token counts only. Raw prompts, tool outputs, local paths, source "
                "text, and credentials are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_hook_check_report.json",
            "markdown": out_dir / "stale_kv_runtime_hook_check_report.md",
            "decisions_jsonl": out_dir / "stale_kv_runtime_hook_decisions.jsonl",
            "events_jsonl": out_dir / "stale_kv_runtime_hook_adapter_events.jsonl",
        },
    )


def write_stale_kv_runtime_hook_check_report(
    report: StaleKvRuntimeHookCheckReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_hook_check_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_hook_check_markdown(report),
        encoding="utf-8",
    )
    report.outputs["decisions_jsonl"].write_text(
        "\n".join(
            json.dumps(_runtime_hook_decision_to_dict(decision), sort_keys=True)
            for decision in report.decisions
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["events_jsonl"].write_text(
        "\n".join(json.dumps(_adapter_event_to_dict(event), sort_keys=True) for event in report.events)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_runtime_hook_check_report_to_dict(
    report: StaleKvRuntimeHookCheckReport,
) -> dict[str, Any]:
    hook_stats = report.hook_stats
    adapter_stats = report.adapter_stats
    return {
        "schema": STALE_KV_RUNTIME_HOOK_CHECK_SCHEMA,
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
            "request_count": hook_stats.request_count,
            "remote_request_count": hook_stats.remote_request_count,
            "local_decision_count": hook_stats.local_decision_count,
            "fail_closed_transport_count": hook_stats.fail_closed_transport_count,
            "malformed_response_count": hook_stats.malformed_response_count,
            "reuse_allowed_count": hook_stats.reuse_allowed_count,
            "reuse_blocked_count": hook_stats.reuse_blocked_count,
            "observe_only_count": hook_stats.observe_only_count,
            "stale_reuse_prevented_count": hook_stats.stale_reuse_prevented_count,
            "observed_risky_reuse_count": hook_stats.observed_risky_reuse_count,
            "unsafe_reuse_count": hook_stats.unsafe_reuse_count,
            "contract_match_count": hook_stats.contract_match_count,
            "contract_mismatch_count": hook_stats.contract_mismatch_count,
            "fresh_reuse_blocked_count": hook_stats.fresh_reuse_blocked_count,
            "adapter_recompute_count": adapter_stats.adapter_recompute_count,
            "adapter_reject_count": adapter_stats.adapter_reject_count,
            "adapter_invalidate_count": adapter_stats.adapter_invalidate_count,
            "tokens_reused": adapter_stats.tokens_reused,
            "tokens_recomputed": adapter_stats.tokens_recomputed,
            "tokens_rejected": adapter_stats.tokens_rejected,
            "tokens_invalidated": adapter_stats.tokens_invalidated,
        },
        "decisions": [_runtime_hook_decision_to_dict(decision) for decision in report.decisions],
        "adapter_events": [_adapter_event_to_dict(event) for event in report.events],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_runtime_hook_check_markdown(
    report: StaleKvRuntimeHookCheckReport,
) -> str:
    stats = report.hook_stats
    adapter_stats = report.adapter_stats
    lines = [
        "# Locality Stale KV Runtime Hook Check",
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
        f"| Requests | {stats.request_count} |",
        f"| Remote adapter calls | {stats.remote_request_count} |",
        f"| Local decisions | {stats.local_decision_count} |",
        f"| Reuse allowed | {stats.reuse_allowed_count} |",
        f"| Reuse blocked | {stats.reuse_blocked_count} |",
        f"| Observe-only decisions | {stats.observe_only_count} |",
        f"| Stale/ambiguous reuse prevented | {stats.stale_reuse_prevented_count} |",
        f"| Observed risky reuse | {stats.observed_risky_reuse_count} |",
        f"| Unsafe reuse | {stats.unsafe_reuse_count} |",
        f"| Contract mismatches | {stats.contract_mismatch_count} |",
        f"| Fail-closed transport fallbacks | {stats.fail_closed_transport_count} |",
        f"| Malformed response fallbacks | {stats.malformed_response_count} |",
        f"| Fresh reuse blocked | {stats.fresh_reuse_blocked_count} |",
        f"| Tokens recomputed | {adapter_stats.tokens_recomputed} |",
        f"| Tokens rejected | {adapter_stats.tokens_rejected} |",
        f"| Tokens invalidated | {adapter_stats.tokens_invalidated} |",
        "",
        "## Hook Decisions",
        "",
        "| Request | KV | Expected | Observed | Outcome | Unsafe | Diagnostics |",
        "|---|---|---|---|---|---:|---|",
    ]
    for decision in report.decisions[:50]:
        diagnostics = ",".join((*decision.mismatch_fields, *decision.missing_fields))
        lines.append(
            "| {request} | {kv} | `{expected}` | `{observed}` | `{outcome}` | {unsafe} | {diagnostics} |".format(
                request=_escape_table(decision.request_id),
                kv=_escape_table(decision.kv_block_id),
                expected=_escape_table(decision.expected_runtime_action),
                observed=_escape_table(decision.observed_runtime_action),
                outcome=_escape_table(decision.hook_outcome),
                unsafe="yes" if decision.unsafe_reuse else "no",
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
            str(report.evidence["runtime_hook_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _runtime_hook_decision_and_event(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    target_url: str | None,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
    timeout_seconds: float,
) -> tuple[RuntimeHookDecision, AdapterReplayEvent]:
    expected = adapt_stale_kv_reuse(
        payload,
        required_fields=required_fields,
        mode=mode,
        deny_policy=deny_policy,
    )
    result = stale_kv_adapter_client_call(
        payload,
        required_fields=required_fields,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    decision = _runtime_hook_decision_from_result(
        expected=expected,
        result=result,
        mode=mode,
    )
    return decision, result.event


def _runtime_hook_decision_from_result(
    *,
    expected: AdapterReplayEvent,
    result: AdapterClientActionResult,
    mode: AdapterMode,
) -> RuntimeHookDecision:
    observed = result.event
    hook_outcome = _hook_outcome(mode=mode, action=observed.runtime_action)
    reuse_allowed = hook_outcome == "reuse_allowed"
    reuse_blocked = hook_outcome == "reuse_blocked"
    reference_enforces = expected.oracle_enforce
    observed_risky_reuse = mode == "observe" and reference_enforces
    unsafe_reuse = mode == "enforce" and reference_enforces and reuse_allowed
    stale_reuse_prevented = reference_enforces and reuse_blocked
    contract_match = _runtime_hook_contract_match(
        expected=expected,
        observed=observed,
        result=result,
        mode=mode,
    )
    return RuntimeHookDecision(
        request_id=observed.request_id,
        kv_block_id=observed.kv_block_id,
        mode=mode,
        expected_oracle_action=expected.oracle_action,
        observed_oracle_action=observed.oracle_action,
        expected_runtime_action=expected.runtime_action,
        observed_runtime_action=observed.runtime_action,
        hook_outcome=hook_outcome,
        contract_match=contract_match,
        reuse_allowed=reuse_allowed,
        reuse_blocked=reuse_blocked,
        stale_reuse_prevented=stale_reuse_prevented,
        observed_risky_reuse=observed_risky_reuse,
        unsafe_reuse=unsafe_reuse,
        transport_fallback=result.fail_closed_transport,
        malformed_response_fallback=result.malformed_response,
        fail_closed=observed.fail_closed,
        tokens=observed.tokens,
        mismatch_fields=tuple(sorted({*expected.mismatch_fields, *observed.mismatch_fields})),
        missing_fields=tuple(sorted({*expected.missing_fields, *observed.missing_fields})),
        reason=observed.reason,
    )


def _runtime_hook_contract_match(
    *,
    expected: AdapterReplayEvent,
    observed: AdapterReplayEvent,
    result: AdapterClientActionResult,
    mode: AdapterMode,
) -> bool:
    if mode == "observe":
        return observed.runtime_action == "observe_reuse"
    if expected.oracle_enforce:
        return observed.runtime_action in _BLOCKING_ACTIONS and observed.fail_closed
    if result.fail_closed_transport or result.malformed_response:
        return observed.runtime_action in _BLOCKING_ACTIONS and observed.fail_closed
    return observed.runtime_action == "reuse" and not observed.fail_closed


def _hook_outcome(
    *,
    mode: AdapterMode,
    action: AdapterRuntimeAction,
) -> RuntimeHookOutcome:
    if mode == "observe":
        return "observe_only"
    if action == "reuse":
        return "reuse_allowed"
    return "reuse_blocked"


def _hook_stats_from_decisions(
    decisions: tuple[RuntimeHookDecision, ...],
    *,
    target_url: str | None,
) -> RuntimeHookStats:
    return RuntimeHookStats(
        request_count=len(decisions),
        remote_request_count=len(decisions) if target_url is not None else 0,
        local_decision_count=len(decisions) if target_url is None else 0,
        fail_closed_transport_count=sum(1 for decision in decisions if decision.transport_fallback),
        malformed_response_count=sum(
            1 for decision in decisions if decision.malformed_response_fallback
        ),
        reuse_allowed_count=sum(1 for decision in decisions if decision.reuse_allowed),
        reuse_blocked_count=sum(1 for decision in decisions if decision.reuse_blocked),
        observe_only_count=sum(1 for decision in decisions if decision.hook_outcome == "observe_only"),
        stale_reuse_prevented_count=sum(
            1 for decision in decisions if decision.stale_reuse_prevented
        ),
        observed_risky_reuse_count=sum(
            1 for decision in decisions if decision.observed_risky_reuse
        ),
        unsafe_reuse_count=sum(1 for decision in decisions if decision.unsafe_reuse),
        contract_match_count=sum(1 for decision in decisions if decision.contract_match),
        contract_mismatch_count=sum(1 for decision in decisions if not decision.contract_match),
        fresh_reuse_blocked_count=sum(
            1
            for decision in decisions
            if decision.expected_oracle_action == "allow_reuse" and decision.reuse_blocked
        ),
    )


def _runtime_hook_status(stats: RuntimeHookStats) -> AdapterReplayStatus:
    if stats.unsafe_reuse_count > 0 or stats.contract_mismatch_count > 0:
        return "fail"
    if (
        stats.fail_closed_transport_count > 0
        or stats.malformed_response_count > 0
        or stats.observed_risky_reuse_count > 0
        or stats.fresh_reuse_blocked_count > 0
    ):
        return "warn"
    return "pass"


def _runtime_hook_recommendations(
    stats: RuntimeHookStats,
) -> tuple[dict[str, str], ...]:
    if stats.unsafe_reuse_count > 0:
        return (
            {
                "priority": "high",
                "title": "Stop unsafe KV reuse before runtime integration",
                "rationale": (
                    f"{stats.unsafe_reuse_count} stale or ambiguous cache hits would have "
                    "been allowed to reuse KV."
                ),
            },
        )
    if stats.contract_mismatch_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix hook action contract mismatches",
                "rationale": f"{stats.contract_mismatch_count} hook decisions differed from the reference contract.",
            },
        )
    if stats.fail_closed_transport_count > 0 or stats.malformed_response_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Treat adapter health as a production readiness gate",
                "rationale": (
                    f"{stats.fail_closed_transport_count} transport failures and "
                    f"{stats.malformed_response_count} malformed responses were made safe "
                    "by blocking reuse, but they would add recompute cost."
                ),
            },
        )
    if stats.observed_risky_reuse_count > 0:
        return (
            {
                "priority": "high",
                "title": "Switch the hook from observe to enforce on a disposable runtime",
                "rationale": (
                    f"{stats.observed_risky_reuse_count} cache hits were risky in observe "
                    "mode and need a blocking action before production claims."
                ),
            },
        )
    if stats.stale_reuse_prevented_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Port this hook to the runtime cache-hit path",
                "rationale": (
                    f"{stats.stale_reuse_prevented_count} stale or ambiguous cache hits "
                    "were converted into non-reuse actions."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep collecting mutating-source traces",
            "rationale": "The checked cache hits were safe to reuse under the current contract.",
        },
    )


def _runtime_hook_decision_to_dict(decision: RuntimeHookDecision) -> dict[str, Any]:
    return {
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "mode": decision.mode,
        "expected_oracle_action": decision.expected_oracle_action,
        "observed_oracle_action": decision.observed_oracle_action,
        "expected_runtime_action": decision.expected_runtime_action,
        "observed_runtime_action": decision.observed_runtime_action,
        "hook_outcome": decision.hook_outcome,
        "contract_match": decision.contract_match,
        "reuse_allowed": decision.reuse_allowed,
        "reuse_blocked": decision.reuse_blocked,
        "stale_reuse_prevented": decision.stale_reuse_prevented,
        "observed_risky_reuse": decision.observed_risky_reuse,
        "unsafe_reuse": decision.unsafe_reuse,
        "transport_fallback": decision.transport_fallback,
        "malformed_response_fallback": decision.malformed_response_fallback,
        "fail_closed": decision.fail_closed,
        "tokens": decision.tokens,
        "mismatch_fields": list(decision.mismatch_fields),
        "missing_fields": list(decision.missing_fields),
        "reason": decision.reason,
    }


def _redacted_target_url(target_url: str | None) -> str:
    if target_url is None:
        return "in_process"
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url
    return "<redacted-adapter-endpoint>"


def _assert_runtime_hook_artifacts_safe(
    report: StaleKvRuntimeHookCheckReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime hook artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime hook artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV runtime hook artifact leaked raw text field name: {forbidden}")
