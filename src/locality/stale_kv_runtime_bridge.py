from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import (
    AdapterDenyPolicy,
    AdapterMode,
    AdapterReplayEvent,
    AdapterReplayStatus,
    AdapterRuntimeAction,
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
from locality.stale_kv_runtime_proof import (
    StaleKvRuntimeProofReport,
    run_stale_kv_runtime_proof_packet,
    stale_kv_runtime_proof_report_to_dict,
)

STALE_KV_RUNTIME_BRIDGE_SCHEMA = "locality-stale-kv-runtime-bridge-check-v1"


@dataclass(frozen=True)
class RuntimeBridgeStats:
    request_count: int
    hook_event_count: int
    runtime_outcome_event_count: int
    fail_closed_transport_count: int
    malformed_response_count: int
    adapter_reuse_count: int
    adapter_recompute_count: int
    adapter_reject_count: int
    adapter_invalidate_count: int
    fail_closed_action_count: int
    tokens_reused: int
    tokens_recomputed: int
    tokens_rejected: int
    tokens_invalidated: int


@dataclass(frozen=True)
class StaleKvRuntimeBridgeReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    target_url: str | None
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    timeout_seconds: float
    stats: RuntimeBridgeStats
    proof_report: StaleKvRuntimeProofReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class StaleKvRuntimeBridge:
    """Reference hook bridge for runtimes that want proof-compatible stale-KV logs."""

    def __init__(
        self,
        *,
        required_fields: tuple[str, ...],
        event_log_path: Path,
        target_url: str | None = None,
        mode: AdapterMode = "enforce",
        deny_policy: AdapterDenyPolicy = "recompute",
        timeout_seconds: float = 5.0,
    ) -> None:
        _validate_adapter_options(mode=mode, deny_policy=deny_policy)
        if timeout_seconds <= 0:
            raise ValueError("runtime bridge timeout must be positive")
        self.required_fields = required_fields
        self.event_log_path = event_log_path
        self.target_url = target_url
        self.mode = mode
        self.deny_policy = deny_policy
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self.event_log_path.parent.mkdir(parents=True, exist_ok=True)

    def before_kv_reuse(self, payload: dict[str, Any]) -> AdapterClientActionResult:
        """Return the runtime action and append the hook decision event."""

        result = stale_kv_adapter_client_call(
            payload,
            required_fields=self.required_fields,
            target_url=self.target_url,
            mode=self.mode,
            deny_policy=self.deny_policy,
            timeout_seconds=self.timeout_seconds,
        )
        self._append_event(_adapter_event_to_dict(result.event))
        return result

    def record_runtime_outcome(
        self,
        event: AdapterReplayEvent,
        *,
        runtime_action: AdapterRuntimeAction | None = None,
        tokens: int | None = None,
    ) -> dict[str, Any]:
        """Append the runtime outcome that obeyed a prior hook decision."""

        outcome = runtime_action or event.runtime_action
        token_count = max(0, event.tokens if tokens is None else tokens)
        payload = _runtime_outcome_event(event, runtime_action=outcome, tokens=token_count)
        self._append_event(payload)
        return payload

    def _append_event(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, sort_keys=True) + "\n"
        with self._lock:
            with self.event_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)


def run_stale_kv_runtime_bridge_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeBridgeReport:
    """Exercise the reference runtime bridge and prove its emitted trace."""

    report = profile_stale_kv_runtime_bridge_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    write_stale_kv_runtime_bridge_report(report)
    _assert_runtime_bridge_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_bridge_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeBridgeReport:
    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    if timeout_seconds <= 0:
        raise ValueError("runtime bridge timeout must be positive")
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV runtime bridge request path does not contain JSON/JSONL requests")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "stale_kv_runtime_bridge_trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    bridge = StaleKvRuntimeBridge(
        required_fields=_load_required_namespace_fields(contract_path),
        event_log_path=trace_path,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    results: list[AdapterClientActionResult] = []
    outcome_events: list[dict[str, Any]] = []
    for row in rows:
        result = bridge.before_kv_reuse(row)
        results.append(result)
        outcome_events.append(bridge.record_runtime_outcome(result.event))
    stats = _runtime_bridge_stats(results=tuple(results), outcome_events=tuple(outcome_events))
    proof_report = run_stale_kv_runtime_proof_packet(
        trace_path=trace_path,
        out_dir=out_dir / "proof",
    )
    status = _runtime_bridge_status(
        proof_report=proof_report,
        stats=stats,
        mode=mode,
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvRuntimeBridgeReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
        stats=stats,
        proof_report=proof_report,
        recommendations=_runtime_bridge_recommendations(
            status=status,
            proof_report=proof_report,
            stats=stats,
            mode=mode,
        ),
        evidence={
            "bridge_boundary": (
                "The reference bridge is the minimal runtime integration surface: call "
                "before_kv_reuse before a cache hit is materialized, obey the returned "
                "runtime_action, and record the actual runtime outcome."
            ),
            "mutation_boundary": (
                "This check does not patch vLLM, SGLang, LMCache, Ollama, or a hosted "
                "endpoint. It exercises the bridge and emits the trace format a real "
                "runtime patch should produce."
            ),
            "proof_boundary": (
                "The nested proof packet verifies this emitted trace only. Real runtime "
                "claims require traces captured from the patched serving path."
            ),
            "privacy_boundary": (
                "The bridge writes sanitized adapter action events and sanitized runtime "
                "outcome events only. Raw prompts, tool output, source text, local paths, "
                "and credential-shaped values are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_bridge_report.json",
            "markdown": out_dir / "stale_kv_runtime_bridge_report.md",
            "runtime_trace_jsonl": trace_path,
        },
    )


def write_stale_kv_runtime_bridge_report(report: StaleKvRuntimeBridgeReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_bridge_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_bridge_markdown(report),
        encoding="utf-8",
    )


def stale_kv_runtime_bridge_report_to_dict(
    report: StaleKvRuntimeBridgeReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_RUNTIME_BRIDGE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "requests": _shareable_path_label(report.request_path),
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "mode": report.mode,
        "deny_policy": report.deny_policy,
        "target_url": _redacted_target_url(report.target_url),
        "timeout_seconds": report.timeout_seconds,
        "summary": {
            "request_count": stats.request_count,
            "hook_event_count": stats.hook_event_count,
            "runtime_outcome_event_count": stats.runtime_outcome_event_count,
            "fail_closed_transport_count": stats.fail_closed_transport_count,
            "malformed_response_count": stats.malformed_response_count,
            "adapter_reuse_count": stats.adapter_reuse_count,
            "adapter_recompute_count": stats.adapter_recompute_count,
            "adapter_reject_count": stats.adapter_reject_count,
            "adapter_invalidate_count": stats.adapter_invalidate_count,
            "fail_closed_action_count": stats.fail_closed_action_count,
            "tokens_reused": stats.tokens_reused,
            "tokens_recomputed": stats.tokens_recomputed,
            "tokens_rejected": stats.tokens_rejected,
            "tokens_invalidated": stats.tokens_invalidated,
            "proof_status": report.proof_report.status,
        },
        "proof": {
            "status": report.proof_report.status,
            "claim": stale_kv_runtime_proof_report_to_dict(report.proof_report)["claim"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_runtime_bridge_markdown(report: StaleKvRuntimeBridgeReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Runtime Bridge Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Hook events emitted | {stats.hook_event_count} |",
        f"| Runtime outcome events emitted | {stats.runtime_outcome_event_count} |",
        f"| Proof status | `{report.proof_report.status}` |",
        f"| Reuse actions | {stats.adapter_reuse_count} |",
        f"| Recompute actions | {stats.adapter_recompute_count} |",
        f"| Reject actions | {stats.adapter_reject_count} |",
        f"| Invalidate actions | {stats.adapter_invalidate_count} |",
        f"| Fail-closed transport fallbacks | {stats.fail_closed_transport_count} |",
        f"| Malformed response fallbacks | {stats.malformed_response_count} |",
        f"| Tokens reused | {stats.tokens_reused} |",
        f"| Tokens recomputed | {stats.tokens_recomputed} |",
        f"| Tokens rejected | {stats.tokens_rejected} |",
        f"| Tokens invalidated | {stats.tokens_invalidated} |",
        "",
        "## Generated Artifacts",
        "",
        "| Artifact | Purpose |",
        "|---|---|",
        "| `stale_kv_runtime_bridge_trace.jsonl` | Proof-compatible hook decision and runtime outcome events. |",
        "| `proof/` | Nested stale-KV runtime proof packet over the emitted trace. |",
        "",
        "## Recommendations",
        "",
        "| Priority | Title | Rationale |",
        "|---|---|---|",
    ]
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
            str(report.evidence["bridge_boundary"]),
            "",
            str(report.evidence["mutation_boundary"]),
            "",
            str(report.evidence["proof_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _runtime_outcome_event(
    event: AdapterReplayEvent,
    *,
    runtime_action: AdapterRuntimeAction,
    tokens: int,
) -> dict[str, Any]:
    if runtime_action in {"reuse", "observe_reuse"}:
        return {
            "event_type": "kv_hit",
            "request_id": event.request_id,
            "kv_block_id": event.kv_block_id,
            "matched_tokens": tokens,
            "runtime_outcome": "reused",
        }
    if runtime_action == "recompute":
        return {
            "event_type": "llm_answer",
            "request_id": event.request_id,
            "kv_block_id": event.kv_block_id,
            "runtime_outcome": "recomputed",
            "recompute_tokens": tokens,
        }
    if runtime_action == "reject":
        return {
            "event_type": "request_rejected",
            "request_id": event.request_id,
            "kv_block_id": event.kv_block_id,
            "runtime_outcome": "rejected",
            "status_code": 409,
            "tokens": tokens,
        }
    return {
        "event_type": "kv_evict",
        "request_id": event.request_id,
        "kv_block_id": event.kv_block_id,
        "runtime_outcome": "invalidated",
        "tokens": tokens,
    }


def _runtime_bridge_stats(
    *,
    results: tuple[AdapterClientActionResult, ...],
    outcome_events: tuple[dict[str, Any], ...],
) -> RuntimeBridgeStats:
    events = tuple(result.event for result in results)
    action_stats = _stats_from_events(events)
    return RuntimeBridgeStats(
        request_count=len(events),
        hook_event_count=len(events),
        runtime_outcome_event_count=len(outcome_events),
        fail_closed_transport_count=sum(1 for result in results if result.fail_closed_transport),
        malformed_response_count=sum(1 for result in results if result.malformed_response),
        adapter_reuse_count=action_stats.adapter_reuse_count,
        adapter_recompute_count=action_stats.adapter_recompute_count,
        adapter_reject_count=action_stats.adapter_reject_count,
        adapter_invalidate_count=action_stats.adapter_invalidate_count,
        fail_closed_action_count=action_stats.fail_closed_action_count,
        tokens_reused=action_stats.tokens_reused,
        tokens_recomputed=action_stats.tokens_recomputed,
        tokens_rejected=action_stats.tokens_rejected,
        tokens_invalidated=action_stats.tokens_invalidated,
    )


def _runtime_bridge_status(
    *,
    proof_report: StaleKvRuntimeProofReport,
    stats: RuntimeBridgeStats,
    mode: AdapterMode,
) -> AdapterReplayStatus:
    if proof_report.status == "fail":
        return "fail"
    if (
        proof_report.status == "warn"
        or stats.fail_closed_transport_count > 0
        or stats.malformed_response_count > 0
        or mode == "observe"
    ):
        return "warn"
    return "pass"


def _runtime_bridge_recommendations(
    *,
    status: AdapterReplayStatus,
    proof_report: StaleKvRuntimeProofReport,
    stats: RuntimeBridgeStats,
    mode: AdapterMode,
) -> tuple[dict[str, str], ...]:
    if proof_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix bridge outcome emission before runtime integration",
                "rationale": "The nested proof packet found unsafe reuse or missing adjustment evidence.",
            },
        )
    if stats.fail_closed_transport_count > 0 or stats.malformed_response_count > 0:
        return (
            {
                "priority": "high",
                "title": "Keep the bridge fail-closed on adapter errors",
                "rationale": (
                    f"{stats.fail_closed_transport_count} transport failures and "
                    f"{stats.malformed_response_count} malformed responses were converted "
                    "to non-reuse runtime outcomes."
                ),
            },
        )
    if mode == "observe" or status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Run the bridge in enforce mode on a disposable runtime",
                "rationale": (
                    "The emitted trace is useful, but the full runtime proof needs enforce "
                    "mode with blocking actions and matching outcomes."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Patch the bridge into the real cache-hit path",
            "rationale": (
                "The bridge emitted proof-compatible hook decisions and runtime outcomes "
                "for every checked request."
            ),
        },
    )


def _redacted_target_url(target_url: str | None) -> str:
    if target_url is None:
        return "in_process"
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url
    return "<redacted-adapter-endpoint>"


def _artifact_paths(report: StaleKvRuntimeBridgeReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.proof_report.outputs.values(),
        *report.proof_report.trace_report.outputs.values(),
        *report.proof_report.adjustment_report.outputs.values(),
    )


def _assert_runtime_bridge_artifacts_safe(report: StaleKvRuntimeBridgeReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime bridge artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime bridge artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV runtime bridge artifact leaked raw text field name: {forbidden}"
            )
