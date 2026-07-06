from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS, _read_json_events
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle import (
    OracleAction,
    StaleKvOracleDecision,
    decide_stale_kv_reuse_fail_closed,
    oracle_decision_to_dict,
)

STALE_KV_ADAPTER_REPLAY_SCHEMA = "locality-stale-kv-adapter-replay-v1"
STALE_KV_ADAPTER_EVENT_SCHEMA = "locality-stale-kv-adapter-event-v1"

AdapterMode = Literal["observe", "enforce"]
AdapterDenyPolicy = Literal["recompute", "reject", "invalidate"]
AdapterRuntimeAction = Literal["observe_reuse", "reuse", "recompute", "reject", "invalidate"]
AdapterReplayStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class AdapterReplayEvent:
    request_id: str
    kv_block_id: str
    mode: AdapterMode
    oracle_action: OracleAction
    oracle_enforce: bool
    runtime_action: AdapterRuntimeAction
    would_recompute: bool
    fail_closed: bool
    tokens: int
    tokens_reused: int
    tokens_recomputed: int
    tokens_rejected: int
    tokens_invalidated: int
    mismatch_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class AdapterReplayStats:
    request_count: int
    allow_reuse_count: int
    deny_reuse_count: int
    deny_missing_namespace_count: int
    oracle_enforced_count: int
    adapter_observe_reuse_count: int
    adapter_reuse_count: int
    adapter_recompute_count: int
    adapter_reject_count: int
    adapter_invalidate_count: int
    fail_closed_action_count: int
    would_recompute_count: int
    adapter_violation_count: int
    tokens_reused: int
    tokens_recomputed: int
    tokens_rejected: int
    tokens_invalidated: int


@dataclass(frozen=True)
class StaleKvAdapterReplayReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    decisions: tuple[StaleKvOracleDecision, ...]
    events: tuple[AdapterReplayEvent, ...]
    stats: AdapterReplayStats
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_adapter_replay(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvAdapterReplayReport:
    """Replay oracle requests through a concrete fail-closed adapter action policy."""

    report = profile_stale_kv_adapter_replay(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        mode=mode,
        deny_policy=deny_policy,
    )
    write_stale_kv_adapter_replay_report(report)
    _assert_adapter_replay_artifacts_safe(report)
    return report


def adapt_stale_kv_reuse(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
) -> AdapterReplayEvent:
    """Map one runtime cache-hit payload to a sanitized adapter action event."""

    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    decision = decide_stale_kv_reuse_fail_closed(payload, required_fields=required_fields)
    return _adapter_event_from_decision(
        decision=decision,
        mode=mode,
        deny_policy=deny_policy,
    )


def build_stale_kv_adapter_handler(
    *,
    contract_path: Path,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    event_log_path: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Build a small HTTP sidecar that returns adapter actions for cache hits."""

    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    required_fields = _load_required_namespace_fields(contract_path)
    lock = threading.Lock()

    class StaleKvAdapterHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") != "/health":
                self._send_json({"error": "not_found"}, status=404)
                return
            self._send_json(
                {
                    "schema": "locality-stale-kv-adapter-health-v1",
                    "status": "ok",
                    "action_endpoint": "/v1/stale-kv/adapt",
                    "mode": mode,
                    "deny_policy": deny_policy,
                }
            )

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/stale-kv/adapt":
                self._send_json({"error": "not_found"}, status=404)
                return
            try:
                payload = self._read_json_body()
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json({"error": "bad_request", "message": str(exc)}, status=400)
                return
            event = adapt_stale_kv_reuse(
                payload,
                required_fields=required_fields,
                mode=mode,
                deny_policy=deny_policy,
            )
            response = _adapter_event_to_dict(event)
            if event_log_path is not None:
                _append_adapter_event_log(event_log_path, response, lock=lock)
            self._send_json(response)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("adapter request body must be a JSON object")
            return payload

        def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return StaleKvAdapterHandler


def run_stale_kv_adapter_server(
    *,
    host: str,
    port: int,
    contract_path: Path,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
    event_log_path: Path | None,
) -> None:
    """Run the stale-KV adapter sidecar until interrupted."""

    handler = build_stale_kv_adapter_handler(
        contract_path=contract_path,
        mode=mode,
        deny_policy=deny_policy,
        event_log_path=event_log_path,
    )
    if event_log_path is not None:
        event_log_path.parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def profile_stale_kv_adapter_replay(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvAdapterReplayReport:
    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV adapter replay request path does not contain JSON/JSONL requests")
    required_fields = _load_required_namespace_fields(contract_path)
    decisions = tuple(
        decide_stale_kv_reuse_fail_closed(row, required_fields=required_fields)
        for row in rows
    )
    events = tuple(
        _adapter_event_from_decision(
            decision=decision,
            mode=mode,
            deny_policy=deny_policy,
        )
        for decision in decisions
    )
    stats = _stats_from_events(events)
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvAdapterReplayReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_adapter_replay_status(mode=mode, stats=stats),
        request_path=request_path,
        contract_path=contract_path,
        mode=mode,
        deny_policy=deny_policy,
        decisions=decisions,
        events=events[:500],
        stats=stats,
        recommendations=_adapter_replay_recommendations(mode=mode, stats=stats),
        evidence={
            "adapter_boundary": (
                "This command turns oracle cache-hit decisions into the concrete runtime "
                "actions an adapter should take. It writes sanitized action events only; "
                "it does not patch vLLM, SGLang, LMCache, or a hosted endpoint."
            ),
            "enforce_rule": (
                "In enforce mode, allow_reuse maps to reuse and every oracle-denied "
                f"cache hit maps to {deny_policy}. In observe mode, the runtime action "
                "remains observe_reuse and would_recompute records the counterfactual."
            ),
            "privacy_boundary": (
                "Adapter replay artifacts include hashed request/KV labels, action names, "
                "field names, token counts, and aggregate metrics. They do not include raw "
                "message bodies, tool results, source text, local paths, or credential-shaped values."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_adapter_replay_report.json",
            "markdown": out_dir / "stale_kv_adapter_replay_report.md",
            "events_jsonl": out_dir / "stale_kv_adapter_events.jsonl",
        },
    )


def write_stale_kv_adapter_replay_report(report: StaleKvAdapterReplayReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_adapter_replay_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_adapter_replay_markdown(report),
        encoding="utf-8",
    )
    report.outputs["events_jsonl"].write_text(
        "\n".join(json.dumps(_adapter_event_to_dict(event), sort_keys=True) for event in report.events)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_adapter_replay_report_to_dict(
    report: StaleKvAdapterReplayReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ADAPTER_REPLAY_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "mode": report.mode,
        "deny_policy": report.deny_policy,
        "summary": {
            "request_count": report.stats.request_count,
            "allow_reuse_count": report.stats.allow_reuse_count,
            "deny_reuse_count": report.stats.deny_reuse_count,
            "deny_missing_namespace_count": report.stats.deny_missing_namespace_count,
            "oracle_enforced_count": report.stats.oracle_enforced_count,
            "adapter_observe_reuse_count": report.stats.adapter_observe_reuse_count,
            "adapter_reuse_count": report.stats.adapter_reuse_count,
            "adapter_recompute_count": report.stats.adapter_recompute_count,
            "adapter_reject_count": report.stats.adapter_reject_count,
            "adapter_invalidate_count": report.stats.adapter_invalidate_count,
            "fail_closed_action_count": report.stats.fail_closed_action_count,
            "would_recompute_count": report.stats.would_recompute_count,
            "adapter_violation_count": report.stats.adapter_violation_count,
            "tokens_reused": report.stats.tokens_reused,
            "tokens_recomputed": report.stats.tokens_recomputed,
            "tokens_rejected": report.stats.tokens_rejected,
            "tokens_invalidated": report.stats.tokens_invalidated,
        },
        "events": [_adapter_event_to_dict(event) for event in report.events],
        "oracle_decisions": [oracle_decision_to_dict(decision) for decision in report.decisions[:500]],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_adapter_replay_markdown(report: StaleKvAdapterReplayReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Adapter Replay",
        "",
        f"Status: `{report.status}`",
        f"Mode: `{report.mode}`",
        f"Deny policy: `{report.deny_policy}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Oracle-enforced decisions | {stats.oracle_enforced_count} |",
        f"| Adapter reuse actions | {stats.adapter_reuse_count} |",
        f"| Adapter observe-only reuse actions | {stats.adapter_observe_reuse_count} |",
        f"| Adapter recompute actions | {stats.adapter_recompute_count} |",
        f"| Adapter reject actions | {stats.adapter_reject_count} |",
        f"| Adapter invalidate actions | {stats.adapter_invalidate_count} |",
        f"| Fail-closed actions | {stats.fail_closed_action_count} |",
        f"| Would-recompute observations | {stats.would_recompute_count} |",
        f"| Adapter contract violations | {stats.adapter_violation_count} |",
        f"| Tokens reused | {stats.tokens_reused} |",
        f"| Tokens recomputed | {stats.tokens_recomputed} |",
        "",
        "## Adapter Events",
        "",
        "| Request | KV | Oracle | Runtime action | Tokens | Fields |",
        "|---|---|---|---|---:|---|",
    ]
    for event in report.events[:50]:
        fields = ",".join((*event.mismatch_fields, *event.missing_fields))
        lines.append(
            "| {request} | {kv} | `{oracle}` | `{runtime}` | {tokens} | {fields} |".format(
                request=_escape_table(event.request_id),
                kv=_escape_table(event.kv_block_id),
                oracle=_escape_table(event.oracle_action),
                runtime=_escape_table(event.runtime_action),
                tokens=event.tokens,
                fields=_escape_table(fields),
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
            str(report.evidence["adapter_boundary"]),
            "",
            str(report.evidence["enforce_rule"]),
            "",
        ]
    )
    return "\n".join(lines)


def _adapter_event_from_decision(
    *,
    decision: StaleKvOracleDecision,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
) -> AdapterReplayEvent:
    if mode == "observe":
        runtime_action: AdapterRuntimeAction = "observe_reuse"
    elif decision.enforce:
        runtime_action = deny_policy
    else:
        runtime_action = "reuse"
    tokens = max(0, decision.tokens)
    return AdapterReplayEvent(
        request_id=decision.request_id,
        kv_block_id=decision.kv_block_id,
        mode=mode,
        oracle_action=decision.action,
        oracle_enforce=decision.enforce,
        runtime_action=runtime_action,
        would_recompute=mode == "observe" and decision.enforce,
        fail_closed=mode == "enforce" and decision.enforce,
        tokens=tokens,
        tokens_reused=tokens if runtime_action in {"reuse", "observe_reuse"} else 0,
        tokens_recomputed=tokens if runtime_action == "recompute" else 0,
        tokens_rejected=tokens if runtime_action == "reject" else 0,
        tokens_invalidated=tokens if runtime_action == "invalidate" else 0,
        mismatch_fields=decision.mismatch_fields,
        missing_fields=decision.missing_fields,
        reason=decision.reason,
    )


def _adapter_event_to_dict(event: AdapterReplayEvent) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ADAPTER_EVENT_SCHEMA,
        "request_id": event.request_id,
        "kv_block_id": event.kv_block_id,
        "mode": event.mode,
        "oracle_action": event.oracle_action,
        "oracle_enforce": event.oracle_enforce,
        "runtime_action": event.runtime_action,
        "would_recompute": event.would_recompute,
        "fail_closed": event.fail_closed,
        "tokens": event.tokens,
        "tokens_reused": event.tokens_reused,
        "tokens_recomputed": event.tokens_recomputed,
        "tokens_rejected": event.tokens_rejected,
        "tokens_invalidated": event.tokens_invalidated,
        "mismatch_fields": list(event.mismatch_fields),
        "missing_fields": list(event.missing_fields),
        "reason": event.reason,
        "evidence_basis": "adapter_replay_sanitized_oracle_decision",
    }


def _validate_adapter_options(
    *,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
) -> None:
    if mode not in {"observe", "enforce"}:
        raise ValueError("adapter mode must be observe or enforce")
    if deny_policy not in {"recompute", "reject", "invalidate"}:
        raise ValueError("adapter deny policy must be recompute, reject, or invalidate")


def _append_adapter_event_log(
    path: Path,
    event: dict[str, Any],
    *,
    lock: threading.Lock,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def _stats_from_events(events: tuple[AdapterReplayEvent, ...]) -> AdapterReplayStats:
    return AdapterReplayStats(
        request_count=len(events),
        allow_reuse_count=sum(1 for event in events if event.oracle_action == "allow_reuse"),
        deny_reuse_count=sum(1 for event in events if event.oracle_action == "deny_reuse"),
        deny_missing_namespace_count=sum(
            1 for event in events if event.oracle_action == "deny_missing_namespace"
        ),
        oracle_enforced_count=sum(1 for event in events if event.oracle_enforce),
        adapter_observe_reuse_count=sum(1 for event in events if event.runtime_action == "observe_reuse"),
        adapter_reuse_count=sum(1 for event in events if event.runtime_action == "reuse"),
        adapter_recompute_count=sum(1 for event in events if event.runtime_action == "recompute"),
        adapter_reject_count=sum(1 for event in events if event.runtime_action == "reject"),
        adapter_invalidate_count=sum(1 for event in events if event.runtime_action == "invalidate"),
        fail_closed_action_count=sum(1 for event in events if event.fail_closed),
        would_recompute_count=sum(1 for event in events if event.would_recompute),
        adapter_violation_count=sum(1 for event in events if _adapter_contract_violation(event)),
        tokens_reused=sum(event.tokens_reused for event in events),
        tokens_recomputed=sum(event.tokens_recomputed for event in events),
        tokens_rejected=sum(event.tokens_rejected for event in events),
        tokens_invalidated=sum(event.tokens_invalidated for event in events),
    )


def _adapter_contract_violation(event: AdapterReplayEvent) -> bool:
    if event.mode == "observe":
        return event.runtime_action != "observe_reuse"
    if event.oracle_enforce:
        return event.runtime_action not in {"recompute", "reject", "invalidate"} or not event.fail_closed
    return event.runtime_action != "reuse" or event.fail_closed


def _adapter_replay_status(
    *,
    mode: AdapterMode,
    stats: AdapterReplayStats,
) -> AdapterReplayStatus:
    if stats.adapter_violation_count > 0:
        return "fail"
    if mode == "observe" and stats.oracle_enforced_count > 0:
        return "warn"
    return "pass"


def _adapter_replay_recommendations(
    *,
    mode: AdapterMode,
    stats: AdapterReplayStats,
) -> tuple[dict[str, str], ...]:
    if stats.adapter_violation_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix adapter action mapping",
                "rationale": f"{stats.adapter_violation_count} adapter events violated the oracle contract.",
            },
        )
    if mode == "observe" and stats.oracle_enforced_count > 0:
        return (
            {
                "priority": "high",
                "title": "Run enforce mode on a disposable runtime",
                "rationale": (
                    f"{stats.oracle_enforced_count} cache hits would have been recomputed, "
                    "rejected, or invalidated if the adapter had been enforcing."
                ),
            },
        )
    if stats.fail_closed_action_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Use these events as an adapter integration contract",
                "rationale": (
                    f"{stats.fail_closed_action_count} oracle-denied cache hits mapped to "
                    "fail-closed runtime actions."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep adapter in observe mode until stale cases appear",
            "rationale": "All observed cache-hit requests were safe to reuse.",
        },
    )


def _assert_adapter_replay_artifacts_safe(report: StaleKvAdapterReplayReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV adapter replay artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV adapter replay artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV adapter replay artifact leaked raw text field name: {forbidden}"
            )
