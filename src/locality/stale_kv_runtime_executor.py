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
    AdapterReplayStatus,
    AdapterRuntimeAction,
    _validate_adapter_options,
)
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS, _read_json_events
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_runtime_bridge import StaleKvRuntimeBridge
from locality.stale_kv_runtime_proof import (
    StaleKvRuntimeProofReport,
    run_stale_kv_runtime_proof_packet,
    stale_kv_runtime_proof_report_to_dict,
)

STALE_KV_RUNTIME_EXECUTOR_SCHEMA = "locality-stale-kv-runtime-executor-check-v1"

CacheOperationKind = Literal["seed", "read", "write", "evict", "skip_reuse", "reject"]


@dataclass(frozen=True)
class RuntimeCacheOperation:
    kind: CacheOperationKind
    request_id: str
    kv_block_id: str
    tokens: int
    reason: str


@dataclass(frozen=True)
class RuntimeExecutionOutcome:
    request_id: str
    kv_block_id: str
    runtime_action: AdapterRuntimeAction
    cache_read: bool
    cache_write: bool
    cache_evicted: bool
    request_rejected: bool
    blocked_reuse_obeyed: bool
    tokens: int
    reason: str
    fail_closed_transport: bool
    malformed_response: bool


@dataclass(frozen=True)
class RuntimeExecutorStats:
    request_count: int
    cache_initial_block_count: int
    cache_final_block_count: int
    cache_seed_count: int
    cache_read_count: int
    cache_write_count: int
    cache_evict_count: int
    request_reject_count: int
    skip_reuse_count: int
    adapter_reuse_count: int
    adapter_recompute_count: int
    adapter_reject_count: int
    adapter_invalidate_count: int
    blocked_reuse_obeyed_count: int
    unsafe_blocked_read_count: int
    fail_closed_transport_count: int
    malformed_response_count: int
    tokens_reused: int
    tokens_recomputed: int
    tokens_rejected: int
    tokens_invalidated: int


@dataclass(frozen=True)
class StaleKvRuntimeExecutorReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    target_url: str | None
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    timeout_seconds: float
    stats: RuntimeExecutorStats
    outcomes: tuple[RuntimeExecutionOutcome, ...]
    operations: tuple[RuntimeCacheOperation, ...]
    proof_report: StaleKvRuntimeProofReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class ReferenceKvCache:
    """Tiny mutable KV-cache interface used to prove action application semantics."""

    def __init__(self) -> None:
        self._blocks: dict[str, int] = {}
        self.operations: list[RuntimeCacheOperation] = []

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    def seed(self, event: AdapterReplayEvent) -> None:
        if event.kv_block_id in self._blocks:
            return
        self._blocks[event.kv_block_id] = max(0, event.tokens)
        self.operations.append(
            RuntimeCacheOperation(
                kind="seed",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens),
                reason="Cache-hit candidate existed before runtime action.",
            )
        )

    def read(self, event: AdapterReplayEvent) -> bool:
        hit = event.kv_block_id in self._blocks
        self.operations.append(
            RuntimeCacheOperation(
                kind="read",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens if hit else 0),
                reason="Runtime reused the cached KV block.",
            )
        )
        return hit

    def write(self, event: AdapterReplayEvent) -> None:
        self._blocks[event.kv_block_id] = max(0, event.tokens)
        self.operations.append(
            RuntimeCacheOperation(
                kind="write",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens),
                reason="Runtime recomputed and wrote fresh KV state.",
            )
        )

    def evict(self, event: AdapterReplayEvent) -> None:
        self._blocks.pop(event.kv_block_id, None)
        self.operations.append(
            RuntimeCacheOperation(
                kind="evict",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens),
                reason="Runtime invalidated the denied KV block.",
            )
        )

    def skip_reuse(self, event: AdapterReplayEvent) -> None:
        self.operations.append(
            RuntimeCacheOperation(
                kind="skip_reuse",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens),
                reason="Runtime skipped cache read after a blocking action.",
            )
        )

    def reject(self, event: AdapterReplayEvent) -> None:
        self.operations.append(
            RuntimeCacheOperation(
                kind="reject",
                request_id=event.request_id,
                kv_block_id=event.kv_block_id,
                tokens=max(0, event.tokens),
                reason="Runtime rejected the request instead of reusing KV.",
            )
        )


class StaleKvRuntimeExecutor:
    """Reference runtime executor that applies stale-KV bridge actions to a KV cache."""

    def __init__(
        self,
        *,
        bridge: StaleKvRuntimeBridge,
        cache: ReferenceKvCache | None = None,
    ) -> None:
        self.bridge = bridge
        self.cache = cache or ReferenceKvCache()

    def process_cache_hit(self, payload: dict[str, Any]) -> RuntimeExecutionOutcome:
        result = self.bridge.before_kv_reuse(payload)
        event = result.event
        self.cache.seed(event)
        cache_read = False
        cache_write = False
        cache_evicted = False
        request_rejected = False
        if event.runtime_action in {"reuse", "observe_reuse"}:
            cache_read = self.cache.read(event)
            self.bridge.record_runtime_outcome(event, runtime_action=event.runtime_action)
            reason = "Runtime materialized the cache hit after an allowing hook action."
        elif event.runtime_action == "recompute":
            self.cache.skip_reuse(event)
            self.cache.write(event)
            cache_write = True
            self.bridge.record_runtime_outcome(event, runtime_action="recompute")
            reason = "Runtime skipped stale KV reuse and recomputed fresh state."
        elif event.runtime_action == "reject":
            self.cache.skip_reuse(event)
            self.cache.reject(event)
            request_rejected = True
            self.bridge.record_runtime_outcome(event, runtime_action="reject")
            reason = "Runtime skipped stale KV reuse and rejected the request."
        else:
            self.cache.skip_reuse(event)
            self.cache.evict(event)
            cache_evicted = True
            self.bridge.record_runtime_outcome(event, runtime_action="invalidate")
            reason = "Runtime skipped stale KV reuse and invalidated the block."
        blocked = event.runtime_action in {"recompute", "reject", "invalidate"}
        return RuntimeExecutionOutcome(
            request_id=event.request_id,
            kv_block_id=event.kv_block_id,
            runtime_action=event.runtime_action,
            cache_read=cache_read,
            cache_write=cache_write,
            cache_evicted=cache_evicted,
            request_rejected=request_rejected,
            blocked_reuse_obeyed=blocked and not cache_read,
            tokens=max(0, event.tokens),
            reason=reason,
            fail_closed_transport=result.fail_closed_transport,
            malformed_response=result.malformed_response,
        )


def run_stale_kv_runtime_executor_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeExecutorReport:
    """Apply bridge actions to a mutable reference KV cache and prove the trace."""

    report = profile_stale_kv_runtime_executor_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    write_stale_kv_runtime_executor_report(report)
    _assert_runtime_executor_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_executor_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    target_url: str | None = None,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvRuntimeExecutorReport:
    _validate_adapter_options(mode=mode, deny_policy=deny_policy)
    if timeout_seconds <= 0:
        raise ValueError("runtime executor timeout must be positive")
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV runtime executor request path does not contain JSON/JSONL requests")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "stale_kv_runtime_executor_trace.jsonl"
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
    cache = ReferenceKvCache()
    executor = StaleKvRuntimeExecutor(bridge=bridge, cache=cache)
    initial_blocks = cache.block_count
    outcomes = tuple(executor.process_cache_hit(row) for row in rows)
    operations = tuple(cache.operations)
    proof_report = run_stale_kv_runtime_proof_packet(
        trace_path=trace_path,
        out_dir=out_dir / "proof",
    )
    stats = _runtime_executor_stats(
        initial_blocks=initial_blocks,
        final_blocks=cache.block_count,
        outcomes=outcomes,
        operations=operations,
    )
    status = _runtime_executor_status(
        proof_report=proof_report,
        stats=stats,
        mode=mode,
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvRuntimeExecutorReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        target_url=target_url,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
        stats=stats,
        outcomes=outcomes[:500],
        operations=operations[:1000],
        proof_report=proof_report,
        recommendations=_runtime_executor_recommendations(
            status=status,
            proof_report=proof_report,
            stats=stats,
            mode=mode,
        ),
        evidence={
            "executor_boundary": (
                "The reference executor applies adapter actions to a mutable KV-cache "
                "interface: reuse reads cache, recompute skips the read and writes fresh "
                "state, reject skips the read and rejects, and invalidate skips the read "
                "and evicts the block."
            ),
            "runtime_boundary": (
                "This is a reference execution harness, not a direct patch to vLLM, "
                "SGLang, LMCache, Ollama, or a hosted endpoint. Runtime claims still "
                "require traces from the patched serving path."
            ),
            "proof_boundary": (
                "The nested proof packet verifies the emitted executor trace and checks "
                "that blocking actions have matching runtime outcome evidence."
            ),
            "privacy_boundary": (
                "Reports include only hashed request/KV labels, action names, token "
                "counts, cache operation kinds, and redacted path labels."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_executor_report.json",
            "markdown": out_dir / "stale_kv_runtime_executor_report.md",
            "outcomes_jsonl": out_dir / "stale_kv_runtime_executor_outcomes.jsonl",
            "operations_jsonl": out_dir / "stale_kv_runtime_executor_operations.jsonl",
            "runtime_trace_jsonl": trace_path,
        },
    )


def write_stale_kv_runtime_executor_report(report: StaleKvRuntimeExecutorReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_executor_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_executor_markdown(report),
        encoding="utf-8",
    )
    report.outputs["outcomes_jsonl"].write_text(
        "\n".join(json.dumps(_outcome_to_dict(outcome), sort_keys=True) for outcome in report.outcomes)
        + "\n",
        encoding="utf-8",
    )
    report.outputs["operations_jsonl"].write_text(
        "\n".join(
            json.dumps(_operation_to_dict(operation), sort_keys=True)
            for operation in report.operations
        )
        + "\n",
        encoding="utf-8",
    )


def stale_kv_runtime_executor_report_to_dict(
    report: StaleKvRuntimeExecutorReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_RUNTIME_EXECUTOR_SCHEMA,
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
            "cache_initial_block_count": stats.cache_initial_block_count,
            "cache_final_block_count": stats.cache_final_block_count,
            "cache_seed_count": stats.cache_seed_count,
            "cache_read_count": stats.cache_read_count,
            "cache_write_count": stats.cache_write_count,
            "cache_evict_count": stats.cache_evict_count,
            "request_reject_count": stats.request_reject_count,
            "skip_reuse_count": stats.skip_reuse_count,
            "adapter_reuse_count": stats.adapter_reuse_count,
            "adapter_recompute_count": stats.adapter_recompute_count,
            "adapter_reject_count": stats.adapter_reject_count,
            "adapter_invalidate_count": stats.adapter_invalidate_count,
            "blocked_reuse_obeyed_count": stats.blocked_reuse_obeyed_count,
            "unsafe_blocked_read_count": stats.unsafe_blocked_read_count,
            "fail_closed_transport_count": stats.fail_closed_transport_count,
            "malformed_response_count": stats.malformed_response_count,
            "tokens_reused": stats.tokens_reused,
            "tokens_recomputed": stats.tokens_recomputed,
            "tokens_rejected": stats.tokens_rejected,
            "tokens_invalidated": stats.tokens_invalidated,
            "proof_status": report.proof_report.status,
        },
        "outcomes": [_outcome_to_dict(outcome) for outcome in report.outcomes],
        "operations": [_operation_to_dict(operation) for operation in report.operations],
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


def render_stale_kv_runtime_executor_markdown(report: StaleKvRuntimeExecutorReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Runtime Executor Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Cache reads | {stats.cache_read_count} |",
        f"| Cache writes | {stats.cache_write_count} |",
        f"| Cache evictions | {stats.cache_evict_count} |",
        f"| Request rejects | {stats.request_reject_count} |",
        f"| Skipped cache reads | {stats.skip_reuse_count} |",
        f"| Blocked reuses obeyed | {stats.blocked_reuse_obeyed_count} |",
        f"| Unsafe blocked reads | {stats.unsafe_blocked_read_count} |",
        f"| Proof status | `{report.proof_report.status}` |",
        f"| Tokens reused | {stats.tokens_reused} |",
        f"| Tokens recomputed | {stats.tokens_recomputed} |",
        f"| Tokens rejected | {stats.tokens_rejected} |",
        f"| Tokens invalidated | {stats.tokens_invalidated} |",
        "",
        "## Cache Operations",
        "",
        "| Kind | Request | KV | Tokens | Reason |",
        "|---|---|---|---:|---|",
    ]
    for operation in report.operations[:120]:
        lines.append(
            "| {kind} | {request} | {kv} | {tokens} | {reason} |".format(
                kind=_escape_table(operation.kind),
                request=_escape_table(operation.request_id),
                kv=_escape_table(operation.kv_block_id),
                tokens=operation.tokens,
                reason=_escape_table(operation.reason),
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
            str(report.evidence["executor_boundary"]),
            "",
            str(report.evidence["runtime_boundary"]),
            "",
            str(report.evidence["proof_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _runtime_executor_stats(
    *,
    initial_blocks: int,
    final_blocks: int,
    outcomes: tuple[RuntimeExecutionOutcome, ...],
    operations: tuple[RuntimeCacheOperation, ...],
) -> RuntimeExecutorStats:
    return RuntimeExecutorStats(
        request_count=len(outcomes),
        cache_initial_block_count=initial_blocks,
        cache_final_block_count=final_blocks,
        cache_seed_count=sum(1 for item in operations if item.kind == "seed"),
        cache_read_count=sum(1 for item in operations if item.kind == "read"),
        cache_write_count=sum(1 for item in operations if item.kind == "write"),
        cache_evict_count=sum(1 for item in operations if item.kind == "evict"),
        request_reject_count=sum(1 for item in operations if item.kind == "reject"),
        skip_reuse_count=sum(1 for item in operations if item.kind == "skip_reuse"),
        adapter_reuse_count=sum(1 for item in outcomes if item.runtime_action in {"reuse", "observe_reuse"}),
        adapter_recompute_count=sum(1 for item in outcomes if item.runtime_action == "recompute"),
        adapter_reject_count=sum(1 for item in outcomes if item.runtime_action == "reject"),
        adapter_invalidate_count=sum(1 for item in outcomes if item.runtime_action == "invalidate"),
        blocked_reuse_obeyed_count=sum(1 for item in outcomes if item.blocked_reuse_obeyed),
        unsafe_blocked_read_count=sum(
            1
            for item in outcomes
            if item.runtime_action in {"recompute", "reject", "invalidate"} and item.cache_read
        ),
        fail_closed_transport_count=sum(1 for item in outcomes if item.fail_closed_transport),
        malformed_response_count=sum(1 for item in outcomes if item.malformed_response),
        tokens_reused=sum(item.tokens for item in outcomes if item.runtime_action in {"reuse", "observe_reuse"}),
        tokens_recomputed=sum(item.tokens for item in outcomes if item.runtime_action == "recompute"),
        tokens_rejected=sum(item.tokens for item in outcomes if item.runtime_action == "reject"),
        tokens_invalidated=sum(item.tokens for item in outcomes if item.runtime_action == "invalidate"),
    )


def _runtime_executor_status(
    *,
    proof_report: StaleKvRuntimeProofReport,
    stats: RuntimeExecutorStats,
    mode: AdapterMode,
) -> AdapterReplayStatus:
    if proof_report.status == "fail" or stats.unsafe_blocked_read_count > 0:
        return "fail"
    if (
        proof_report.status == "warn"
        or stats.fail_closed_transport_count > 0
        or stats.malformed_response_count > 0
        or mode == "observe"
    ):
        return "warn"
    return "pass"


def _runtime_executor_recommendations(
    *,
    status: AdapterReplayStatus,
    proof_report: StaleKvRuntimeProofReport,
    stats: RuntimeExecutorStats,
    mode: AdapterMode,
) -> tuple[dict[str, str], ...]:
    if proof_report.status == "fail" or stats.unsafe_blocked_read_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix executor action application before runtime patching",
                "rationale": (
                    f"{stats.unsafe_blocked_read_count} blocking actions still read cache, "
                    "or the emitted trace failed the nested runtime proof."
                ),
            },
        )
    if stats.fail_closed_transport_count > 0 or stats.malformed_response_count > 0:
        return (
            {
                "priority": "high",
                "title": "Keep fail-closed executor behavior on adapter errors",
                "rationale": (
                    f"{stats.fail_closed_transport_count} transport failures and "
                    f"{stats.malformed_response_count} malformed responses were converted "
                    "to non-reuse cache operations."
                ),
            },
        )
    if mode == "observe" or status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Run executor checks in enforce mode",
                "rationale": "Observe mode records risk but still permits cache reads.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Port the executor semantics into a real runtime patch",
            "rationale": (
                "The reference executor applied reuse, recompute, reject, and invalidate "
                "without unsafe blocked cache reads, then passed the nested proof packet."
            ),
        },
    )


def _outcome_to_dict(outcome: RuntimeExecutionOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "kv_block_id": outcome.kv_block_id,
        "runtime_action": outcome.runtime_action,
        "cache_read": outcome.cache_read,
        "cache_write": outcome.cache_write,
        "cache_evicted": outcome.cache_evicted,
        "request_rejected": outcome.request_rejected,
        "blocked_reuse_obeyed": outcome.blocked_reuse_obeyed,
        "tokens": outcome.tokens,
        "reason": outcome.reason,
        "fail_closed_transport": outcome.fail_closed_transport,
        "malformed_response": outcome.malformed_response,
    }


def _operation_to_dict(operation: RuntimeCacheOperation) -> dict[str, Any]:
    return {
        "kind": operation.kind,
        "request_id": operation.request_id,
        "kv_block_id": operation.kv_block_id,
        "tokens": operation.tokens,
        "reason": operation.reason,
    }


def _redacted_target_url(target_url: str | None) -> str:
    if target_url is None:
        return "in_process"
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url
    return "<redacted-adapter-endpoint>"


def _artifact_paths(report: StaleKvRuntimeExecutorReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.proof_report.outputs.values(),
        *report.proof_report.trace_report.outputs.values(),
        *report.proof_report.adjustment_report.outputs.values(),
    )


def _assert_runtime_executor_artifacts_safe(report: StaleKvRuntimeExecutorReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime executor artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime executor artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV runtime executor artifact leaked raw text field name: {forbidden}"
            )
