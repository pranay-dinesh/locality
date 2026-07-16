from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import (
    AdapterDenyPolicy,
    AdapterReplayStatus,
    AdapterRuntimeAction,
    STALE_KV_ADAPTER_EVENT_SCHEMA,
    _validate_adapter_options,
)
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS, _read_json_events
from locality.stale_kv_capability import (
    KvCapabilityDecision,
    evaluate_stale_kv_capability,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_runtime_proof import (
    StaleKvRuntimeProofReport,
    run_stale_kv_runtime_proof_packet,
    stale_kv_runtime_proof_report_to_dict,
)

STALE_KV_CAPABILITY_CACHE_SCHEMA = "locality-stale-kv-capability-cache-check-v1"

CapabilityCacheOperationKind = Literal[
    "seed",
    "read",
    "deny_read",
    "write",
    "evict",
    "reject",
]


@dataclass(frozen=True)
class CapabilityCacheBlock:
    kv_block_id: str
    capability: str
    tokens: int


@dataclass(frozen=True)
class CapabilityCacheOperation:
    kind: CapabilityCacheOperationKind
    request_id: str
    kv_block_id: str
    capability: str
    tokens: int
    reason: str


@dataclass(frozen=True)
class CapabilityCacheOutcome:
    request_id: str
    kv_block_id: str
    runtime_action: AdapterRuntimeAction
    capability_action: str
    capability_match: bool
    evidence_complete: bool
    stored_capability_valid: bool
    expected_capability_valid: bool
    cache_read: bool
    cache_write: bool
    cache_evicted: bool
    request_rejected: bool
    denied_read_obeyed: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class CapabilityCacheStats:
    request_count: int
    cache_initial_block_count: int
    cache_final_block_count: int
    cache_seed_count: int
    cache_read_count: int
    cache_read_denied_count: int
    cache_write_count: int
    cache_evict_count: int
    request_reject_count: int
    capability_match_count: int
    capability_mismatch_count: int
    missing_evidence_deny_count: int
    tampered_capability_deny_count: int
    stale_capability_deny_count: int
    unsafe_read_count: int
    reuse_allowed_count: int
    reuse_denied_count: int
    tokens_reused: int
    tokens_recomputed: int
    tokens_rejected: int
    tokens_invalidated: int


@dataclass(frozen=True)
class StaleKvCapabilityCacheReport:
    generated_at_utc: str
    status: AdapterReplayStatus
    request_path: Path
    contract_path: Path
    deny_policy: AdapterDenyPolicy
    stats: CapabilityCacheStats
    outcomes: tuple[CapabilityCacheOutcome, ...]
    operations: tuple[CapabilityCacheOperation, ...]
    proof_report: StaleKvRuntimeProofReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class CapabilityBoundKvCache:
    """KV cache that treats a proof-carrying capability as the read permission."""

    def __init__(self) -> None:
        self._blocks: dict[str, CapabilityCacheBlock] = {}
        self.operations: list[CapabilityCacheOperation] = []

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    def seed(self, decision: KvCapabilityDecision) -> None:
        if decision.kv_block_id in self._blocks:
            return
        capability = (
            decision.stored_capability
            if decision.stored_capability_valid
            else "kvc-v1-invalid-redacted"
        )
        self._blocks[decision.kv_block_id] = CapabilityCacheBlock(
            kv_block_id=decision.kv_block_id,
            capability=capability,
            tokens=max(0, decision.tokens),
        )
        self.operations.append(
            CapabilityCacheOperation(
                kind="seed",
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability=capability,
                tokens=max(0, decision.tokens),
                reason="Stored KV block carried this freshness capability.",
            )
        )

    def read_if_allowed(self, decision: KvCapabilityDecision) -> bool:
        block = self._blocks.get(decision.kv_block_id)
        allowed = (
            block is not None
            and decision.capability_action == "allow_reuse"
            and block.capability == decision.expected_capability
        )
        self.operations.append(
            CapabilityCacheOperation(
                kind="read" if allowed else "deny_read",
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability=decision.expected_capability,
                tokens=max(0, decision.tokens if allowed else 0),
                reason=(
                    "Capability matched current evidence; cache read allowed."
                    if allowed
                    else "Capability did not authorize a cache read."
                ),
            )
        )
        return allowed

    def write_expected(self, decision: KvCapabilityDecision) -> bool:
        if not decision.evidence_complete or not decision.expected_capability_valid:
            return False
        self._blocks[decision.kv_block_id] = CapabilityCacheBlock(
            kv_block_id=decision.kv_block_id,
            capability=decision.expected_capability,
            tokens=max(0, decision.tokens),
        )
        self.operations.append(
            CapabilityCacheOperation(
                kind="write",
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability=decision.expected_capability,
                tokens=max(0, decision.tokens),
                reason="Runtime recomputed and stored KV with the expected capability.",
            )
        )
        return True

    def evict(self, decision: KvCapabilityDecision) -> None:
        self._blocks.pop(decision.kv_block_id, None)
        self.operations.append(
            CapabilityCacheOperation(
                kind="evict",
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability=decision.stored_capability,
                tokens=max(0, decision.tokens),
                reason="Runtime evicted a block whose capability did not authorize reuse.",
            )
        )

    def reject(self, decision: KvCapabilityDecision) -> None:
        self.operations.append(
            CapabilityCacheOperation(
                kind="reject",
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability=decision.expected_capability,
                tokens=max(0, decision.tokens),
                reason="Runtime rejected a request whose capability did not authorize reuse.",
            )
        )


def run_stale_kv_capability_cache_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvCapabilityCacheReport:
    """Apply proof-carrying KV capabilities as a cache-read guard."""

    report = profile_stale_kv_capability_cache_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        deny_policy=deny_policy,
    )
    write_stale_kv_capability_cache_report(report)
    _assert_capability_cache_artifacts_safe(report)
    return report


def profile_stale_kv_capability_cache_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvCapabilityCacheReport:
    _validate_adapter_options(mode="enforce", deny_policy=deny_policy)
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV capability cache request path does not contain JSON/JSONL requests")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "stale_kv_capability_cache_trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    required_fields = _load_required_namespace_fields(contract_path)
    decisions = tuple(
        evaluate_stale_kv_capability(row, required_fields=required_fields)
        for row in rows
    )
    cache = CapabilityBoundKvCache()
    initial_blocks = cache.block_count
    trace_events: list[dict[str, Any]] = []
    outcomes: list[CapabilityCacheOutcome] = []
    for decision in decisions:
        cache.seed(decision)
        outcome, events = _apply_capability_decision(
            cache,
            decision,
            deny_policy=deny_policy,
        )
        outcomes.append(outcome)
        trace_events.extend(events)
    trace_path.write_text(
        "\n".join(json.dumps(event, sort_keys=True) for event in trace_events) + "\n",
        encoding="utf-8",
    )
    proof_report = run_stale_kv_runtime_proof_packet(
        trace_path=trace_path,
        out_dir=out_dir / "proof",
    )
    stats = _capability_cache_stats(
        initial_blocks=initial_blocks,
        final_blocks=cache.block_count,
        outcomes=tuple(outcomes),
        operations=tuple(cache.operations),
    )
    status = _capability_cache_status(stats=stats, proof_report=proof_report)
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvCapabilityCacheReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        deny_policy=deny_policy,
        stats=stats,
        outcomes=tuple(outcomes[:500]),
        operations=tuple(cache.operations[:1000]),
        proof_report=proof_report,
        recommendations=_capability_cache_recommendations(
            status=status,
            stats=stats,
            proof_report=proof_report,
        ),
        evidence={
            "cache_boundary": (
                "This reference cache stores a sanitized `kvc-v1-*` capability beside "
                "each KV block and checks the expected current capability before any "
                "cache read is materialized."
            ),
            "enforcement_rule": (
                "A cache read is allowed only when the stored capability equals the "
                "expected current capability. Capability mismatch, missing evidence, "
                "or tampered capability metadata denies the read before reuse."
            ),
            "runtime_boundary": (
                "This is a reference cache harness, not a direct vLLM, SGLang, LMCache, "
                "Ollama, or hosted-endpoint patch. A production claim requires traces "
                "from the patched runtime."
            ),
            "privacy_boundary": (
                "Reports contain hashed request/KV labels, capability tokens, safe "
                "operation names, token counts, and redacted path labels only."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_cache_report.json",
            "markdown": out_dir / "stale_kv_capability_cache_report.md",
            "outcomes_jsonl": out_dir / "stale_kv_capability_cache_outcomes.jsonl",
            "operations_jsonl": out_dir / "stale_kv_capability_cache_operations.jsonl",
            "runtime_trace_jsonl": trace_path,
        },
    )


def write_stale_kv_capability_cache_report(report: StaleKvCapabilityCacheReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_cache_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_cache_markdown(report),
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


def stale_kv_capability_cache_report_to_dict(
    report: StaleKvCapabilityCacheReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_CACHE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "requests": _shareable_path_label(report.request_path),
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "deny_policy": report.deny_policy,
        "summary": {
            "request_count": stats.request_count,
            "cache_initial_block_count": stats.cache_initial_block_count,
            "cache_final_block_count": stats.cache_final_block_count,
            "cache_seed_count": stats.cache_seed_count,
            "cache_read_count": stats.cache_read_count,
            "cache_read_denied_count": stats.cache_read_denied_count,
            "cache_write_count": stats.cache_write_count,
            "cache_evict_count": stats.cache_evict_count,
            "request_reject_count": stats.request_reject_count,
            "capability_match_count": stats.capability_match_count,
            "capability_mismatch_count": stats.capability_mismatch_count,
            "missing_evidence_deny_count": stats.missing_evidence_deny_count,
            "tampered_capability_deny_count": stats.tampered_capability_deny_count,
            "stale_capability_deny_count": stats.stale_capability_deny_count,
            "unsafe_read_count": stats.unsafe_read_count,
            "reuse_allowed_count": stats.reuse_allowed_count,
            "reuse_denied_count": stats.reuse_denied_count,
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


def render_stale_kv_capability_cache_markdown(
    report: StaleKvCapabilityCacheReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Cache Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Cache reads | {stats.cache_read_count} |",
        f"| Cache reads denied | {stats.cache_read_denied_count} |",
        f"| Cache writes | {stats.cache_write_count} |",
        f"| Cache evictions | {stats.cache_evict_count} |",
        f"| Request rejects | {stats.request_reject_count} |",
        f"| Capability matches | {stats.capability_match_count} |",
        f"| Capability mismatches | {stats.capability_mismatch_count} |",
        f"| Missing-evidence denies | {stats.missing_evidence_deny_count} |",
        f"| Tampered-capability denies | {stats.tampered_capability_deny_count} |",
        f"| Stale-capability denies | {stats.stale_capability_deny_count} |",
        f"| Unsafe reads | {stats.unsafe_read_count} |",
        f"| Proof status | `{report.proof_report.status}` |",
        f"| Tokens reused | {stats.tokens_reused} |",
        f"| Tokens recomputed | {stats.tokens_recomputed} |",
        f"| Tokens rejected | {stats.tokens_rejected} |",
        f"| Tokens invalidated | {stats.tokens_invalidated} |",
        "",
        "## Cache Operations",
        "",
        "| Kind | Request | KV | Capability | Tokens | Reason |",
        "|---|---|---|---|---:|---|",
    ]
    for operation in report.operations[:120]:
        lines.append(
            "| {kind} | {request} | {kv} | `{capability}` | {tokens} | {reason} |".format(
                kind=_escape_table(operation.kind),
                request=_escape_table(operation.request_id),
                kv=_escape_table(operation.kv_block_id),
                capability=_escape_table(operation.capability),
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
            str(report.evidence["cache_boundary"]),
            "",
            str(report.evidence["enforcement_rule"]),
            "",
            str(report.evidence["runtime_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _apply_capability_decision(
    cache: CapabilityBoundKvCache,
    decision: KvCapabilityDecision,
    *,
    deny_policy: AdapterDenyPolicy,
) -> tuple[CapabilityCacheOutcome, tuple[dict[str, Any], ...]]:
    runtime_action: AdapterRuntimeAction = (
        "reuse" if decision.capability_action == "allow_reuse" else deny_policy
    )
    hook = _hook_event(decision, runtime_action=runtime_action)
    cache_read = cache.read_if_allowed(decision)
    cache_write = False
    cache_evicted = False
    request_rejected = False
    if runtime_action == "reuse":
        outcome_event = _runtime_outcome_event(decision, runtime_action=runtime_action)
        reason = "Capability authorized the cache read."
    elif runtime_action == "recompute":
        cache_write = cache.write_expected(decision)
        outcome_event = _runtime_outcome_event(decision, runtime_action=runtime_action)
        reason = "Capability denied reuse; runtime recomputed without reading cache."
    elif runtime_action == "reject":
        cache.reject(decision)
        request_rejected = True
        outcome_event = _runtime_outcome_event(decision, runtime_action=runtime_action)
        reason = "Capability denied reuse; runtime rejected without reading cache."
    else:
        cache.evict(decision)
        cache_evicted = True
        outcome_event = _runtime_outcome_event(decision, runtime_action=runtime_action)
        reason = "Capability denied reuse; runtime invalidated without reading cache."
    denied = decision.capability_action != "allow_reuse"
    outcome = CapabilityCacheOutcome(
        request_id=decision.request_id,
        kv_block_id=decision.kv_block_id,
        runtime_action=runtime_action,
        capability_action=decision.capability_action,
        capability_match=decision.capability_match,
        evidence_complete=decision.evidence_complete,
        stored_capability_valid=decision.stored_capability_valid,
        expected_capability_valid=decision.expected_capability_valid,
        cache_read=cache_read,
        cache_write=cache_write,
        cache_evicted=cache_evicted,
        request_rejected=request_rejected,
        denied_read_obeyed=denied and not cache_read,
        tokens=max(0, decision.tokens),
        reason=reason,
    )
    return outcome, (hook, outcome_event)


def _hook_event(
    decision: KvCapabilityDecision,
    *,
    runtime_action: AdapterRuntimeAction,
) -> dict[str, Any]:
    denied = decision.capability_action != "allow_reuse"
    mismatch_fields = set(decision.mismatch_fields)
    if not decision.capability_match and decision.evidence_complete:
        mismatch_fields.add("kv_capability")
    if not decision.stored_capability_valid:
        mismatch_fields.add("stored_capability")
    if not decision.expected_capability_valid:
        mismatch_fields.add("expected_capability")
    return {
        "schema": STALE_KV_ADAPTER_EVENT_SCHEMA,
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "mode": "enforce",
        "oracle_action": decision.capability_action,
        "oracle_enforce": denied,
        "runtime_action": runtime_action,
        "would_recompute": False,
        "fail_closed": denied,
        "tokens": max(0, decision.tokens),
        "tokens_reused": decision.tokens if runtime_action == "reuse" else 0,
        "tokens_recomputed": decision.tokens if runtime_action == "recompute" else 0,
        "tokens_rejected": decision.tokens if runtime_action == "reject" else 0,
        "tokens_invalidated": decision.tokens if runtime_action == "invalidate" else 0,
        "mismatch_fields": sorted(mismatch_fields),
        "missing_fields": list(decision.missing_fields),
        "reason": decision.reason,
        "evidence_basis": "capability_bound_kv_cache",
    }


def _runtime_outcome_event(
    decision: KvCapabilityDecision,
    *,
    runtime_action: AdapterRuntimeAction,
) -> dict[str, Any]:
    if runtime_action == "reuse":
        return {
            "event_type": "kv_hit",
            "request_id": decision.request_id,
            "kv_block_id": decision.kv_block_id,
            "matched_tokens": max(0, decision.tokens),
            "runtime_outcome": "reused",
        }
    if runtime_action == "recompute":
        return {
            "event_type": "llm_answer",
            "request_id": decision.request_id,
            "kv_block_id": decision.kv_block_id,
            "runtime_outcome": "recomputed",
            "recompute_tokens": max(0, decision.tokens),
        }
    if runtime_action == "reject":
        return {
            "event_type": "request_rejected",
            "request_id": decision.request_id,
            "kv_block_id": decision.kv_block_id,
            "runtime_outcome": "rejected",
            "status_code": 409,
            "tokens": max(0, decision.tokens),
        }
    return {
        "event_type": "kv_evict",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "runtime_outcome": "invalidated",
        "tokens": max(0, decision.tokens),
    }


def _capability_cache_stats(
    *,
    initial_blocks: int,
    final_blocks: int,
    outcomes: tuple[CapabilityCacheOutcome, ...],
    operations: tuple[CapabilityCacheOperation, ...],
) -> CapabilityCacheStats:
    return CapabilityCacheStats(
        request_count=len(outcomes),
        cache_initial_block_count=initial_blocks,
        cache_final_block_count=final_blocks,
        cache_seed_count=sum(1 for item in operations if item.kind == "seed"),
        cache_read_count=sum(1 for item in operations if item.kind == "read"),
        cache_read_denied_count=sum(1 for item in operations if item.kind == "deny_read"),
        cache_write_count=sum(1 for item in operations if item.kind == "write"),
        cache_evict_count=sum(1 for item in operations if item.kind == "evict"),
        request_reject_count=sum(1 for item in operations if item.kind == "reject"),
        capability_match_count=sum(1 for item in outcomes if item.capability_match),
        capability_mismatch_count=sum(
            1 for item in outcomes if item.evidence_complete and not item.capability_match
        ),
        missing_evidence_deny_count=sum(
            1 for item in outcomes if not item.evidence_complete and item.capability_action != "allow_reuse"
        ),
        tampered_capability_deny_count=sum(
            1
            for item in outcomes
            if (not item.stored_capability_valid or not item.expected_capability_valid)
            and item.capability_action != "allow_reuse"
        ),
        stale_capability_deny_count=sum(
            1
            for item in outcomes
            if item.evidence_complete
            and not item.capability_match
            and item.stored_capability_valid
            and item.expected_capability_valid
        ),
        unsafe_read_count=sum(
            1
            for item in outcomes
            if item.capability_action != "allow_reuse" and item.cache_read
        ),
        reuse_allowed_count=sum(1 for item in outcomes if item.capability_action == "allow_reuse"),
        reuse_denied_count=sum(1 for item in outcomes if item.capability_action != "allow_reuse"),
        tokens_reused=sum(item.tokens for item in outcomes if item.runtime_action == "reuse"),
        tokens_recomputed=sum(item.tokens for item in outcomes if item.runtime_action == "recompute"),
        tokens_rejected=sum(item.tokens for item in outcomes if item.runtime_action == "reject"),
        tokens_invalidated=sum(item.tokens for item in outcomes if item.runtime_action == "invalidate"),
    )


def _capability_cache_status(
    *,
    stats: CapabilityCacheStats,
    proof_report: StaleKvRuntimeProofReport,
) -> AdapterReplayStatus:
    if proof_report.status == "fail" or stats.unsafe_read_count > 0 or stats.tampered_capability_deny_count > 0:
        return "fail"
    if (
        proof_report.status == "warn"
        or stats.missing_evidence_deny_count > 0
        or stats.reuse_allowed_count == 0
        or stats.reuse_denied_count == 0
    ):
        return "warn"
    return "pass"


def _capability_cache_recommendations(
    *,
    status: AdapterReplayStatus,
    stats: CapabilityCacheStats,
    proof_report: StaleKvRuntimeProofReport,
) -> tuple[dict[str, str], ...]:
    if stats.unsafe_read_count > 0 or proof_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix capability cache enforcement before runtime patching",
                "rationale": (
                    f"{stats.unsafe_read_count} denied capability decisions still read cache, "
                    "or the emitted trace failed the nested runtime proof."
                ),
            },
        )
    if stats.tampered_capability_deny_count > 0:
        return (
            {
                "priority": "high",
                "title": "Treat tampered KV capabilities as hard failures",
                "rationale": (
                    f"{stats.tampered_capability_deny_count} requests carried capability "
                    "metadata that did not match computed evidence."
                ),
            },
        )
    if stats.missing_evidence_deny_count > 0:
        return (
            {
                "priority": "high",
                "title": "Attach complete source and namespace evidence to KV writes",
                "rationale": (
                    f"{stats.missing_evidence_deny_count} requests could not compute a "
                    "complete current capability and therefore failed closed."
                ),
            },
        )
    if status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Exercise both capability hits and misses",
                "rationale": "A strong cache check should include at least one authorized read and one denied read.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Port capability reads into the serving KV-cache path",
            "rationale": (
                "The reference cache authorized fresh reads and denied stale reads before "
                "cache materialization, then passed the nested runtime proof."
            ),
        },
    )


def _outcome_to_dict(outcome: CapabilityCacheOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "kv_block_id": outcome.kv_block_id,
        "runtime_action": outcome.runtime_action,
        "capability_action": outcome.capability_action,
        "capability_match": outcome.capability_match,
        "evidence_complete": outcome.evidence_complete,
        "stored_capability_valid": outcome.stored_capability_valid,
        "expected_capability_valid": outcome.expected_capability_valid,
        "cache_read": outcome.cache_read,
        "cache_write": outcome.cache_write,
        "cache_evicted": outcome.cache_evicted,
        "request_rejected": outcome.request_rejected,
        "denied_read_obeyed": outcome.denied_read_obeyed,
        "tokens": outcome.tokens,
        "reason": outcome.reason,
    }


def _operation_to_dict(operation: CapabilityCacheOperation) -> dict[str, Any]:
    return {
        "kind": operation.kind,
        "request_id": operation.request_id,
        "kv_block_id": operation.kv_block_id,
        "capability": operation.capability,
        "tokens": operation.tokens,
        "reason": operation.reason,
    }


def _artifact_paths(report: StaleKvCapabilityCacheReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.proof_report.outputs.values(),
        *report.proof_report.trace_report.outputs.values(),
        *report.proof_report.adjustment_report.outputs.values(),
    )


def _assert_capability_cache_artifacts_safe(report: StaleKvCapabilityCacheReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability cache artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability cache artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability cache artifact leaked raw text field name: {forbidden}"
            )
