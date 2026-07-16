from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import AdapterDenyPolicy, AdapterRuntimeAction, _validate_adapter_options
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS, _read_json_events
from locality.stale_kv_capability import KvCapabilityDecision, evaluate_stale_kv_capability
from locality.stale_kv_capability_patch_acceptance import (
    StaleKvCapabilityPatchAcceptanceReport,
    run_stale_kv_capability_patch_acceptance,
    stale_kv_capability_patch_acceptance_to_dict,
)
from locality.stale_kv_lmcache_shim import (
    _capability_event,
    _jsonl,
    _runtime_outcome_event,
    _safe_source_refs,
    _source_mutation_event,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields

STALE_KV_LMCACHE_PERSISTENCE_SCHEMA = "locality-stale-kv-lmcache-persistence-check-v1"
STALE_KV_LMCACHE_PERSISTENT_STORE_SCHEMA = "locality-stale-kv-lmcache-persistent-store-v1"
STALE_KV_LMCACHE_PERSISTENCE_MANIFEST_SCHEMA = (
    "locality-stale-kv-lmcache-persistence-manifest-v1"
)

LmcachePersistenceStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class PersistentLmcacheBlock:
    kv_block_id: str
    stored_capability: str
    tokens: int
    source_refs: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class LmcachePersistenceOutcome:
    request_id: str
    kv_block_id: str
    phase: Literal["warm", "after_restart"]
    capability_action: str
    runtime_action: AdapterRuntimeAction
    cache_read: bool
    cache_write: bool
    cache_evicted: bool
    restored_block_available: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class LmcachePersistenceStats:
    request_count: int
    restart_count: int
    persisted_block_count: int
    restored_block_count: int
    native_event_count: int
    capability_event_count: int
    lmcache_store_count: int
    lmcache_hit_count: int
    lmcache_evict_count: int
    source_mutation_count: int
    runtime_recompute_count: int
    stale_denied_after_restart_count: int
    unsafe_restored_read_count: int
    tokens_reused_after_restart: int
    tokens_recomputed_after_restart: int
    acceptance_status: str


@dataclass(frozen=True)
class StaleKvLmcachePersistenceReport:
    generated_at_utc: str
    status: LmcachePersistenceStatus
    request_path: Path
    contract_path: Path
    deny_policy: AdapterDenyPolicy
    stats: LmcachePersistenceStats
    outcomes: tuple[LmcachePersistenceOutcome, ...]
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class PersistentLmcacheCapabilityStore:
    """Tiny persistent store envelope for proof-carrying external KV metadata."""

    def __init__(self) -> None:
        self.blocks: dict[str, PersistentLmcacheBlock] = {}

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    def write(self, decision: KvCapabilityDecision, source_refs: tuple[dict[str, str], ...]) -> None:
        self.blocks[decision.kv_block_id] = PersistentLmcacheBlock(
            kv_block_id=decision.kv_block_id,
            stored_capability=decision.expected_capability,
            tokens=max(0, decision.tokens),
            source_refs=source_refs,
        )

    def seed_stored(
        self,
        decision: KvCapabilityDecision,
        source_refs: tuple[dict[str, str], ...],
    ) -> None:
        self.blocks.setdefault(
            decision.kv_block_id,
            PersistentLmcacheBlock(
                kv_block_id=decision.kv_block_id,
                stored_capability=decision.stored_capability,
                tokens=max(0, decision.tokens),
                source_refs=source_refs,
            ),
        )

    def evict(self, kv_block_id: str) -> None:
        self.blocks.pop(kv_block_id, None)

    def can_read(self, decision: KvCapabilityDecision) -> bool:
        block = self.blocks.get(decision.kv_block_id)
        return (
            block is not None
            and decision.capability_action == "allow_reuse"
            and block.stored_capability == decision.expected_capability
        )

    def snapshot_payload(self, *, generated_at_utc: str) -> dict[str, Any]:
        return {
            "schema": STALE_KV_LMCACHE_PERSISTENT_STORE_SCHEMA,
            "generated_at_utc": generated_at_utc,
            "block_count": len(self.blocks),
            "blocks": [
                {
                    "kv_block_id": block.kv_block_id,
                    "stored_capability": block.stored_capability,
                    "tokens": block.tokens,
                    "source_refs": list(block.source_refs),
                }
                for block in sorted(self.blocks.values(), key=lambda item: item.kv_block_id)
            ],
            "privacy": {
                "contains_raw_kv_tensors": False,
                "contains_private_source_text": False,
                "contains_tool_results": False,
                "contains_local_absolute_paths": False,
                "contains_credentials": False,
            },
        }

    @classmethod
    def from_snapshot(cls, payload: dict[str, Any]) -> PersistentLmcacheCapabilityStore:
        if payload.get("schema") != STALE_KV_LMCACHE_PERSISTENT_STORE_SCHEMA:
            raise ValueError("LMCache persistent snapshot schema did not match")
        store = cls()
        blocks = payload.get("blocks")
        if not isinstance(blocks, list):
            raise ValueError("LMCache persistent snapshot blocks must be a list")
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kv_block_id = _safe_string(block.get("kv_block_id"))
            capability = _safe_string(block.get("stored_capability"))
            if kv_block_id is None or capability is None:
                continue
            source_refs = block.get("source_refs")
            safe_refs = tuple(
                ref
                for ref in source_refs
                if isinstance(ref, dict)
                and all(isinstance(ref.get(key), str) for key in ("source_id", "source_kind", "version"))
            ) if isinstance(source_refs, list) else ()
            store.blocks[kv_block_id] = PersistentLmcacheBlock(
                kv_block_id=kv_block_id,
                stored_capability=capability,
                tokens=_safe_int(block.get("tokens")),
                source_refs=safe_refs,
            )
        return store


def run_stale_kv_lmcache_persistence_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcachePersistenceReport:
    """Persist proof-carrying LMCache metadata, reload it, and verify stale denial."""

    report = profile_stale_kv_lmcache_persistence_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        deny_policy=deny_policy,
    )
    write_stale_kv_lmcache_persistence_report(report)
    _assert_lmcache_persistence_artifacts_safe(report)
    return report


def profile_stale_kv_lmcache_persistence_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcachePersistenceReport:
    _validate_adapter_options(mode="enforce", deny_policy=deny_policy)
    rows = _read_json_events(request_path)
    if len(rows) < 2:
        raise ValueError("LMCache persistence check requires at least one warm and one after-restart request")
    out_dir.mkdir(parents=True, exist_ok=True)
    required_fields = _load_required_namespace_fields(contract_path)
    native_events: list[dict[str, Any]] = []
    capability_events: list[dict[str, Any]] = []
    outcomes: list[LmcachePersistenceOutcome] = []
    ts = _Ticker()

    warm_store = PersistentLmcacheCapabilityStore()
    warm_decision = evaluate_stale_kv_capability(rows[0], required_fields=required_fields)
    warm_refs = _safe_source_refs(rows[0])
    warm_store.seed_stored(warm_decision, warm_refs)
    native_events.append(_store_event(warm_decision, source_refs=warm_refs, ts=ts.next()))
    capability_events.append(_capability_event(warm_decision, runtime_action="reuse", ts=ts.next()))
    warm_cache_read = warm_store.can_read(warm_decision)
    if warm_cache_read:
        native_events.append(_hit_event(warm_decision, ts=ts.next()))
    outcomes.append(
        LmcachePersistenceOutcome(
            request_id=warm_decision.request_id,
            kv_block_id=warm_decision.kv_block_id,
            phase="warm",
            capability_action=warm_decision.capability_action,
            runtime_action="reuse",
            cache_read=warm_cache_read,
            cache_write=False,
            cache_evicted=False,
            restored_block_available=True,
            tokens=max(0, warm_decision.tokens),
            reason="Warm worker wrote and read a capability-authorized external KV block.",
        )
    )

    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    snapshot_path = out_dir / "lmcache_persistent_store_snapshot.json"
    snapshot_payload = warm_store.snapshot_payload(generated_at_utc=generated_at)
    snapshot_path.write_text(json.dumps(snapshot_payload, indent=2, sort_keys=True), encoding="utf-8")
    restored_store = PersistentLmcacheCapabilityStore.from_snapshot(snapshot_payload)
    native_events.append(
        {
            "timestamp_ms": ts.next(),
            "event_type": "lmcache_worker_restart",
            "runtime": "lmcache",
            "restored_block_count": restored_store.block_count,
        }
    )

    for row in rows[1:]:
        decision = evaluate_stale_kv_capability(row, required_fields=required_fields)
        runtime_action: AdapterRuntimeAction = (
            "reuse" if decision.capability_action == "allow_reuse" else deny_policy
        )
        capability_events.append(_capability_event(decision, runtime_action=runtime_action, ts=ts.next()))
        block_available = decision.kv_block_id in restored_store.blocks
        if runtime_action == "reuse":
            cache_read = restored_store.can_read(decision)
            if cache_read:
                native_events.append(_hit_event(decision, ts=ts.next()))
            outcomes.append(
                LmcachePersistenceOutcome(
                    request_id=decision.request_id,
                    kv_block_id=decision.kv_block_id,
                    phase="after_restart",
                    capability_action=decision.capability_action,
                    runtime_action="reuse",
                    cache_read=cache_read,
                    cache_write=False,
                    cache_evicted=False,
                    restored_block_available=block_available,
                    tokens=max(0, decision.tokens),
                    reason="Restarted worker reused a capability-authorized persistent KV block.",
                )
            )
            continue
        native_events.append(
            _runtime_outcome_event(decision, runtime_action=_outcome_label(runtime_action), ts=ts.next())
        )
        mutation = _source_mutation_event(row, ts=ts.next())
        if mutation is not None:
            native_events.append(mutation)
        restored_store.evict(decision.kv_block_id)
        native_events.append(_evict_event(decision, ts=ts.next()))
        cache_write = False
        if runtime_action == "recompute" and decision.evidence_complete and decision.expected_capability_valid:
            refs = _safe_source_refs(row)
            restored_store.write(decision, refs)
            native_events.append(_store_event(decision, source_refs=refs, ts=ts.next()))
            cache_write = True
        outcomes.append(
            LmcachePersistenceOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                phase="after_restart",
                capability_action=decision.capability_action,
                runtime_action=runtime_action,
                cache_read=False,
                cache_write=cache_write,
                cache_evicted=True,
                restored_block_available=block_available,
                tokens=max(0, decision.tokens),
                reason="Restarted worker denied stale persistent KV before materializing cache.",
            )
        )

    native_path = out_dir / "lmcache_persistence_native_events.jsonl"
    capability_path = out_dir / "lmcache_persistence_capability_events.jsonl"
    native_path.write_text(_jsonl(native_events), encoding="utf-8")
    capability_path.write_text(_jsonl(capability_events), encoding="utf-8")
    acceptance_report = run_stale_kv_capability_patch_acceptance(
        native_events_path=native_path,
        capability_events_path=capability_path,
        contract_path=contract_path,
        runtime="lmcache",
        out_dir=out_dir / "acceptance",
    )
    stats = _stats(
        request_count=len(rows),
        snapshot_payload=snapshot_payload,
        restored_block_count=restored_store.block_count,
        native_events=tuple(native_events),
        capability_events=tuple(capability_events),
        outcomes=tuple(outcomes),
        acceptance_report=acceptance_report,
    )
    status = _status(stats)
    return StaleKvLmcachePersistenceReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        deny_policy=deny_policy,
        stats=stats,
        outcomes=tuple(outcomes[:500]),
        acceptance_report=acceptance_report,
        recommendations=_recommendations(status=status, stats=stats),
        evidence={
            "persistence_boundary": (
                "This check models an LMCache-style external KV store that persists "
                "capability metadata, reloads it after a worker restart, and re-checks "
                "freshness before any post-restart KV read."
            ),
            "enforcement_rule": (
                "A restored KV block is readable only when the stored capability still "
                "matches the expected current capability. Stale or incomplete evidence "
                "must recompute, reject, or invalidate before materializing cache."
            ),
            "acceptance_boundary": (
                "The emitted post-restart native and capability event streams are fed "
                "through the same `--runtime lmcache` patch acceptance gate used for "
                "runtime implementations."
            ),
            "privacy_boundary": (
                "The persistent snapshot stores sanitized KV/source labels, capability "
                "tokens, and token counts only; no raw KV tensors, prompts, source text, "
                "tool output, local paths, or credentials are written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_lmcache_persistence_report.json",
            "markdown": out_dir / "stale_kv_lmcache_persistence_report.md",
            "snapshot_json": snapshot_path,
            "native_events_jsonl": native_path,
            "capability_events_jsonl": capability_path,
            "outcomes_jsonl": out_dir / "stale_kv_lmcache_persistence_outcomes.jsonl",
            "manifest_json": out_dir / "manifest.json",
            "acceptance_json": acceptance_report.outputs["json"],
            "acceptance_markdown": acceptance_report.outputs["markdown"],
        },
    )


def write_stale_kv_lmcache_persistence_report(report: StaleKvLmcachePersistenceReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_lmcache_persistence_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_lmcache_persistence_markdown(report),
        encoding="utf-8",
    )
    report.outputs["outcomes_jsonl"].write_text(
        _jsonl(_outcome_to_dict(outcome) for outcome in report.outcomes),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_lmcache_persistence_report_to_dict(
    report: StaleKvLmcachePersistenceReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_LMCACHE_PERSISTENCE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "deny_policy": report.deny_policy,
        "summary": {
            "request_count": stats.request_count,
            "restart_count": stats.restart_count,
            "persisted_block_count": stats.persisted_block_count,
            "restored_block_count": stats.restored_block_count,
            "native_event_count": stats.native_event_count,
            "capability_event_count": stats.capability_event_count,
            "lmcache_store_count": stats.lmcache_store_count,
            "lmcache_hit_count": stats.lmcache_hit_count,
            "lmcache_evict_count": stats.lmcache_evict_count,
            "source_mutation_count": stats.source_mutation_count,
            "runtime_recompute_count": stats.runtime_recompute_count,
            "stale_denied_after_restart_count": stats.stale_denied_after_restart_count,
            "unsafe_restored_read_count": stats.unsafe_restored_read_count,
            "tokens_reused_after_restart": stats.tokens_reused_after_restart,
            "tokens_recomputed_after_restart": stats.tokens_recomputed_after_restart,
            "acceptance_status": stats.acceptance_status,
        },
        "outcomes": [_outcome_to_dict(outcome) for outcome in report.outcomes],
        "acceptance": {
            "status": report.acceptance_report.status,
            "summary": stale_kv_capability_patch_acceptance_to_dict(
                report.acceptance_report
            )["summary"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_lmcache_persistence_markdown(
    report: StaleKvLmcachePersistenceReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV LMCache Persistence Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Restarts | {stats.restart_count} |",
        f"| Persisted blocks | {stats.persisted_block_count} |",
        f"| Restored blocks after check | {stats.restored_block_count} |",
        f"| LMCache hits | {stats.lmcache_hit_count} |",
        f"| LMCache evicts | {stats.lmcache_evict_count} |",
        f"| Source mutations | {stats.source_mutation_count} |",
        f"| Stale denied after restart | {stats.stale_denied_after_restart_count} |",
        f"| Unsafe restored reads | {stats.unsafe_restored_read_count} |",
        f"| Tokens reused after restart | {stats.tokens_reused_after_restart} |",
        f"| Tokens recomputed after restart | {stats.tokens_recomputed_after_restart} |",
        f"| Acceptance status | `{stats.acceptance_status}` |",
        "",
        "## Outcomes",
        "",
        "| Phase | Request | KV | Capability | Runtime Action | Cache Read | Restored Block | Tokens | Reason |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for outcome in report.outcomes[:120]:
        lines.append(
            "| {phase} | {request} | {kv} | `{capability}` | `{action}` | {cache_read} | {restored} | {tokens} | {reason} |".format(
                phase=_escape_table(outcome.phase),
                request=_escape_table(outcome.request_id),
                kv=_escape_table(outcome.kv_block_id),
                capability=_escape_table(outcome.capability_action),
                action=_escape_table(outcome.runtime_action),
                cache_read="yes" if outcome.cache_read else "no",
                restored="yes" if outcome.restored_block_available else "no",
                tokens=outcome.tokens,
                reason=_escape_table(outcome.reason),
            )
        )
    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "| Artifact | Purpose |",
            "|---|---|",
            "| `lmcache_persistent_store_snapshot.json` | Sanitized persisted KV metadata envelope. |",
            "| `lmcache_persistence_native_events.jsonl` | Native post-restart LMCache-style events. |",
            "| `lmcache_persistence_capability_events.jsonl` | Capability guard events before reads. |",
            "| `acceptance/` | Nested patch acceptance report and capability proof packet. |",
            "| `manifest.json` | SHA-256 and size metadata for top-level artifacts. |",
            "",
            "## Boundary",
            "",
            str(report.evidence["persistence_boundary"]),
            "",
            str(report.evidence["enforcement_rule"]),
            "",
            str(report.evidence["acceptance_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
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
    lines.append("")
    return "\n".join(lines)


class _Ticker:
    def __init__(self) -> None:
        self.value = 0

    def next(self) -> int:
        self.value += 1
        return self.value


def _store_event(
    decision: KvCapabilityDecision,
    *,
    source_refs: tuple[dict[str, str], ...],
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_store",
        "runtime": "lmcache",
        "kv_block_id": decision.kv_block_id,
        "tokens": max(0, decision.tokens),
        "stored_capability": decision.expected_capability,
        "source_refs": list(source_refs),
    }


def _hit_event(decision: KvCapabilityDecision, *, ts: int) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_hit",
        "runtime": "lmcache",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "matched_tokens": max(0, decision.tokens),
    }


def _evict_event(decision: KvCapabilityDecision, *, ts: int) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_evict",
        "runtime": "lmcache",
        "kv_block_id": decision.kv_block_id,
        "runtime_action": "invalidate",
    }


def _outcome_label(
    runtime_action: AdapterRuntimeAction,
) -> Literal["recomputed", "rejected", "invalidated"]:
    if runtime_action == "reject":
        return "rejected"
    if runtime_action == "invalidate":
        return "invalidated"
    return "recomputed"


def _stats(
    *,
    request_count: int,
    snapshot_payload: dict[str, Any],
    restored_block_count: int,
    native_events: tuple[dict[str, Any], ...],
    capability_events: tuple[dict[str, Any], ...],
    outcomes: tuple[LmcachePersistenceOutcome, ...],
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport,
) -> LmcachePersistenceStats:
    return LmcachePersistenceStats(
        request_count=request_count,
        restart_count=_event_count(native_events, "lmcache_worker_restart"),
        persisted_block_count=_safe_int(snapshot_payload.get("block_count")),
        restored_block_count=restored_block_count,
        native_event_count=len(native_events),
        capability_event_count=len(capability_events),
        lmcache_store_count=_event_count(native_events, "lmcache_store"),
        lmcache_hit_count=_event_count(native_events, "lmcache_hit"),
        lmcache_evict_count=_event_count(native_events, "lmcache_evict"),
        source_mutation_count=_event_count(native_events, "source_mutation"),
        runtime_recompute_count=sum(1 for outcome in outcomes if outcome.runtime_action == "recompute"),
        stale_denied_after_restart_count=sum(
            1
            for outcome in outcomes
            if outcome.phase == "after_restart" and outcome.capability_action != "allow_reuse"
        ),
        unsafe_restored_read_count=sum(
            1
            for outcome in outcomes
            if outcome.phase == "after_restart"
            and outcome.capability_action != "allow_reuse"
            and outcome.cache_read
        ),
        tokens_reused_after_restart=sum(
            outcome.tokens for outcome in outcomes if outcome.phase == "after_restart" and outcome.cache_read
        ),
        tokens_recomputed_after_restart=sum(
            outcome.tokens
            for outcome in outcomes
            if outcome.phase == "after_restart" and outcome.runtime_action == "recompute"
        ),
        acceptance_status=acceptance_report.status,
    )


def _status(stats: LmcachePersistenceStats) -> LmcachePersistenceStatus:
    if (
        stats.acceptance_status == "fail"
        or stats.unsafe_restored_read_count > 0
        or stats.stale_denied_after_restart_count == 0
        or stats.restart_count == 0
        or stats.persisted_block_count == 0
    ):
        return "fail"
    if stats.acceptance_status == "warn" or stats.lmcache_hit_count == 0:
        return "warn"
    return "pass"


def _recommendations(
    *,
    status: LmcachePersistenceStatus,
    stats: LmcachePersistenceStats,
) -> tuple[dict[str, str], ...]:
    if status == "fail":
        return (
            {
                "priority": "high",
                "title": "Do not claim persistent KV safety yet",
                "rationale": (
                    f"Acceptance was {stats.acceptance_status}; "
                    f"{stats.unsafe_restored_read_count} stale restored reads escaped; "
                    f"{stats.stale_denied_after_restart_count} stale paths were denied after restart."
                ),
            },
        )
    return (
        {
            "priority": "high",
            "title": "Move the persistent envelope into real LMCache metadata",
            "rationale": (
                "The prototype proves capability tags can survive restart and still "
                "block stale reuse; the next proof needs upstream LMCache store/load hooks."
            ),
        },
        {
            "priority": "medium",
            "title": "Add multi-worker and tier-migration traces",
            "rationale": (
                "Persistent KV safety should be checked across worker restarts, disk/offload "
                "tiers, and replicated cache readers."
            ),
        },
    )


def _event_count(events: tuple[dict[str, Any], ...], event_type: str) -> int:
    return sum(1 for event in events if event.get("event_type") == event_type)


def _outcome_to_dict(outcome: LmcachePersistenceOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "kv_block_id": outcome.kv_block_id,
        "phase": outcome.phase,
        "capability_action": outcome.capability_action,
        "runtime_action": outcome.runtime_action,
        "cache_read": outcome.cache_read,
        "cache_write": outcome.cache_write,
        "cache_evicted": outcome.cache_evicted,
        "restored_block_available": outcome.restored_block_available,
        "tokens": outcome.tokens,
        "reason": outcome.reason,
    }


def _manifest_payload(report: StaleKvLmcachePersistenceReport) -> dict[str, Any]:
    artifact_keys = (
        "json",
        "markdown",
        "snapshot_json",
        "native_events_jsonl",
        "capability_events_jsonl",
        "outcomes_jsonl",
    )
    return {
        "schema": STALE_KV_LMCACHE_PERSISTENCE_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
        "acceptance": {
            "status": report.acceptance_report.status,
            "report": _shareable_path_label(report.acceptance_report.outputs["json"]),
        },
        "privacy": {
            "contains_raw_kv_tensors": False,
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
    }


def _artifact_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _safe_string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    return 0


def _assert_lmcache_persistence_artifacts_safe(
    report: StaleKvLmcachePersistenceReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache persistence artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache persistence artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV LMCache persistence artifact leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvLmcachePersistenceReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.acceptance_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
