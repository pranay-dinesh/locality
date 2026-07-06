from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import AdapterDenyPolicy, AdapterRuntimeAction, _validate_adapter_options
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    _first_value,
    _read_json_events,
    _source_refs_from_value,
)
from locality.stale_kv_capability import KvCapabilityDecision, evaluate_stale_kv_capability
from locality.stale_kv_capability_patch_acceptance import (
    StaleKvCapabilityPatchAcceptanceReport,
    run_stale_kv_capability_patch_acceptance,
    stale_kv_capability_patch_acceptance_to_dict,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields

STALE_KV_LMCACHE_SHIM_SCHEMA = "locality-stale-kv-lmcache-shim-check-v1"
STALE_KV_LMCACHE_SHIM_MANIFEST_SCHEMA = "locality-stale-kv-lmcache-shim-manifest-v1"

LmcacheShimStatus = Literal["pass", "warn", "fail"]

_SAFE_ENUM_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")


@dataclass(frozen=True)
class LmcacheShimBlock:
    kv_block_id: str
    stored_capability: str
    tokens: int
    source_refs: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class LmcacheShimOutcome:
    request_id: str
    kv_block_id: str
    capability_action: str
    runtime_action: AdapterRuntimeAction
    cache_read: bool
    cache_write: bool
    cache_evicted: bool
    request_rejected: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class LmcacheShimStats:
    request_count: int
    native_event_count: int
    capability_event_count: int
    lmcache_store_count: int
    lmcache_hit_count: int
    lmcache_evict_count: int
    source_mutation_count: int
    runtime_recompute_count: int
    request_reject_count: int
    capability_allow_count: int
    capability_deny_count: int
    unsafe_denied_read_count: int
    tokens_reused: int
    tokens_recomputed: int
    acceptance_status: str


@dataclass(frozen=True)
class StaleKvLmcacheShimReport:
    generated_at_utc: str
    status: LmcacheShimStatus
    request_path: Path
    contract_path: Path
    deny_policy: AdapterDenyPolicy
    stats: LmcacheShimStats
    outcomes: tuple[LmcacheShimOutcome, ...]
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class LmcacheCapabilityShim:
    """Minimal external-KV shim that emits proof-carrying LMCache-style logs."""

    def __init__(self, *, deny_policy: AdapterDenyPolicy) -> None:
        _validate_adapter_options(mode="enforce", deny_policy=deny_policy)
        self.deny_policy = deny_policy
        self._blocks: dict[str, LmcacheShimBlock] = {}
        self.native_events: list[dict[str, Any]] = []
        self.capability_events: list[dict[str, Any]] = []
        self.outcomes: list[LmcacheShimOutcome] = []
        self._timestamp_ms = 0

    def process(self, payload: dict[str, Any], *, required_fields: tuple[str, ...]) -> None:
        decision = evaluate_stale_kv_capability(payload, required_fields=required_fields)
        source_refs = _safe_source_refs(payload)
        self._store_if_missing(decision, source_refs=source_refs)
        runtime_action: AdapterRuntimeAction = (
            "reuse" if decision.capability_action == "allow_reuse" else self.deny_policy
        )
        self.capability_events.append(_capability_event(decision, runtime_action=runtime_action, ts=self._tick()))
        if runtime_action == "reuse":
            self._reuse(decision)
        elif runtime_action == "recompute":
            self._recompute(decision, source_refs=source_refs, payload=payload)
        elif runtime_action == "reject":
            self._reject(decision, payload=payload)
        else:
            self._invalidate(decision, payload=payload)

    def _store_if_missing(
        self,
        decision: KvCapabilityDecision,
        *,
        source_refs: tuple[dict[str, str], ...],
    ) -> None:
        if decision.kv_block_id in self._blocks:
            return
        block = LmcacheShimBlock(
            kv_block_id=decision.kv_block_id,
            stored_capability=decision.stored_capability,
            tokens=max(0, decision.tokens),
            source_refs=source_refs,
        )
        self._blocks[decision.kv_block_id] = block
        self.native_events.append(
            {
                "timestamp_ms": self._tick(),
                "event_type": "lmcache_store",
                "runtime": "lmcache",
                "kv_block_id": block.kv_block_id,
                "tokens": block.tokens,
                "stored_capability": block.stored_capability,
                "source_refs": list(block.source_refs),
            }
        )

    def _reuse(self, decision: KvCapabilityDecision) -> None:
        block = self._blocks.get(decision.kv_block_id)
        cache_read = block is not None and block.stored_capability == decision.expected_capability
        if cache_read:
            self.native_events.append(
                {
                    "timestamp_ms": self._tick(),
                    "event_type": "lmcache_hit",
                    "runtime": "lmcache",
                    "request_id": decision.request_id,
                    "kv_block_id": decision.kv_block_id,
                    "matched_tokens": max(0, decision.tokens),
                }
            )
        self.outcomes.append(
            LmcacheShimOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability_action=decision.capability_action,
                runtime_action="reuse",
                cache_read=cache_read,
                cache_write=False,
                cache_evicted=False,
                request_rejected=False,
                tokens=max(0, decision.tokens),
                reason=(
                    "LMCache shim materialized the cache hit after capability allow."
                    if cache_read
                    else "LMCache shim could not find a matching capability block."
                ),
            )
        )

    def _recompute(
        self,
        decision: KvCapabilityDecision,
        *,
        source_refs: tuple[dict[str, str], ...],
        payload: dict[str, Any],
    ) -> None:
        self.native_events.append(_runtime_outcome_event(decision, runtime_action="recomputed", ts=self._tick()))
        self._emit_mutation_and_evict(decision, payload=payload)
        if decision.evidence_complete and decision.expected_capability_valid:
            self._blocks[decision.kv_block_id] = LmcacheShimBlock(
                kv_block_id=decision.kv_block_id,
                stored_capability=decision.expected_capability,
                tokens=max(0, decision.tokens),
                source_refs=source_refs,
            )
            self.native_events.append(
                {
                    "timestamp_ms": self._tick(),
                    "event_type": "lmcache_store",
                    "runtime": "lmcache",
                    "kv_block_id": decision.kv_block_id,
                    "tokens": max(0, decision.tokens),
                    "stored_capability": decision.expected_capability,
                    "source_refs": list(source_refs),
                }
            )
        self.outcomes.append(
            LmcacheShimOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability_action=decision.capability_action,
                runtime_action="recompute",
                cache_read=False,
                cache_write=decision.evidence_complete and decision.expected_capability_valid,
                cache_evicted=True,
                request_rejected=False,
                tokens=max(0, decision.tokens),
                reason="LMCache shim recomputed without materializing stale KV.",
            )
        )

    def _reject(self, decision: KvCapabilityDecision, *, payload: dict[str, Any]) -> None:
        self.native_events.append(_runtime_outcome_event(decision, runtime_action="rejected", ts=self._tick()))
        self._emit_mutation_and_evict(decision, payload=payload)
        self.outcomes.append(
            LmcacheShimOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability_action=decision.capability_action,
                runtime_action="reject",
                cache_read=False,
                cache_write=False,
                cache_evicted=True,
                request_rejected=True,
                tokens=max(0, decision.tokens),
                reason="LMCache shim rejected without materializing stale KV.",
            )
        )

    def _invalidate(self, decision: KvCapabilityDecision, *, payload: dict[str, Any]) -> None:
        self.native_events.append(_runtime_outcome_event(decision, runtime_action="invalidated", ts=self._tick()))
        self._emit_mutation_and_evict(decision, payload=payload)
        self.outcomes.append(
            LmcacheShimOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                capability_action=decision.capability_action,
                runtime_action="invalidate",
                cache_read=False,
                cache_write=False,
                cache_evicted=True,
                request_rejected=False,
                tokens=max(0, decision.tokens),
                reason="LMCache shim invalidated without materializing stale KV.",
            )
        )

    def _emit_mutation_and_evict(self, decision: KvCapabilityDecision, *, payload: dict[str, Any]) -> None:
        mutation = _source_mutation_event(payload, ts=self._tick())
        if mutation is not None:
            self.native_events.append(mutation)
        self._blocks.pop(decision.kv_block_id, None)
        self.native_events.append(
            {
                "timestamp_ms": self._tick(),
                "event_type": "lmcache_evict",
                "runtime": "lmcache",
                "kv_block_id": decision.kv_block_id,
                "runtime_action": "invalidate",
            }
        )

    def _tick(self) -> int:
        self._timestamp_ms += 1
        return self._timestamp_ms


def run_stale_kv_lmcache_shim_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcacheShimReport:
    """Run the LMCache-style capability shim and acceptance proof."""

    report = profile_stale_kv_lmcache_shim_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        deny_policy=deny_policy,
    )
    write_stale_kv_lmcache_shim_report(report)
    _assert_lmcache_shim_artifacts_safe(report)
    return report


def profile_stale_kv_lmcache_shim_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcacheShimReport:
    _validate_adapter_options(mode="enforce", deny_policy=deny_policy)
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV LMCache shim request path does not contain JSON/JSONL requests")
    out_dir.mkdir(parents=True, exist_ok=True)
    required_fields = _load_required_namespace_fields(contract_path)
    shim = LmcacheCapabilityShim(deny_policy=deny_policy)
    for row in rows:
        shim.process(row, required_fields=required_fields)
    native_path = out_dir / "lmcache_native_events.jsonl"
    capability_path = out_dir / "lmcache_capability_events.jsonl"
    native_path.write_text(_jsonl(shim.native_events), encoding="utf-8")
    capability_path.write_text(_jsonl(shim.capability_events), encoding="utf-8")
    acceptance_report = run_stale_kv_capability_patch_acceptance(
        native_events_path=native_path,
        capability_events_path=capability_path,
        contract_path=contract_path,
        runtime="lmcache",
        out_dir=out_dir / "acceptance",
    )
    stats = _stats(
        request_count=len(rows),
        native_events=tuple(shim.native_events),
        capability_events=tuple(shim.capability_events),
        outcomes=tuple(shim.outcomes),
        acceptance_report=acceptance_report,
    )
    status = _status(stats)
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvLmcacheShimReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        deny_policy=deny_policy,
        stats=stats,
        outcomes=tuple(shim.outcomes[:500]),
        acceptance_report=acceptance_report,
        recommendations=_recommendations(status=status, stats=stats),
        evidence={
            "shim_boundary": (
                "This is a runnable LMCache-style external KV shim. It models the "
                "storage/retrieval boundary a real LMCache integration would patch, "
                "but it is not imported into upstream LMCache."
            ),
            "enforcement_rule": (
                "The shim stores a proof-carrying `kvc-v1-*` capability on KV write, "
                "runs the capability guard before every read, and never emits "
                "`lmcache_hit` for denied stale or missing evidence."
            ),
            "acceptance_boundary": (
                "The emitted native and capability event streams are fed into "
                "`stale-kv-capability-patch-acceptance --runtime lmcache`; a passing "
                "status means the prototype trace satisfies the same gate expected "
                "from a patched runtime path."
            ),
            "privacy_boundary": (
                "The shim writes sanitized request/KV/source labels, capability tags, "
                "safe event names, actions, token counts, and artifact hashes only."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_lmcache_shim_report.json",
            "markdown": out_dir / "stale_kv_lmcache_shim_report.md",
            "native_events_jsonl": native_path,
            "capability_events_jsonl": capability_path,
            "outcomes_jsonl": out_dir / "stale_kv_lmcache_shim_outcomes.jsonl",
            "manifest_json": out_dir / "manifest.json",
            "acceptance_json": acceptance_report.outputs["json"],
            "acceptance_markdown": acceptance_report.outputs["markdown"],
        },
    )


def write_stale_kv_lmcache_shim_report(report: StaleKvLmcacheShimReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_lmcache_shim_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_lmcache_shim_markdown(report),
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


def stale_kv_lmcache_shim_report_to_dict(report: StaleKvLmcacheShimReport) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_LMCACHE_SHIM_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "deny_policy": report.deny_policy,
        "summary": {
            "request_count": stats.request_count,
            "native_event_count": stats.native_event_count,
            "capability_event_count": stats.capability_event_count,
            "lmcache_store_count": stats.lmcache_store_count,
            "lmcache_hit_count": stats.lmcache_hit_count,
            "lmcache_evict_count": stats.lmcache_evict_count,
            "source_mutation_count": stats.source_mutation_count,
            "runtime_recompute_count": stats.runtime_recompute_count,
            "request_reject_count": stats.request_reject_count,
            "capability_allow_count": stats.capability_allow_count,
            "capability_deny_count": stats.capability_deny_count,
            "unsafe_denied_read_count": stats.unsafe_denied_read_count,
            "tokens_reused": stats.tokens_reused,
            "tokens_recomputed": stats.tokens_recomputed,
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


def render_stale_kv_lmcache_shim_markdown(report: StaleKvLmcacheShimReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV LMCache Shim Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Native events | {stats.native_event_count} |",
        f"| Capability events | {stats.capability_event_count} |",
        f"| LMCache stores | {stats.lmcache_store_count} |",
        f"| LMCache hits | {stats.lmcache_hit_count} |",
        f"| LMCache evicts | {stats.lmcache_evict_count} |",
        f"| Source mutations | {stats.source_mutation_count} |",
        f"| Runtime recomputes | {stats.runtime_recompute_count} |",
        f"| Capability allows | {stats.capability_allow_count} |",
        f"| Capability denies | {stats.capability_deny_count} |",
        f"| Unsafe denied reads | {stats.unsafe_denied_read_count} |",
        f"| Tokens reused | {stats.tokens_reused} |",
        f"| Tokens recomputed | {stats.tokens_recomputed} |",
        f"| Acceptance status | `{stats.acceptance_status}` |",
        "",
        "## Outcomes",
        "",
        "| Request | KV | Capability | Runtime Action | Cache Read | Tokens | Reason |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for outcome in report.outcomes[:120]:
        lines.append(
            "| {request} | {kv} | `{capability}` | `{action}` | {cache_read} | {tokens} | {reason} |".format(
                request=_escape_table(outcome.request_id),
                kv=_escape_table(outcome.kv_block_id),
                capability=_escape_table(outcome.capability_action),
                action=_escape_table(outcome.runtime_action),
                cache_read="yes" if outcome.cache_read else "no",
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
            "| `lmcache_native_events.jsonl` | Sanitized LMCache-style native store/hit/outcome/mutation/evict events. |",
            "| `lmcache_capability_events.jsonl` | Sanitized pre-read capability guard decisions. |",
            "| `acceptance/` | Nested patch acceptance report and capability proof packet. |",
            "| `manifest.json` | SHA-256 and size metadata for top-level artifacts. |",
            "",
            "## Boundary",
            "",
            str(report.evidence["shim_boundary"]),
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


def _capability_event(
    decision: KvCapabilityDecision,
    *,
    runtime_action: AdapterRuntimeAction,
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "capability_check",
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "tokens": max(0, decision.tokens),
        "capability_action": decision.capability_action,
        "runtime_action": runtime_action,
        "stored_capability": decision.stored_capability,
        "expected_capability": decision.expected_capability,
        "capability_match": decision.capability_match,
        "cache_read_allowed": decision.capability_action == "allow_reuse",
        "fail_closed": decision.capability_action != "allow_reuse",
        "missing_fields": list(decision.missing_fields),
        "mismatch_fields": list(decision.mismatch_fields),
    }


def _runtime_outcome_event(
    decision: KvCapabilityDecision,
    *,
    runtime_action: Literal["recomputed", "rejected", "invalidated"],
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "llm_answer",
        "runtime": "lmcache",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "runtime_outcome": runtime_action,
        "recompute_tokens": max(0, decision.tokens) if runtime_action == "recomputed" else 0,
    }


def _source_mutation_event(payload: dict[str, Any], *, ts: int) -> dict[str, Any] | None:
    refs = _source_refs_from_value(_first_value(payload, ("expected_source_refs", "source_refs")))
    if not refs:
        return None
    ref = refs[0]
    return {
        "timestamp_ms": ts,
        "event_type": "source_mutation",
        "runtime": "lmcache",
        "source_id": _hash_label("source", ref.source_id),
        "source_kind": _safe_enum(ref.kind) or "unknown",
        "version": _hash_label("version", ref.version),
    }


def _safe_source_refs(payload: dict[str, Any]) -> tuple[dict[str, str], ...]:
    refs = _source_refs_from_value(_first_value(payload, ("stored_source_refs", "source_refs")))
    return tuple(
        {
            "source_id": _hash_label("source", ref.source_id),
            "source_kind": _safe_enum(ref.kind) or "unknown",
            "version": _hash_label("version", ref.version),
        }
        for ref in refs
    )


def _stats(
    *,
    request_count: int,
    native_events: tuple[dict[str, Any], ...],
    capability_events: tuple[dict[str, Any], ...],
    outcomes: tuple[LmcacheShimOutcome, ...],
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport,
) -> LmcacheShimStats:
    return LmcacheShimStats(
        request_count=request_count,
        native_event_count=len(native_events),
        capability_event_count=len(capability_events),
        lmcache_store_count=_event_count(native_events, "lmcache_store"),
        lmcache_hit_count=_event_count(native_events, "lmcache_hit"),
        lmcache_evict_count=_event_count(native_events, "lmcache_evict"),
        source_mutation_count=_event_count(native_events, "source_mutation"),
        runtime_recompute_count=sum(1 for outcome in outcomes if outcome.runtime_action == "recompute"),
        request_reject_count=sum(1 for outcome in outcomes if outcome.request_rejected),
        capability_allow_count=sum(1 for outcome in outcomes if outcome.capability_action == "allow_reuse"),
        capability_deny_count=sum(1 for outcome in outcomes if outcome.capability_action != "allow_reuse"),
        unsafe_denied_read_count=sum(
            1 for outcome in outcomes if outcome.capability_action != "allow_reuse" and outcome.cache_read
        ),
        tokens_reused=sum(outcome.tokens for outcome in outcomes if outcome.cache_read),
        tokens_recomputed=sum(outcome.tokens for outcome in outcomes if outcome.runtime_action == "recompute"),
        acceptance_status=acceptance_report.status,
    )


def _status(stats: LmcacheShimStats) -> LmcacheShimStatus:
    if stats.acceptance_status == "fail" or stats.unsafe_denied_read_count > 0:
        return "fail"
    if (
        stats.capability_allow_count == 0
        or stats.capability_deny_count == 0
        or stats.runtime_recompute_count == 0
        or stats.lmcache_hit_count == 0
        or stats.lmcache_evict_count == 0
    ):
        return "warn"
    if stats.acceptance_status == "warn":
        return "warn"
    return "pass"


def _recommendations(
    *,
    status: LmcacheShimStatus,
    stats: LmcacheShimStats,
) -> tuple[dict[str, str], ...]:
    if status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix the LMCache shim before treating it as a patch prototype",
                "rationale": (
                    f"Acceptance status was {stats.acceptance_status} and "
                    f"{stats.unsafe_denied_read_count} denied requests still read cache."
                ),
            },
        )
    if status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Exercise both fresh reuse and stale denial paths",
                "rationale": (
                    "A convincing runtime patch trace should include at least one "
                    "LMCache hit, one stale capability deny, one recompute, and one eviction."
                ),
            },
        )
    return (
        {
            "priority": "high",
            "title": "Port this shim to the real LMCache store/retrieve hooks",
            "rationale": (
                "The external-KV semantics now pass Locality's patch acceptance gate; "
                "the next claim needs traces from upstream LMCache hook points."
            ),
        },
        {
            "priority": "medium",
            "title": "Run the same trace shape across worker restarts and persistence tiers",
            "rationale": (
                "Persistent KV reuse is where stale-source capability metadata matters most."
            ),
        },
    )


def _event_count(events: tuple[dict[str, Any], ...], event_type: str) -> int:
    return sum(1 for event in events if event.get("event_type") == event_type)


def _outcome_to_dict(outcome: LmcacheShimOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "kv_block_id": outcome.kv_block_id,
        "capability_action": outcome.capability_action,
        "runtime_action": outcome.runtime_action,
        "cache_read": outcome.cache_read,
        "cache_write": outcome.cache_write,
        "cache_evicted": outcome.cache_evicted,
        "request_rejected": outcome.request_rejected,
        "tokens": outcome.tokens,
        "reason": outcome.reason,
    }


def _manifest_payload(report: StaleKvLmcacheShimReport) -> dict[str, Any]:
    artifact_keys = (
        "json",
        "markdown",
        "native_events_jsonl",
        "capability_events_jsonl",
        "outcomes_jsonl",
    )
    return {
        "schema": STALE_KV_LMCACHE_SHIM_MANIFEST_SCHEMA,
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


def _jsonl(rows: Any) -> str:
    return "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"


def _hash_label(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _safe_enum(value: str) -> str | None:
    stripped = value.strip().lower()
    if _SAFE_ENUM_PATTERN.fullmatch(stripped):
        return stripped
    return None


def _assert_lmcache_shim_artifacts_safe(report: StaleKvLmcacheShimReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache shim artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache shim artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV LMCache shim artifact leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvLmcacheShimReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.acceptance_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
