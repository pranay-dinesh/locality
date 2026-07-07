from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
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
    _first_string,
    _first_value,
    _read_json_events,
)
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

STALE_KV_LMCACHE_UPSTREAM_SCHEMA = "locality-stale-kv-lmcache-upstream-check-v1"
STALE_KV_LMCACHE_UPSTREAM_SNAPSHOT_SCHEMA = (
    "locality-stale-kv-lmcache-upstream-key-snapshot-v1"
)
STALE_KV_LMCACHE_UPSTREAM_MANIFEST_SCHEMA = (
    "locality-stale-kv-lmcache-upstream-manifest-v1"
)

LmcacheUpstreamStatus = Literal["pass", "warn", "fail"]

_CAPABILITY_TAG_KEY = "lmcache.tag.locality_capability"
_SAFE_MODEL_PATTERN = re.compile(r"^[A-Za-z0-9_.:/-]{1,160}$")
_CAPABILITY_PATTERN = re.compile(r"^kvc-v1-[0-9a-f]{24}$")


@dataclass(frozen=True)
class LmcacheImportEvidence:
    source_label: str
    commit: str | None
    imported_from_source_path: bool
    cache_engine_key_module: str


@dataclass(frozen=True)
class LmcacheKeyApi:
    cache_engine_key_cls: Any
    torch_module: Any
    evidence: LmcacheImportEvidence


@dataclass(frozen=True)
class LmcacheCapabilityKey:
    key_object: Any
    key_string: str
    key_sha256: str
    key_label: str
    chunk_hash: int
    capability: str
    roundtrip_ok: bool
    capability_tag_present: bool


@dataclass(frozen=True)
class UpstreamLmcacheBlock:
    kv_block_id: str
    key_sha256: str
    key_label: str
    stored_capability: str
    tokens: int
    source_refs: tuple[dict[str, str], ...]
    key_roundtrip_ok: bool
    capability_tag_present: bool


@dataclass(frozen=True)
class LmcacheUpstreamOutcome:
    request_id: str
    kv_block_id: str
    phase: Literal["warm", "after_restart"]
    capability_action: str
    runtime_action: AdapterRuntimeAction
    stored_key_label: str
    expected_key_label: str
    restored_block_available: bool
    cache_read: bool
    cache_write: bool
    cache_evicted: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class LmcacheUpstreamStats:
    request_count: int
    restart_count: int
    native_event_count: int
    capability_event_count: int
    lmcache_store_count: int
    lmcache_hit_count: int
    lmcache_evict_count: int
    runtime_recompute_count: int
    stale_denied_after_restart_count: int
    unsafe_restored_read_count: int
    capability_tagged_key_count: int
    key_roundtrip_failure_count: int
    persisted_block_count: int
    restored_block_count: int
    acceptance_status: str


@dataclass(frozen=True)
class StaleKvLmcacheUpstreamReport:
    generated_at_utc: str
    status: LmcacheUpstreamStatus
    request_path: Path
    contract_path: Path
    lmcache_import: LmcacheImportEvidence
    deny_policy: AdapterDenyPolicy
    stats: LmcacheUpstreamStats
    outcomes: tuple[LmcacheUpstreamOutcome, ...]
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class UpstreamLmcacheCapabilityStore:
    """Synthetic store that uses upstream LMCache key serialization as identity."""

    def __init__(self) -> None:
        self.blocks_by_key_sha: dict[str, UpstreamLmcacheBlock] = {}

    @property
    def block_count(self) -> int:
        return len(self.blocks_by_key_sha)

    def write(
        self,
        *,
        decision: KvCapabilityDecision,
        key: LmcacheCapabilityKey,
        source_refs: tuple[dict[str, str], ...],
    ) -> None:
        self.blocks_by_key_sha[key.key_sha256] = UpstreamLmcacheBlock(
            kv_block_id=decision.kv_block_id,
            key_sha256=key.key_sha256,
            key_label=key.key_label,
            stored_capability=key.capability,
            tokens=max(0, decision.tokens),
            source_refs=source_refs,
            key_roundtrip_ok=key.roundtrip_ok,
            capability_tag_present=key.capability_tag_present,
        )

    def contains(self, key: LmcacheCapabilityKey) -> bool:
        return key.key_sha256 in self.blocks_by_key_sha

    def read_allowed(self, key: LmcacheCapabilityKey, decision: KvCapabilityDecision) -> bool:
        block = self.blocks_by_key_sha.get(key.key_sha256)
        return (
            block is not None
            and decision.capability_action == "allow_reuse"
            and block.stored_capability == decision.expected_capability
        )

    def evict(self, key: LmcacheCapabilityKey) -> bool:
        return self.blocks_by_key_sha.pop(key.key_sha256, None) is not None

    def snapshot_payload(self, *, generated_at_utc: str) -> dict[str, Any]:
        blocks = sorted(self.blocks_by_key_sha.values(), key=lambda block: block.key_sha256)
        return {
            "schema": STALE_KV_LMCACHE_UPSTREAM_SNAPSHOT_SCHEMA,
            "generated_at_utc": generated_at_utc,
            "block_count": len(blocks),
            "identity_boundary": "LMCache CacheEngineKey.to_string() SHA-256",
            "blocks": [
                {
                    "kv_block_id": block.kv_block_id,
                    "lmcache_key_sha256": block.key_sha256,
                    "lmcache_key_label": block.key_label,
                    "stored_capability": block.stored_capability,
                    "tokens": block.tokens,
                    "source_refs": list(block.source_refs),
                    "lmcache_key_roundtrip_ok": block.key_roundtrip_ok,
                    "lmcache_capability_tag_present": block.capability_tag_present,
                }
                for block in blocks
            ],
            "privacy": {
                "contains_raw_lmcache_key": False,
                "contains_raw_kv_tensors": False,
                "contains_private_source_text": False,
                "contains_tool_results": False,
                "contains_local_absolute_paths": False,
                "contains_credentials": False,
            },
        }

    @classmethod
    def from_snapshot(cls, payload: dict[str, Any]) -> UpstreamLmcacheCapabilityStore:
        if payload.get("schema") != STALE_KV_LMCACHE_UPSTREAM_SNAPSHOT_SCHEMA:
            raise ValueError("LMCache upstream key snapshot schema did not match")
        store = cls()
        blocks = payload.get("blocks")
        if not isinstance(blocks, list):
            raise ValueError("LMCache upstream key snapshot blocks must be a list")
        for block in blocks:
            if not isinstance(block, dict):
                continue
            key_sha = _safe_sha256(block.get("lmcache_key_sha256"))
            stored_capability = _safe_capability(block.get("stored_capability"))
            kv_block_id = _safe_label(block.get("kv_block_id"), prefix="kv")
            key_label = _safe_label(block.get("lmcache_key_label"), prefix="lmcache-key")
            if key_sha is None or stored_capability is None:
                continue
            source_refs = _safe_snapshot_source_refs(block.get("source_refs"))
            store.blocks_by_key_sha[key_sha] = UpstreamLmcacheBlock(
                kv_block_id=kv_block_id,
                key_sha256=key_sha,
                key_label=key_label,
                stored_capability=stored_capability,
                tokens=_safe_int(block.get("tokens")),
                source_refs=source_refs,
                key_roundtrip_ok=bool(block.get("lmcache_key_roundtrip_ok")),
                capability_tag_present=bool(block.get("lmcache_capability_tag_present")),
            )
        return store


def run_stale_kv_lmcache_upstream_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    lmcache_path: Path | None = None,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcacheUpstreamReport:
    """Run a metadata-only spike against upstream LMCache CacheEngineKey."""

    report = profile_stale_kv_lmcache_upstream_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
        lmcache_path=lmcache_path,
        deny_policy=deny_policy,
    )
    write_stale_kv_lmcache_upstream_report(report)
    _assert_lmcache_upstream_artifacts_safe(report)
    return report


def profile_stale_kv_lmcache_upstream_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
    lmcache_path: Path | None = None,
    deny_policy: AdapterDenyPolicy = "recompute",
) -> StaleKvLmcacheUpstreamReport:
    _validate_adapter_options(mode="enforce", deny_policy=deny_policy)
    rows = _read_json_events(request_path)
    if len(rows) < 2:
        raise ValueError("LMCache upstream check requires warm and after-restart requests")
    out_dir.mkdir(parents=True, exist_ok=True)
    required_fields = _load_required_namespace_fields(contract_path)
    key_api = _load_lmcache_key_api(lmcache_path)

    native_events: list[dict[str, Any]] = []
    capability_events: list[dict[str, Any]] = []
    outcomes: list[LmcacheUpstreamOutcome] = []
    ts = _Ticker()

    warm_store = UpstreamLmcacheCapabilityStore()
    warm_decision = evaluate_stale_kv_capability(rows[0], required_fields=required_fields)
    warm_key = _lmcache_key_for_capability(
        key_api,
        rows[0],
        warm_decision,
        capability=warm_decision.stored_capability,
    )
    warm_refs = _safe_source_refs(rows[0])
    warm_store.write(decision=warm_decision, key=warm_key, source_refs=warm_refs)
    native_events.append(_store_event(warm_decision, key=warm_key, source_refs=warm_refs, ts=ts.next()))
    capability_events.append(_capability_event(warm_decision, runtime_action="reuse", ts=ts.next()))
    warm_cache_read = warm_store.read_allowed(warm_key, warm_decision)
    if warm_cache_read:
        native_events.append(_hit_event(warm_decision, key=warm_key, ts=ts.next()))
    outcomes.append(
        LmcacheUpstreamOutcome(
            request_id=warm_decision.request_id,
            kv_block_id=warm_decision.kv_block_id,
            phase="warm",
            capability_action=warm_decision.capability_action,
            runtime_action="reuse",
            stored_key_label=warm_key.key_label,
            expected_key_label=warm_key.key_label,
            restored_block_available=True,
            cache_read=warm_cache_read,
            cache_write=True,
            cache_evicted=False,
            tokens=max(0, warm_decision.tokens),
            reason=(
                "Warm path stored and read an upstream LMCache CacheEngineKey carrying "
                "the Locality capability tag."
            ),
        )
    )

    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    snapshot_path = out_dir / "lmcache_upstream_key_snapshot.json"
    snapshot_payload = warm_store.snapshot_payload(generated_at_utc=generated_at)
    snapshot_path.write_text(json.dumps(snapshot_payload, indent=2, sort_keys=True), encoding="utf-8")
    restored_store = UpstreamLmcacheCapabilityStore.from_snapshot(snapshot_payload)
    native_events.append(
        {
            "timestamp_ms": ts.next(),
            "event_type": "lmcache_worker_restart",
            "runtime": "lmcache",
            "restored_block_count": restored_store.block_count,
            "lmcache_identity_boundary": "CacheEngineKey.to_string.sha256",
        }
    )

    for row in rows[1:]:
        decision = evaluate_stale_kv_capability(row, required_fields=required_fields)
        stored_key = _lmcache_key_for_capability(
            key_api,
            row,
            decision,
            capability=decision.stored_capability,
        )
        expected_key = _lmcache_key_for_capability(
            key_api,
            row,
            decision,
            capability=decision.expected_capability,
        )
        runtime_action: AdapterRuntimeAction = (
            "reuse" if decision.capability_action == "allow_reuse" else deny_policy
        )
        capability_events.append(_capability_event(decision, runtime_action=runtime_action, ts=ts.next()))
        restored_block_available = restored_store.contains(stored_key)

        if runtime_action == "reuse":
            cache_read = restored_store.read_allowed(expected_key, decision)
            if cache_read:
                native_events.append(_hit_event(decision, key=expected_key, ts=ts.next()))
            outcomes.append(
                LmcacheUpstreamOutcome(
                    request_id=decision.request_id,
                    kv_block_id=decision.kv_block_id,
                    phase="after_restart",
                    capability_action=decision.capability_action,
                    runtime_action="reuse",
                    stored_key_label=stored_key.key_label,
                    expected_key_label=expected_key.key_label,
                    restored_block_available=restored_block_available,
                    cache_read=cache_read,
                    cache_write=False,
                    cache_evicted=False,
                    tokens=max(0, decision.tokens),
                    reason="Restarted path reused only when the expected capability key existed.",
                )
            )
            continue

        native_events.append(
            _runtime_outcome_event(decision, runtime_action=_outcome_label(runtime_action), ts=ts.next())
        )
        mutation = _source_mutation_event(row, ts=ts.next())
        if mutation is not None:
            native_events.append(mutation)
        evicted = restored_store.evict(stored_key)
        native_events.append(_evict_event(decision, key=stored_key, evicted=evicted, ts=ts.next()))
        cache_write = False
        if runtime_action == "recompute" and decision.evidence_complete and decision.expected_capability_valid:
            refs = _safe_source_refs(row)
            restored_store.write(decision=decision, key=expected_key, source_refs=refs)
            native_events.append(_store_event(decision, key=expected_key, source_refs=refs, ts=ts.next()))
            cache_write = True
        outcomes.append(
            LmcacheUpstreamOutcome(
                request_id=decision.request_id,
                kv_block_id=decision.kv_block_id,
                phase="after_restart",
                capability_action=decision.capability_action,
                runtime_action=runtime_action,
                stored_key_label=stored_key.key_label,
                expected_key_label=expected_key.key_label,
                restored_block_available=restored_block_available,
                cache_read=False,
                cache_write=cache_write,
                cache_evicted=evicted,
                tokens=max(0, decision.tokens),
                reason=(
                    "Restarted path denied the stale upstream LMCache key before "
                    "materializing KV cache."
                ),
            )
        )

    native_path = out_dir / "lmcache_upstream_native_events.jsonl"
    capability_path = out_dir / "lmcache_upstream_capability_events.jsonl"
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
    return StaleKvLmcacheUpstreamReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        lmcache_import=key_api.evidence,
        deny_policy=deny_policy,
        stats=stats,
        outcomes=tuple(outcomes[:500]),
        acceptance_report=acceptance_report,
        recommendations=_recommendations(status=status, stats=stats),
        evidence={
            "upstream_boundary": (
                "This check imports upstream LMCache and uses its real "
                "`lmcache.utils.CacheEngineKey` serialization/equality boundary. "
                "Locality capability metadata is carried in "
                "`request_configs['lmcache.tag.locality_capability']`, which "
                "LMCache already folds into cache-key identity."
            ),
            "store_load_boundary": (
                "LMCacheEngine.store() passes request_configs through "
                "TokenDatabase into CacheEngineKey; StorageManager and backends "
                "then store/load by that key. This spike exercises that identity "
                "boundary without allocating model KV tensors."
            ),
            "restart_boundary": (
                "The sanitized snapshot stores only SHA-256 labels for upstream "
                "CacheEngineKey strings plus capability tags. After reload, stale "
                "source capability mismatch denies read and evicts the stale key."
            ),
            "claim_boundary": (
                "This is not an upstream LMCache code patch. It is direct "
                "upstream API evidence that LMCache's request-config tag keyspace "
                "can carry proof-carrying freshness capabilities and block stale "
                "reuse at the store/load metadata boundary."
            ),
            "privacy_boundary": (
                "Artifacts contain hashed LMCache key labels, sanitized IDs, "
                "capability tokens, event names, counters, and artifact hashes "
                "only. Raw prompts, source text, LMCache raw key strings, KV "
                "tensors, local paths, credentials, and model weights are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_lmcache_upstream_report.json",
            "markdown": out_dir / "stale_kv_lmcache_upstream_report.md",
            "snapshot_json": snapshot_path,
            "native_events_jsonl": native_path,
            "capability_events_jsonl": capability_path,
            "outcomes_jsonl": out_dir / "stale_kv_lmcache_upstream_outcomes.jsonl",
            "manifest_json": out_dir / "manifest.json",
            "acceptance_json": acceptance_report.outputs["json"],
            "acceptance_markdown": acceptance_report.outputs["markdown"],
        },
    )


def write_stale_kv_lmcache_upstream_report(report: StaleKvLmcacheUpstreamReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_lmcache_upstream_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_lmcache_upstream_markdown(report),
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


def stale_kv_lmcache_upstream_report_to_dict(
    report: StaleKvLmcacheUpstreamReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_LMCACHE_UPSTREAM_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
            "lmcache": {
                "source_label": report.lmcache_import.source_label,
                "commit": report.lmcache_import.commit,
                "imported_from_source_path": report.lmcache_import.imported_from_source_path,
                "cache_engine_key_module": report.lmcache_import.cache_engine_key_module,
            },
        },
        "deny_policy": report.deny_policy,
        "summary": {
            "request_count": stats.request_count,
            "restart_count": stats.restart_count,
            "native_event_count": stats.native_event_count,
            "capability_event_count": stats.capability_event_count,
            "lmcache_store_count": stats.lmcache_store_count,
            "lmcache_hit_count": stats.lmcache_hit_count,
            "lmcache_evict_count": stats.lmcache_evict_count,
            "runtime_recompute_count": stats.runtime_recompute_count,
            "stale_denied_after_restart_count": stats.stale_denied_after_restart_count,
            "unsafe_restored_read_count": stats.unsafe_restored_read_count,
            "capability_tagged_key_count": stats.capability_tagged_key_count,
            "key_roundtrip_failure_count": stats.key_roundtrip_failure_count,
            "persisted_block_count": stats.persisted_block_count,
            "restored_block_count": stats.restored_block_count,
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


def render_stale_kv_lmcache_upstream_markdown(
    report: StaleKvLmcacheUpstreamReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV LMCache Upstream Check",
        "",
        f"Status: `{report.status}`",
        f"LMCache source: `{_escape_table(report.lmcache_import.source_label)}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Restarts | {stats.restart_count} |",
        f"| LMCache stores | {stats.lmcache_store_count} |",
        f"| LMCache hits | {stats.lmcache_hit_count} |",
        f"| LMCache evicts | {stats.lmcache_evict_count} |",
        f"| Runtime recomputes | {stats.runtime_recompute_count} |",
        f"| Stale denied after restart | {stats.stale_denied_after_restart_count} |",
        f"| Unsafe restored reads | {stats.unsafe_restored_read_count} |",
        f"| Capability-tagged upstream keys | {stats.capability_tagged_key_count} |",
        f"| Upstream key roundtrip failures | {stats.key_roundtrip_failure_count} |",
        f"| Persisted blocks | {stats.persisted_block_count} |",
        f"| Restored blocks after check | {stats.restored_block_count} |",
        f"| Acceptance status | `{stats.acceptance_status}` |",
        "",
        "## Outcomes",
        "",
        "| Phase | Request | KV | Capability | Runtime Action | Stored Key | Expected Key | Cache Read | Tokens | Reason |",
        "|---|---|---|---|---|---|---|---:|---:|---|",
    ]
    for outcome in report.outcomes[:120]:
        lines.append(
            "| {phase} | {request} | {kv} | `{capability}` | `{action}` | `{stored}` | `{expected}` | {cache_read} | {tokens} | {reason} |".format(
                phase=_escape_table(outcome.phase),
                request=_escape_table(outcome.request_id),
                kv=_escape_table(outcome.kv_block_id),
                capability=_escape_table(outcome.capability_action),
                action=_escape_table(outcome.runtime_action),
                stored=_escape_table(outcome.stored_key_label),
                expected=_escape_table(outcome.expected_key_label),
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
            "| `lmcache_upstream_key_snapshot.json` | Sanitized persisted LMCache key metadata envelope. |",
            "| `lmcache_upstream_native_events.jsonl` | LMCache-shaped store/hit/restart/outcome/evict events. |",
            "| `lmcache_upstream_capability_events.jsonl` | Locality capability checks before reads. |",
            "| `acceptance/` | Nested `--runtime lmcache` patch acceptance report. |",
            "| `manifest.json` | SHA-256 and size metadata for top-level artifacts. |",
            "",
            "## Boundary",
            "",
            str(report.evidence["upstream_boundary"]),
            "",
            str(report.evidence["store_load_boundary"]),
            "",
            str(report.evidence["restart_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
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


def _load_lmcache_key_api(lmcache_path: Path | None) -> LmcacheKeyApi:
    inserted = False
    resolved_path: Path | None = None
    if lmcache_path is not None:
        resolved_path = lmcache_path.expanduser().resolve()
        if not resolved_path.exists():
            raise ValueError(f"LMCache source path does not exist: {lmcache_path}")
        sys.path.insert(0, str(resolved_path))
        inserted = True
    try:
        utils_module = importlib.import_module("lmcache.utils")
        torch_module = importlib.import_module("torch")
    except Exception as exc:
        raise ValueError(
            "Could not import upstream LMCache CacheEngineKey. Install LMCache or pass --lmcache-path."
        ) from exc
    finally:
        if inserted and resolved_path is not None:
            try:
                sys.path.remove(str(resolved_path))
            except ValueError:
                pass

    key_cls = getattr(utils_module, "CacheEngineKey", None)
    if key_cls is None:
        raise ValueError("Imported LMCache did not expose lmcache.utils.CacheEngineKey")

    commit = _git_commit(resolved_path) if resolved_path is not None else None
    source_label = f"LMCache@{commit}" if commit is not None else "LMCache(imported)"
    return LmcacheKeyApi(
        cache_engine_key_cls=key_cls,
        torch_module=torch_module,
        evidence=LmcacheImportEvidence(
            source_label=source_label,
            commit=commit,
            imported_from_source_path=resolved_path is not None,
            cache_engine_key_module=str(getattr(key_cls, "__module__", "lmcache.utils")),
        ),
    )


def _git_commit(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    commit = result.stdout.strip()
    return commit or None


def _lmcache_key_for_capability(
    key_api: LmcacheKeyApi,
    payload: dict[str, Any],
    decision: KvCapabilityDecision,
    *,
    capability: str,
) -> LmcacheCapabilityKey:
    dtype = _torch_dtype(key_api.torch_module, payload)
    key_object = key_api.cache_engine_key_cls(
        _model_name(payload),
        _safe_positive_int(_first_value(payload, ("lmcache_world_size", "world_size")), default=1),
        _safe_int(_first_value(payload, ("lmcache_worker_id", "worker_id"))),
        _chunk_hash(payload, decision),
        dtype,
        {_CAPABILITY_TAG_KEY: capability},
    )
    key_string = str(key_object.to_string())
    key_sha = hashlib.sha256(key_string.encode("utf-8")).hexdigest()
    roundtrip_ok = False
    try:
        roundtrip_ok = key_api.cache_engine_key_cls.from_string(key_string) == key_object
    except Exception:
        roundtrip_ok = False
    tags = getattr(key_object, "tags", None)
    capability_tag_present = False
    if isinstance(tags, tuple):
        capability_tag_present = any(
            isinstance(item, tuple)
            and len(item) == 2
            and item[0] == "locality_capability"
            and item[1] == capability
            for item in tags
        )
    return LmcacheCapabilityKey(
        key_object=key_object,
        key_string=key_string,
        key_sha256=key_sha,
        key_label=f"lmcache-key-{key_sha[:12]}",
        chunk_hash=_safe_int(getattr(key_object, "chunk_hash", 0)),
        capability=capability,
        roundtrip_ok=roundtrip_ok,
        capability_tag_present=capability_tag_present,
    )


def _torch_dtype(torch_module: Any, payload: dict[str, Any]) -> Any:
    dtype_name = (_first_string(payload, ("lmcache_dtype", "kv_dtype")) or "bfloat16").strip().lower()
    dtype_map = {
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "float16": "float16",
        "half": "float16",
        "float32": "float32",
        "fp32": "float32",
    }
    attr = dtype_map.get(dtype_name, "bfloat16")
    return getattr(torch_module, attr)


def _model_name(payload: dict[str, Any]) -> str:
    namespace = _first_value(payload, ("expected_namespace", "stored_namespace", "namespace"))
    model_name: str | None = None
    if isinstance(namespace, dict):
        model_name = _first_string(namespace, ("model_id", "model_name"))
    model_name = model_name or _first_string(payload, ("model_id", "model_name")) or "locality-model"
    stripped = model_name.strip()
    if _SAFE_MODEL_PATTERN.fullmatch(stripped) and not RAW_PATH_PATTERN.search(stripped):
        return stripped
    return "model-" + hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:12]


def _chunk_hash(payload: dict[str, Any], decision: KvCapabilityDecision) -> int:
    raw = _first_value(payload, ("lmcache_chunk_hash", "chunk_hash", "prefix_hash"))
    if isinstance(raw, bool):
        return _stable_u64(decision.kv_block_id)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        try:
            return int(stripped, 0)
        except ValueError:
            return _stable_u64(stripped)
    return _stable_u64(decision.kv_block_id)


def _store_event(
    decision: KvCapabilityDecision,
    *,
    key: LmcacheCapabilityKey,
    source_refs: tuple[dict[str, str], ...],
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_store",
        "runtime": "lmcache",
        "kv_block_id": decision.kv_block_id,
        "cache_key": key.key_label,
        "tokens": max(0, decision.tokens),
        "stored_capability": key.capability,
        "source_refs": list(source_refs),
        "lmcache_key_sha256": key.key_sha256,
        "lmcache_key_label": key.key_label,
        "lmcache_chunk_hash": key.chunk_hash,
        "lmcache_key_roundtrip_ok": key.roundtrip_ok,
        "lmcache_capability_tag_present": key.capability_tag_present,
        "lmcache_identity_boundary": "CacheEngineKey.request_configs",
    }


def _hit_event(
    decision: KvCapabilityDecision,
    *,
    key: LmcacheCapabilityKey,
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_hit",
        "runtime": "lmcache",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "cache_key": key.key_label,
        "matched_tokens": max(0, decision.tokens),
        "lmcache_key_sha256": key.key_sha256,
        "lmcache_capability_tag_present": key.capability_tag_present,
    }


def _evict_event(
    decision: KvCapabilityDecision,
    *,
    key: LmcacheCapabilityKey,
    evicted: bool,
    ts: int,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "lmcache_evict",
        "runtime": "lmcache",
        "kv_block_id": decision.kv_block_id,
        "cache_key": key.key_label,
        "runtime_action": "invalidate",
        "evicted": evicted,
        "lmcache_key_sha256": key.key_sha256,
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
    outcomes: tuple[LmcacheUpstreamOutcome, ...],
    acceptance_report: StaleKvCapabilityPatchAcceptanceReport,
) -> LmcacheUpstreamStats:
    return LmcacheUpstreamStats(
        request_count=request_count,
        restart_count=_event_count(native_events, "lmcache_worker_restart"),
        native_event_count=len(native_events),
        capability_event_count=len(capability_events),
        lmcache_store_count=_event_count(native_events, "lmcache_store"),
        lmcache_hit_count=_event_count(native_events, "lmcache_hit"),
        lmcache_evict_count=_event_count(native_events, "lmcache_evict"),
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
        capability_tagged_key_count=sum(
            1 for event in native_events if event.get("lmcache_capability_tag_present") is True
        ),
        key_roundtrip_failure_count=sum(
            1 for event in native_events if event.get("lmcache_key_roundtrip_ok") is False
        ),
        persisted_block_count=_safe_int(snapshot_payload.get("block_count")),
        restored_block_count=restored_block_count,
        acceptance_status=acceptance_report.status,
    )


def _status(stats: LmcacheUpstreamStats) -> LmcacheUpstreamStatus:
    if (
        stats.acceptance_status == "fail"
        or stats.unsafe_restored_read_count > 0
        or stats.key_roundtrip_failure_count > 0
        or stats.capability_tagged_key_count == 0
        or stats.stale_denied_after_restart_count == 0
        or stats.persisted_block_count == 0
        or stats.restart_count == 0
    ):
        return "fail"
    if stats.acceptance_status == "warn" or stats.lmcache_hit_count == 0:
        return "warn"
    return "pass"


def _recommendations(
    *,
    status: LmcacheUpstreamStatus,
    stats: LmcacheUpstreamStats,
) -> tuple[dict[str, str], ...]:
    if status == "fail":
        return (
            {
                "priority": "high",
                "title": "Do not claim upstream-shaped LMCache integration yet",
                "rationale": (
                    f"Acceptance was {stats.acceptance_status}; "
                    f"{stats.unsafe_restored_read_count} stale reads escaped; "
                    f"{stats.key_roundtrip_failure_count} upstream key roundtrips failed."
                ),
            },
        )
    return (
        {
            "priority": "high",
            "title": "Patch LMCacheEngine store/retrieve to compute this tag in-process",
            "rationale": (
                "The upstream CacheEngineKey boundary carries Locality capability tags; "
                "the next step is a direct LMCache PR that derives the tag before "
                "TokenDatabase key construction."
            ),
        },
        {
            "priority": "medium",
            "title": "Extend beyond key identity into backend sidecar metadata",
            "rationale": (
                "Key tagging blocks stale reuse by miss/evict. A richer patch should "
                "also persist audited capability metadata beside existing backend entries."
            ),
        },
    )


def _event_count(events: tuple[dict[str, Any], ...], event_type: str) -> int:
    return sum(1 for event in events if event.get("event_type") == event_type)


def _outcome_to_dict(outcome: LmcacheUpstreamOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "kv_block_id": outcome.kv_block_id,
        "phase": outcome.phase,
        "capability_action": outcome.capability_action,
        "runtime_action": outcome.runtime_action,
        "stored_key_label": outcome.stored_key_label,
        "expected_key_label": outcome.expected_key_label,
        "restored_block_available": outcome.restored_block_available,
        "cache_read": outcome.cache_read,
        "cache_write": outcome.cache_write,
        "cache_evicted": outcome.cache_evicted,
        "tokens": outcome.tokens,
        "reason": outcome.reason,
    }


def _manifest_payload(report: StaleKvLmcacheUpstreamReport) -> dict[str, Any]:
    artifact_keys = (
        "json",
        "markdown",
        "snapshot_json",
        "native_events_jsonl",
        "capability_events_jsonl",
        "outcomes_jsonl",
    )
    return {
        "schema": STALE_KV_LMCACHE_UPSTREAM_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "lmcache": {
            "source_label": report.lmcache_import.source_label,
            "commit": report.lmcache_import.commit,
            "cache_engine_key_module": report.lmcache_import.cache_engine_key_module,
        },
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
        "acceptance": {
            "status": report.acceptance_report.status,
            "report": _shareable_path_label(report.acceptance_report.outputs["json"]),
        },
        "privacy": {
            "contains_raw_lmcache_key": False,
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


def _safe_snapshot_source_refs(value: Any) -> tuple[dict[str, str], ...]:
    if not isinstance(value, list):
        return ()
    refs: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        source_id = _safe_label(item.get("source_id"), prefix="source")
        source_kind = _safe_label(item.get("source_kind"), prefix="kind")
        version = _safe_label(item.get("version"), prefix="version")
        refs.append({"source_id": source_id, "source_kind": source_kind, "version": version})
    return tuple(refs)


def _safe_sha256(value: Any) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return value
    return None


def _safe_capability(value: Any) -> str | None:
    if isinstance(value, str) and _CAPABILITY_PATTERN.fullmatch(value):
        return value
    return None


def _safe_label(value: Any, *, prefix: str) -> str:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
        return value
    raw = value if isinstance(value, str) else ""
    return f"{prefix}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    return 0


def _safe_positive_int(value: Any, *, default: int) -> int:
    parsed = _safe_int(value)
    return parsed if parsed > 0 else default


def _stable_u64(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


class _Ticker:
    def __init__(self) -> None:
        self.value = 0

    def next(self) -> int:
        self.value += 1
        return self.value


def _assert_lmcache_upstream_artifacts_safe(report: StaleKvLmcacheUpstreamReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache upstream artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache upstream artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV LMCache upstream artifact leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvLmcacheUpstreamReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.acceptance_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
