from __future__ import annotations

import hashlib
import inspect
import importlib
import importlib.util
import json
import re
import subprocess
import sys
import types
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
STALE_KV_LMCACHE_UPSTREAM_METHOD_PATCH_SCHEMA = (
    "locality-stale-kv-lmcache-upstream-method-patch-v1"
)

LmcacheUpstreamStatus = Literal["pass", "warn", "fail"]

_CAPABILITY_TAG_KEY = "lmcache.tag.locality_capability"
_LOCALITY_EXPECTED_CAPABILITY_KEY = "locality.expected_capability"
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
class LmcacheNativeApi:
    lmcache_engine_cls: Any
    chunked_token_database_cls: Any
    storage_manager_cls: Any
    metadata_cls: Any
    cache_engine_key_cls: Any
    torch_module: Any
    evidence: LmcacheImportEvidence
    numba_stub_used: bool
    python_requires: str | None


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
    method_patch_status: str
    method_patch_installed_count: int
    engine_lookup_path_exercised_count: int
    baseline_untagged_stale_hit_tokens: int
    patched_fresh_hit_tokens: int
    patched_stale_hit_tokens: int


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
    method_patch_probe: dict[str, Any]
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
    method_patch_probe = _run_lmcache_native_method_patch_probe(
        request_rows=rows,
        required_fields=required_fields,
        lmcache_path=lmcache_path,
        generated_at_utc=generated_at,
    )
    stats = _stats(
        request_count=len(rows),
        snapshot_payload=snapshot_payload,
        restored_block_count=restored_store.block_count,
        native_events=tuple(native_events),
        capability_events=tuple(capability_events),
        outcomes=tuple(outcomes),
        acceptance_report=acceptance_report,
        method_patch_probe=method_patch_probe,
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
        method_patch_probe=method_patch_probe,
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
                "This is not a merged upstream LMCache PR. It is direct "
                "upstream API evidence plus a runtime method-patch spike: "
                "actual LMCacheEngine.lookup, ChunkedTokenDatabase.process_tokens, "
                "and StorageManager.batched_contains methods are wrapped/exercised "
                "on a metadata-only engine object."
            ),
            "method_patch_boundary": (
                "The method patch injects "
                "`request_configs['lmcache.tag.locality_capability']` from a "
                "Locality capability hook before LMCache key construction. The "
                "patched lookup path reuses persisted KV for the fresh capability "
                "and returns zero hit tokens for the stale capability after reload."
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
            "method_patch_json": out_dir / "lmcache_upstream_method_patch_probe.json",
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
    report.outputs["method_patch_json"].write_text(
        json.dumps(report.method_patch_probe, indent=2, sort_keys=True),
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
            "method_patch_status": stats.method_patch_status,
            "method_patch_installed_count": stats.method_patch_installed_count,
            "engine_lookup_path_exercised_count": stats.engine_lookup_path_exercised_count,
            "baseline_untagged_stale_hit_tokens": stats.baseline_untagged_stale_hit_tokens,
            "patched_fresh_hit_tokens": stats.patched_fresh_hit_tokens,
            "patched_stale_hit_tokens": stats.patched_stale_hit_tokens,
        },
        "method_patch": {
            "status": report.method_patch_probe.get("status"),
            "methods": report.method_patch_probe.get("methods"),
            "results": report.method_patch_probe.get("results"),
            "constraints": report.method_patch_probe.get("constraints"),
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
        f"| Method patch status | `{stats.method_patch_status}` |",
        f"| Method patches installed | {stats.method_patch_installed_count} |",
        f"| Engine lookup path exercised | {stats.engine_lookup_path_exercised_count} |",
        f"| Baseline untagged stale hit tokens | {stats.baseline_untagged_stale_hit_tokens} |",
        f"| Patched fresh hit tokens | {stats.patched_fresh_hit_tokens} |",
        f"| Patched stale hit tokens | {stats.patched_stale_hit_tokens} |",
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
            str(report.evidence["method_patch_boundary"]),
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
    _install_numba_njit_stub_if_needed()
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


def _load_lmcache_native_api(lmcache_path: Path | None) -> LmcacheNativeApi:
    inserted = False
    resolved_path: Path | None = None
    if lmcache_path is not None:
        resolved_path = lmcache_path.expanduser().resolve()
        if not resolved_path.exists():
            raise ValueError(f"LMCache source path does not exist: {lmcache_path}")
        sys.path.insert(0, str(resolved_path))
        inserted = True

    numba_stub_used = _install_numba_njit_stub_if_needed()
    try:
        torch_module = importlib.import_module("torch")
        utils_module = importlib.import_module("lmcache.utils")
        token_database_module = importlib.import_module("lmcache.v1.token_database")
        cache_engine_module = importlib.import_module("lmcache.v1.cache_engine")
        storage_manager_module = importlib.import_module(
            "lmcache.v1.storage_backend.storage_manager"
        )
        metadata_module = importlib.import_module("lmcache.v1.metadata")
    except Exception as exc:
        raise ValueError(
            "Could not import upstream LMCache native lookup/storage methods. "
            "Install LMCache runtime dependencies or pass a complete --lmcache-path."
        ) from exc
    finally:
        if inserted and resolved_path is not None:
            try:
                sys.path.remove(str(resolved_path))
            except ValueError:
                pass

    commit = _git_commit(resolved_path) if resolved_path is not None else None
    source_label = f"LMCache@{commit}" if commit is not None else "LMCache(imported)"
    return LmcacheNativeApi(
        lmcache_engine_cls=getattr(cache_engine_module, "LMCacheEngine"),
        chunked_token_database_cls=getattr(token_database_module, "ChunkedTokenDatabase"),
        storage_manager_cls=getattr(storage_manager_module, "StorageManager"),
        metadata_cls=getattr(metadata_module, "LMCacheMetadata"),
        cache_engine_key_cls=getattr(utils_module, "CacheEngineKey"),
        torch_module=torch_module,
        evidence=LmcacheImportEvidence(
            source_label=source_label,
            commit=commit,
            imported_from_source_path=resolved_path is not None,
            cache_engine_key_module=str(
                getattr(getattr(utils_module, "CacheEngineKey"), "__module__", "lmcache.utils")
            ),
        ),
        numba_stub_used=numba_stub_used,
        python_requires=_lmcache_python_requires(resolved_path),
    )


def _install_numba_njit_stub_if_needed() -> bool:
    existing = sys.modules.get("numba")
    if existing is not None:
        return bool(getattr(existing, "__locality_lmcache_stub__", False))
    try:
        if importlib.util.find_spec("numba") is not None:
            return False
    except (ImportError, ValueError):
        pass

    numba_module = types.ModuleType("numba")
    numba_module.__locality_lmcache_stub__ = True  # type: ignore[attr-defined]

    def njit(*args: Any, **_kwargs: Any) -> Any:
        if args and callable(args[0]) and len(args) == 1:
            return args[0]

        def decorator(fn: Any) -> Any:
            return fn

        return decorator

    numba_module.njit = njit  # type: ignore[attr-defined]
    sys.modules["numba"] = numba_module
    return True


def _lmcache_python_requires(path: Path | None) -> str | None:
    if path is None:
        return None
    pyproject = path / "pyproject.toml"
    if not pyproject.exists():
        return None
    match = re.search(
        r'^\s*requires-python\s*=\s*"([^"]+)"',
        pyproject.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    return match.group(1) if match else None


def _run_lmcache_native_method_patch_probe(
    *,
    request_rows: list[dict[str, Any]],
    required_fields: tuple[str, ...],
    lmcache_path: Path | None,
    generated_at_utc: str,
) -> dict[str, Any]:
    if len(request_rows) < 2:
        return _failed_method_patch_probe(
            generated_at_utc=generated_at_utc,
            reason="method patch probe requires warm and stale request rows",
        )

    try:
        native_api = _load_lmcache_native_api(lmcache_path)
    except Exception as exc:
        return _failed_method_patch_probe(
            generated_at_utc=generated_at_utc,
            reason=_safe_error_message(str(exc)),
            error_type=type(exc).__name__,
        )

    warm_row = request_rows[0]
    stale_row = request_rows[1]
    warm_decision = evaluate_stale_kv_capability(warm_row, required_fields=required_fields)
    stale_decision = evaluate_stale_kv_capability(stale_row, required_fields=required_fields)
    token_count = max(1, _safe_int(_first_value(warm_row, ("tokens",))) or warm_decision.tokens)
    chunk_hash = _chunk_hash(warm_row, warm_decision)
    offsets = [token_count]
    hashes = [chunk_hash]

    events: list[dict[str, Any]] = []
    try:
        metadata = _synthetic_lmcache_metadata(native_api, warm_row, token_count=token_count)
        baseline_key = _native_key_from_process_tokens(
            native_api,
            metadata=metadata,
            hashes=hashes,
            offsets=offsets,
            request_configs=None,
        )
        baseline_backend = _SyntheticLmcacheBackend(
            keys=[_native_key_roundtrip(native_api, baseline_key)],
            events=events,
            phase="baseline_untagged",
        )
        baseline_engine = _SyntheticLmcacheLookupEngine(
            native_api=native_api,
            metadata=metadata,
            storage_backend=baseline_backend,
        )
        baseline_stale_hit_tokens = int(
            native_api.lmcache_engine_cls.lookup(
                baseline_engine,
                hashes=hashes,
                offsets=offsets,
                request_configs=None,
            )
        )

        patch = _LocalityLmcacheMethodPatch(native_api=native_api, events=events)
        with patch:
            warm_store_key = _native_key_from_process_tokens(
                native_api,
                metadata=metadata,
                hashes=hashes,
                offsets=offsets,
                request_configs={
                    _LOCALITY_EXPECTED_CAPABILITY_KEY: warm_decision.expected_capability
                },
            )
            restored_key = _native_key_roundtrip(native_api, warm_store_key)
            restored_backend = _SyntheticLmcacheBackend(
                keys=[restored_key],
                events=events,
                phase="patched_reloaded",
            )
            patched_engine = _SyntheticLmcacheLookupEngine(
                native_api=native_api,
                metadata=metadata,
                storage_backend=restored_backend,
            )
            patched_fresh_hit_tokens = int(
                native_api.lmcache_engine_cls.lookup(
                    patched_engine,
                    hashes=hashes,
                    offsets=offsets,
                    request_configs={
                        _LOCALITY_EXPECTED_CAPABILITY_KEY: warm_decision.expected_capability
                    },
                )
            )
            patched_stale_hit_tokens = int(
                native_api.lmcache_engine_cls.lookup(
                    patched_engine,
                    hashes=hashes,
                    offsets=offsets,
                    request_configs={
                        _LOCALITY_EXPECTED_CAPABILITY_KEY: stale_decision.expected_capability,
                        _CAPABILITY_TAG_KEY: stale_decision.stored_capability,
                    },
                )
            )

        methods = _method_patch_method_report(native_api, events=events)
        warm_key_meta = _native_key_metadata(warm_store_key)
        stale_expected_key = _native_key_from_process_tokens(
            native_api,
            metadata=metadata,
            hashes=hashes,
            offsets=offsets,
            request_configs={_CAPABILITY_TAG_KEY: stale_decision.expected_capability},
        )
        stale_key_meta = _native_key_metadata(stale_expected_key)
        status = (
            "pass"
            if baseline_stale_hit_tokens == token_count
            and patched_fresh_hit_tokens == token_count
            and patched_stale_hit_tokens == 0
            and warm_key_meta["roundtrip_ok"] is True
            and stale_key_meta["capability_tag_present"] is True
            else "fail"
        )
        return {
            "schema": STALE_KV_LMCACHE_UPSTREAM_METHOD_PATCH_SCHEMA,
            "generated_at_utc": generated_at_utc,
            "status": status,
            "lmcache": {
                "source_label": native_api.evidence.source_label,
                "commit": native_api.evidence.commit,
                "imported_from_source_path": native_api.evidence.imported_from_source_path,
                "cache_engine_key_module": native_api.evidence.cache_engine_key_module,
            },
            "constraints": {
                "metadata_only": True,
                "uses_model_kv_tensors": False,
                "uses_gpu": False,
                "lmcache_python_requires": native_api.python_requires,
                "host_python": _host_python(),
                "numba_njit_stub_used": native_api.numba_stub_used,
                "numba_stub_reason": (
                    "LMCache imports numba.njit in hashing helpers; this probe runs on "
                    "Python 3.14 while this checkout declares Python <3.14. The shim is "
                    "not used for the exercised LMCacheEngine.lookup metadata path."
                    if native_api.numba_stub_used
                    else "native numba import available or already loaded"
                ),
            },
            "hook_contract": {
                "locality_hook_config_key": _LOCALITY_EXPECTED_CAPABILITY_KEY,
                "lmcache_native_tag_key": _CAPABILITY_TAG_KEY,
                "rule": (
                    "Locality computes the expected source-freshness capability before "
                    "LMCache key construction; the patch overwrites any stale LMCache "
                    "capability tag with that expected capability."
                ),
            },
            "methods": methods,
            "results": {
                "tokens": token_count,
                "chunk_hash_label": f"chunk-{hashlib.sha256(str(chunk_hash).encode('utf-8')).hexdigest()[:12]}",
                "baseline_untagged_stale_hit_tokens": baseline_stale_hit_tokens,
                "patched_fresh_hit_tokens": patched_fresh_hit_tokens,
                "patched_stale_hit_tokens": patched_stale_hit_tokens,
                "patched_stale_denied": patched_stale_hit_tokens == 0,
                "fresh_capability": warm_decision.expected_capability,
                "stale_expected_capability": stale_decision.expected_capability,
                "stale_stored_capability": stale_decision.stored_capability,
                "stored_key_label": warm_key_meta["key_label"],
                "stale_expected_key_label": stale_key_meta["key_label"],
                "stored_key_equals_stale_expected_key": warm_key_meta["key_sha256"]
                == stale_key_meta["key_sha256"],
                "persisted_key_roundtrip_ok": warm_key_meta["roundtrip_ok"],
                "stored_key_capability_tag_present": warm_key_meta[
                    "capability_tag_present"
                ],
                "stale_expected_key_capability_tag_present": stale_key_meta[
                    "capability_tag_present"
                ],
            },
            "events": events[:200],
            "claim": (
                "Executed upstream LMCacheEngine.lookup through a runtime method patch. "
                "The untagged baseline admits a stale persisted hit; the patched path "
                "keeps fresh hits and blocks stale hits by changing native LMCache key "
                "identity before StorageManager.batched_contains."
            ),
        }
    except Exception as exc:
        return _failed_method_patch_probe(
            generated_at_utc=generated_at_utc,
            reason=_safe_error_message(str(exc)),
            error_type=type(exc).__name__,
            native_api=native_api,
            events=events,
        )


def _failed_method_patch_probe(
    *,
    generated_at_utc: str,
    reason: str,
    error_type: str | None = None,
    native_api: LmcacheNativeApi | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_LMCACHE_UPSTREAM_METHOD_PATCH_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "status": "fail",
        "lmcache": (
            {
                "source_label": native_api.evidence.source_label,
                "commit": native_api.evidence.commit,
                "imported_from_source_path": native_api.evidence.imported_from_source_path,
                "cache_engine_key_module": native_api.evidence.cache_engine_key_module,
            }
            if native_api is not None
            else {}
        ),
        "constraints": {
            "metadata_only": True,
            "uses_model_kv_tensors": False,
            "uses_gpu": False,
            "host_python": _host_python(),
            "lmcache_python_requires": native_api.python_requires if native_api else None,
            "numba_njit_stub_used": native_api.numba_stub_used if native_api else False,
        },
        "error": {
            "type": error_type or "MethodPatchProbeError",
            "message": reason,
        },
        "methods": {},
        "results": {
            "baseline_untagged_stale_hit_tokens": 0,
            "patched_fresh_hit_tokens": 0,
            "patched_stale_hit_tokens": 0,
            "patched_stale_denied": False,
        },
        "events": list(events or ())[:200],
        "claim": "Native LMCache method patch probe did not complete.",
    }


class _LocalityLmcacheMethodPatch:
    def __init__(self, *, native_api: LmcacheNativeApi, events: list[dict[str, Any]]) -> None:
        self.native_api = native_api
        self.events = events
        self._originals: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> _LocalityLmcacheMethodPatch:
        self._patch_lmcache_engine_lookup()
        self._patch_token_database_process_tokens()
        self._patch_storage_manager_batched_contains()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        for cls, name, original in reversed(self._originals):
            setattr(cls, name, original)
        self._originals.clear()

    def _patch(self, cls: Any, name: str, replacement: Any) -> None:
        original = getattr(cls, name)
        self._originals.append((cls, name, original))
        setattr(cls, name, replacement)
        self.events.append(
            {
                "event_type": "locality_lmcache_method_patch_installed",
                "target": f"{cls.__module__}.{cls.__name__}.{name}",
            }
        )

    def _patch_lmcache_engine_lookup(self) -> None:
        original = self.native_api.lmcache_engine_cls.lookup
        events = self.events

        def lookup_wrapper(engine_self: Any, *args: Any, **kwargs: Any) -> Any:
            request_configs = kwargs.get("request_configs")
            events.append(
                {
                    "event_type": "locality_lmcache_engine_lookup_hook",
                    "target": "LMCacheEngine.lookup",
                    "has_request_configs": isinstance(request_configs, dict),
                    "has_locality_expected_capability": isinstance(request_configs, dict)
                    and _LOCALITY_EXPECTED_CAPABILITY_KEY in request_configs,
                    "has_lmcache_capability_tag": isinstance(request_configs, dict)
                    and _CAPABILITY_TAG_KEY in request_configs,
                }
            )
            return original(engine_self, *args, **kwargs)

        self._patch(self.native_api.lmcache_engine_cls, "lookup", lookup_wrapper)

    def _patch_token_database_process_tokens(self) -> None:
        original = self.native_api.chunked_token_database_cls.process_tokens
        events = self.events

        def process_tokens_wrapper(token_db_self: Any, *args: Any, **kwargs: Any) -> Any:
            original_configs = kwargs.get("request_configs")
            capability = _capability_from_request_configs(original_configs)
            if capability is not None:
                patched_configs = dict(original_configs or {})
                previous_tag = patched_configs.get(_CAPABILITY_TAG_KEY)
                patched_configs.pop(_LOCALITY_EXPECTED_CAPABILITY_KEY, None)
                patched_configs[_CAPABILITY_TAG_KEY] = capability
                kwargs["request_configs"] = patched_configs
                events.append(
                    {
                        "event_type": "locality_lmcache_capability_injected",
                        "target": "ChunkedTokenDatabase.process_tokens",
                        "lmcache_tag_key": _CAPABILITY_TAG_KEY,
                        "overrode_existing_tag": previous_tag not in (None, capability),
                    }
                )
            return original(token_db_self, *args, **kwargs)

        self._patch(
            self.native_api.chunked_token_database_cls,
            "process_tokens",
            process_tokens_wrapper,
        )

    def _patch_storage_manager_batched_contains(self) -> None:
        original = self.native_api.storage_manager_cls.batched_contains
        events = self.events

        def batched_contains_wrapper(storage_self: Any, *args: Any, **kwargs: Any) -> Any:
            keys = args[0] if args else kwargs.get("keys", [])
            key_count = len(keys) if isinstance(keys, list) else 0
            tagged_count = sum(
                1 for key in keys if _native_key_has_capability_tag(key)
            ) if isinstance(keys, list) else 0
            events.append(
                {
                    "event_type": "locality_lmcache_storage_contains_hook",
                    "target": "StorageManager.batched_contains",
                    "key_count": key_count,
                    "capability_tagged_key_count": tagged_count,
                }
            )
            return original(storage_self, *args, **kwargs)

        self._patch(
            self.native_api.storage_manager_cls,
            "batched_contains",
            batched_contains_wrapper,
        )


class _SyntheticLmcacheBackend:
    def __init__(
        self,
        *,
        keys: list[Any],
        events: list[dict[str, Any]],
        phase: str,
    ) -> None:
        self.keys = set(keys)
        self.events = events
        self.phase = phase

    def batched_contains(self, keys: list[Any], pin: bool = False) -> int:
        hit_count = 0
        for key in keys:
            if key not in self.keys:
                break
            hit_count += 1
        self.events.append(
            {
                "event_type": "lmcache_backend_batched_contains",
                "runtime": "lmcache",
                "phase": self.phase,
                "key_count": len(keys),
                "hit_chunks": hit_count,
                "pin": pin,
            }
        )
        return hit_count


class _SyntheticLmcacheStorageManager:
    def __init__(
        self,
        *,
        native_api: LmcacheNativeApi,
        backend: _SyntheticLmcacheBackend,
        events: list[dict[str, Any]],
    ) -> None:
        self.native_api = native_api
        self.backend = backend
        self.events = events

    def get_active_storage_backends(
        self,
        search_range: list[str] | None = None,
    ) -> list[tuple[str, _SyntheticLmcacheBackend]]:
        if search_range is not None and "LocalCPUBackend" not in search_range:
            return []
        return [("LocalCPUBackend", self.backend)]

    def batched_contains(
        self,
        keys: list[Any],
        search_range: list[str] | None = None,
        pin: bool = False,
    ) -> tuple[int, dict[str, list[Any]]]:
        hit_chunks, block_mapping = self.native_api.storage_manager_cls.batched_contains(
            self,
            keys,
            search_range,
            pin,
        )
        if not isinstance(block_mapping, dict):
            block_mapping = {}
        return int(hit_chunks), block_mapping

    def touch_cache(self) -> None:
        self.events.append({"event_type": "lmcache_touch_cache", "runtime": "lmcache"})


class _SyntheticLmcacheStatsMonitor:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def on_lookup_request(self, tokens: int) -> str:
        handle = f"lookup-{len(self.events)}"
        self.events.append(
            {
                "event_type": "lmcache_lookup_request",
                "runtime": "lmcache",
                "tokens": tokens,
                "handle": handle,
            }
        )
        return handle

    def on_lookup_finished(self, handle: str, hit_tokens: int) -> None:
        self.events.append(
            {
                "event_type": "lmcache_lookup_finished",
                "runtime": "lmcache",
                "handle": handle,
                "hit_tokens": int(hit_tokens),
            }
        )


class _SyntheticLmcacheLookupEngine:
    def __init__(
        self,
        *,
        native_api: LmcacheNativeApi,
        metadata: Any,
        storage_backend: _SyntheticLmcacheBackend,
    ) -> None:
        self.token_database = native_api.chunked_token_database_cls(None, metadata)
        self.storage_manager = _SyntheticLmcacheStorageManager(
            native_api=native_api,
            backend=storage_backend,
            events=storage_backend.events,
        )
        self.stats_monitor = _SyntheticLmcacheStatsMonitor(storage_backend.events)
        self.retrieve_locations = ["LocalCPUBackend"]
        self.use_layerwise = False
        self.num_layers = 1
        self.lookup_pins: dict[str, dict[str, list[Any]]] = {}

    def is_healthy(self) -> bool:
        return True


def _synthetic_lmcache_metadata(
    native_api: LmcacheNativeApi,
    payload: dict[str, Any],
    *,
    token_count: int,
) -> Any:
    return native_api.metadata_cls(
        model_name=_model_name(payload),
        world_size=_safe_positive_int(_first_value(payload, ("lmcache_world_size", "world_size")), default=1),
        local_world_size=1,
        worker_id=_safe_int(_first_value(payload, ("lmcache_worker_id", "worker_id"))),
        local_worker_id=0,
        kv_dtype=getattr(native_api.torch_module, "bfloat16"),
        kv_shape=(1, 2, token_count, 1, 64),
        use_mla=False,
        role="worker",
        chunk_size=token_count,
    )


def _native_key_from_process_tokens(
    native_api: LmcacheNativeApi,
    *,
    metadata: Any,
    hashes: list[int],
    offsets: list[int],
    request_configs: dict[str, str] | None,
) -> Any:
    token_database = native_api.chunked_token_database_cls(None, metadata)
    chunks = list(
        token_database.process_tokens(
            hashes=hashes,
            offsets=offsets,
            request_configs=request_configs,
        )
    )
    if not chunks:
        raise ValueError("LMCache token database produced no cache key")
    key = chunks[0][2]
    if not isinstance(key, native_api.cache_engine_key_cls):
        raise ValueError("LMCache token database did not produce CacheEngineKey")
    return key


def _native_key_roundtrip(native_api: LmcacheNativeApi, key: Any) -> Any:
    return native_api.cache_engine_key_cls.from_string(str(key.to_string()))


def _native_key_metadata(key: Any) -> dict[str, Any]:
    key_string = str(key.to_string())
    key_sha = hashlib.sha256(key_string.encode("utf-8")).hexdigest()
    roundtrip_ok = False
    try:
        roundtrip_ok = type(key).from_string(key_string) == key
    except Exception:
        roundtrip_ok = False
    return {
        "key_sha256": key_sha,
        "key_label": f"lmcache-key-{key_sha[:12]}",
        "roundtrip_ok": roundtrip_ok,
        "capability_tag_present": _native_key_has_capability_tag(key),
    }


def _native_key_has_capability_tag(key: Any) -> bool:
    tags = getattr(key, "tags", None)
    if not isinstance(tags, tuple):
        return False
    return any(
        isinstance(item, tuple)
        and len(item) == 2
        and item[0] == "locality_capability"
        and isinstance(item[1], str)
        and _CAPABILITY_PATTERN.fullmatch(item[1]) is not None
        for item in tags
    )


def _capability_from_request_configs(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    for key in (_LOCALITY_EXPECTED_CAPABILITY_KEY, _CAPABILITY_TAG_KEY):
        capability = value.get(key)
        if isinstance(capability, str) and _CAPABILITY_PATTERN.fullmatch(capability):
            return capability
    return None


def _method_patch_method_report(
    native_api: LmcacheNativeApi,
    *,
    events: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    installed = {
        str(event.get("target"))
        for event in events
        if event.get("event_type") == "locality_lmcache_method_patch_installed"
    }
    return {
        "LMCacheEngine.lookup": _method_report_item(
            native_api.lmcache_engine_cls,
            "lookup",
            installed=installed,
            called=sum(
                1
                for event in events
                if event.get("event_type") == "locality_lmcache_engine_lookup_hook"
            ),
        ),
        "ChunkedTokenDatabase.process_tokens": _method_report_item(
            native_api.chunked_token_database_cls,
            "process_tokens",
            installed=installed,
            called=sum(
                1
                for event in events
                if event.get("event_type") == "locality_lmcache_capability_injected"
            ),
        ),
        "StorageManager.batched_contains": _method_report_item(
            native_api.storage_manager_cls,
            "batched_contains",
            installed=installed,
            called=sum(
                1
                for event in events
                if event.get("event_type") == "locality_lmcache_storage_contains_hook"
            ),
        ),
        "StorageManager.batched_put": _method_report_item(
            native_api.storage_manager_cls,
            "batched_put",
            installed=installed,
            called=0,
            note=(
                "Signature inspected but not invoked; native batched_put requires "
                "LMCache MemoryObj allocator state. The metadata proof stores only "
                "serialized CacheEngineKey identity."
            ),
        ),
    }


def _method_report_item(
    cls: Any,
    name: str,
    *,
    installed: set[str],
    called: int,
    note: str | None = None,
) -> dict[str, Any]:
    method = getattr(cls, name)
    target = f"{cls.__module__}.{cls.__name__}.{name}"
    item = {
        "target": target,
        "signature": _safe_signature(method),
        "patched": target in installed,
        "called": called,
    }
    if note is not None:
        item["note"] = note
    return item


def _safe_signature(method: Any) -> str:
    try:
        return f"{inspect.signature(method)}"
    except (TypeError, ValueError):
        return "<unavailable>"


def _safe_error_message(message: str) -> str:
    redacted = RAW_PATH_PATTERN.sub("<redacted-path>", message)
    redacted = SECRET_PATTERN.sub("<redacted-secret>", redacted)
    return str(redacted)[:500]


def _host_python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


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
    method_patch_probe: dict[str, Any],
) -> LmcacheUpstreamStats:
    method_results = method_patch_probe.get("results")
    if not isinstance(method_results, dict):
        method_results = {}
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
        method_patch_status=str(method_patch_probe.get("status", "fail")),
        method_patch_installed_count=sum(
            1
            for item in _safe_dict(method_patch_probe.get("methods")).values()
            if isinstance(item, dict) and item.get("patched") is True
        ),
        engine_lookup_path_exercised_count=sum(
            1
            for event in _safe_list(method_patch_probe.get("events"))
            if isinstance(event, dict)
            and event.get("event_type") == "locality_lmcache_engine_lookup_hook"
        ),
        baseline_untagged_stale_hit_tokens=_safe_int(
            method_results.get("baseline_untagged_stale_hit_tokens")
        ),
        patched_fresh_hit_tokens=_safe_int(method_results.get("patched_fresh_hit_tokens")),
        patched_stale_hit_tokens=_safe_int(method_results.get("patched_stale_hit_tokens")),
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
        or stats.method_patch_status != "pass"
        or stats.method_patch_installed_count < 3
        or stats.engine_lookup_path_exercised_count == 0
        or stats.baseline_untagged_stale_hit_tokens == 0
        or stats.patched_fresh_hit_tokens == 0
        or stats.patched_stale_hit_tokens != 0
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
                    f"{stats.key_roundtrip_failure_count} upstream key roundtrips failed; "
                    f"method patch status was {stats.method_patch_status}."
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
        "method_patch_json",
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


def _safe_dict(value: Any) -> dict[Any, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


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
