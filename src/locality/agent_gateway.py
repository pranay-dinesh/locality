from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal


SUPPORTED_DEVELOPER_ROLE_MODES = ("system", "preserve")
SUPPORTED_AFFINITY_POLICIES = (
    "observe-only",
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
    "resume-aware-locality-lease",
)
GATEWAY_WORKFLOW_FAMILY = "locality-gateway"
GATEWAY_USER_AGENT = "locality-gateway/1"
DEFAULT_AGENT_LOCALITY_LEASE_MS = 30_000


@dataclass(frozen=True)
class GatewayUpstream:
    upstream_id: str
    base_url: str
    worker_id: str


@dataclass(frozen=True)
class GatewayConfig:
    upstream_base_url: str
    trace_dir: Path
    engine: str = "openai-compatible"
    gpu_pool: str = "locality-local-gateway"
    worker_id: str = "local-upstream-worker"
    developer_role_mode: Literal["system", "preserve"] = "system"
    affinity_policy: Literal[
        "observe-only",
        "round-robin",
        "session-affinity",
        "agent-locality-lease",
        "resume-aware-locality-lease",
    ] = "observe-only"
    upstreams: tuple[GatewayUpstream, ...] = ()
    enable_response_cache: bool = True
    upstream_api_key: str | None = None
    request_timeout_sec: float = 300.0


@dataclass(frozen=True)
class RequestTransform:
    payload: dict[str, Any]
    request_id: str
    session_id: str
    session_affinity_key: str
    workflow_id: str
    step_id: str
    prefix_hash: str
    response_cache_key: str | None
    prompt_tokens_estimated: int
    forwarded_prompt_tokens_estimated: int
    stable_context_tokens_estimated: int
    cacheable_prefix_tokens_estimated: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GatewayResult:
    response_id: str | None
    start_time: str
    end_time: str
    latency_ms: float
    ttft_ms: float | None
    tpot_ms: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    prompt_tokens_estimated: bool
    output_tokens_estimated: bool
    output_chars: int
    stream_chunk_count: int
    finish_reason: str | None
    success: bool
    status_code: int


@dataclass(frozen=True)
class UpstreamResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes
    result: GatewayResult
    upstream: GatewayUpstream


@dataclass(frozen=True)
class CacheEntry:
    status_code: int
    headers: dict[str, str]
    body: bytes
    result: GatewayResult
    upstream: GatewayUpstream


@dataclass(frozen=True)
class AgentLocalityLease:
    upstream_id: str
    expires_at_ms: int
    score: int
    reason: str
    lease_ms: int


@dataclass
class GatewayState:
    config: GatewayConfig
    response_cache: dict[str, CacheEntry] = field(default_factory=dict)
    seen_prefixes: set[str] = field(default_factory=set)
    seen_response_cache_keys: set[str] = field(default_factory=set)
    session_request_counts: dict[str, int] = field(default_factory=dict)
    round_robin_index: int = 0
    session_upstream_ids: dict[str, str] = field(default_factory=dict)
    session_locality_leases: dict[str, AgentLocalityLease] = field(default_factory=dict)
    session_prefix_upstream_ids: dict[tuple[str, str], str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.config.trace_dir.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def stable_hash(*parts: str, length: int = 16) -> str:
    joined = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:length]


def parse_upstream_spec(value: str) -> GatewayUpstream:
    if "=" in value:
        upstream_id, base_url = value.split("=", 1)
        upstream_id = upstream_id.strip()
        base_url = base_url.strip()
    else:
        base_url = value.strip()
        upstream_id = "upstream-" + stable_hash(base_url, length=8)
    if not upstream_id:
        raise ValueError("upstream id must be non-empty")
    if not base_url:
        raise ValueError("upstream base URL must be non-empty")
    return GatewayUpstream(
        upstream_id=upstream_id,
        base_url=base_url,
        worker_id=upstream_id,
    )


def approximate_token_count(text: str) -> int:
    if not text:
        return 0
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return max(1, len(tokens))


def prompt_token_estimate(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total += approximate_token_count(content)
        elif isinstance(content, list):
            total += approximate_token_count(json.dumps(content, sort_keys=True))
    return total


def transform_chat_payload(
    payload: dict[str, Any],
    *,
    config: GatewayConfig,
    incoming_request_id: str | None = None,
) -> RequestTransform:
    messages = _coerce_messages(payload.get("messages"))
    raw_prompt_tokens = prompt_token_estimate(messages)
    metadata = _coerce_mapping(payload.get("metadata"))
    locality_metadata = _coerce_mapping(metadata.get("locality"))

    canonical_messages = canonicalize_messages(
        messages,
        developer_role_mode=config.developer_role_mode,
    )
    compaction_metadata = compact_messages_if_requested(
        canonical_messages,
        locality_metadata=locality_metadata,
        developer_role_mode=config.developer_role_mode,
    )
    forwarded_messages = compaction_metadata.pop("messages")
    transformed_payload = dict(payload)
    transformed_payload["messages"] = forwarded_messages

    request_id = _string_or_default(
        locality_metadata.get("request_id"),
        incoming_request_id or "gw-" + stable_hash(utc_now_iso(), length=12),
    )
    session_id = _string_or_default(
        locality_metadata.get("session_id"),
        "sess-" + stable_hash(str(payload.get("model", "")), length=12),
    )
    session_affinity_key = _string_or_default(
        locality_metadata.get("session_affinity_key"),
        session_id,
    )
    workflow_id = _string_or_default(
        locality_metadata.get("workflow_id"),
        "wf-" + stable_hash(session_id, length=12),
    )
    step_id = _string_or_default(locality_metadata.get("step_id"), request_id)

    stable_messages = [
        message for message in forwarded_messages if message.get("role") in {"system", "developer"}
    ]
    stable_serialized = json.dumps(stable_messages, sort_keys=True, separators=(",", ":"))
    prefix_hash = "prefix-" + stable_hash(stable_serialized, length=16)
    forwarded_prompt_tokens = prompt_token_estimate(forwarded_messages)
    response_cache_key = build_response_cache_key(transformed_payload)
    context_compaction_saved_tokens = _optional_int(
        compaction_metadata.get("context_compaction_saved_tokens_estimated")
    )
    affinity_lease_ms = _optional_nonnegative_int(locality_metadata.get("affinity_lease_ms"))
    min_prefix_tokens = _optional_nonnegative_int(locality_metadata.get("min_prefix_tokens"))
    tool_wait_expected_ms = _optional_nonnegative_int(
        locality_metadata.get("tool_wait_expected_ms")
    )
    routing_time_ms = _optional_nonnegative_int(locality_metadata.get("routing_time_ms"))

    payload_metadata = {
        "schema": "locality-gateway-request-v1",
        "message_count": len(messages),
        "forwarded_message_count": len(forwarded_messages),
        "message_roles": [message.get("role") for message in messages],
        "forwarded_message_roles": [message.get("role") for message in forwarded_messages],
        "developer_role_mode": config.developer_role_mode,
        "prompt_tokens_estimated": raw_prompt_tokens,
        "forwarded_prompt_tokens_estimated": forwarded_prompt_tokens,
        "prompt_layout_canonicalized": True,
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "stored_tool_output": False,
        "response_cache_key": response_cache_key,
        "response_cache_eligible": response_cache_key is not None,
        "session_id": session_id,
        "session_affinity_key": session_affinity_key,
        "affinity_policy": config.affinity_policy,
        "preferred_worker_id": config.worker_id,
        "agent_locality_lease_active": False,
        "agent_locality_lease_reused": False,
        "agent_locality_lease_ms": affinity_lease_ms,
        "agent_locality_lease_expires_at_ms": None,
        "agent_locality_lease_score": 0,
        "agent_locality_lease_reason": "not_evaluated",
        "agent_locality_resume_aware_route": False,
        "agent_locality_resume_aware_reason": "not_evaluated",
        "agent_locality_min_prefix_tokens": min_prefix_tokens,
        "agent_locality_tool_wait_expected_ms": tool_wait_expected_ms,
        "agent_locality_routing_time_ms": routing_time_ms,
        "agent_locality_context_compaction_saved_tokens": context_compaction_saved_tokens,
        **compaction_metadata,
    }
    return RequestTransform(
        payload=transformed_payload,
        request_id=request_id,
        session_id=session_id,
        session_affinity_key=session_affinity_key,
        workflow_id=workflow_id,
        step_id=step_id,
        prefix_hash=prefix_hash,
        response_cache_key=response_cache_key,
        prompt_tokens_estimated=raw_prompt_tokens,
        forwarded_prompt_tokens_estimated=forwarded_prompt_tokens,
        stable_context_tokens_estimated=prompt_token_estimate(stable_messages),
        cacheable_prefix_tokens_estimated=prompt_token_estimate(stable_messages),
        metadata=payload_metadata,
    )


def canonicalize_messages(
    messages: list[dict[str, Any]],
    *,
    developer_role_mode: Literal["system", "preserve"],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for message in messages:
        copied = dict(message)
        if copied.get("role") == "developer" and developer_role_mode == "system":
            copied["role"] = "system"
        normalized.append(copied)
    stable = [
        message for message in normalized if message.get("role") in {"system", "developer"}
    ]
    dynamic = [
        message for message in normalized if message.get("role") not in {"system", "developer"}
    ]
    return stable + dynamic


def compact_messages_if_requested(
    messages: list[dict[str, Any]],
    *,
    locality_metadata: dict[str, Any],
    developer_role_mode: Literal["system", "preserve"],
) -> dict[str, Any]:
    compact_history = locality_metadata.get("compact_history") is True
    compacted_context = locality_metadata.get("compacted_context")
    if not compact_history:
        return {
            "messages": messages,
            "context_compaction_requested": False,
            "context_compaction_applied": False,
        }
    if not isinstance(compacted_context, str) or not compacted_context.strip():
        return {
            "messages": messages,
            "context_compaction_requested": True,
            "context_compaction_applied": False,
            "context_compaction_skip_reason": "missing_compacted_context",
        }

    stable = [message for message in messages if message.get("role") in {"system", "developer"}]
    dynamic = [message for message in messages if message.get("role") not in {"system", "developer"}]
    if len(dynamic) <= 1:
        return {
            "messages": messages,
            "context_compaction_requested": True,
            "context_compaction_applied": False,
            "context_compaction_skip_reason": "no_prior_dynamic_history",
        }

    raw_history = dynamic[:-1]
    latest_turn = dynamic[-1:]
    raw_history_tokens = prompt_token_estimate(raw_history)
    role = "developer" if developer_role_mode == "preserve" else "system"
    compacted_message = {
        "role": role,
        "content": (
            "Compacted safe agent history supplied by caller. "
            "Raw tool outputs, secrets, logs, code, and customer data are omitted. "
            f"Summary: {compacted_context.strip()}"
        ),
    }
    compacted_tokens = prompt_token_estimate([compacted_message])
    saved_tokens = max(0, raw_history_tokens - compacted_tokens)
    return {
        "messages": stable + [compacted_message] + latest_turn,
        "context_policy": "compacted",
        "context_compaction_requested": True,
        "context_compaction_applied": True,
        "raw_history_message_count": len(raw_history),
        "raw_history_tokens_estimated": raw_history_tokens,
        "compacted_context_tokens_estimated": compacted_tokens,
        "actual_history_tokens_estimated": compacted_tokens,
        "context_compaction_saved_tokens_estimated": saved_tokens,
        "context_compaction_opportunity_tokens": saved_tokens,
        "context_compaction_ratio": (
            compacted_tokens / raw_history_tokens if raw_history_tokens > 0 else None
        ),
        "context_signal_basis": "caller_marked_history_safe_to_compact",
    }


def build_response_cache_key(payload: dict[str, Any]) -> str | None:
    if not _is_deterministic_payload(payload):
        return None
    cache_payload = {
        key: value
        for key, value in payload.items()
        if key not in {"metadata", "user"}
    }
    serialized = json.dumps(cache_payload, sort_keys=True, separators=(",", ":"))
    return "resp-cache-" + stable_hash(serialized, length=20)


def forward_chat_completion(
    *,
    transform: RequestTransform,
    state: GatewayState,
    incoming_headers: dict[str, str],
) -> tuple[UpstreamResponse, bool]:
    cache_key = transform.response_cache_key if state.config.enable_response_cache else None
    if cache_key is not None:
        with state.lock:
            cached = state.response_cache.get(cache_key)
        if cached is not None:
            result = _cached_result(cached.result)
            return (
                UpstreamResponse(
                    status_code=cached.status_code,
                    headers=cached.headers,
                    body=cached.body,
                    result=result,
                    upstream=cached.upstream,
                ),
                True,
            )

    upstream = select_upstream(state=state, transform=transform)
    response = _call_upstream(
        payload=transform.payload,
        config=state.config,
        upstream=upstream,
        incoming_headers=incoming_headers,
    )
    if cache_key is not None and 200 <= response.status_code < 300:
        with state.lock:
            state.response_cache.setdefault(
                cache_key,
                CacheEntry(
                    status_code=response.status_code,
                    headers=response.headers,
                    body=response.body,
                    result=response.result,
                    upstream=response.upstream,
                ),
            )
    return response, False


def configured_upstreams(config: GatewayConfig) -> tuple[GatewayUpstream, ...]:
    if config.upstreams:
        return config.upstreams
    return (
        GatewayUpstream(
            upstream_id=config.worker_id,
            base_url=config.upstream_base_url,
            worker_id=config.worker_id,
        ),
    )


def select_upstream(
    *,
    state: GatewayState,
    transform: RequestTransform,
) -> GatewayUpstream:
    upstreams = configured_upstreams(state.config)
    if len(upstreams) == 1 or state.config.affinity_policy == "observe-only":
        _set_agent_locality_metadata(
            transform,
            active=False,
            reused=False,
            lease_ms=None,
            expires_at_ms=None,
            score=0,
            reason="not_evaluated",
        )
        return upstreams[0]

    if state.config.affinity_policy == "round-robin":
        with state.lock:
            upstream = _select_round_robin_locked(state, upstreams)
        _set_agent_locality_metadata(
            transform,
            active=False,
            reused=False,
            lease_ms=None,
            expires_at_ms=None,
            score=0,
            reason="not_evaluated",
        )
        return upstream

    if state.config.affinity_policy == "session-affinity":
        with state.lock:
            existing_id = state.session_upstream_ids.get(transform.session_affinity_key)
            if existing_id is not None:
                for upstream in upstreams:
                    if upstream.upstream_id == existing_id:
                        _set_agent_locality_metadata(
                            transform,
                            active=False,
                            reused=False,
                            lease_ms=None,
                            expires_at_ms=None,
                            score=0,
                            reason="not_evaluated",
                        )
                        return upstream
            upstream = _select_round_robin_locked(state, upstreams)
            state.session_upstream_ids[transform.session_affinity_key] = upstream.upstream_id
        _set_agent_locality_metadata(
            transform,
            active=False,
            reused=False,
            lease_ms=None,
            expires_at_ms=None,
            score=0,
            reason="not_evaluated",
        )
        return upstream

    if state.config.affinity_policy in {
        "agent-locality-lease",
        "resume-aware-locality-lease",
    }:
        with state.lock:
            now_ms = _routing_time_ms(transform)
            score, reason = _agent_locality_score(transform)
            requested_lease_ms = _metadata_int(transform, "agent_locality_lease_ms")
            lease_ms = (
                requested_lease_ms
                if requested_lease_ms is not None
                else DEFAULT_AGENT_LOCALITY_LEASE_MS
            )
            existing = state.session_locality_leases.get(transform.session_affinity_key)
            if existing is not None and existing.expires_at_ms > now_ms:
                leased_upstream = _find_upstream_by_id(upstreams, existing.upstream_id)
                if leased_upstream is not None:
                    active_lease = existing
                    if score > 0 and lease_ms > 0:
                        active_lease = AgentLocalityLease(
                            upstream_id=existing.upstream_id,
                            expires_at_ms=now_ms + lease_ms,
                            score=score,
                            reason=reason,
                            lease_ms=lease_ms,
                        )
                        state.session_locality_leases[
                            transform.session_affinity_key
                        ] = active_lease
                    _set_agent_locality_metadata(
                        transform,
                        active=True,
                        reused=True,
                        lease_ms=active_lease.lease_ms,
                        expires_at_ms=active_lease.expires_at_ms,
                        score=active_lease.score,
                        reason=active_lease.reason,
                    )
                    _remember_session_prefix_upstream(
                        state=state,
                        transform=transform,
                        upstream=leased_upstream,
                        score=active_lease.score,
                    )
                    return leased_upstream
                state.session_locality_leases.pop(transform.session_affinity_key, None)

            if (
                state.config.affinity_policy == "resume-aware-locality-lease"
                and score > 0
                and lease_ms > 0
                and transform.cacheable_prefix_tokens_estimated > 0
            ):
                session_prefix = _session_prefix_key(transform)
                resume_upstream_id = state.session_prefix_upstream_ids.get(session_prefix)
                if resume_upstream_id is not None:
                    resume_upstream = _find_upstream_by_id(upstreams, resume_upstream_id)
                    if resume_upstream is not None:
                        lease = AgentLocalityLease(
                            upstream_id=resume_upstream.upstream_id,
                            expires_at_ms=now_ms + lease_ms,
                            score=score,
                            reason=reason,
                            lease_ms=lease_ms,
                        )
                        state.session_locality_leases[transform.session_affinity_key] = lease
                        _remember_session_prefix_upstream(
                            state=state,
                            transform=transform,
                            upstream=resume_upstream,
                            score=score,
                        )
                        _set_agent_locality_metadata(
                            transform,
                            active=True,
                            reused=False,
                            lease_ms=lease.lease_ms,
                            expires_at_ms=lease.expires_at_ms,
                            score=lease.score,
                            reason=lease.reason,
                            resume_aware_route=True,
                            resume_aware_reason="session_prefix_seen_before",
                        )
                        return resume_upstream
                    state.session_prefix_upstream_ids.pop(session_prefix, None)

            upstream = _select_round_robin_locked(state, upstreams)
            if score > 0 and lease_ms > 0:
                lease = AgentLocalityLease(
                    upstream_id=upstream.upstream_id,
                    expires_at_ms=now_ms + lease_ms,
                    score=score,
                    reason=reason,
                    lease_ms=lease_ms,
                )
                state.session_locality_leases[transform.session_affinity_key] = lease
                _remember_session_prefix_upstream(
                    state=state,
                    transform=transform,
                    upstream=upstream,
                    score=score,
                )
                _set_agent_locality_metadata(
                    transform,
                    active=True,
                    reused=False,
                    lease_ms=lease.lease_ms,
                    expires_at_ms=lease.expires_at_ms,
                    score=lease.score,
                    reason=lease.reason,
                )
            else:
                state.session_locality_leases.pop(transform.session_affinity_key, None)
                _set_agent_locality_metadata(
                    transform,
                    active=False,
                    reused=False,
                    lease_ms=lease_ms,
                    expires_at_ms=None,
                    score=score,
                    reason=reason,
                )
            return upstream

    raise ValueError(f"Unsupported affinity policy: {state.config.affinity_policy}")


def _select_round_robin_locked(
    state: GatewayState,
    upstreams: tuple[GatewayUpstream, ...],
) -> GatewayUpstream:
    upstream = upstreams[state.round_robin_index % len(upstreams)]
    state.round_robin_index += 1
    return upstream


def _find_upstream_by_id(
    upstreams: tuple[GatewayUpstream, ...],
    upstream_id: str,
) -> GatewayUpstream | None:
    for upstream in upstreams:
        if upstream.upstream_id == upstream_id:
            return upstream
    return None


def _session_prefix_key(transform: RequestTransform) -> tuple[str, str]:
    return (transform.session_affinity_key, transform.prefix_hash)


def _remember_session_prefix_upstream(
    *,
    state: GatewayState,
    transform: RequestTransform,
    upstream: GatewayUpstream,
    score: int,
) -> None:
    if score <= 0 or transform.cacheable_prefix_tokens_estimated <= 0:
        return
    state.session_prefix_upstream_ids[_session_prefix_key(transform)] = upstream.upstream_id


def _routing_time_ms(transform: RequestTransform) -> int:
    synthetic_time_ms = _metadata_int(transform, "agent_locality_routing_time_ms")
    if synthetic_time_ms is not None:
        return synthetic_time_ms
    return int(time.time() * 1000)


def _agent_locality_score(transform: RequestTransform) -> tuple[int, str]:
    stable_prefix_tokens = max(0, transform.cacheable_prefix_tokens_estimated)
    min_prefix_tokens = max(
        0,
        _metadata_int(transform, "agent_locality_min_prefix_tokens") or 0,
    )
    if min_prefix_tokens > 0 and stable_prefix_tokens < min_prefix_tokens:
        return 0, "below_min_prefix_tokens"
    compaction_saved_tokens = max(
        0,
        _metadata_int(transform, "agent_locality_context_compaction_saved_tokens") or 0,
    )
    tool_wait_expected_ms = max(
        0,
        _metadata_int(transform, "agent_locality_tool_wait_expected_ms") or 0,
    )
    tool_wait_score = tool_wait_expected_ms // 100
    score = stable_prefix_tokens + compaction_saved_tokens + tool_wait_score
    reasons: list[str] = []
    if stable_prefix_tokens > 0:
        reasons.append("stable_prefix")
    if compaction_saved_tokens > 0:
        reasons.append("compaction_savings")
    if tool_wait_expected_ms > 0:
        reasons.append("tool_wait_expected")
    if not reasons:
        return 0, "no_positive_locality_signal"
    if min_prefix_tokens > 0:
        reasons.append(f"min_prefix_tokens_{min_prefix_tokens}")
    return score, "+".join(reasons)


def _set_agent_locality_metadata(
    transform: RequestTransform,
    *,
    active: bool,
    reused: bool,
    lease_ms: int | None,
    expires_at_ms: int | None,
    score: int,
    reason: str,
    resume_aware_route: bool = False,
    resume_aware_reason: str = "not_evaluated",
) -> None:
    transform.metadata["agent_locality_lease_active"] = active
    transform.metadata["agent_locality_lease_reused"] = reused
    transform.metadata["agent_locality_lease_ms"] = lease_ms
    transform.metadata["agent_locality_lease_expires_at_ms"] = expires_at_ms
    transform.metadata["agent_locality_lease_score"] = score
    transform.metadata["agent_locality_lease_reason"] = reason
    transform.metadata["agent_locality_resume_aware_route"] = resume_aware_route
    transform.metadata["agent_locality_resume_aware_reason"] = resume_aware_reason


def _metadata_int(transform: RequestTransform, key: str) -> int | None:
    return _optional_nonnegative_int(transform.metadata.get(key))


def write_gateway_trace(
    *,
    state: GatewayState,
    transform: RequestTransform,
    response: UpstreamResponse,
    cache_hit: bool,
) -> None:
    with state.lock:
        repeated_prefix = transform.prefix_hash in state.seen_prefixes
        state.seen_prefixes.add(transform.prefix_hash)
        duplicate_request_observed = (
            transform.response_cache_key in state.seen_response_cache_keys
            if transform.response_cache_key is not None
            else False
        )
        if transform.response_cache_key is not None:
            state.seen_response_cache_keys.add(transform.response_cache_key)
        previous_session_count = state.session_request_counts.get(
            transform.session_affinity_key,
            0,
        )
        session_turn_index = previous_session_count + 1
        state.session_request_counts[transform.session_affinity_key] = session_turn_index
        agent_row = build_agent_trace_row(
            transform=transform,
            result=response.result,
            config=state.config,
            upstream=response.upstream,
            cache_hit=cache_hit,
            repeated_prefix=repeated_prefix,
            duplicate_request_observed=duplicate_request_observed,
            session_turn_index=session_turn_index,
        )
        request_row = build_engine_request_row(
            transform=transform,
            result=response.result,
            config=state.config,
            upstream=response.upstream,
            cache_hit=cache_hit,
            repeated_prefix=repeated_prefix,
            duplicate_request_observed=duplicate_request_observed,
            session_turn_index=session_turn_index,
        )
        _append_jsonl(state.config.trace_dir / "agent_trace.jsonl", agent_row)
        _append_jsonl(state.config.trace_dir / "request_dump.jsonl", request_row)


def build_agent_trace_row(
    *,
    transform: RequestTransform,
    result: GatewayResult,
    config: GatewayConfig,
    upstream: GatewayUpstream,
    cache_hit: bool,
    repeated_prefix: bool,
    duplicate_request_observed: bool,
    session_turn_index: int,
) -> dict[str, Any]:
    return {
        "workflow_id": transform.workflow_id,
        "session_id": transform.session_id,
        "step_id": transform.step_id,
        "span_kind": "llm",
        "workflow_family": GATEWAY_WORKFLOW_FAMILY,
        "agent_name": "locality-gateway",
        "engine": config.engine,
        "model": transform.payload.get("model"),
        "gpu_pool": config.gpu_pool,
        "request_id": transform.request_id,
        "upstream_id": upstream.upstream_id,
        "upstream_count": len(configured_upstreams(config)),
        "session_affinity_key": transform.session_affinity_key,
        "session_turn_index": session_turn_index,
        "session_request_count": session_turn_index,
        "affinity_policy": config.affinity_policy,
        "routing_policy": config.affinity_policy,
        "preferred_worker_id": upstream.worker_id,
        "observed_worker_id": upstream.worker_id,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "prompt_tokens_estimated": result.prompt_tokens_estimated,
        "output_tokens_estimated": result.output_tokens_estimated,
        "prefix_hash": transform.prefix_hash,
        "static_context_position": "stable-prefix",
        "static_context_tokens_estimated": transform.stable_context_tokens_estimated,
        "cacheable_prefix_tokens_estimated": transform.cacheable_prefix_tokens_estimated,
        "prefix_cache_hits": 1 if repeated_prefix else 0,
        "prefix_cache_misses": 0 if repeated_prefix else 1,
        "prefill_ms": result.ttft_ms,
        "decode_ms": _decode_ms(result),
        "success": result.success,
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "response_cache_key": transform.response_cache_key,
        "response_cache_hit": cache_hit,
        "response_cache_policy": (
            "gateway-response-cache" if config.enable_response_cache else "disabled"
        ),
        "duplicate_request_observed": duplicate_request_observed,
        "gpu_call_required": not cache_hit,
        "cache_signal_basis": "identical_canonical_request_payload",
        **_context_metadata_for_trace(transform.metadata),
    }


def build_engine_request_row(
    *,
    transform: RequestTransform,
    result: GatewayResult,
    config: GatewayConfig,
    upstream: GatewayUpstream,
    cache_hit: bool,
    repeated_prefix: bool,
    duplicate_request_observed: bool,
    session_turn_index: int,
) -> dict[str, Any]:
    return {
        "id": transform.request_id,
        "request_id": transform.request_id,
        "response_id": result.response_id,
        "server": config.engine,
        "engine": config.engine,
        "model_id": transform.payload.get("model"),
        "instance_id": upstream.worker_id,
        "workload_label": GATEWAY_WORKFLOW_FAMILY,
        "gpu_pool": config.gpu_pool,
        "upstream_id": upstream.upstream_id,
        "upstream_count": len(configured_upstreams(config)),
        "session_id": transform.session_id,
        "session_affinity_key": transform.session_affinity_key,
        "session_turn_index": session_turn_index,
        "session_request_count": session_turn_index,
        "affinity_policy": config.affinity_policy,
        "routing_policy": config.affinity_policy,
        "preferred_worker_id": upstream.worker_id,
        "observed_worker_id": upstream.worker_id,
        "prefix_hash": transform.prefix_hash,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "latency_ms": result.latency_ms,
        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "prompt_tokens_estimated": result.prompt_tokens_estimated,
        "output_tokens_estimated": result.output_tokens_estimated,
        "output_chars": result.output_chars,
        "stream_chunk_count": result.stream_chunk_count,
        "finish_reason": result.finish_reason,
        "repeated_prefix_observed": repeated_prefix,
        "prefix_cache_hit": repeated_prefix,
        "prefix_cache_miss": not repeated_prefix,
        "response_cache_key": transform.response_cache_key,
        "response_cache_hit": cache_hit,
        "response_cache_policy": (
            "gateway-response-cache" if config.enable_response_cache else "disabled"
        ),
        "duplicate_request_observed": duplicate_request_observed,
        "gpu_call_required": not cache_hit,
        "status_code": result.status_code,
        "success": result.success,
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "payload_metadata": transform.metadata,
        "cache_signal_basis": "identical_canonical_request_payload",
    }


def run_gateway_server(config: GatewayConfig, *, host: str, port: int) -> None:
    state = GatewayState(config=config)
    handler = build_gateway_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def build_gateway_handler(state: GatewayState) -> type[BaseHTTPRequestHandler]:
    class AgentGatewayHandler(BaseHTTPRequestHandler):
        server_version = "LocalityAgentGateway/0.1"

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "upstream": state.config.upstream_base_url,
                        "upstreams": [
                            {
                                "upstream_id": upstream.upstream_id,
                                "base_url": upstream.base_url,
                                "worker_id": upstream.worker_id,
                            }
                            for upstream in configured_upstreams(state.config)
                        ],
                        "affinity_policy": state.config.affinity_policy,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                payload = self._read_json_body()
                transform = transform_chat_payload(
                    payload,
                    config=state.config,
                    incoming_request_id=self.headers.get("X-Request-Id"),
                )
                upstream_response, cache_hit = forward_chat_completion(
                    transform=transform,
                    state=state,
                    incoming_headers={key: value for key, value in self.headers.items()},
                )
                write_gateway_trace(
                    state=state,
                    transform=transform,
                    response=upstream_response,
                    cache_hit=cache_hit,
                )
                self._send_upstream_response(upstream_response, cache_hit=cache_hit)
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid_json"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except OSError as exc:
                self._send_json(502, {"error": f"upstream_unavailable: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json_body(self) -> dict[str, Any]:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length)
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_upstream_response(
            self,
            response: UpstreamResponse,
            *,
            cache_hit: bool,
        ) -> None:
            self.send_response(response.status_code)
            for key, value in response.headers.items():
                lower = key.lower()
                if lower in {"connection", "transfer-encoding", "content-length"}:
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("X-Locality-Cache", "hit" if cache_hit else "miss")
            self.send_header("X-Locality-Upstream", response.upstream.upstream_id)
            self.send_header("X-Locality-Worker", response.upstream.worker_id)
            self.send_header("X-Locality-Affinity-Policy", state.config.affinity_policy)
            self.end_headers()
            self.wfile.write(response.body)

    return AgentGatewayHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Locality Gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--upstream-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--upstream",
        action="append",
        default=[],
        help=(
            "Repeatable upstream target as id=url. When set, these replace "
            "--upstream-base-url for routing."
        ),
    )
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--engine", default="openai-compatible")
    parser.add_argument("--gpu-pool", default="locality-local-gateway")
    parser.add_argument("--worker-id", default="local-upstream-worker")
    parser.add_argument(
        "--developer-role-mode",
        choices=SUPPORTED_DEVELOPER_ROLE_MODES,
        default="system",
    )
    parser.add_argument(
        "--affinity-policy",
        choices=SUPPORTED_AFFINITY_POLICIES,
        default="observe-only",
    )
    parser.add_argument("--disable-response-cache", action="store_true")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trace_dir = args.trace_dir or Path("runs") / f"locality_gateway_{_run_timestamp()}"
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    config = GatewayConfig(
        upstream_base_url=args.upstream_base_url,
        trace_dir=trace_dir,
        engine=args.engine,
        gpu_pool=args.gpu_pool,
        worker_id=args.worker_id,
        developer_role_mode=args.developer_role_mode,
        affinity_policy=args.affinity_policy,
        upstreams=tuple(parse_upstream_spec(value) for value in args.upstream),
        enable_response_cache=not args.disable_response_cache,
        upstream_api_key=api_key,
        request_timeout_sec=args.timeout_sec,
    )
    print(
        f"Locality Gateway listening on http://{args.host}:{args.port}/v1 "
        f"-> {args.upstream_base_url}"
    )
    print(f"Writing sanitized packet traces to {trace_dir}")
    run_gateway_server(config, host=args.host, port=args.port)
    return 0


def _call_upstream(
    *,
    payload: dict[str, Any],
    config: GatewayConfig,
    upstream: GatewayUpstream,
    incoming_headers: dict[str, str],
) -> UpstreamResponse:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Accept": incoming_headers.get("Accept", "application/json"),
        "Content-Type": "application/json",
        "User-Agent": GATEWAY_USER_AGENT,
    }
    auth_header = incoming_headers.get("Authorization")
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    elif auth_header:
        headers["Authorization"] = auth_header
    request = urllib.request.Request(
        f"{upstream.base_url.rstrip('/')}/chat/completions",
        data=body,
        headers=headers,
        method="POST",
    )

    start_time = utc_now_iso()
    start_perf = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=config.request_timeout_sec) as response:
            response_body = response.read()
            status_code = int(response.status)
            response_headers = {
                key: value
                for key, value in response.headers.items()
                if key.lower() not in {"connection", "transfer-encoding"}
            }
    except urllib.error.HTTPError as exc:
        response_body = exc.read()
        status_code = exc.code
        response_headers = {
            key: value
            for key, value in exc.headers.items()
            if key.lower() not in {"connection", "transfer-encoding"}
        }
    end_perf = time.perf_counter()
    end_time = utc_now_iso()
    result = parse_upstream_result(
        body=response_body,
        status_code=status_code,
        content_type=response_headers.get("Content-Type", ""),
        start_time=start_time,
        end_time=end_time,
        start_perf=start_perf,
        end_perf=end_perf,
        prompt_tokens_fallback=prompt_token_estimate(_coerce_messages(payload.get("messages"))),
    )
    return UpstreamResponse(
        status_code=status_code,
        headers=response_headers,
        body=response_body,
        result=result,
        upstream=upstream,
    )


def parse_upstream_result(
    *,
    body: bytes,
    status_code: int,
    content_type: str,
    start_time: str,
    end_time: str,
    start_perf: float,
    end_perf: float,
    prompt_tokens_fallback: int,
) -> GatewayResult:
    latency_ms = round(max(0.0, (end_perf - start_perf) * 1000.0), 3)
    if "text/event-stream" in content_type.lower():
        parsed = _parse_sse_body(body)
    else:
        parsed = _parse_json_body(body)
    prompt_tokens = parsed.get("prompt_tokens")
    output_tokens = parsed.get("output_tokens")
    output_chars = int(parsed.get("output_chars") or 0)
    stream_chunk_count = int(parsed.get("stream_chunk_count") or 0)
    if prompt_tokens is None:
        prompt_tokens = prompt_tokens_fallback
        prompt_estimated = True
    else:
        prompt_estimated = False
    if output_tokens is None and output_chars > 0:
        output_tokens = max(1, round(output_chars / 4))
        output_estimated = True
    else:
        output_estimated = output_tokens is None
    return GatewayResult(
        response_id=_optional_str(parsed.get("response_id")),
        start_time=start_time,
        end_time=end_time,
        latency_ms=latency_ms,
        ttft_ms=latency_ms if stream_chunk_count > 0 else None,
        tpot_ms=None,
        prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
        output_tokens=int(output_tokens) if output_tokens is not None else None,
        prompt_tokens_estimated=prompt_estimated,
        output_tokens_estimated=output_estimated,
        output_chars=output_chars,
        stream_chunk_count=stream_chunk_count,
        finish_reason=_optional_str(parsed.get("finish_reason")),
        success=200 <= status_code < 300,
        status_code=status_code,
    )


def _parse_json_body(body: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    usage_prompt, usage_output = _extract_usage_tokens(payload.get("usage"))
    output_chars = 0
    finish_reason = None
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                output_chars += len(message["content"])
            elif isinstance(choice.get("text"), str):
                output_chars += len(choice["text"])
    return {
        "response_id": payload.get("id"),
        "prompt_tokens": usage_prompt,
        "output_tokens": usage_output,
        "output_chars": output_chars,
        "finish_reason": finish_reason,
        "stream_chunk_count": 0,
    }


def _parse_sse_body(body: bytes) -> dict[str, Any]:
    response_id = None
    prompt_tokens = None
    output_tokens = None
    output_chars = 0
    stream_chunk_count = 0
    finish_reason = None
    for raw_line in body.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if response_id is None and isinstance(chunk.get("id"), str):
            response_id = chunk["id"]
        usage_prompt, usage_output = _extract_usage_tokens(chunk.get("usage"))
        if usage_prompt is not None:
            prompt_tokens = usage_prompt
        if usage_output is not None:
            output_tokens = usage_output
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
            text = _extract_delta_text(choice)
            if text:
                stream_chunk_count += 1
                output_chars += len(text)
    return {
        "response_id": response_id,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "output_chars": output_chars,
        "finish_reason": finish_reason,
        "stream_chunk_count": stream_chunk_count,
    }


def _extract_usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    prompt_tokens = _optional_int(
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("num_prompt_tokens")
    )
    output_tokens = _optional_int(
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or usage.get("num_generated_tokens")
    )
    return prompt_tokens, output_tokens


def _extract_delta_text(choice: dict[str, Any]) -> str:
    delta = choice.get("delta")
    if isinstance(delta, dict):
        for key in ("content", "reasoning_content"):
            value = delta.get(key)
            if isinstance(value, str):
                return value
    text = choice.get("text")
    return text if isinstance(text, str) else ""


def _cached_result(result: GatewayResult) -> GatewayResult:
    timestamp = utc_now_iso()
    return GatewayResult(
        response_id=result.response_id,
        start_time=timestamp,
        end_time=timestamp,
        latency_ms=0.0,
        ttft_ms=0.0,
        tpot_ms=None,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        prompt_tokens_estimated=result.prompt_tokens_estimated,
        output_tokens_estimated=result.output_tokens_estimated,
        output_chars=0,
        stream_chunk_count=0,
        finish_reason="response_cache_hit",
        success=result.success,
        status_code=result.status_code,
    )


def _is_deterministic_payload(payload: dict[str, Any]) -> bool:
    temperature = payload.get("temperature")
    if temperature not in (0, 0.0):
        return False
    if payload.get("n") not in (None, 1):
        return False
    if payload.get("top_p") not in (None, 1, 1.0):
        return False
    if payload.get("parallel_tool_calls") is True:
        return False
    return True


def _coerce_messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("chat completions payload must include a messages list")
    messages: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"messages[{index}] must be an object")
        role = item.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError(f"messages[{index}].role must be a non-empty string")
        messages.append(dict(item))
    return messages


def _coerce_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _string_or_default(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value else default


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return None
    return None


def _optional_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    parsed = _optional_int(value)
    if parsed is None or parsed < 0:
        return None
    return parsed


def _context_metadata_for_trace(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = {
        "agent_locality_context_compaction_saved_tokens",
        "agent_locality_lease_active",
        "agent_locality_lease_expires_at_ms",
        "agent_locality_lease_ms",
        "agent_locality_lease_reason",
        "agent_locality_lease_reused",
        "agent_locality_lease_score",
        "agent_locality_min_prefix_tokens",
        "agent_locality_resume_aware_reason",
        "agent_locality_resume_aware_route",
        "agent_locality_routing_time_ms",
        "agent_locality_tool_wait_expected_ms",
        "context_compaction_requested",
        "context_compaction_applied",
        "context_compaction_skip_reason",
        "context_policy",
        "raw_history_message_count",
        "raw_history_tokens_estimated",
        "compacted_context_tokens_estimated",
        "actual_history_tokens_estimated",
        "context_compaction_saved_tokens_estimated",
        "context_compaction_opportunity_tokens",
        "context_compaction_ratio",
        "context_signal_basis",
        "session_id",
        "session_affinity_key",
        "affinity_policy",
        "preferred_worker_id",
    }
    return {key: metadata[key] for key in keys if key in metadata}


def _decode_ms(result: GatewayResult) -> float | None:
    if result.ttft_ms is None:
        return None
    return round(max(0.0, result.latency_ms - result.ttft_ms), 3)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def _run_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


if __name__ == "__main__":
    raise SystemExit(main())
