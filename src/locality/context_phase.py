from __future__ import annotations

from typing import Any

from locality.policy_replay import ReplayRequest


def context_phase_signals_for_replay_requests(
    requests: list[ReplayRequest],
) -> dict[str, Any]:
    phases: dict[str, dict[str, Any]] = {}
    previous_phase_by_session: dict[str, str] = {}
    phase_shift_sessions: set[str] = set()
    phase_shift_count = 0
    phase_entry_prefix_tokens = 0
    cache_hot_followup_row_count = 0
    cache_hot_followup_prefix_tokens = 0
    response_cache_saved_tokens_proxy = 0
    response_cache_missed_duplicate_tokens_proxy = 0
    prefill_bound_proxy_row_count = 0
    decode_bound_proxy_row_count = 0
    compaction_opportunity_tokens = 0

    for request in requests:
        phase_key = request.locality_key
        if request.response_cache_hit:
            response_cache_saved_tokens_proxy += request.prompt_tokens + request.output_tokens
        elif request.duplicate_request_observed and request.gpu_call_required:
            response_cache_missed_duplicate_tokens_proxy += (
                request.prompt_tokens + request.output_tokens
            )
        compaction_opportunity_tokens += request.compaction_opportunity_tokens
        if request.gpu_call_required and request_prefill_bound_proxy(request):
            prefill_bound_proxy_row_count += 1
        if request.gpu_call_required and request_decode_bound_proxy(request):
            decode_bound_proxy_row_count += 1

        if phase_key is None:
            continue
        phase = phases.setdefault(
            phase_key,
            {
                "phase_key": phase_key,
                "row_count": 0,
                "worker_ids": set(),
                "cacheable_prefix_tokens_total": 0,
                "cache_hot_followup_row_count": 0,
                "response_cache_hit_count": 0,
            },
        )
        phase["row_count"] += 1
        phase["cacheable_prefix_tokens_total"] += request.cacheable_prefix_tokens
        if request.source_worker_id is not None:
            phase["worker_ids"].add(request.source_worker_id)
        if request.response_cache_hit:
            phase["response_cache_hit_count"] += 1

        previous_phase = previous_phase_by_session.get(request.session_key)
        same_phase_followup = previous_phase == phase_key
        if same_phase_followup or request.response_cache_hit:
            cache_hot_followup_row_count += 1
            cache_hot_followup_prefix_tokens += request.cacheable_prefix_tokens
            phase["cache_hot_followup_row_count"] += 1
        else:
            phase_entry_prefix_tokens += request.cacheable_prefix_tokens
            if previous_phase is not None:
                phase_shift_count += 1
                phase_shift_sessions.add(request.session_key)
        previous_phase_by_session[request.session_key] = phase_key

    top_phases = [
        {
            "phase_key": str(value["phase_key"]),
            "row_count": int(value["row_count"]),
            "worker_count": len(value["worker_ids"]),
            "cacheable_prefix_tokens_total": int(
                value["cacheable_prefix_tokens_total"]
            ),
            "cache_hot_followup_row_count": int(value["cache_hot_followup_row_count"]),
            "response_cache_hit_count": int(value["response_cache_hit_count"]),
        }
        for value in sorted(
            phases.values(),
            key=lambda item: (
                -int(item["cacheable_prefix_tokens_total"]),
                -int(item["row_count"]),
                str(item["phase_key"]),
            ),
        )[:5]
    ]
    return {
        "phase_key_source": "replay_request.locality_key",
        "phase_count": len(phases),
        "phase_shift_count": phase_shift_count,
        "phase_shift_session_count": len(phase_shift_sessions),
        "phase_entry_prefix_tokens": phase_entry_prefix_tokens,
        "cache_hot_followup_row_count": cache_hot_followup_row_count,
        "cache_hot_followup_prefix_tokens": cache_hot_followup_prefix_tokens,
        "prefill_bound_proxy_row_count": prefill_bound_proxy_row_count,
        "decode_bound_proxy_row_count": decode_bound_proxy_row_count,
        "response_cache_saved_tokens_proxy": response_cache_saved_tokens_proxy,
        "response_cache_missed_duplicate_tokens_proxy": (
            response_cache_missed_duplicate_tokens_proxy
        ),
        "compaction_opportunity_tokens": compaction_opportunity_tokens,
        "top_phases": top_phases,
        "policy_opportunities": context_phase_policy_opportunities(
            phase_count=len(phases),
            phase_shift_count=phase_shift_count,
            cache_hot_followup_prefix_tokens=cache_hot_followup_prefix_tokens,
            compaction_opportunity_tokens=compaction_opportunity_tokens,
            response_cache_missed_duplicate_tokens_proxy=(
                response_cache_missed_duplicate_tokens_proxy
            ),
            decode_bound_proxy_row_count=decode_bound_proxy_row_count,
        ),
        "signal_boundary": (
            "Offline context phases are inferred from sanitized locality keys, token "
            "counts, duplicate/cache flags, and compaction counters. They are policy "
            "discovery hypotheses, not exact engine KV-cache events."
        ),
    }


def context_phase_policy_opportunities(
    *,
    phase_count: int,
    phase_shift_count: int,
    cache_hot_followup_prefix_tokens: int,
    compaction_opportunity_tokens: int,
    response_cache_missed_duplicate_tokens_proxy: int,
    decode_bound_proxy_row_count: int,
) -> list[dict[str, Any]]:
    opportunities: list[dict[str, Any]] = []
    if phase_count > 0 and cache_hot_followup_prefix_tokens > 0:
        opportunities.append(
            {
                "name": "phase_locality_lease",
                "status": "present",
                "evidence": (
                    f"{cache_hot_followup_prefix_tokens} cache-hot follow-up "
                    f"prefix tokens across {phase_count} inferred phases"
                ),
            }
        )
    if phase_shift_count > 0:
        opportunities.append(
            {
                "name": "phase_release_boundary",
                "status": "present",
                "evidence": f"{phase_shift_count} same-session phase shifts",
            }
        )
    if compaction_opportunity_tokens > 0:
        opportunities.append(
            {
                "name": "context_compaction",
                "status": "present",
                "evidence": f"{compaction_opportunity_tokens} opportunity tokens",
            }
        )
    if response_cache_missed_duplicate_tokens_proxy > 0:
        opportunities.append(
            {
                "name": "response_cache_dedup",
                "status": "present",
                "evidence": (
                    f"{response_cache_missed_duplicate_tokens_proxy} duplicate "
                    "tokens still routed to GPU"
                ),
            }
        )
    if decode_bound_proxy_row_count > 0:
        opportunities.append(
            {
                "name": "decode_batching_review",
                "status": "review",
                "evidence": f"{decode_bound_proxy_row_count} decode-bound proxy rows",
            }
        )
    return opportunities


def request_prefill_bound_proxy(request: ReplayRequest) -> bool:
    return (
        request.cacheable_prefix_tokens >= 1024
        and request.cacheable_prefix_tokens >= request.output_tokens * 4
    )


def request_decode_bound_proxy(request: ReplayRequest) -> bool:
    return (
        request.output_tokens >= 128
        and request.output_tokens >= request.cacheable_prefix_tokens
    )
