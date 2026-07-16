from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

PROBE_COMPARISON_SCHEMA = "locality-agent-locality-probe-comparison-v1"
SINGLE_POLICY_SUMMARY_NAME = "agent_locality_lease_summary.json"
COMPARISON_SUMMARY_NAME = "agent_locality_lease_comparison_summary.json"
POLICY_ORDER = (
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
    "resume-aware-locality-lease",
)
MetricValue = float | int | None
MetricDelta = dict[str, MetricValue]
MetricDeltaGroup = dict[str, MetricDelta]


@dataclass(frozen=True)
class AgentLocalityProbeObservation:
    policy: str
    source_path: Path
    source_member: str
    workload_shape: str
    model: str
    sessions: int
    turns: int
    call_count: int
    lease_ms: int
    min_prefix_tokens: int
    upstream_counts: dict[str, int]
    session_worker_switch_count: int
    worker_request_imbalance: int
    max_worker_request_share: float
    expected_worker_prefix_hit_ratio: float
    estimated_cold_prefix_recompute_tokens: int
    estimated_worker_prefix_cache_value_tokens: int
    estimated_prefill_token_imbalance: int
    latency_p95_ms: float
    ttft_p95_ms: float
    duration_sec: float
    useful_tokens_per_sec: float
    output_tokens: int
    agent_locality_lease_reused_count: int
    agent_locality_lease_expired_count: int
    raw_summary: dict[str, Any]


@dataclass(frozen=True)
class AgentLocalityProbeComparison:
    out_dir: Path
    observations: tuple[AgentLocalityProbeObservation, ...]
    key_deltas: dict[str, MetricDeltaGroup]
    recommendation: dict[str, Any]
    caveats: tuple[str, ...]


def run_agent_locality_probe_comparison(
    *,
    summary_specs: list[str],
    out_dir: Path,
) -> AgentLocalityProbeComparison:
    observations = tuple(_load_observations(summary_specs))
    if len(observations) < 2:
        raise ValueError("agent-locality comparison requires at least two policy summaries")
    duplicate_policies = _duplicates(item.policy for item in observations)
    if duplicate_policies:
        raise ValueError(
            "agent-locality comparison requires one summary per policy; duplicates: "
            + ", ".join(duplicate_policies)
        )
    ordered = tuple(
        sorted(
            observations,
            key=lambda item: (
                POLICY_ORDER.index(item.policy)
                if item.policy in POLICY_ORDER
                else len(POLICY_ORDER),
                item.policy,
            ),
        )
    )
    key_deltas = _build_key_deltas(ordered)
    comparison = AgentLocalityProbeComparison(
        out_dir=out_dir,
        observations=ordered,
        key_deltas=key_deltas,
        recommendation=_build_recommendation(ordered),
        caveats=_build_caveats(ordered),
    )
    write_agent_locality_probe_comparison(comparison)
    return comparison


def write_agent_locality_probe_comparison(comparison: AgentLocalityProbeComparison) -> None:
    comparison.out_dir.mkdir(parents=True, exist_ok=True)
    payload = agent_locality_probe_comparison_to_dict(comparison)
    (comparison.out_dir / "agent_locality_probe_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (comparison.out_dir / COMPARISON_SUMMARY_NAME).write_text(
        json.dumps(_compat_comparison_summary(comparison), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (comparison.out_dir / "agent_locality_probe_comparison.md").write_text(
        render_agent_locality_probe_comparison_markdown(comparison),
        encoding="utf-8",
    )


def agent_locality_probe_comparison_to_dict(
    comparison: AgentLocalityProbeComparison,
) -> dict[str, Any]:
    return {
        "schema": PROBE_COMPARISON_SCHEMA,
        "recommendation": comparison.recommendation,
        "key_deltas": comparison.key_deltas,
        "caveats": list(comparison.caveats),
        "observations": [_observation_to_dict(item) for item in comparison.observations],
        "outputs": {
            "markdown": str(comparison.out_dir / "agent_locality_probe_comparison.md"),
            "json": str(comparison.out_dir / "agent_locality_probe_comparison.json"),
            "proof_compatible_summary": str(comparison.out_dir / COMPARISON_SUMMARY_NAME),
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "policy labels, routing counters, token counts, and latency summaries only"
            ),
        },
    }


def render_agent_locality_probe_comparison_markdown(
    comparison: AgentLocalityProbeComparison,
) -> str:
    lines = [
        "# Agent Locality Probe Comparison",
        "",
        (
            "This report compares single-policy live probe summaries. Use it after "
            "running the same workload shape against round-robin, static session "
            "affinity, agent-locality leases, and opt-in resume-aware locality "
            "leases."
        ),
        "",
        "## Recommendation",
        "",
        f"Status: `{comparison.recommendation['status']}`",
        f"Candidate policy: `{comparison.recommendation['policy']}`",
        "",
        str(comparison.recommendation["why"]),
        "",
        "## Policy Metrics",
        "",
        (
            "| Policy | Split | Switches | Imbal | Max share | Prefix hit | "
            "Cold recompute | Prefix value | p95 TTFT | p95 latency | Duration |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for observation in comparison.observations:
        lines.append(
            f"| `{observation.policy}` | "
            f"{_worker_split(observation.upstream_counts)} | "
            f"{observation.session_worker_switch_count} | "
            f"{observation.worker_request_imbalance} | "
            f"{_format_percent(observation.max_worker_request_share)} | "
            f"{_format_percent(observation.expected_worker_prefix_hit_ratio)} | "
            f"{observation.estimated_cold_prefix_recompute_tokens} | "
            f"{observation.estimated_worker_prefix_cache_value_tokens} | "
            f"{observation.ttft_p95_ms:.3f} ms | "
            f"{observation.latency_p95_ms:.3f} ms | "
            f"{observation.duration_sec:.3f} s |"
        )

    if comparison.key_deltas:
        lines.extend(["", "## Key Deltas", ""])
        for label, deltas in comparison.key_deltas.items():
            lines.extend([f"### {label.replace('_', ' ').title()}", ""])
            lines.append("| Metric | Baseline | Candidate | Delta |")
            lines.append("|---|---:|---:|---:|")
            for metric_name, delta in deltas.items():
                lines.append(
                    f"| `{metric_name}` | "
                    f"{_format_metric(delta['baseline'])} | "
                    f"{_format_metric(delta['candidate'])} | "
                    f"{_format_delta_pct(delta['delta_pct'])} |"
                )
            lines.append("")

    lines.extend(["## Caveats", ""])
    for caveat in comparison.caveats:
        lines.append(f"- {caveat}")
    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```powershell",
            "locality agent-locality-compare --summary round-robin=<path> "
            "--summary session-affinity=<path> "
            "--summary agent-locality-lease=<path> "
            "--summary resume-aware-locality-lease=<path> "
            "--out reports\\agent_locality_compare",
            "```",
            "",
            "The comparison also writes `agent_locality_lease_comparison_summary.json`, "
            "which can be passed to `locality agent-locality-proof` for skewed-agent "
            "proof packaging.",
            "",
        ]
    )
    return "\n".join(lines)


def _load_observations(
    summary_specs: list[str],
) -> list[AgentLocalityProbeObservation]:
    observations: list[AgentLocalityProbeObservation] = []
    for spec in summary_specs:
        label, path = _parse_summary_spec(spec)
        payload, member = _load_summary_payload(path)
        policy = label or str(payload.get("policy") or "")
        if not policy:
            raise ValueError(f"{path} is missing policy; pass --summary policy={path}")
        observations.append(
            _observation_from_summary(
                policy=policy,
                source_path=path,
                source_member=member,
                summary=payload,
            )
        )
    return observations


def _parse_summary_spec(spec: str) -> tuple[str | None, Path]:
    if "=" not in spec:
        return None, Path(spec)
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"summary spec has an empty policy label: {spec!r}")
    return label, Path(raw_path)


def _load_summary_payload(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_dir():
        summary_path = path / SINGLE_POLICY_SUMMARY_NAME
        return _load_json(summary_path), str(summary_path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = sorted(
                name for name in archive.namelist() if name.endswith(SINGLE_POLICY_SUMMARY_NAME)
            )
            if not members:
                raise ValueError(f"{path} does not contain {SINGLE_POLICY_SUMMARY_NAME}")
            member = min(members, key=len)
            payload = json.loads(archive.read(member).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{member} must contain a JSON object")
        return payload, member
    return _load_json(path), str(path)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _observation_from_summary(
    *,
    policy: str,
    source_path: Path,
    source_member: str,
    summary: dict[str, Any],
) -> AgentLocalityProbeObservation:
    return AgentLocalityProbeObservation(
        policy=policy,
        source_path=source_path,
        source_member=source_member,
        workload_shape=str(summary.get("workload_shape") or "unknown"),
        model=str(summary.get("model") or "unknown"),
        sessions=_int_value(summary.get("session_count") or summary.get("sessions") or 0),
        turns=_int_value(summary.get("turns") or 0),
        call_count=_int_value(summary.get("call_count") or 0),
        lease_ms=_int_value(summary.get("lease_ms") or 0),
        min_prefix_tokens=_int_value(summary.get("agent_locality_min_prefix_tokens") or 0),
        upstream_counts={
            str(worker): _int_value(count)
            for worker, count in _dict_value(summary.get("upstream_counts")).items()
        },
        session_worker_switch_count=_int_value(summary.get("session_worker_switch_count") or 0),
        worker_request_imbalance=_int_value(summary.get("worker_request_imbalance") or 0),
        max_worker_request_share=_float_value(summary.get("max_worker_request_share") or 0.0),
        expected_worker_prefix_hit_ratio=_float_value(
            summary.get("expected_worker_prefix_hit_ratio") or 0.0
        ),
        estimated_cold_prefix_recompute_tokens=_int_value(
            summary.get("estimated_cold_prefix_recompute_tokens") or 0
        ),
        estimated_worker_prefix_cache_value_tokens=_int_value(
            summary.get("estimated_worker_prefix_cache_value_tokens") or 0
        ),
        estimated_prefill_token_imbalance=_int_value(
            summary.get("estimated_prefill_token_imbalance") or 0
        ),
        latency_p95_ms=_float_value(summary.get("latency_p95_ms") or 0.0),
        ttft_p95_ms=_float_value(summary.get("ttft_p95_ms") or 0.0),
        duration_sec=_float_value(summary.get("duration_sec") or 0.0),
        useful_tokens_per_sec=_float_value(summary.get("useful_tokens_per_sec") or 0.0),
        output_tokens=_int_value(summary.get("output_tokens") or 0),
        agent_locality_lease_reused_count=_int_value(
            summary.get("agent_locality_lease_reused_count") or 0
        ),
        agent_locality_lease_expired_count=_int_value(
            summary.get("agent_locality_lease_expired_count") or 0
        ),
        raw_summary=summary,
    )


def _build_key_deltas(
    observations: tuple[AgentLocalityProbeObservation, ...],
) -> dict[str, MetricDeltaGroup]:
    by_policy = {item.policy: item for item in observations}
    groups: dict[str, MetricDeltaGroup] = {}
    affinity = by_policy.get("session-affinity")
    round_robin = by_policy.get("round-robin")
    for policy, label in (
        ("agent-locality-lease", "lease"),
        ("resume-aware-locality-lease", "resume_aware"),
    ):
        candidate = by_policy.get(policy)
        if candidate is None:
            continue
        if affinity is not None:
            groups[f"{label}_vs_session_affinity"] = _comparison_deltas(
                baseline=affinity,
                candidate=candidate,
                metric_names=(
                    "worker_request_imbalance",
                    "estimated_prefill_token_imbalance",
                    "latency_p95_ms",
                    "ttft_p95_ms",
                    "duration_sec",
                    "estimated_cold_prefix_recompute_tokens",
                    "estimated_worker_prefix_cache_value_tokens",
                    "max_worker_request_share",
                ),
            )
        if round_robin is not None:
            groups[f"{label}_vs_round_robin"] = _comparison_deltas(
                baseline=round_robin,
                candidate=candidate,
                metric_names=(
                    "session_worker_switch_count",
                    "worker_request_imbalance",
                    "estimated_cold_prefix_recompute_tokens",
                    "expected_worker_prefix_hit_ratio",
                    "latency_p95_ms",
                    "ttft_p95_ms",
                    "duration_sec",
                    "estimated_worker_prefix_cache_value_tokens",
                ),
            )
    return groups


def _comparison_deltas(
    *,
    baseline: AgentLocalityProbeObservation,
    candidate: AgentLocalityProbeObservation,
    metric_names: tuple[str, ...],
) -> MetricDeltaGroup:
    return {
        metric_name: _metric_delta(
            baseline=_metric_value(baseline, metric_name),
            candidate=_metric_value(candidate, metric_name),
        )
        for metric_name in metric_names
    }


def _metric_value(
    observation: AgentLocalityProbeObservation,
    metric_name: str,
) -> int | float:
    value = getattr(observation, metric_name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{metric_name} is not numeric")
    return cast(int | float, value)


def _metric_delta(*, baseline: int | float, candidate: int | float) -> MetricDelta:
    delta_pct: float | None = None
    if baseline != 0:
        delta_pct = ((candidate - baseline) / abs(baseline)) * 100.0
    return {"baseline": baseline, "candidate": candidate, "delta_pct": delta_pct}


def _build_recommendation(
    observations: tuple[AgentLocalityProbeObservation, ...],
) -> dict[str, Any]:
    by_policy = {item.policy: item for item in observations}
    affinity = by_policy.get("session-affinity")
    round_robin = by_policy.get("round-robin")
    candidates = tuple(
        item
        for policy in ("agent-locality-lease", "resume-aware-locality-lease")
        if (item := by_policy.get(policy)) is not None
    )
    if not candidates:
        return {
            "status": "incomplete",
            "policy": "no-clear-winner",
            "why": "No locality-lease candidate summary was supplied.",
        }
    if affinity is None or round_robin is None:
        candidate = candidates[0]
        return {
            "status": "incomplete",
            "policy": candidate.policy,
            "why": (
                "A locality candidate was supplied, but both round-robin and "
                "session-affinity baselines are required for a bounded recommendation."
            ),
        }
    viable = [
        candidate
        for candidate in candidates
        if _keeps_locality(candidate=candidate, round_robin=round_robin)
        and _releases_stickiness(candidate=candidate, affinity=affinity)
    ]
    if viable:
        candidate = sorted(viable, key=_candidate_rank)[0]
        return {
            "status": "candidate",
            "policy": candidate.policy,
            "lease_ms": candidate.lease_ms,
            "min_prefix_tokens": candidate.min_prefix_tokens,
            "policy_label": _candidate_policy_label(candidate),
            "why": (
                "The selected locality candidate preserved more worker-local prefix "
                "signal than round-robin while reducing static-affinity stickiness. "
                "Validate this policy on repeated, warmed, or order-balanced runs "
                "before changing production routing."
            ),
        }
    return {
        "status": "inconclusive",
        "policy": "no-clear-winner",
        "why": (
            "The supplied summaries do not show the lease beating both forgetful "
            "round-robin and sticky session-affinity on the core locality/balance tests."
        ),
    }


def _keeps_locality(
    *,
    candidate: AgentLocalityProbeObservation,
    round_robin: AgentLocalityProbeObservation,
) -> bool:
    return (
        candidate.session_worker_switch_count < round_robin.session_worker_switch_count
        and candidate.expected_worker_prefix_hit_ratio
        > round_robin.expected_worker_prefix_hit_ratio
    )


def _releases_stickiness(
    *,
    candidate: AgentLocalityProbeObservation,
    affinity: AgentLocalityProbeObservation,
) -> bool:
    return (
        candidate.worker_request_imbalance < affinity.worker_request_imbalance
        or candidate.max_worker_request_share < affinity.max_worker_request_share
    )


def _candidate_rank(
    observation: AgentLocalityProbeObservation,
) -> tuple[int, float, float, int, int]:
    return (
        observation.estimated_cold_prefix_recompute_tokens,
        -observation.expected_worker_prefix_hit_ratio,
        observation.latency_p95_ms,
        observation.worker_request_imbalance,
        _candidate_complexity(observation.policy),
    )


def _candidate_complexity(policy: str) -> int:
    return 1 if policy == "resume-aware-locality-lease" else 0


def _candidate_policy_label(observation: AgentLocalityProbeObservation) -> str:
    if observation.policy == "resume-aware-locality-lease":
        return (
            f"resume-aware-locality-lease@{observation.lease_ms}ms/"
            f"min_prefix={observation.min_prefix_tokens}"
        )
    return (
        f"phase-locality-lease@{observation.lease_ms}ms/"
        f"min_prefix={observation.min_prefix_tokens}"
    )


def _build_caveats(
    observations: tuple[AgentLocalityProbeObservation, ...],
) -> tuple[str, ...]:
    workload_shapes = sorted({item.workload_shape for item in observations})
    models = sorted({item.model for item in observations})
    caveats = [
        "Compare warmed or order-balanced runs before making a performance claim; first-run model load can dominate latency.",
        "This report uses sanitized counters and summaries, not prompts, completions, tool outputs, or raw KV tensors.",
    ]
    if len(workload_shapes) > 1:
        caveats.append(
            "The supplied summaries use different workload shapes: " + ", ".join(workload_shapes)
        )
    if len(models) > 1:
        caveats.append("The supplied summaries use different models: " + ", ".join(models))
    return tuple(caveats)


def _compat_comparison_summary(comparison: AgentLocalityProbeComparison) -> dict[str, Any]:
    summaries = {item.policy: item.raw_summary for item in comparison.observations}
    lease = _find_policy(comparison.observations, "agent-locality-lease")
    first = comparison.observations[0]
    return {
        "schema": "locality-agent-locality-lease-comparison-v1",
        "model": lease.model if lease is not None else first.model,
        "workload_shape": lease.workload_shape if lease is not None else first.workload_shape,
        "sessions": lease.sessions if lease is not None else first.sessions,
        "turns": lease.turns if lease is not None else first.turns,
        "lease_ms": lease.lease_ms if lease is not None else first.lease_ms,
        "agent_locality_min_prefix_tokens": (
            lease.min_prefix_tokens if lease is not None else first.min_prefix_tokens
        ),
        "static_context_repetitions": _compat_static_context_repetitions(comparison),
        "caveat": "Generated from single-policy probe summaries. Repeat warmed/order-balanced runs before claiming latency wins.",
        "summaries": summaries,
        "lease_vs_session_affinity": comparison.key_deltas.get(
            "lease_vs_session_affinity",
            {},
        ),
        "lease_vs_round_robin": comparison.key_deltas.get("lease_vs_round_robin", {}),
    }


def _compat_static_context_repetitions(comparison: AgentLocalityProbeComparison) -> int:
    for observation in comparison.observations:
        value = observation.raw_summary.get("static_context_repetitions")
        if value is not None:
            return _int_value(value)
    return 0


def _observation_to_dict(observation: AgentLocalityProbeObservation) -> dict[str, Any]:
    return {
        "policy": observation.policy,
        "source_path": str(observation.source_path),
        "source_member": observation.source_member,
        "workload_shape": observation.workload_shape,
        "model": observation.model,
        "sessions": observation.sessions,
        "turns": observation.turns,
        "call_count": observation.call_count,
        "lease_ms": observation.lease_ms,
        "agent_locality_min_prefix_tokens": observation.min_prefix_tokens,
        "upstream_counts": observation.upstream_counts,
        "session_worker_switch_count": observation.session_worker_switch_count,
        "worker_request_imbalance": observation.worker_request_imbalance,
        "max_worker_request_share": observation.max_worker_request_share,
        "expected_worker_prefix_hit_ratio": observation.expected_worker_prefix_hit_ratio,
        "estimated_cold_prefix_recompute_tokens": (
            observation.estimated_cold_prefix_recompute_tokens
        ),
        "estimated_worker_prefix_cache_value_tokens": (
            observation.estimated_worker_prefix_cache_value_tokens
        ),
        "estimated_prefill_token_imbalance": observation.estimated_prefill_token_imbalance,
        "latency_p95_ms": observation.latency_p95_ms,
        "ttft_p95_ms": observation.ttft_p95_ms,
        "duration_sec": observation.duration_sec,
        "useful_tokens_per_sec": observation.useful_tokens_per_sec,
        "output_tokens": observation.output_tokens,
        "agent_locality_lease_reused_count": observation.agent_locality_lease_reused_count,
        "agent_locality_lease_expired_count": observation.agent_locality_lease_expired_count,
    }


def _find_policy(
    observations: tuple[AgentLocalityProbeObservation, ...],
    policy: str,
) -> AgentLocalityProbeObservation | None:
    for observation in observations:
        if observation.policy == policy:
            return observation
    return None


def _duplicates(values: Any) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(str(value))
        seen.add(str(value))
    return sorted(duplicates)


def _worker_split(counts: dict[str, int]) -> str:
    return " / ".join(str(count) for _, count in sorted(counts.items()))


def _format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _format_metric(value: MetricValue) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _format_delta_pct(value: MetricValue) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.1f}%"


def _dict_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise ValueError("expected a JSON object")


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("expected an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"expected an integer, got {value!r}")


def _float_value(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("expected a number")
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"expected a number, got {value!r}")
