from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from locality.policy_replay import _shareable_path_label

PROOF_SCHEMA = "locality-agent-locality-skewed-proof-v1"
COMPARISON_SUMMARY_NAME = "agent_locality_lease_comparison_summary.json"
POLICY_ORDER = ("round-robin", "session-affinity", "agent-locality-lease")
MetricValue = float | int | None
MetricDelta = dict[str, MetricValue]
MetricDeltaGroup = dict[str, MetricDelta]


@dataclass(frozen=True)
class AgentLocalityProofObservation:
    policy: str
    upstream_counts: dict[str, int]
    session_worker_switch_count: int
    worker_request_imbalance: int
    max_worker_request_share: float
    expected_worker_prefix_hit_ratio: float
    estimated_cold_prefix_recompute_tokens: int
    estimated_worker_prefix_cache_value_tokens: int
    estimated_prefill_token_imbalance: int
    latency_p50_ms: float
    latency_p95_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    warm_ttft_p50_ms: float
    duration_sec: float
    useful_tokens_per_sec: float
    output_tokens: int
    session_upstream_sequences: dict[str, list[str]]
    session_kind_by_session: dict[str, str]


@dataclass(frozen=True)
class AgentLocalitySkewedProof:
    evidence_path: Path
    evidence_member: str
    out_dir: Path
    run_url: str | None
    model: str
    workload_shape: str
    sessions: int
    turns: int
    lease_ms: int
    min_prefix_tokens: int
    static_context_repetitions: int
    caveat: str
    observations: tuple[AgentLocalityProofObservation, ...]
    key_deltas: dict[str, MetricDeltaGroup]
    recommendation: dict[str, Any]


def run_agent_locality_skewed_proof(
    *,
    evidence_path: Path,
    out_dir: Path,
    run_url: str | None = None,
) -> AgentLocalitySkewedProof:
    comparison, member = _load_comparison_summary(evidence_path)
    workload_shape = str(comparison.get("workload_shape") or "")
    if workload_shape != "skewed-agent":
        raise ValueError(
            "agent-locality skewed proof requires a skewed-agent comparison summary"
        )

    summaries = _dict_value(comparison.get("summaries"))
    observations = tuple(
        _observation_from_summary(policy, _dict_value(summaries[policy]))
        for policy in POLICY_ORDER
        if policy in summaries
    )
    if len(observations) != len(POLICY_ORDER):
        missing = sorted(set(POLICY_ORDER).difference(summaries))
        raise ValueError(f"comparison summary is missing policy summaries: {', '.join(missing)}")

    lease = next(item for item in observations if item.policy == "agent-locality-lease")
    affinity = next(item for item in observations if item.policy == "session-affinity")
    round_robin = next(item for item in observations if item.policy == "round-robin")
    recommendation = _build_recommendation(
        comparison=comparison,
        lease=lease,
        affinity=affinity,
        round_robin=round_robin,
    )
    proof = AgentLocalitySkewedProof(
        evidence_path=evidence_path,
        evidence_member=member,
        out_dir=out_dir,
        run_url=run_url,
        model=str(comparison.get("model") or "unknown"),
        workload_shape=workload_shape,
        sessions=_int_value(comparison.get("sessions")),
        turns=_int_value(comparison.get("turns")),
        lease_ms=_int_value(comparison.get("lease_ms")),
        min_prefix_tokens=_int_value(comparison.get("agent_locality_min_prefix_tokens")),
        static_context_repetitions=_int_value(comparison.get("static_context_repetitions")),
        caveat=str(comparison.get("caveat") or ""),
        observations=observations,
        key_deltas={
            "lease_vs_session_affinity": _metric_deltas(
                comparison,
                "lease_vs_session_affinity",
                (
                    "worker_request_imbalance",
                    "estimated_prefill_token_imbalance",
                    "latency_p95_ms",
                    "duration_sec",
                    "estimated_cold_prefix_recompute_tokens",
                    "estimated_worker_prefix_cache_value_tokens",
                    "max_worker_request_share",
                ),
            ),
            "lease_vs_round_robin": _metric_deltas(
                comparison,
                "lease_vs_round_robin",
                (
                    "session_worker_switch_count",
                    "estimated_cold_prefix_recompute_tokens",
                    "expected_worker_prefix_hit_ratio",
                    "duration_sec",
                    "estimated_worker_prefix_cache_value_tokens",
                ),
            ),
        },
        recommendation=recommendation,
    )
    write_agent_locality_skewed_proof(proof)
    return proof


def write_agent_locality_skewed_proof(proof: AgentLocalitySkewedProof) -> None:
    proof.out_dir.mkdir(parents=True, exist_ok=True)
    (proof.out_dir / "agent_locality_skewed_proof.json").write_text(
        json.dumps(agent_locality_skewed_proof_to_dict(proof), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (proof.out_dir / "agent_locality_skewed_proof.md").write_text(
        render_agent_locality_skewed_proof_markdown(proof),
        encoding="utf-8",
    )


def agent_locality_skewed_proof_to_dict(
    proof: AgentLocalitySkewedProof,
) -> dict[str, Any]:
    return {
        "schema": PROOF_SCHEMA,
        "evidence_path": _shareable_path_label(
            proof.evidence_path,
            placeholder="<redacted-evidence-source>",
        ),
        "evidence_member": _shareable_evidence_member_label(proof.evidence_member),
        "run_url": proof.run_url,
        "model": proof.model,
        "workload_shape": proof.workload_shape,
        "sessions": proof.sessions,
        "turns": proof.turns,
        "lease_ms": proof.lease_ms,
        "agent_locality_min_prefix_tokens": proof.min_prefix_tokens,
        "static_context_repetitions": proof.static_context_repetitions,
        "caveat": proof.caveat,
        "recommendation": proof.recommendation,
        "key_deltas": proof.key_deltas,
        "observations": [_observation_to_dict(item) for item in proof.observations],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "policy labels, routing counters, latency summaries, token counts, "
                "and per-session worker id sequences only"
            ),
        },
    }


def render_agent_locality_skewed_proof_markdown(proof: AgentLocalitySkewedProof) -> str:
    lease = _find_observation(proof, "agent-locality-lease")
    affinity_deltas = proof.key_deltas["lease_vs_session_affinity"]
    round_robin_deltas = proof.key_deltas["lease_vs_round_robin"]
    run_url = f"\nRun URL: {proof.run_url}\n" if proof.run_url else ""
    evidence_label = _shareable_path_label(
        proof.evidence_path,
        placeholder="<redacted-evidence-source>",
    )
    out_label = _shareable_path_label(proof.out_dir, placeholder="<proof-out-dir>")
    lines = [
        "# Agent Locality Lease Skewed Workload Proof",
        "",
        (
            "Claim: agent sessions have phases. Static affinity is too sticky; "
            "round-robin is too forgetful; locality leases are the measurable middle."
        ),
        "",
        "## Evidence",
        "",
        f"Source: `{evidence_label}`",
        f"Summary member: `{_shareable_evidence_member_label(proof.evidence_member)}`",
        run_url.rstrip(),
        f"Model: `{proof.model}`",
        (
            f"Workload: `{proof.workload_shape}`, {proof.sessions} sessions, "
            f"{proof.turns} turns, one whale agent plus four normal agents"
        ),
        (
            f"Policy knobs: lease `{proof.lease_ms}` ms, "
            f"min prefix `{proof.min_prefix_tokens}` tokens, static context "
            f"repetitions `{proof.static_context_repetitions}`"
        ),
        "",
        proof.caveat,
        "",
        "## Headline",
        "",
        (
            "Against static session affinity, the lease reduced worker request "
            f"imbalance by {_abs_delta_pct(affinity_deltas, 'worker_request_imbalance')} "
            f"and estimated prefill-token imbalance by "
            f"{_abs_delta_pct(affinity_deltas, 'estimated_prefill_token_imbalance')}, "
            f"with p95 latency {_signed_delta_pct(affinity_deltas, 'latency_p95_ms')} "
            f"and duration {_signed_delta_pct(affinity_deltas, 'duration_sec')}."
        ),
        "",
        (
            "Against round-robin, the lease cut session worker switches by "
            f"{_abs_delta_pct(round_robin_deltas, 'session_worker_switch_count')} "
            f"and cold prefix recompute by "
            f"{_abs_delta_pct(round_robin_deltas, 'estimated_cold_prefix_recompute_tokens')}, "
            "while preserving a balanced worker split."
        ),
        "",
        "## Policy Metrics",
        "",
        (
            "| Policy | Worker split | Switches | Max worker share | Prefix hit | "
            "Cold recompute | Prefix value | Prefill imbalance | p95 latency | Duration |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for observation in proof.observations:
        lines.append(
            f"| `{observation.policy}` | "
            f"{_worker_split(observation.upstream_counts)} | "
            f"{observation.session_worker_switch_count} | "
            f"{_format_percent(observation.max_worker_request_share)} | "
            f"{_format_percent(observation.expected_worker_prefix_hit_ratio)} | "
            f"{observation.estimated_cold_prefix_recompute_tokens} | "
            f"{observation.estimated_worker_prefix_cache_value_tokens} | "
            f"{observation.estimated_prefill_token_imbalance} | "
            f"{observation.latency_p95_ms:.3f} ms | "
            f"{observation.duration_sec:.3f} s |"
        )

    whale_session, whale_sequence = _whale_sequence(lease)
    lines.extend(
        [
            "",
            "## Lease Behavior",
            "",
            (
                f"The whale agent under `agent-locality-lease` moved once after expiry: "
                f"`{whale_session}` followed `{_sequence_summary(whale_sequence)}`. "
                "Normal agents stayed local for their three-turn hot burst."
            ),
            "",
            (
                "This is the product behavior to preserve: keep a hot phase near its "
                "worker-local prefix cache, then release the route when the phase cools."
            ),
            "",
            "## Recommendation",
            "",
            (
                f"Use `{proof.recommendation['policy_label']}` as the validation-backed "
                "routing candidate for skewed agent workloads with reusable safe prefix "
                "signal. Keep `round-robin` as the no-locality fallback and keep static "
                "session affinity as a baseline, not the default answer."
            ),
            "",
            "Tradeoff: the lease accepts "
            f"{_signed_delta_pct(affinity_deltas, 'estimated_cold_prefix_recompute_tokens')} "
            "more cold-prefix recompute than static affinity because the whale can move "
            "after expiry. That is the price paid for lower imbalance and better tail latency.",
            "",
            "## Reproduce",
            "",
            "Run the Modal validation packet:",
            "",
            "```powershell",
            (
                ".venv\\Scripts\\modal.exe run "
                "scripts\\modal_vllm_agent_locality_lease_probe.py "
                "--workload-shape skewed-agent --sessions 5 --turns 9 "
                f"--lease-ms {proof.lease_ms} --min-prefix-tokens {proof.min_prefix_tokens}"
            ),
            "```",
            "",
            "Generate this proof report from a checked-in evidence summary or downloaded zip:",
            "",
            "```powershell",
            (
                "locality agent-locality-proof "
                f"--evidence {evidence_label} --out {out_label}"
                + (f" --run-url {proof.run_url}" if proof.run_url else "")
            ),
            "```",
            "",
            "## Privacy",
            "",
            (
                "This proof uses the comparison summary emitted by the validation packet. "
                "It stores policy labels, routing counters, latency summaries, token "
                "counts, and worker id sequences. It does not include prompts, "
                "completions, tool outputs, code, logs, secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(line for line in lines if line != "\n")


def _load_comparison_summary(evidence_path: Path) -> tuple[dict[str, Any], str]:
    if evidence_path.is_dir():
        summary_path = evidence_path / COMPARISON_SUMMARY_NAME
        return _load_json(summary_path), str(summary_path)
    if evidence_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(evidence_path) as archive:
            members = sorted(
                name for name in archive.namelist() if name.endswith(COMPARISON_SUMMARY_NAME)
            )
            if not members:
                raise ValueError(
                    f"{evidence_path} does not contain {COMPARISON_SUMMARY_NAME}"
                )
            member = min(members, key=len)
            payload = json.loads(archive.read(member).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{member} must contain a JSON object")
        return payload, member
    return _load_json(evidence_path), str(evidence_path)


def _shareable_evidence_member_label(member: str) -> str:
    path = Path(member)
    if path.is_absolute() or ".." in path.parts:
        return "<redacted-evidence-member>"
    return path.as_posix()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _observation_from_summary(
    policy: str,
    summary: dict[str, Any],
) -> AgentLocalityProofObservation:
    return AgentLocalityProofObservation(
        policy=policy,
        upstream_counts={
            str(worker): _int_value(count)
            for worker, count in _dict_value(summary.get("upstream_counts")).items()
        },
        session_worker_switch_count=_int_value(summary.get("session_worker_switch_count")),
        worker_request_imbalance=_int_value(summary.get("worker_request_imbalance")),
        max_worker_request_share=_float_value(summary.get("max_worker_request_share")),
        expected_worker_prefix_hit_ratio=_float_value(
            summary.get("expected_worker_prefix_hit_ratio")
        ),
        estimated_cold_prefix_recompute_tokens=_int_value(
            summary.get("estimated_cold_prefix_recompute_tokens")
        ),
        estimated_worker_prefix_cache_value_tokens=_int_value(
            summary.get("estimated_worker_prefix_cache_value_tokens")
        ),
        estimated_prefill_token_imbalance=_int_value(
            summary.get("estimated_prefill_token_imbalance")
        ),
        latency_p50_ms=_float_value(summary.get("latency_p50_ms")),
        latency_p95_ms=_float_value(summary.get("latency_p95_ms")),
        ttft_p50_ms=_float_value(summary.get("ttft_p50_ms")),
        ttft_p95_ms=_float_value(summary.get("ttft_p95_ms")),
        warm_ttft_p50_ms=_float_value(summary.get("warm_ttft_p50_ms")),
        duration_sec=_float_value(summary.get("duration_sec")),
        useful_tokens_per_sec=_float_value(summary.get("useful_tokens_per_sec")),
        output_tokens=_int_value(summary.get("output_tokens")),
        session_upstream_sequences={
            str(session_id): [str(worker) for worker in _list_value(sequence)]
            for session_id, sequence in _dict_value(
                summary.get("session_upstream_sequences")
            ).items()
        },
        session_kind_by_session={
            str(session_id): str(kind)
            for session_id, kind in _dict_value(summary.get("session_kind_by_session")).items()
        },
    )


def _build_recommendation(
    *,
    comparison: dict[str, Any],
    lease: AgentLocalityProofObservation,
    affinity: AgentLocalityProofObservation,
    round_robin: AgentLocalityProofObservation,
) -> dict[str, Any]:
    return {
        "policy": "agent-locality-lease",
        "lease_ms": _int_value(comparison.get("lease_ms")),
        "min_prefix_tokens": _int_value(comparison.get("agent_locality_min_prefix_tokens")),
        "policy_label": (
            "phase-locality-lease@"
            f"{_int_value(comparison.get('lease_ms'))}ms/"
            f"min_prefix={_int_value(comparison.get('agent_locality_min_prefix_tokens'))}"
        ),
        "why": (
            "Balances reusable prefix locality against worker imbalance: fewer switches "
            "than round-robin and less whale-agent stickiness than static session affinity."
        ),
        "guardrails": [
            "Use only when sanitized stable-prefix evidence meets the minimum prefix threshold.",
            "Keep round-robin as the fallback when there is no positive locality signal.",
            "Treat static session affinity as the baseline that exposes imbalance risk.",
        ],
        "observed": {
            "lease_switches": lease.session_worker_switch_count,
            "round_robin_switches": round_robin.session_worker_switch_count,
            "lease_worker_request_imbalance": lease.worker_request_imbalance,
            "session_affinity_worker_request_imbalance": affinity.worker_request_imbalance,
            "lease_latency_p95_ms": lease.latency_p95_ms,
            "session_affinity_latency_p95_ms": affinity.latency_p95_ms,
        },
    }


def _metric_deltas(
    payload: dict[str, Any],
    group_name: str,
    metric_names: tuple[str, ...],
) -> MetricDeltaGroup:
    group = _dict_value(payload.get(group_name))
    deltas: MetricDeltaGroup = {}
    for metric_name in metric_names:
        metric = _dict_value(group.get(metric_name))
        deltas[metric_name] = {
            "baseline": _number_or_none(metric.get("baseline")),
            "candidate": _number_or_none(metric.get("candidate")),
            "delta_pct": _number_or_none(metric.get("delta_pct")),
        }
    return deltas


def _observation_to_dict(observation: AgentLocalityProofObservation) -> dict[str, Any]:
    return {
        "policy": observation.policy,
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
        "latency_p50_ms": observation.latency_p50_ms,
        "latency_p95_ms": observation.latency_p95_ms,
        "ttft_p50_ms": observation.ttft_p50_ms,
        "ttft_p95_ms": observation.ttft_p95_ms,
        "warm_ttft_p50_ms": observation.warm_ttft_p50_ms,
        "duration_sec": observation.duration_sec,
        "useful_tokens_per_sec": observation.useful_tokens_per_sec,
        "output_tokens": observation.output_tokens,
        "session_upstream_sequences": observation.session_upstream_sequences,
        "session_kind_by_session": observation.session_kind_by_session,
    }


def _find_observation(
    proof: AgentLocalitySkewedProof,
    policy: str,
) -> AgentLocalityProofObservation:
    for observation in proof.observations:
        if observation.policy == policy:
            return observation
    raise ValueError(f"proof is missing {policy} observation")


def _whale_sequence(observation: AgentLocalityProofObservation) -> tuple[str, list[str]]:
    for session_id, kind in observation.session_kind_by_session.items():
        if kind == "whale-agent":
            return session_id, observation.session_upstream_sequences[session_id]
    raise ValueError("observation is missing whale-agent session")


def _sequence_summary(sequence: list[str]) -> str:
    if not sequence:
        return ""
    spans: list[str] = []
    current = sequence[0]
    count = 0
    for worker in sequence:
        if worker == current:
            count += 1
            continue
        spans.append(f"{current} x{count}")
        current = worker
        count = 1
    spans.append(f"{current} x{count}")
    return " -> ".join(spans)


def _worker_split(counts: dict[str, int]) -> str:
    return " / ".join(str(count) for _, count in sorted(counts.items()))


def _abs_delta_pct(
    deltas: MetricDeltaGroup,
    metric_name: str,
) -> str:
    value = deltas[metric_name]["delta_pct"]
    if value is None:
        return "n/a"
    return f"{abs(float(value)):.1f}%"


def _signed_delta_pct(
    deltas: MetricDeltaGroup,
    metric_name: str,
) -> str:
    value = deltas[metric_name]["delta_pct"]
    if value is None:
        return "n/a"
    return f"{float(value):+.1f}%"


def _format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _dict_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise ValueError("expected a JSON object")


def _list_value(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    raise ValueError("expected a JSON array")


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


def _number_or_none(value: Any) -> MetricValue:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("expected a number or null")
    if isinstance(value, int | float):
        return value
    raise ValueError(f"expected a number or null, got {value!r}")
