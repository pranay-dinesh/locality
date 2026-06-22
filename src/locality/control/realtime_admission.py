from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from locality.control.phase_history import PhaseHistoryTracker
from locality.control.policy_base import ControlDecision, ControlPolicy, JobDescriptor
from locality.experiments.replay import record_decision, state_at_event
from locality.telemetry.storage import (
    connect,
    fetch_gpu_samples,
    initialize_schema,
    insert_controller_decisions,
)


@dataclass(frozen=True, slots=True)
class RealtimeAdmissionStats:
    decision_count: int
    delayed_count: int
    total_delay_ms: int


class RealtimeAdmissionController:
    """Observation-only admission delay controller for local workload experiments."""

    def __init__(
        self,
        *,
        db_path: Path,
        run_id: str,
        policy: ControlPolicy,
        config: dict[str, Any],
        policy_name_suffix: str = "live",
    ) -> None:
        self._db_path = db_path
        self._run_id = run_id
        self._policy = policy
        self._config = config
        self._policy_name = f"{policy.name}-{policy_name_suffix}"
        self._decision_count = 0
        self._delayed_count = 0
        self._total_delay_ms = 0
        self._conn = connect(self._db_path)
        self._phase_history = PhaseHistoryTracker()
        self._request_first_seen_ts_ns: dict[str, int] = {}
        initialize_schema(self._conn)

    @property
    def stats(self) -> RealtimeAdmissionStats:
        return RealtimeAdmissionStats(
            decision_count=self._decision_count,
            delayed_count=self._delayed_count,
            total_delay_ms=self._total_delay_ms,
        )

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision | None:
        event_ts_ns = time.time_ns()
        phase_context = self._phase_history.context_for_job(
            job_id=job_id,
            workload_class=workload_class,
        )
        job_metadata: dict[str, Any] = {
            "phase_key": phase_context.phase_key,
            "phase_job_index": phase_context.phase_job_index,
            "previous_phase_class": phase_context.previous_phase_class,
            "previous_phase_key": phase_context.previous_phase_key,
        }
        if metadata:
            job_metadata.update(dict(metadata))
        request_id = _request_id_from_metadata_or_job_id(job_metadata, job_id)
        request_wait_ms = _metadata_float(
            job_metadata.get("request_wait_ms", job_metadata.get("request_age_ms"))
        )
        if request_id is not None:
            first_seen_ts_ns = self._request_first_seen_ts_ns.setdefault(
                request_id,
                event_ts_ns,
            )
            if request_wait_ms is None:
                request_wait_ms = max(0.0, (event_ts_ns - first_seen_ts_ns) / 1_000_000)
            job_metadata["request_id"] = request_id
            job_metadata["request_wait_ms"] = request_wait_ms
        job = JobDescriptor(
            job_id=job_id,
            workload_name=workload_name,
            workload_class=workload_class,
            batch_size=batch_size,
            metadata=job_metadata,
        )
        samples = fetch_gpu_samples(self._conn, self._run_id)
        state = state_at_event(samples, event_ts_ns, self._config)
        decision = self._policy.decide(state, job)
        insert_controller_decisions(
            self._conn,
            self._run_id,
            [
                record_decision(
                    policy_name=self._policy_name,
                    state=state,
                    job=job,
                    decision=decision,
                )
            ],
        )
        self._conn.commit()

        self._decision_count += 1
        if decision.decision == "delay":
            self._delayed_count += 1
            self._total_delay_ms += decision.delay_ms
        return decision

    def close(self) -> None:
        self._conn.close()


def _request_id_from_metadata_or_job_id(
    metadata: Mapping[str, Any],
    job_id: str | None,
) -> str | None:
    metadata_request_id = metadata.get("request_id")
    if metadata_request_id is not None and str(metadata_request_id).strip():
        return str(metadata_request_id)
    if not job_id or "-" not in job_id:
        return None
    prefix = job_id.split("-", 1)[0]
    return prefix if prefix.lower().startswith("req") else None


def _metadata_float(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
