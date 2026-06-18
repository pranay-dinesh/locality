from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PhaseContext:
    phase_key: str | None
    phase_job_index: int
    previous_phase_class: str | None
    previous_phase_key: str | None


class PhaseHistoryTracker:
    """Track lightweight workload phase context from job ids."""

    def __init__(self) -> None:
        self._current_phase_key: str | None = None
        self._current_phase_class: str | None = None
        self._previous_phase_class: str | None = None
        self._previous_phase_key: str | None = None
        self._phase_job_index = 0

    def context_for_job(self, *, job_id: str | None, workload_class: str | None) -> PhaseContext:
        phase_key = _phase_key(job_id)
        if phase_key != self._current_phase_key:
            self._previous_phase_class = self._current_phase_class
            self._previous_phase_key = self._current_phase_key
            self._current_phase_key = phase_key
            self._current_phase_class = workload_class
            self._phase_job_index = 0

        context = PhaseContext(
            phase_key=phase_key,
            phase_job_index=self._phase_job_index,
            previous_phase_class=self._previous_phase_class,
            previous_phase_key=self._previous_phase_key,
        )
        self._phase_job_index += 1
        return context


def _phase_key(job_id: str | None) -> str | None:
    if not job_id:
        return None
    return job_id.rsplit("-", 1)[0] if "-" in job_id else job_id
