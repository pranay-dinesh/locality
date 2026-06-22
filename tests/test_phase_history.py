from __future__ import annotations

from locality.control.phase_history import PhaseHistoryTracker


def test_phase_history_tracks_previous_phase_class() -> None:
    tracker = PhaseHistoryTracker()

    first_matmul = tracker.context_for_job(
        job_id="matmul-stochastic-1-0",
        workload_class="matmul",
    )
    second_matmul = tracker.context_for_job(
        job_id="matmul-stochastic-1-1",
        workload_class="matmul",
    )
    first_memory = tracker.context_for_job(
        job_id="memory-stochastic-2-2",
        workload_class="memory",
    )

    assert first_matmul.phase_key == "matmul-stochastic-1"
    assert first_matmul.phase_job_index == 0
    assert first_matmul.previous_phase_class is None
    assert first_matmul.previous_phase_key is None
    assert second_matmul.phase_job_index == 1
    assert second_matmul.previous_phase_class is None
    assert second_matmul.previous_phase_key is None
    assert first_memory.phase_key == "memory-stochastic-2"
    assert first_memory.phase_job_index == 0
    assert first_memory.previous_phase_class == "matmul"
    assert first_memory.previous_phase_key == "matmul-stochastic-1"
