from __future__ import annotations

from scripts.benchmark_sdpa_prefill_break_even import (
    ARMS,
    SHAPES,
    break_even_requests,
    build_jobs,
)


def test_break_even_accounts_for_explicit_prewarm() -> None:
    assert (
        break_even_requests(
            prewarm_ms=300.0,
            upstream_steady_ms=1.5,
            candidate_steady_ms=0.25,
        )
        == 240
    )
    assert (
        break_even_requests(
            prewarm_ms=300.0,
            upstream_steady_ms=1.0,
            candidate_steady_ms=1.0,
        )
        is None
    )


def test_job_matrix_has_one_fresh_process_job_per_combination() -> None:
    jobs = build_jobs(starts=3, seed=20260709)

    assert len(jobs) == 3 * len(SHAPES) * len(ARMS)
    assert {
        (job.start_index, job.shape_name, job.arm) for job in jobs
    } == {
        (start_index, shape.name, arm)
        for start_index in range(3)
        for shape in SHAPES
        for arm in ARMS
    }
    assert jobs == build_jobs(starts=3, seed=20260709)
