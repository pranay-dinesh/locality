"""Small dependency-light bootstrap helpers for repeated GPU experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    low: float
    high: float
    confidence: float
    resamples: int


def hierarchical_paired_improvement_percent(
    baseline_by_start: Sequence[Sequence[float]],
    candidate_by_start: Sequence[Sequence[float]],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapInterval:
    """Bootstrap percent latency reduction across starts and paired requests.

    Independent process starts are resampled first.  Paired request indices are
    then resampled within every selected start.  Positive values mean that the
    candidate is faster.  Pairing is appropriate when both arms use the same
    deterministic request/input sequence in randomized arm order.
    """

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if len(baseline_by_start) == 0 or len(baseline_by_start) != len(candidate_by_start):
        raise ValueError("baseline and candidate need the same non-zero number of starts")

    baseline = [np.asarray(group, dtype=np.float64) for group in baseline_by_start]
    candidate = [np.asarray(group, dtype=np.float64) for group in candidate_by_start]
    for base_group, candidate_group in zip(baseline, candidate, strict=True):
        if base_group.ndim != 1 or base_group.size == 0:
            raise ValueError("every start must contain at least one baseline request")
        if candidate_group.shape != base_group.shape:
            raise ValueError("paired arms must contain the same requests per start")
        if np.any(base_group <= 0.0) or np.any(candidate_group < 0.0):
            raise ValueError("latencies must have positive baselines and non-negative candidates")

    def improvement(base_values: np.ndarray, candidate_values: np.ndarray) -> float:
        base_mean = float(np.mean(base_values))
        candidate_mean = float(np.mean(candidate_values))
        return (base_mean - candidate_mean) / base_mean * 100.0

    estimate = improvement(np.concatenate(baseline), np.concatenate(candidate))
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, dtype=np.float64)
    start_count = len(baseline)
    for sample_index in range(resamples):
        sampled_starts = rng.integers(0, start_count, size=start_count)
        base_parts: list[np.ndarray] = []
        candidate_parts: list[np.ndarray] = []
        for start_index in sampled_starts:
            group_size = baseline[start_index].size
            request_indices = rng.integers(0, group_size, size=group_size)
            base_parts.append(baseline[start_index][request_indices])
            candidate_parts.append(candidate[start_index][request_indices])
        samples[sample_index] = improvement(
            np.concatenate(base_parts), np.concatenate(candidate_parts)
        )

    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return BootstrapInterval(
        estimate=estimate,
        low=float(low),
        high=float(high),
        confidence=confidence,
        resamples=resamples,
    )

