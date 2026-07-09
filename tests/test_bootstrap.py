from __future__ import annotations

import pytest

from locality.analysis.bootstrap import hierarchical_paired_improvement_percent


def test_hierarchical_bootstrap_reports_positive_paired_improvement() -> None:
    baseline = [[10.0, 11.0, 9.0], [12.0, 10.0, 11.0], [9.0, 10.0, 11.0]]
    candidate = [[8.0, 8.8, 7.2], [9.6, 8.0, 8.8], [7.2, 8.0, 8.8]]

    interval = hierarchical_paired_improvement_percent(
        baseline,
        candidate,
        resamples=2_000,
        seed=17,
    )

    assert interval.estimate == pytest.approx(20.0)
    assert interval.low > 0.0
    assert interval.high > interval.low


def test_hierarchical_bootstrap_rejects_unpaired_groups() -> None:
    with pytest.raises(ValueError, match="same requests"):
        hierarchical_paired_improvement_percent([[1.0, 2.0]], [[1.0]])

