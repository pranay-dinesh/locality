from __future__ import annotations

from locality.config import SyntheticExperimentConfig
from locality.experiments.synthetic_experiment import _workload_config
from locality.workloads.synthetic_torch import (
    SyntheticWorkloadConfig,
    _mixed_phase_plan,
    _stochastic_phase_plan,
    _trace_phase_plan,
)


def test_mixed_workload_config_uses_distinct_phase_durations() -> None:
    config = SyntheticExperimentConfig.model_validate(
        {
            "experiment_name": "mixed-heavy",
            "workload": {
                "mode": "mixed",
                "duration_sec": 42,
                "hot_sec": 10,
                "matmul_sec": 12,
                "memory_sec": 4,
                "cool_sec": 2,
            },
        }
    )

    workload = _workload_config(config)

    assert workload.duration_sec == 42
    assert workload.matmul_sec == 12
    assert workload.memory_sec == 4


def test_mixed_workload_config_derives_duration_from_distinct_phase_lengths() -> None:
    config = SyntheticExperimentConfig.model_validate(
        {
            "experiment_name": "mixed-heavy",
            "workload": {
                "mode": "mixed",
                "matmul_sec": 12,
                "memory_sec": 4,
                "cool_sec": 2,
                "cycles": 3,
            },
        }
    )

    workload = _workload_config(config)

    assert workload.duration_sec == 54


def test_mixed_workload_config_passes_shuffle_fields() -> None:
    config = SyntheticExperimentConfig.model_validate(
        {
            "experiment_name": "mixed-shuffled",
            "workload": {
                "mode": "mixed",
                "duration_sec": 30,
                "shuffle_phases": True,
                "phase_seed": 7,
            },
        }
    )

    workload = _workload_config(config)

    assert workload.shuffle_phases is True
    assert workload.phase_seed == 7


def test_mixed_phase_plan_can_shuffle_hot_phase_order_deterministically() -> None:
    fixed_config = SyntheticWorkloadConfig(
        mode="mixed",
        duration_sec=30,
        hot_sec=1,
        cool_sec=0.25,
        cycles=8,
    )
    shuffled_config = SyntheticWorkloadConfig(
        mode="mixed",
        duration_sec=30,
        hot_sec=1,
        cool_sec=0.25,
        cycles=8,
        shuffle_phases=True,
        phase_seed=7,
    )

    fixed_hot_modes = [
        phase["mode"] for phase in _mixed_phase_plan(fixed_config) if phase["mode"] != "idle"
    ]
    shuffled_plan = _mixed_phase_plan(shuffled_config)
    shuffled_again = _mixed_phase_plan(shuffled_config)
    shuffled_hot_modes = [phase["mode"] for phase in shuffled_plan if phase["mode"] != "idle"]

    assert shuffled_plan == shuffled_again
    assert shuffled_hot_modes != fixed_hot_modes
    assert sorted(shuffled_hot_modes) == sorted(fixed_hot_modes)


def test_stochastic_workload_config_passes_seed_and_ranges() -> None:
    config = SyntheticExperimentConfig.model_validate(
        {
            "experiment_name": "stochastic",
            "workload": {
                "mode": "stochastic",
                "duration_sec": 30,
                "matrix_size": 4096,
                "stochastic_seed": 11,
                "stochastic_matmul_probability": 0.7,
                "stochastic_idle_probability": 0.25,
                "stochastic_min_hot_sec": 1.0,
                "stochastic_max_hot_sec": 3.0,
                "stochastic_min_idle_sec": 0.1,
                "stochastic_max_idle_sec": 0.5,
                "stochastic_min_matrix_size": 2048,
                "stochastic_max_matrix_size": 4096,
            },
        }
    )

    workload = _workload_config(config)

    assert workload.mode == "stochastic"
    assert workload.stochastic_seed == 11
    assert workload.stochastic_matmul_probability == 0.7
    assert workload.stochastic_min_matrix_size == 2048
    assert workload.stochastic_max_matrix_size == 4096


def test_stochastic_phase_plan_is_seeded_and_respects_ranges() -> None:
    config = SyntheticWorkloadConfig(
        mode="stochastic",
        duration_sec=30,
        matrix_size=4096,
        stochastic_seed=11,
        stochastic_matmul_probability=0.5,
        stochastic_idle_probability=0.25,
        stochastic_min_hot_sec=1.0,
        stochastic_max_hot_sec=3.0,
        stochastic_min_idle_sec=0.1,
        stochastic_max_idle_sec=0.5,
        stochastic_min_matrix_size=2048,
        stochastic_max_matrix_size=4096,
    )

    plan = _stochastic_phase_plan(config)
    plan_again = _stochastic_phase_plan(config)
    hot_phases = [phase for phase in plan if phase["mode"] != "idle"]

    assert plan == plan_again
    assert {phase["mode"] for phase in hot_phases} == {"matmul", "memory"}
    assert all(1.0 <= phase["duration_sec"] <= 3.0 for phase in hot_phases)
    assert all(2048 <= phase["matrix_size"] <= 4096 for phase in hot_phases)


def test_trace_workload_config_derives_duration_and_passes_phases() -> None:
    config = SyntheticExperimentConfig.model_validate(
        {
            "experiment_name": "trace",
            "workload": {
                "mode": "trace",
                "matrix_size": 4096,
                "trace_phases": [
                    {"mode": "matmul", "duration_sec": 2, "matrix_size": 4096},
                    {"mode": "memory", "duration_sec": 1.5, "repeat": 2},
                    {"mode": "idle", "duration_sec": 0.5},
                ],
            },
        }
    )

    workload = _workload_config(config)

    assert workload.mode == "trace"
    assert workload.duration_sec == 5.5
    assert workload.trace_phases[1]["repeat"] == 2


def test_trace_phase_plan_expands_repeats() -> None:
    config = SyntheticWorkloadConfig(
        mode="trace",
        duration_sec=10,
        trace_phases=[
            {"mode": "matmul", "duration_sec": 2, "label": "hot"},
            {"mode": "memory", "duration_sec": 1, "label": "cool", "repeat": 2},
        ],
    )

    plan = _trace_phase_plan(config)

    assert [phase["mode"] for phase in plan] == ["matmul", "memory", "memory"]
    assert [phase["phase"] for phase in plan] == ["hot", "cool-0", "cool-1"]
