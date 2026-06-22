from __future__ import annotations

from locality.models.slope_predictor import predict_temperature_from_samples


def test_slope_predictor_projects_linear_temperature_rise() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 50.0},
        {"ts_ns": 10_000_000_000, "temperature_gpu_c": 60.0},
    ]

    prediction = predict_temperature_from_samples(
        samples,
        horizon_sec=10,
        history_sec=60,
        uncertainty_margin_c=2,
    )

    assert prediction is not None
    assert prediction.predicted_temp_c == 70.0
    assert prediction.uncertainty_c == 2.0
    assert prediction.slope_c_per_sec == 1.0
