from __future__ import annotations

from locality.telemetry.mock_provider import MockTelemetryProvider


def test_mock_provider_produces_valid_gpu_sample() -> None:
    provider = MockTelemetryProvider(hostname="test-host")

    samples = list(provider.sample())

    assert provider.is_available() is True
    assert len(samples) == 1
    sample = samples[0]
    assert sample.provider == "mock"
    assert sample.hostname == "test-host"
    assert sample.gpu_uuid == "MOCK-GPU-0"
    assert sample.temperature_gpu_c is not None
    assert sample.temperature_gpu_c > 0
    assert sample.power_draw_w is not None
    assert sample.power_draw_w > 0
    assert sample.raw["mock_elapsed_sec"] >= 0
