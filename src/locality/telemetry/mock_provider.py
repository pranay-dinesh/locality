from __future__ import annotations

import math
import socket
import time
from typing import Sequence

from locality.telemetry.schema import GpuSample


class MockTelemetryProvider:
    """Synthetic GPU telemetry provider for GPU-free development and tests."""

    name = "mock"

    def __init__(self, gpu_count: int = 1, hostname: str | None = None) -> None:
        if gpu_count < 1:
            raise ValueError("gpu_count must be at least 1")
        self._gpu_count = gpu_count
        self._hostname = hostname or socket.gethostname()
        self._start_monotonic = time.monotonic()
        self._last_ts_ns = time.time_ns()
        self._energy_j = [0.0 for _ in range(gpu_count)]

    def is_available(self) -> bool:
        return True

    def sample(self) -> Sequence[GpuSample]:
        now_ns = time.time_ns()
        elapsed_sec = max(0.0, time.monotonic() - self._start_monotonic)
        dt_sec = max(0.0, (now_ns - self._last_ts_ns) / 1_000_000_000)
        self._last_ts_ns = now_ns

        samples: list[GpuSample] = []
        for gpu_index in range(self._gpu_count):
            phase = elapsed_sec + gpu_index * 4.0
            hot_wave = 0.5 + 0.5 * math.sin(phase / 7.0)
            burst_wave = 0.5 + 0.5 * math.sin(phase / 2.5)
            utilization_gpu_pct = min(100.0, max(0.0, 35.0 + 55.0 * hot_wave))
            utilization_memory_pct = min(100.0, max(0.0, 25.0 + 45.0 * burst_wave))
            temperature_gpu_c = 42.0 + min(24.0, elapsed_sec * 0.25) + 4.0 * hot_wave
            temperature_memory_c = temperature_gpu_c + 5.0
            temperature_hotspot_c = temperature_gpu_c + 9.0
            power_draw_w = 55.0 + utilization_gpu_pct * 1.85
            power_limit_w = 250.0
            self._energy_j[gpu_index] += power_draw_w * dt_sec
            throttle_active = temperature_gpu_c >= 82.0

            samples.append(
                GpuSample(
                    ts_ns=now_ns,
                    hostname=self._hostname,
                    provider=self.name,
                    gpu_index=gpu_index,
                    gpu_uuid=f"MOCK-GPU-{gpu_index}",
                    gpu_name="Mock GPU",
                    temperature_gpu_c=round(temperature_gpu_c, 3),
                    temperature_memory_c=round(temperature_memory_c, 3),
                    temperature_hotspot_c=round(temperature_hotspot_c, 3),
                    power_draw_w=round(power_draw_w, 3),
                    power_limit_w=power_limit_w,
                    energy_j=round(self._energy_j[gpu_index], 6),
                    utilization_gpu_pct=round(utilization_gpu_pct, 3),
                    utilization_memory_pct=round(utilization_memory_pct, 3),
                    memory_used_mb=round(512.0 + 256.0 * burst_wave, 3),
                    memory_total_mb=24_576.0,
                    graphics_clock_mhz=round(900.0 + 650.0 * hot_wave, 3),
                    sm_clock_mhz=round(850.0 + 700.0 * hot_wave, 3),
                    memory_clock_mhz=round(5_000.0 + 800.0 * burst_wave, 3),
                    video_clock_mhz=None,
                    pstate="P2" if utilization_gpu_pct > 50.0 else "P8",
                    throttle_active=throttle_active,
                    throttle_reason_gpu_idle=utilization_gpu_pct < 5.0,
                    throttle_reason_app_clocks=False,
                    throttle_reason_sw_power_cap=False,
                    throttle_reason_hw_slowdown=throttle_active,
                    throttle_reason_hw_thermal=throttle_active,
                    throttle_reason_sw_thermal=False,
                    throttle_reason_sync_boost=False,
                    throttle_reason_hw_power_brake=False,
                    raw={
                        "mock_elapsed_sec": elapsed_sec,
                        "mock_hot_wave": hot_wave,
                        "mock_burst_wave": burst_wave,
                    },
                )
            )
        return samples
