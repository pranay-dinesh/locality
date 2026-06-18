from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from typing import Any


@dataclass(slots=True)
class GpuSample:
    ts_ns: int
    hostname: str
    provider: str
    gpu_index: int | None
    gpu_uuid: str | None
    gpu_name: str | None

    temperature_gpu_c: float | None
    temperature_memory_c: float | None
    temperature_hotspot_c: float | None

    power_draw_w: float | None
    power_limit_w: float | None
    energy_j: float | None

    utilization_gpu_pct: float | None
    utilization_memory_pct: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None

    graphics_clock_mhz: float | None
    sm_clock_mhz: float | None
    memory_clock_mhz: float | None
    video_clock_mhz: float | None
    pstate: str | None

    throttle_active: bool | None
    throttle_reason_gpu_idle: bool | None
    throttle_reason_app_clocks: bool | None
    throttle_reason_sw_power_cap: bool | None
    throttle_reason_hw_slowdown: bool | None
    throttle_reason_hw_thermal: bool | None
    throttle_reason_sw_thermal: bool | None
    throttle_reason_sync_boost: bool | None
    throttle_reason_hw_power_brake: bool | None

    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CpuSample:
    ts_ns: int
    hostname: str
    cpu_utilization_pct: float | None
    cpu_freq_mhz: float | None
    cpu_package_temp_c: float | None
    cpu_power_w: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WorkloadEvent:
    ts_ns: int
    event_type: str
    job_id: str | None = None
    workload_name: str | None = None
    workload_class: str | None = None
    model_id: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    batch_size: int | None = None
    concurrency: int | None = None
    latency_ms: float | None = None
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ControllerDecisionRecord:
    ts_ns: int
    policy_name: str
    decision: Literal["admit", "delay", "reduce_concurrency", "set_power_limit", "noop"]
    gpu_uuid: str | None = None
    job_id: str | None = None
    delay_ms: int | None = None
    predicted_temp_c: float | None = None
    thermal_credit_c: float | None = None
    thermal_debt_c_s: float | None = None
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
