from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

DecisionKind = Literal["admit", "delay", "reduce_concurrency", "set_power_limit", "noop"]


@dataclass(frozen=True, slots=True)
class JobDescriptor:
    job_id: str | None = None
    workload_name: str | None = None
    workload_class: str | None = None
    batch_size: int | None = None
    concurrency: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SystemState:
    ts_ns: int
    gpu_uuid: str | None
    current_temp_c: float | None
    predicted_temp_c: float | None
    uncertainty_c: float | None
    throttle_active: bool
    thermal_debt_c_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ControlDecision:
    decision: DecisionKind
    delay_ms: int = 0
    target_power_limit_w: float | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ControlPolicy(Protocol):
    name: str

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        """Return an observation-only admission decision."""
