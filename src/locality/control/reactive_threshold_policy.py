from __future__ import annotations

from dataclasses import dataclass

from locality.control.policy_base import ControlDecision, JobDescriptor, SystemState


@dataclass(frozen=True, slots=True)
class ReactiveThresholdConfig:
    temp_limit_c: float = 82.0
    delay_ms: int = 1000


class ReactiveThresholdPolicy:
    name = "reactive-threshold"

    def __init__(self, config: ReactiveThresholdConfig | None = None) -> None:
        self.config = config or ReactiveThresholdConfig()

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        if state.current_temp_c is None:
            return ControlDecision(decision="noop", reason="missing current temperature")
        if state.current_temp_c >= self.config.temp_limit_c:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.delay_ms,
                reason="temperature above reactive threshold",
            )
        return ControlDecision(decision="admit", reason="temperature below reactive threshold")
