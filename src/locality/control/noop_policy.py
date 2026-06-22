from __future__ import annotations

from locality.control.policy_base import ControlDecision, JobDescriptor, SystemState


class NoopPolicy:
    name = "noop"

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        return ControlDecision(decision="admit", reason="no-op baseline")
