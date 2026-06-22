from __future__ import annotations

from dataclasses import dataclass, field

from locality.control.policy_base import ControlDecision, JobDescriptor, SystemState

_SOFT_DEBT_GUARD_DEBT_SOURCES = {"total", "recent"}


@dataclass(frozen=True, slots=True)
class ThermalHeadroomMpcConfig:
    safe_temp_limit_c: float = 82.0
    default_action_temp_rise_c: float = 0.5
    action_temp_rise_by_class_c: dict[str, float] = field(default_factory=dict)
    action_temp_rise_by_phase_key_c: dict[str, float] = field(default_factory=dict)
    default_job_cost_c: float = 0.2
    job_costs: dict[str, float] = field(default_factory=dict)
    debt_penalty_coeff: float = 0.005
    min_delay_ms: int = 250
    max_delay_ms: int = 1500
    decode_value_c: float = 0.35
    unlock_prefill_value_c: float = 0.90
    nonfinal_prefill_value_c: float = 0.25
    slo_urgency_value_c: float = 0.0
    slo_urgency_wait_ms: float | None = None
    slo_urgency_classes: set[str] = field(default_factory=lambda: {"decode"})
    slo_urgency_max_recent_debt_c_s: float | None = None
    slo_urgency_max_total_debt_c_s: float | None = None
    slo_urgency_min_predicted_headroom_c: float | None = None
    slo_urgency_recent_debt_taper_c_s: float | None = None
    slo_urgency_total_debt_taper_c_s: float | None = None
    slo_urgency_headroom_taper_c: float | None = None
    debt_soft_cap_c_s: float = 45.0
    soft_debt_guard_classes: set[str] = field(default_factory=set)
    soft_debt_guard_debt_source: str = "total"
    decode_classes: set[str] = field(default_factory=lambda: {"decode"})
    unlock_prefill_classes: set[str] = field(default_factory=set)
    unlock_prefill_phase_keys: set[str] = field(default_factory=set)


class ThermalHeadroomMpcPolicy:
    name = "thermal-headroom-mpc"

    def __init__(self, config: ThermalHeadroomMpcConfig | None = None) -> None:
        self.config = config or ThermalHeadroomMpcConfig()
        self._soft_debt_guard_debt_source = _normalize_soft_debt_guard_debt_source(
            self.config.soft_debt_guard_debt_source
        )

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        if state.throttle_active:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.max_delay_ms,
                reason="mpc already throttling",
            )
        if state.current_temp_c is None:
            return ControlDecision(decision="noop", reason="missing current temperature")

        workload_class = job.workload_class if job else None
        phase_key = job.metadata.get("phase_key") if job else None
        action_temp_rise_c = self._action_temp_rise_c(workload_class, phase_key)
        phase_predicted_temp_c = state.current_temp_c + action_temp_rise_c
        predicted_temp_headroom_c = self.config.safe_temp_limit_c - phase_predicted_temp_c
        uncertainty_c = state.uncertainty_c or 0.0
        debt_penalty_c = self.config.debt_penalty_coeff * state.thermal_debt_c_s
        base_value_credit_c = self._base_value_credit_c(job)
        slo_urgency_credit_c = self._slo_urgency_credit_c(
            state,
            job,
            predicted_temp_headroom_c=predicted_temp_headroom_c,
        )
        value_credit_c = base_value_credit_c + slo_urgency_credit_c
        job_cost_c = self._job_cost_c(workload_class)
        soft_debt_guard_debt_c_s = self._soft_debt_guard_debt_c_s(state)
        action_credit_c = (
            self.config.safe_temp_limit_c
            - phase_predicted_temp_c
            - uncertainty_c
            - debt_penalty_c
            + value_credit_c
        )
        metadata = {
            "decision_model": "thermal_headroom_mpc",
            "workload_class": workload_class,
            "phase_key": phase_key,
            "previous_phase_class": (
                job.metadata.get("previous_phase_class") if job else None
            ),
            "previous_phase_key": (
                job.metadata.get("previous_phase_key") if job else None
            ),
            "current_temp_c": state.current_temp_c,
            "phase_predicted_temp_c": phase_predicted_temp_c,
            "horizon_predicted_temp_c": state.predicted_temp_c,
            "action_temp_rise_c": action_temp_rise_c,
            "action_credit_c": action_credit_c,
            "job_cost_c": job_cost_c,
            "base_value_credit_c": base_value_credit_c,
            "value_credit_c": value_credit_c,
            "slo_urgency_credit_c": slo_urgency_credit_c,
            "slo_urgency_wait_ms": self.config.slo_urgency_wait_ms,
            "slo_urgency_max_recent_debt_c_s": (
                self.config.slo_urgency_max_recent_debt_c_s
            ),
            "slo_urgency_max_total_debt_c_s": (
                self.config.slo_urgency_max_total_debt_c_s
            ),
            "slo_urgency_min_predicted_headroom_c": (
                self.config.slo_urgency_min_predicted_headroom_c
            ),
            "slo_urgency_recent_debt_taper_c_s": (
                self.config.slo_urgency_recent_debt_taper_c_s
            ),
            "slo_urgency_total_debt_taper_c_s": (
                self.config.slo_urgency_total_debt_taper_c_s
            ),
            "slo_urgency_headroom_taper_c": (
                self.config.slo_urgency_headroom_taper_c
            ),
            "slo_urgency_scale": (
                slo_urgency_credit_c / self.config.slo_urgency_value_c
                if self.config.slo_urgency_value_c > 0
                else 0.0
            ),
            "request_id": job.metadata.get("request_id") if job else None,
            "request_wait_ms": job.metadata.get("request_wait_ms") if job else None,
            "request_age_ms": job.metadata.get("request_age_ms") if job else None,
            "debt_penalty_c": debt_penalty_c,
            "thermal_debt_c_s": state.thermal_debt_c_s,
            "recent_thermal_debt_c_s": state.metadata.get("recent_thermal_debt_c_s"),
            "soft_debt_guard_debt_source": self._soft_debt_guard_debt_source,
            "soft_debt_guard_debt_c_s": soft_debt_guard_debt_c_s,
            "debt_soft_cap_c_s": self.config.debt_soft_cap_c_s,
            "predicted_temp_headroom_c": predicted_temp_headroom_c,
            "unlocks_decode": self._is_unlock_prefill(job),
        }

        if phase_predicted_temp_c > self.config.safe_temp_limit_c + uncertainty_c:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.max_delay_ms,
                reason="mpc action exceeds thermal envelope",
                metadata=metadata,
            )
        if self._soft_debt_guard(job, soft_debt_guard_debt_c_s):
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.min_delay_ms,
                reason="mpc soft debt guard",
                metadata=metadata,
            )
        if action_credit_c >= job_cost_c:
            return ControlDecision(
                decision="admit",
                reason="mpc action value fits thermal headroom",
                metadata=metadata,
            )
        if action_credit_c >= 0:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.min_delay_ms,
                reason="mpc low action credit",
                metadata=metadata,
            )
        return ControlDecision(
            decision="delay",
            delay_ms=self.config.max_delay_ms,
            reason="mpc action credit negative",
            metadata=metadata,
        )

    def _action_temp_rise_c(
        self,
        workload_class: str | None,
        phase_key: object | None,
    ) -> float:
        if phase_key is not None:
            phase_key_value = str(phase_key)
            if phase_key_value in self.config.action_temp_rise_by_phase_key_c:
                return self.config.action_temp_rise_by_phase_key_c[phase_key_value]
        if workload_class is not None:
            return self.config.action_temp_rise_by_class_c.get(
                workload_class,
                self.config.default_action_temp_rise_c,
            )
        return self.config.default_action_temp_rise_c

    def _base_value_credit_c(self, job: JobDescriptor | None) -> float:
        if self._is_decode(job):
            return self.config.decode_value_c
        if self._is_unlock_prefill(job):
            return self.config.unlock_prefill_value_c
        return self.config.nonfinal_prefill_value_c

    def _slo_urgency_credit_c(
        self,
        state: SystemState,
        job: JobDescriptor | None,
        *,
        predicted_temp_headroom_c: float,
    ) -> float:
        if job is None:
            return 0.0
        if self.config.slo_urgency_value_c <= 0:
            return 0.0
        if self.config.slo_urgency_wait_ms is None:
            return 0.0
        if not self._is_slo_urgency_class(job):
            return 0.0
        request_wait_ms = _metadata_float(
            job.metadata.get("request_wait_ms", job.metadata.get("request_age_ms"))
        )
        if request_wait_ms is None:
            return 0.0
        if request_wait_ms < self.config.slo_urgency_wait_ms:
            return 0.0
        scale = 1.0
        scale *= _upper_budget_scale(
            value=state.thermal_debt_c_s,
            maximum=self.config.slo_urgency_max_total_debt_c_s,
            taper=self.config.slo_urgency_total_debt_taper_c_s,
        )
        recent_debt_c_s = _metadata_float(state.metadata.get("recent_thermal_debt_c_s"))
        scale *= _upper_budget_scale(
            value=recent_debt_c_s,
            maximum=self.config.slo_urgency_max_recent_debt_c_s,
            taper=self.config.slo_urgency_recent_debt_taper_c_s,
        )
        scale *= _lower_budget_scale(
            value=predicted_temp_headroom_c,
            minimum=self.config.slo_urgency_min_predicted_headroom_c,
            taper=self.config.slo_urgency_headroom_taper_c,
        )
        if scale <= 0.0:
            return 0.0
        return self.config.slo_urgency_value_c * scale

    def _job_cost_c(self, workload_class: str | None) -> float:
        if workload_class is None:
            return self.config.default_job_cost_c
        return self.config.job_costs.get(workload_class, self.config.default_job_cost_c)

    def _soft_debt_guard(
        self,
        job: JobDescriptor | None,
        guard_debt_c_s: float,
    ) -> bool:
        if job is None or job.workload_class is None:
            return False
        if self._is_unlock_prefill(job):
            return False
        if job.workload_class not in self.config.soft_debt_guard_classes:
            return False
        return (
            self.config.debt_soft_cap_c_s > 0
            and guard_debt_c_s > self.config.debt_soft_cap_c_s
        )

    def _soft_debt_guard_debt_c_s(self, state: SystemState) -> float:
        if self._soft_debt_guard_debt_source == "recent":
            recent_debt = state.metadata.get("recent_thermal_debt_c_s")
            return state.thermal_debt_c_s if recent_debt is None else float(recent_debt)
        return state.thermal_debt_c_s

    def _is_decode(self, job: JobDescriptor | None) -> bool:
        if job is None:
            return False
        if job.workload_class in self.config.decode_classes:
            return True
        phase_key = job.metadata.get("phase_key")
        return phase_key is not None and "decode" in str(phase_key)

    def _is_slo_urgency_class(self, job: JobDescriptor) -> bool:
        if not self.config.slo_urgency_classes:
            return True
        if job.workload_class in self.config.slo_urgency_classes:
            return True
        phase_type = job.metadata.get("phase_type")
        if phase_type is not None and str(phase_type) in self.config.slo_urgency_classes:
            return True
        phase_key = job.metadata.get("phase_key")
        return (
            phase_key is not None
            and any(label in str(phase_key) for label in self.config.slo_urgency_classes)
        )

    def _is_unlock_prefill(self, job: JobDescriptor | None) -> bool:
        if job is None:
            return False
        if job.workload_class in self.config.unlock_prefill_classes:
            return True
        phase_key = job.metadata.get("phase_key")
        return (
            phase_key is not None
            and str(phase_key) in self.config.unlock_prefill_phase_keys
        )


def _normalize_soft_debt_guard_debt_source(source: str) -> str:
    normalized = source.lower().strip()
    if normalized not in _SOFT_DEBT_GUARD_DEBT_SOURCES:
        options = ", ".join(sorted(_SOFT_DEBT_GUARD_DEBT_SOURCES))
        raise ValueError(f"soft_debt_guard_debt_source must be one of: {options}")
    return normalized


def _metadata_float(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _upper_budget_scale(
    *,
    value: float | None,
    maximum: float | None,
    taper: float | None,
) -> float:
    if maximum is None:
        return 1.0
    if value is None or value > maximum:
        return 0.0
    if taper is None or taper <= 0:
        return 1.0
    full_credit_at = maximum - taper
    if value <= full_credit_at:
        return 1.0
    return _clamp((maximum - value) / taper)


def _lower_budget_scale(
    *,
    value: float | None,
    minimum: float | None,
    taper: float | None,
) -> float:
    if minimum is None:
        return 1.0
    if value is None or value < minimum:
        return 0.0
    if taper is None or taper <= 0:
        return 1.0
    full_credit_at = minimum + taper
    if value >= full_credit_at:
        return 1.0
    return _clamp((value - minimum) / taper)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))
