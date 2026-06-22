from __future__ import annotations

from dataclasses import dataclass, field

from locality.control.policy_base import ControlDecision, JobDescriptor, SystemState


@dataclass(frozen=True, slots=True)
class ThermalCreditPhaseGuardConfig:
    delay_ms: int | None = None
    classes: set[str] | None = None
    phase_keys: set[str] = field(default_factory=set)
    after_classes: set[str] = field(default_factory=set)
    after_phase_keys: set[str] = field(default_factory=set)
    min_current_temp_c: float | None = None
    min_headroom_c: float | None = None
    min_total_debt_c_s: float | None = None
    min_recent_debt_c_s: float | None = None
    min_temp_change_c: float | None = None
    min_slope_c_per_sec: float | None = None


@dataclass(frozen=True, slots=True)
class ThermalCreditConfig:
    safe_temp_limit_c: float = 82.0
    default_job_cost_c: float = 2.0
    debt_penalty_coeff: float = 0.005
    min_delay_ms: int = 250
    max_delay_ms: int = 3000
    current_temp_limit_c: float | None = None
    current_temp_delay_ms: int | None = None
    current_temp_guard_classes: set[str] | None = None
    debt_guard_threshold_c_s: float | None = None
    debt_guard_delay_ms: int | None = None
    debt_guard_delay_per_c_s_ms: float | None = None
    debt_guard_max_delay_ms: int | None = None
    debt_guard_classes: set[str] | None = None
    debt_guard_window_sec: float | None = None
    debt_guard_min_current_temp_c: float | None = None
    response_guard_delay_ms: int | None = None
    response_guard_delay_by_phase_key_ms: dict[str, int] = field(default_factory=dict)
    response_guard_delay_by_class_ms: dict[str, int] = field(default_factory=dict)
    response_guard_classes: set[str] | None = None
    response_guard_temp_limit_c: float | None = None
    response_guard_min_headroom_c: float | None = None
    response_guard_min_temp_change_c: float | None = None
    response_guard_min_slope_c_per_sec: float | None = None
    response_guard_window_sec: float | None = None
    phase_guard_delay_ms: int | None = None
    phase_guard_classes: set[str] | None = None
    phase_guard_after_classes: set[str] = field(default_factory=set)
    phase_guard_min_current_temp_c: float | None = None
    phase_guard_min_headroom_c: float | None = None
    phase_guard_min_total_debt_c_s: float | None = None
    phase_guard_min_recent_debt_c_s: float | None = None
    phase_guard_min_temp_change_c: float | None = None
    phase_guard_min_slope_c_per_sec: float | None = None
    phase_guard_phase_keys: set[str] = field(default_factory=set)
    phase_guard_after_phase_keys: set[str] = field(default_factory=set)
    phase_guards: list[ThermalCreditPhaseGuardConfig] = field(default_factory=list)
    hysteresis_classes: set[str] = field(default_factory=set)
    hysteresis_release_temp_c: float | None = None
    hysteresis_release_debt_c_s: float | None = None
    hysteresis_delay_ms: int | None = None
    always_admit_classes: set[str] = field(default_factory=set)
    cooling_admit_classes: set[str] = field(default_factory=set)
    cooling_admit_temp_limit_c: float | None = None
    cooling_admit_max_slope_c_per_sec: float | None = None
    cooling_admit_after_classes: set[str] = field(default_factory=set)
    job_costs: dict[str, float] = field(default_factory=dict)


class ThermalCreditPolicy:
    name = "thermal-credit"

    def __init__(self, config: ThermalCreditConfig | None = None) -> None:
        self.config = config or ThermalCreditConfig()
        self._held_classes: set[str] = set()

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        if state.throttle_active:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.max_delay_ms,
                reason="already throttling",
            )
        hysteresis_class = self._hysteresis_class(job)
        if hysteresis_class is not None and hysteresis_class in self._held_classes:
            if self._hysteresis_release_conditions_pass(state):
                self._held_classes.remove(hysteresis_class)
            else:
                return ControlDecision(
                    decision="delay",
                    delay_ms=self.config.hysteresis_delay_ms
                    or self._debt_guard_delay_ms(state)
                    or self.config.current_temp_delay_ms
                    or self.config.min_delay_ms,
                    reason="hysteresis guard",
                    metadata={
                        "workload_class": hysteresis_class,
                        "current_temp_c": state.current_temp_c,
                        "hysteresis_release_temp_c": self.config.hysteresis_release_temp_c,
                        "debt_guard_value_c_s": self._debt_guard_value_c_s(state),
                        "hysteresis_release_debt_c_s": self.config.hysteresis_release_debt_c_s,
                    },
                )
        phase_guard = self._matching_phase_guard(state, job)
        if phase_guard is not None:
            delay_ms = phase_guard.delay_ms or self.config.max_delay_ms
            reason = "phase transition guard"
            debt_guard_active = self._debt_guard_conditions_pass(state, job)
            if debt_guard_active:
                delay_ms = max(delay_ms, self._debt_guard_delay_ms(state))
                reason = "phase transition debt guard"
            self._hold_hysteresis_class(job)
            return ControlDecision(
                decision="delay",
                delay_ms=delay_ms,
                reason=reason,
                metadata={
                    "workload_class": job.workload_class if job else None,
                    "current_temp_c": state.current_temp_c,
                    "current_temp_headroom_c": self._response_headroom_c(state),
                    "phase_guard_min_current_temp_c": (
                        phase_guard.min_current_temp_c
                    ),
                    "phase_guard_min_headroom_c": (
                        phase_guard.min_headroom_c
                    ),
                    "phase_guard_min_total_debt_c_s": (
                        phase_guard.min_total_debt_c_s
                    ),
                    "recent_thermal_debt_c_s": self._recent_debt_value_c_s(state),
                    "phase_guard_min_recent_debt_c_s": (
                        phase_guard.min_recent_debt_c_s
                    ),
                    "recent_temperature_change_c": state.metadata.get(
                        "recent_temperature_change_c"
                    ),
                    "phase_guard_min_temp_change_c": (
                        phase_guard.min_temp_change_c
                    ),
                    "recent_temperature_slope_c_per_sec": state.metadata.get(
                        "recent_temperature_slope_c_per_sec"
                    ),
                    "phase_guard_min_slope_c_per_sec": (
                        phase_guard.min_slope_c_per_sec
                    ),
                    "phase_key": job.metadata.get("phase_key") if job else None,
                    "previous_phase_class": (
                        job.metadata.get("previous_phase_class") if job else None
                    ),
                    "previous_phase_key": (
                        job.metadata.get("previous_phase_key") if job else None
                    ),
                    "phase_guard_phase_keys": sorted(phase_guard.phase_keys),
                    "phase_guard_after_classes": sorted(
                        phase_guard.after_classes
                    ),
                    "phase_guard_after_phase_keys": sorted(
                        phase_guard.after_phase_keys
                    ),
                    "thermal_debt_c_s": state.thermal_debt_c_s,
                    "debt_guard_active": debt_guard_active,
                    "debt_guard_delay_ms": self._debt_guard_delay_ms(state),
                    "debt_guard_threshold_c_s": self.config.debt_guard_threshold_c_s,
                    "debt_guard_window_sec": self.config.debt_guard_window_sec,
                    "debt_guard_min_current_temp_c": (
                        self.config.debt_guard_min_current_temp_c
                    ),
                },
            )
        if self._response_guard_conditions_pass(state, job):
            delay_ms = self._response_guard_delay_ms(job)
            reason = "thermal response guard"
            debt_guard_active = self._debt_guard_conditions_pass(state, job)
            debt_guard_value_c_s = self._debt_guard_value_c_s(state)
            if debt_guard_active:
                delay_ms = max(delay_ms, self._debt_guard_delay_ms(state))
                reason = "thermal response debt guard"
            self._hold_hysteresis_class(job)
            return ControlDecision(
                decision="delay",
                delay_ms=delay_ms,
                reason=reason,
                metadata={
                    "workload_class": job.workload_class if job else None,
                    "current_temp_c": state.current_temp_c,
                    "response_guard_temp_limit_c": self._response_guard_reference_temp_c(),
                    "response_guard_delay_ms": delay_ms,
                    "current_temp_headroom_c": self._response_headroom_c(state),
                    "response_guard_min_headroom_c": (
                        self.config.response_guard_min_headroom_c
                    ),
                    "recent_temperature_change_c": state.metadata.get(
                        "recent_temperature_change_c"
                    ),
                    "response_guard_min_temp_change_c": (
                        self.config.response_guard_min_temp_change_c
                    ),
                    "recent_temperature_slope_c_per_sec": state.metadata.get(
                        "recent_temperature_slope_c_per_sec"
                    ),
                    "response_guard_min_slope_c_per_sec": (
                        self.config.response_guard_min_slope_c_per_sec
                    ),
                    "response_guard_window_sec": self.config.response_guard_window_sec,
                    "thermal_debt_c_s": state.thermal_debt_c_s,
                    "debt_guard_value_c_s": debt_guard_value_c_s,
                    "debt_guard_active": debt_guard_active,
                    "debt_guard_delay_ms": self._debt_guard_delay_ms(state),
                    "debt_guard_threshold_c_s": self.config.debt_guard_threshold_c_s,
                    "debt_guard_window_sec": self.config.debt_guard_window_sec,
                    "debt_guard_min_current_temp_c": (
                        self.config.debt_guard_min_current_temp_c
                    ),
                },
            )
        if (
            self.config.current_temp_limit_c is not None
            and state.current_temp_c is not None
            and state.current_temp_c >= self.config.current_temp_limit_c
            and self._job_class_matches(job, self.config.current_temp_guard_classes)
        ):
            delay_ms = self.config.current_temp_delay_ms or self.config.min_delay_ms
            reason = "current temperature guard"
            debt_guard_active = self._debt_guard_conditions_pass(state, job)
            debt_guard_value_c_s = self._debt_guard_value_c_s(state)
            if debt_guard_active:
                delay_ms = max(delay_ms, self._debt_guard_delay_ms(state))
                reason = "current temperature debt guard"
            self._hold_hysteresis_class(job)
            return ControlDecision(
                decision="delay",
                delay_ms=delay_ms,
                reason=reason,
                metadata={
                    "current_temp_c": state.current_temp_c,
                    "current_temp_limit_c": self.config.current_temp_limit_c,
                    "thermal_debt_c_s": state.thermal_debt_c_s,
                    "debt_guard_value_c_s": debt_guard_value_c_s,
                    "debt_guard_active": debt_guard_active,
                    "debt_guard_delay_ms": self._debt_guard_delay_ms(state),
                    "debt_guard_threshold_c_s": self.config.debt_guard_threshold_c_s,
                    "debt_guard_window_sec": self.config.debt_guard_window_sec,
                    "debt_guard_min_current_temp_c": (
                        self.config.debt_guard_min_current_temp_c
                    ),
                },
            )
        if self._debt_guard_conditions_pass(state, job):
            self._hold_hysteresis_class(job)
            return ControlDecision(
                decision="delay",
                delay_ms=self._debt_guard_delay_ms(state),
                reason="thermal debt guard",
                metadata={
                    "current_temp_c": state.current_temp_c,
                    "thermal_debt_c_s": state.thermal_debt_c_s,
                    "debt_guard_value_c_s": self._debt_guard_value_c_s(state),
                    "debt_guard_active": True,
                    "debt_guard_delay_ms": self._debt_guard_delay_ms(state),
                    "debt_guard_threshold_c_s": self.config.debt_guard_threshold_c_s,
                    "debt_guard_window_sec": self.config.debt_guard_window_sec,
                    "debt_guard_min_current_temp_c": (
                        self.config.debt_guard_min_current_temp_c
                    ),
                },
            )
        if (
            job is not None
            and job.workload_class is not None
            and job.workload_class in self.config.always_admit_classes
        ):
            return ControlDecision(
                decision="admit",
                reason="always-admit workload class",
                metadata={"workload_class": job.workload_class},
            )
        if (
            job is not None
            and job.workload_class is not None
            and job.workload_class in self.config.cooling_admit_classes
            and self._cooling_admit_conditions_pass(state, job)
        ):
            slope_c_per_sec = state.metadata.get("temperature_slope_c_per_sec")
            return ControlDecision(
                decision="admit",
                reason="conditional cooling-class admit",
                metadata={
                    "workload_class": job.workload_class,
                    "current_temp_c": state.current_temp_c,
                    "cooling_admit_temp_limit_c": self.config.cooling_admit_temp_limit_c,
                    "temperature_slope_c_per_sec": slope_c_per_sec,
                    "cooling_admit_max_slope_c_per_sec": (
                        self.config.cooling_admit_max_slope_c_per_sec
                    ),
                    "previous_phase_class": job.metadata.get("previous_phase_class"),
                    "cooling_admit_after_classes": sorted(
                        self.config.cooling_admit_after_classes
                    ),
                },
            )
        if state.predicted_temp_c is None:
            return ControlDecision(decision="noop", reason="missing predicted temperature")

        uncertainty_c = state.uncertainty_c or 0.0
        debt_penalty_c = self.config.debt_penalty_coeff * state.thermal_debt_c_s
        credit_c = (
            self.config.safe_temp_limit_c
            - state.predicted_temp_c
            - uncertainty_c
            - debt_penalty_c
        )
        configured_job_cost = (
            self.config.job_costs.get(job.workload_class)
            if job and job.workload_class is not None
            else None
        )
        explicit_job_cost = job.metadata.get("required_credit_c") if job else None
        job_cost_c = float(
            explicit_job_cost
            if explicit_job_cost is not None
            else configured_job_cost
            if configured_job_cost is not None
            else self.config.default_job_cost_c
        )
        metadata = {
            "credit_c": credit_c,
            "job_cost_c": job_cost_c,
            "debt_penalty_c": debt_penalty_c,
        }

        if credit_c >= job_cost_c:
            return ControlDecision(
                decision="admit",
                reason="sufficient thermal credit",
                metadata=metadata,
            )
        if credit_c >= 0:
            return ControlDecision(
                decision="delay",
                delay_ms=self.config.min_delay_ms,
                reason="low thermal credit",
                metadata=metadata,
            )
        return ControlDecision(
            decision="delay",
            delay_ms=self.config.max_delay_ms,
            reason="thermal credit negative",
            metadata=metadata,
        )

    def _cooling_admit_conditions_pass(
        self,
        state: SystemState,
        job: JobDescriptor,
    ) -> bool:
        has_condition = (
            self.config.cooling_admit_temp_limit_c is not None
            or self.config.cooling_admit_max_slope_c_per_sec is not None
            or bool(self.config.cooling_admit_after_classes)
        )
        if not has_condition:
            return False
        if self.config.cooling_admit_after_classes:
            previous_phase_class = job.metadata.get("previous_phase_class")
            if previous_phase_class not in self.config.cooling_admit_after_classes:
                return False
        if self.config.cooling_admit_temp_limit_c is not None:
            if state.current_temp_c is None:
                return False
            if state.current_temp_c >= self.config.cooling_admit_temp_limit_c:
                return False
        if self.config.cooling_admit_max_slope_c_per_sec is not None:
            slope_raw = state.metadata.get("temperature_slope_c_per_sec")
            if slope_raw is None:
                return False
            if float(slope_raw) > self.config.cooling_admit_max_slope_c_per_sec:
                return False
        return True

    def _debt_guard_conditions_pass(
        self,
        state: SystemState,
        job: JobDescriptor | None,
    ) -> bool:
        if self.config.debt_guard_threshold_c_s is None:
            return False
        if self.config.debt_guard_min_current_temp_c is not None:
            if state.current_temp_c is None:
                return False
            if state.current_temp_c < self.config.debt_guard_min_current_temp_c:
                return False
        if self._debt_guard_value_c_s(state) < self.config.debt_guard_threshold_c_s:
            return False
        return self._job_class_matches(job, self.config.debt_guard_classes)

    def _debt_guard_value_c_s(self, state: SystemState) -> float:
        if self.config.debt_guard_window_sec is None:
            return state.thermal_debt_c_s
        return self._recent_debt_value_c_s(state)

    @staticmethod
    def _recent_debt_value_c_s(state: SystemState) -> float:
        recent_debt = state.metadata.get("recent_thermal_debt_c_s")
        return state.thermal_debt_c_s if recent_debt is None else float(recent_debt)

    def _debt_guard_delay_ms(self, state: SystemState) -> int:
        delay_ms = self.config.debt_guard_delay_ms or self.config.max_delay_ms
        if (
            self.config.debt_guard_delay_per_c_s_ms is not None
            and self.config.debt_guard_threshold_c_s is not None
        ):
            excess_c_s = max(
                0.0,
                self._debt_guard_value_c_s(state) - self.config.debt_guard_threshold_c_s,
            )
            delay_ms = int(
                round(delay_ms + (excess_c_s * self.config.debt_guard_delay_per_c_s_ms))
            )
        if self.config.debt_guard_max_delay_ms is not None:
            delay_ms = min(delay_ms, self.config.debt_guard_max_delay_ms)
        return delay_ms

    def _hysteresis_class(self, job: JobDescriptor | None) -> str | None:
        if not self.config.hysteresis_classes:
            return None
        if job is None or job.workload_class is None:
            return None
        if job.workload_class not in self.config.hysteresis_classes:
            return None
        if (
            self.config.hysteresis_release_temp_c is None
            and self.config.hysteresis_release_debt_c_s is None
        ):
            return None
        return job.workload_class

    def _hold_hysteresis_class(self, job: JobDescriptor | None) -> None:
        class_name = self._hysteresis_class(job)
        if class_name is not None:
            self._held_classes.add(class_name)

    def _hysteresis_release_conditions_pass(self, state: SystemState) -> bool:
        if (
            self.config.hysteresis_release_temp_c is not None
            and state.current_temp_c is not None
            and state.current_temp_c <= self.config.hysteresis_release_temp_c
        ):
            return True
        if (
            self.config.hysteresis_release_debt_c_s is not None
            and self._debt_guard_value_c_s(state) <= self.config.hysteresis_release_debt_c_s
        ):
            return True
        return False

    @staticmethod
    def _job_class_matches(
        job: JobDescriptor | None,
        classes: set[str] | None,
    ) -> bool:
        if classes is None:
            return True
        return job is not None and job.workload_class in classes

    def _response_guard_conditions_pass(
        self,
        state: SystemState,
        job: JobDescriptor | None,
    ) -> bool:
        has_condition = (
            self.config.response_guard_temp_limit_c is not None
            or self.config.response_guard_min_headroom_c is not None
            or self.config.response_guard_min_temp_change_c is not None
            or self.config.response_guard_min_slope_c_per_sec is not None
        )
        if not has_condition:
            return False
        if not self._job_class_matches(job, self.config.response_guard_classes):
            return False
        if self.config.response_guard_temp_limit_c is not None:
            if state.current_temp_c is None:
                return False
            if state.current_temp_c < self.config.response_guard_temp_limit_c:
                return False
        if self.config.response_guard_min_headroom_c is not None:
            headroom_c = self._response_headroom_c(state)
            if headroom_c is None:
                return False
            if headroom_c > self.config.response_guard_min_headroom_c:
                return False
        if self.config.response_guard_min_temp_change_c is not None:
            temp_change_raw = state.metadata.get("recent_temperature_change_c")
            if temp_change_raw is None:
                return False
            if float(temp_change_raw) < self.config.response_guard_min_temp_change_c:
                return False
        if self.config.response_guard_min_slope_c_per_sec is not None:
            slope_raw = state.metadata.get("recent_temperature_slope_c_per_sec")
            if slope_raw is None:
                return False
            if float(slope_raw) < self.config.response_guard_min_slope_c_per_sec:
                return False
        return True

    def _response_guard_delay_ms(self, job: JobDescriptor | None) -> int:
        if job is not None:
            phase_key = job.metadata.get("phase_key")
            if phase_key is not None:
                phase_delay_ms = self.config.response_guard_delay_by_phase_key_ms.get(
                    str(phase_key)
                )
                if phase_delay_ms is not None:
                    return phase_delay_ms
        if job is not None and job.workload_class is not None:
            class_delay_ms = self.config.response_guard_delay_by_class_ms.get(
                job.workload_class
            )
            if class_delay_ms is not None:
                return class_delay_ms
        return self.config.response_guard_delay_ms or self.config.max_delay_ms

    def _configured_phase_guards(self) -> list[ThermalCreditPhaseGuardConfig]:
        guards = list(self.config.phase_guards)
        if self.config.phase_guard_delay_ms is not None:
            guards.insert(
                0,
                ThermalCreditPhaseGuardConfig(
                    delay_ms=self.config.phase_guard_delay_ms,
                    classes=self.config.phase_guard_classes,
                    phase_keys=self.config.phase_guard_phase_keys,
                    after_classes=self.config.phase_guard_after_classes,
                    after_phase_keys=self.config.phase_guard_after_phase_keys,
                    min_current_temp_c=self.config.phase_guard_min_current_temp_c,
                    min_headroom_c=self.config.phase_guard_min_headroom_c,
                    min_total_debt_c_s=self.config.phase_guard_min_total_debt_c_s,
                    min_recent_debt_c_s=self.config.phase_guard_min_recent_debt_c_s,
                    min_temp_change_c=self.config.phase_guard_min_temp_change_c,
                    min_slope_c_per_sec=self.config.phase_guard_min_slope_c_per_sec,
                ),
            )
        return guards

    def _matching_phase_guard(
        self,
        state: SystemState,
        job: JobDescriptor | None,
    ) -> ThermalCreditPhaseGuardConfig | None:
        for guard in self._configured_phase_guards():
            if self._phase_guard_conditions_pass(guard, state, job):
                return guard
        return None

    def _phase_guard_conditions_pass(
        self,
        guard: ThermalCreditPhaseGuardConfig,
        state: SystemState,
        job: JobDescriptor | None,
    ) -> bool:
        if guard.delay_ms is None:
            return False
        if job is None:
            return False
        has_phase_filter = bool(
            guard.phase_keys or guard.after_classes or guard.after_phase_keys
        )
        if not has_phase_filter:
            return False
        if not self._job_class_matches(job, guard.classes):
            return False
        if guard.phase_keys:
            phase_key = job.metadata.get("phase_key")
            if phase_key not in guard.phase_keys:
                return False
        if guard.after_classes:
            previous_phase_class = job.metadata.get("previous_phase_class")
            if previous_phase_class not in guard.after_classes:
                return False
        if guard.after_phase_keys:
            previous_phase_key = job.metadata.get("previous_phase_key")
            if previous_phase_key not in guard.after_phase_keys:
                return False
        if guard.min_current_temp_c is not None:
            if state.current_temp_c is None:
                return False
            if state.current_temp_c < guard.min_current_temp_c:
                return False
        if guard.min_headroom_c is not None:
            headroom_c = self._response_headroom_c(state)
            if headroom_c is None:
                return False
            if headroom_c > guard.min_headroom_c:
                return False
        if guard.min_total_debt_c_s is not None:
            if state.thermal_debt_c_s < guard.min_total_debt_c_s:
                return False
        if guard.min_recent_debt_c_s is not None:
            if self._recent_debt_value_c_s(state) < guard.min_recent_debt_c_s:
                return False
        if guard.min_temp_change_c is not None:
            temp_change_raw = state.metadata.get("recent_temperature_change_c")
            if temp_change_raw is None:
                return False
            if float(temp_change_raw) < guard.min_temp_change_c:
                return False
        if guard.min_slope_c_per_sec is not None:
            slope_raw = state.metadata.get("recent_temperature_slope_c_per_sec")
            if slope_raw is None:
                return False
            if float(slope_raw) < guard.min_slope_c_per_sec:
                return False
        return True

    def _response_headroom_c(self, state: SystemState) -> float | None:
        headroom_raw = state.metadata.get("current_temp_headroom_c")
        if headroom_raw is not None:
            return float(headroom_raw)
        reference_temp_c = self._response_guard_reference_temp_c()
        if reference_temp_c is None or state.current_temp_c is None:
            return None
        return reference_temp_c - state.current_temp_c

    def _response_guard_reference_temp_c(self) -> float | None:
        return (
            self.config.response_guard_temp_limit_c
            if self.config.response_guard_temp_limit_c is not None
            else self.config.current_temp_limit_c
        )
