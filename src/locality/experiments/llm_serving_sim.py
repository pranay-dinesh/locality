from __future__ import annotations

import json
import math
import random
import socket
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from locality.analysis.metrics import (
    recent_temperature_change_c,
    thermal_debt_c_s,
)
from locality.analysis.report import analyze_run
from locality.config import LlmServingExperimentConfig
from locality.control.policy_base import ControlDecision, ControlPolicy, JobDescriptor, SystemState
from locality.experiments.replay import build_policy, record_decision
from locality.telemetry.schema import ControllerDecisionRecord, GpuSample, WorkloadEvent
from locality.telemetry.storage import (
    connect,
    create_run,
    finalize_run,
    initialize_schema,
    insert_controller_decisions,
    insert_gpu_samples,
    insert_workload_events,
)

NANOSECONDS_PER_SEC = 1_000_000_000
_PHASE_WINDOW_POLICY_NAMES = {"thermal-credit-window", "thermal-headroom-mpc"}


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    arrival_sec: float
    prompt_tokens: int
    output_tokens: int


@dataclass(slots=True)
class RequestRuntime:
    spec: RequestSpec
    prefill_start_sec: float | None = None
    first_token_sec: float | None = None
    completion_sec: float | None = None
    prefill_tokens_completed: int = 0
    output_tokens_completed: int = 0


@dataclass(frozen=True, slots=True)
class PhaseWorkItem:
    request_id: str
    phase_type: str
    ready_sec: float
    sequence: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    chunk_index: int = 0
    previous_phase_type: str | None = None

    @property
    def job_id(self) -> str:
        if self.phase_type == "prefill":
            return f"{self.request_id}-prefill-{self.chunk_index}"
        return f"{self.request_id}-decode-{self.chunk_index}"

    @property
    def token_count(self) -> int:
        return self.prompt_tokens if self.phase_type == "prefill" else self.output_tokens


@dataclass(frozen=True, slots=True)
class ScheduledPhase:
    item: PhaseWorkItem
    decision: ControlDecision | None
    delay_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class LlmServingPolicyResult:
    policy_name: str
    run_id: str
    report_dir: Path
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LlmServingExperimentResult:
    db_path: Path
    out_dir: Path
    policy_results: list[LlmServingPolicyResult]
    comparison: dict[str, Any]


@dataclass(slots=True)
class _ThermalModel:
    config: LlmServingExperimentConfig
    base_ns: int
    time_sec: float = 0.0
    temp_c: float = 0.0
    energy_j: float = 0.0
    last_slope_c_per_sec: float = 0.0
    samples: list[GpuSample] = field(default_factory=list)
    _next_sample_sec: float = 0.0
    _throttle_active: bool = False
    _hostname: str = field(default_factory=socket.gethostname)

    def __post_init__(self) -> None:
        self.temp_c = self.config.thermal.initial_temp_c
        self._record_sample(power_w=self.config.thermal.idle_power_w, utilization_pct=0.0)
        self._next_sample_sec = self.config.thermal.sample_interval_sec

    def advance(
        self,
        *,
        duration_sec: float,
        power_w: float,
        utilization_pct: float,
    ) -> None:
        if duration_sec <= 0:
            return

        end_sec = self.time_sec + duration_sec
        while self.time_sec < end_sec - 1e-12:
            next_sec = min(end_sec, self._next_sample_sec)
            dt_sec = max(0.0, next_sec - self.time_sec)
            self._advance_state(dt_sec=dt_sec, power_w=power_w)
            self.time_sec = next_sec
            if self.time_sec >= self._next_sample_sec - 1e-12:
                self._record_sample(power_w=power_w, utilization_pct=utilization_pct)
                self._next_sample_sec += self.config.thermal.sample_interval_sec

        if not self.samples or self.samples[-1].ts_ns != self.ts_ns:
            self._record_sample(power_w=power_w, utilization_pct=utilization_pct)

    def _advance_state(self, *, dt_sec: float, power_w: float) -> None:
        if dt_sec <= 0:
            return
        start_temp_c = self.temp_c
        self.temp_c = self.predict_temp_after(
            duration_sec=dt_sec,
            power_w=power_w,
            start_temp_c=start_temp_c,
        )
        self.last_slope_c_per_sec = (self.temp_c - start_temp_c) / dt_sec
        thermal = self.config.thermal
        if self.temp_c < thermal.ambient_temp_c:
            self.temp_c = thermal.ambient_temp_c
            self.last_slope_c_per_sec = 0.0
        self._update_throttle_state()
        self.energy_j += power_w * dt_sec

    def predict_temp_after(
        self,
        *,
        duration_sec: float,
        power_w: float,
        start_temp_c: float | None = None,
    ) -> float:
        thermal = self.config.thermal
        dt_sec = max(0.0, duration_sec)
        temp_c = self.temp_c if start_temp_c is None else start_temp_c
        if dt_sec <= 0:
            return max(thermal.ambient_temp_c, temp_c)

        active_power_w = max(0.0, power_w - thermal.idle_power_w)
        heat_c_per_sec = thermal.heat_gain_c_per_s_at_100w * (active_power_w / 100.0)
        cooling_coeff = thermal.cooling_coeff_per_sec
        if cooling_coeff <= 0:
            predicted_temp_c = temp_c + (heat_c_per_sec * dt_sec)
        else:
            steady_state_temp_c = thermal.ambient_temp_c + (
                heat_c_per_sec / cooling_coeff
            )
            predicted_temp_c = steady_state_temp_c + (
                (temp_c - steady_state_temp_c) * math.exp(-cooling_coeff * dt_sec)
            )
        return max(thermal.ambient_temp_c, predicted_temp_c)

    @property
    def ts_ns(self) -> int:
        return self.base_ns + int(round(self.time_sec * NANOSECONDS_PER_SEC))

    @property
    def throttle_active(self) -> bool:
        return self._throttle_active

    def _update_throttle_state(self) -> None:
        thermal = self.config.thermal
        if self.temp_c >= thermal.throttle_temp_c:
            self._throttle_active = True
            return

        release_temp_c = thermal.throttle_temp_c - thermal.throttle_hysteresis_c
        if self.temp_c < release_temp_c:
            self._throttle_active = False

    def _record_sample(self, *, power_w: float, utilization_pct: float) -> None:
        thermal = self.config.thermal
        self._update_throttle_state()
        throttle_active = self.throttle_active
        self.samples.append(
            GpuSample(
                ts_ns=self.ts_ns,
                hostname=self._hostname,
                provider="llm-serving-sim",
                gpu_index=0,
                gpu_uuid="GPU-llm-serving-sim",
                gpu_name="Simulated GPU",
                temperature_gpu_c=self.temp_c,
                temperature_memory_c=None,
                temperature_hotspot_c=None,
                power_draw_w=power_w,
                power_limit_w=max(thermal.prefill_power_w, thermal.decode_power_w),
                energy_j=self.energy_j,
                utilization_gpu_pct=utilization_pct,
                utilization_memory_pct=None,
                memory_used_mb=None,
                memory_total_mb=None,
                graphics_clock_mhz=None,
                sm_clock_mhz=None,
                memory_clock_mhz=None,
                video_clock_mhz=None,
                pstate=None,
                throttle_active=throttle_active,
                throttle_reason_gpu_idle=utilization_pct <= 0,
                throttle_reason_app_clocks=False,
                throttle_reason_sw_power_cap=False,
                throttle_reason_hw_slowdown=throttle_active,
                throttle_reason_hw_thermal=throttle_active,
                throttle_reason_sw_thermal=throttle_active,
                throttle_reason_sync_boost=False,
                throttle_reason_hw_power_brake=False,
                raw={
                    "simulation_time_sec": self.time_sec,
                    "thermal_slope_c_per_sec": self.last_slope_c_per_sec,
                },
            )
        )


class _NoControlPolicy:
    name = "fifo-no-control"

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        return ControlDecision(
            decision="admit",
            reason="fifo no-control baseline",
            metadata={
                "current_temp_c": state.current_temp_c,
                "workload_class": job.workload_class if job else None,
                "phase_key": job.metadata.get("phase_key") if job else None,
            },
        )


class _TemperatureAwareAdmissionPolicy:
    name = "temp-aware"

    def __init__(self, *, safe_temp_limit_c: float, delay_ms: int) -> None:
        self.safe_temp_limit_c = safe_temp_limit_c
        self.delay_ms = delay_ms

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        metadata = {
            "current_temp_c": state.current_temp_c,
            "predicted_temp_c": state.predicted_temp_c,
            "safe_temp_limit_c": self.safe_temp_limit_c,
            "workload_class": job.workload_class if job else None,
            "phase_key": job.metadata.get("phase_key") if job else None,
        }
        if state.throttle_active:
            return ControlDecision(
                decision="delay",
                delay_ms=self.delay_ms,
                reason="already throttling",
                metadata=metadata,
            )
        if state.current_temp_c is not None and state.current_temp_c >= self.safe_temp_limit_c:
            return ControlDecision(
                decision="delay",
                delay_ms=self.delay_ms,
                reason="current temperature above safe limit",
                metadata=metadata,
            )
        if state.predicted_temp_c is not None and state.predicted_temp_c >= self.safe_temp_limit_c:
            return ControlDecision(
                decision="delay",
                delay_ms=self.delay_ms,
                reason="predicted temperature above safe limit",
                metadata=metadata,
            )
        return ControlDecision(
            decision="admit",
            reason="temperature below safe limit",
            metadata=metadata,
        )


class _ThermalHeadroomMpcPolicy:
    name = "thermal-headroom-mpc"

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        return ControlDecision(
            decision="noop",
            reason="thermal-headroom MPC decisions are made by the serving scheduler",
            metadata={
                "current_temp_c": state.current_temp_c,
                "workload_class": job.workload_class if job else None,
                "phase_key": job.metadata.get("phase_key") if job else None,
            },
        )


class _PowerCapOnlyPolicy:
    def __init__(self, *, name: str = "power-cap-only") -> None:
        self.name = name

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        return ControlDecision(
            decision="noop",
            reason=f"{self.name} decisions are made by the serving scheduler",
            metadata={
                "current_temp_c": state.current_temp_c,
                "workload_class": job.workload_class if job else None,
                "phase_key": job.metadata.get("phase_key") if job else None,
            },
        )


class _LlmServingSimulator:
    def __init__(
        self,
        *,
        config: LlmServingExperimentConfig,
        policy_name: str,
        request_trace: list[RequestSpec],
        base_ns: int,
    ) -> None:
        self.config = config
        self.policy_name = _normalize_policy_name(policy_name)
        self.request_trace = request_trace
        self.base_ns = base_ns
        self.thermal_model = _ThermalModel(config=config, base_ns=base_ns)
        self.policy = _build_serving_policy(self.policy_name, config)
        self.events: list[WorkloadEvent] = []
        self.decisions: list[ControllerDecisionRecord] = []
        self.requests: dict[str, RequestRuntime] = {
            spec.request_id: RequestRuntime(spec=spec) for spec in request_trace
        }
        self.ready: list[PhaseWorkItem] = []
        self._arrival_cursor = 0
        self._sequence = 0
        self._decode_batch_sizes: list[int] = []
        self._prefill_chunk_sizes: list[int] = []
        self._mixed_batch_sizes: list[int] = []
        self._mixed_prefill_counts: list[int] = []
        self._mpc_feasible_decode_slot_count = 0
        self._mpc_decode_preserving_bypass_count = 0
        self._mpc_decode_batch_growth_count = 0
        self._mpc_decode_batch_thermal_reject_count = 0
        self._mpc_decode_batch_debt_recovery_reject_count = 0
        self._mpc_blocked_decode_power_cap_candidate_count = 0
        self._mpc_blocked_decode_power_cap_admissible_count = 0
        self._mpc_blocked_decode_power_cap_utility_reject_count = 0
        self._mpc_blocked_decode_power_cap_bypass_count = 0
        self._mpc_decode_cooling_recovery_candidate_count = 0
        self._mpc_decode_cooling_recovery_feasible_count = 0
        self._mpc_decode_cooling_recovery_utility_reject_count = 0
        self._mpc_decode_cooling_recovery_schedule_count = 0
        self._mpc_decode_cooling_recovery_batch_size_sum = 0
        self._mpc_decode_cooling_recovery_max_batch_size = 0
        self._mpc_ready_prefill_chunk_shrink_count = 0
        self._mpc_ready_prefill_chunk_growth_count = 0
        self._mpc_prefill_target_candidate_count = 0
        self._mpc_prefill_target_candidate_win_count = 0
        self._mpc_prefill_marginal_candidate_count = 0
        self._mpc_prefill_marginal_candidate_win_count = 0
        self._mpc_virtual_queue_update_count = 0
        self._mpc_vq_thermal_debt = 0.0
        self._mpc_vq_slo = 0.0
        self._mpc_vq_energy = 0.0
        self._mpc_fifo_power_cap_bypass_count = 0
        self._mpc_serving_power_cap_candidate_count = 0
        self._mpc_serving_power_cap_admissible_count = 0
        self._mpc_serving_power_cap_utility_reject_count = 0
        self._mpc_serving_power_cap_debt_reject_count = 0
        self._mpc_serving_power_cap_stall_reject_count = 0
        self._mpc_serving_power_cap_magnitude_reject_count = 0
        self._mpc_serving_power_cap_schedule_count = 0
        self._mpc_sparse_fifo_power_cap_schedule_count = 0
        self._mpc_sparse_fifo_full_speed_schedule_count = 0
        self._power_capped_phase_count = 0
        self._mpc_power_capped_phase_count = 0

    def run(self) -> dict[str, Any]:
        self._log_event(
            "workload_start",
            workload_name=self.config.experiment_name,
            workload_class="llm-serving",
            metadata={
                "policy": self.policy_name,
                "request_count": len(self.request_trace),
            },
        )

        max_time_sec = (
            self.config.request.duration_sec + self.config.request.drain_timeout_sec
        )
        while self._has_work() and self.thermal_model.time_sec <= max_time_sec:
            self._admit_arrivals()
            if not self.ready:
                next_arrival = self._next_arrival_sec()
                if next_arrival is None:
                    break
                idle_sec = max(0.0, next_arrival - self.thermal_model.time_sec)
                self._idle(idle_sec)
                self._admit_arrivals()
                continue

            scheduled = self._schedule_next_phase()
            if scheduled.delay_sec > 0:
                self._idle(scheduled.delay_sec)
                continue
            self._run_scheduled_phase(scheduled)

        self._log_event(
            "workload_end",
            workload_name=self.config.experiment_name,
            workload_class="llm-serving",
            success=True,
            metadata={
                "policy": self.policy_name,
                "completed_requests": self._completed_request_count(),
                "unfinished_requests": self._unfinished_request_count(),
            },
        )
        return self._summary()

    def _has_work(self) -> bool:
        return self._arrival_cursor < len(self.request_trace) or bool(self.ready)

    def _next_arrival_sec(self) -> float | None:
        if self._arrival_cursor >= len(self.request_trace):
            return None
        return self.request_trace[self._arrival_cursor].arrival_sec

    def _admit_arrivals(self) -> None:
        now = self.thermal_model.time_sec
        while self._arrival_cursor < len(self.request_trace):
            spec = self.request_trace[self._arrival_cursor]
            if spec.arrival_sec > now + 1e-12:
                break
            self._arrival_cursor += 1
            self._log_event(
                "request_arrival",
                job_id=spec.request_id,
                workload_name=self.config.experiment_name,
                workload_class="llm-request",
                prompt_tokens=spec.prompt_tokens,
                output_tokens=spec.output_tokens,
                metadata={"arrival_sec": spec.arrival_sec},
            )
            self._push_ready(
                PhaseWorkItem(
                    request_id=spec.request_id,
                    phase_type="prefill",
                    ready_sec=max(spec.arrival_sec, now),
                    sequence=self._next_sequence(),
                    prompt_tokens=self._next_prefill_chunk_tokens(
                        spec=spec,
                        completed_tokens=0,
                    ),
                )
            )

    def _schedule_next_phase(self) -> ScheduledPhase:
        if self.policy_name in _PHASE_WINDOW_POLICY_NAMES:
            self._refresh_ready_prefill_chunks()
        if self.policy_name == "slo-fifo":
            self.ready.sort(key=self._slo_fifo_sort_key)
        elif self.policy_name in {
            "cheapest-phase-first",
            "sarathi-like",
            "sarathi-power-cap",
        }:
            self.ready.sort(key=_cheapest_phase_sort_key)
        elif self.policy_name in _PHASE_WINDOW_POLICY_NAMES:
            self.ready.sort(key=self._decode_window_sort_key)
        else:
            self.ready.sort(key=_fifo_sort_key)
        if self.policy_name == "thermal-headroom-mpc":
            return self._schedule_thermal_headroom_mpc()
        if self.policy_name == "thermal-credit-window":
            return self._schedule_thermal_credit_window()
        if self.policy_name == "thermal-credit":
            return self._schedule_thermal_credit()
        return self._schedule_fifo_like()

    def _schedule_fifo_like(self) -> ScheduledPhase:
        item = self.ready[0]
        decision = self._decide(item)
        if decision.decision == "delay":
            return ScheduledPhase(
                item=item,
                decision=decision,
                delay_sec=max(0.0, decision.delay_ms / 1000.0),
            )
        return ScheduledPhase(item=item, decision=decision)

    def _schedule_thermal_credit(self) -> ScheduledPhase:
        fifo_item = self.ready[0]
        fifo_decision = self._decide(fifo_item)
        if fifo_decision.decision != "delay":
            return ScheduledPhase(item=fifo_item, decision=fifo_decision)

        for item in sorted(self.ready[1:], key=_thermal_credit_fallback_sort_key):
            decision = self._decide(item)
            if decision.decision != "delay":
                return ScheduledPhase(item=item, decision=decision)

        return ScheduledPhase(
            item=fifo_item,
            decision=fifo_decision,
            delay_sec=max(0.0, fifo_decision.delay_ms / 1000.0),
        )

    def _schedule_thermal_credit_window(self) -> ScheduledPhase:
        decode_items = [item for item in self.ready if item.phase_type == "decode"]
        prefill_items = [item for item in self.ready if item.phase_type == "prefill"]

        for item in sorted(decode_items, key=self._decode_batch_sort_key):
            decision = self._decide(item)
            if decision.decision != "delay":
                return ScheduledPhase(item=item, decision=decision)

        for item in sorted(prefill_items, key=self._prefill_unlock_sort_key):
            decision = self._decide(item)
            if decision.decision != "delay":
                return ScheduledPhase(item=item, decision=decision)

        fallback_item = self.ready[0]
        fallback_decision = self._decide(fallback_item)
        return ScheduledPhase(
            item=fallback_item,
            decision=fallback_decision,
            delay_sec=max(0.0, fallback_decision.delay_ms / 1000.0),
        )

    def _schedule_thermal_headroom_mpc(self) -> ScheduledPhase:
        if self.config.scheduler.thermal_headroom_mpc_score_mode == "virtual_queue":
            self._thermal_headroom_mpc_update_virtual_queues()

        sparse_fifo_schedule = self._thermal_headroom_mpc_sparse_fifo_power_cap_schedule()
        if sparse_fifo_schedule is not None:
            serving_power_cap_schedule = (
                self._thermal_headroom_mpc_serving_power_cap_candidate(
                    selected=sparse_fifo_schedule,
                    context="sparse_fifo",
                )
            )
            if serving_power_cap_schedule is not None:
                self._mpc_serving_power_cap_schedule_count += 1
                return serving_power_cap_schedule
            self._mpc_sparse_fifo_power_cap_schedule_count += 1
            if (
                sparse_fifo_schedule.decision is not None
                and sparse_fifo_schedule.decision.metadata.get(
                    "mpc_sparse_fifo_full_speed",
                )
            ):
                self._mpc_sparse_fifo_full_speed_schedule_count += 1
            return sparse_fifo_schedule

        admitted_decode: list[tuple[PhaseWorkItem, ControlDecision, float]] = []
        admitted_prefill: list[tuple[PhaseWorkItem, ControlDecision, float]] = []
        delayed: list[tuple[PhaseWorkItem, ControlDecision, float]] = []
        for item in self.ready:
            decision = self._decide(item)
            score = self._thermal_headroom_mpc_score(item, decision)
            if decision.decision == "delay":
                delayed.append((item, decision, score))
            elif item.phase_type == "decode":
                admitted_decode.append((item, decision, score))
            else:
                admitted_prefill.append((item, decision, score))

        if admitted_decode:
            fifo_bypass = self._thermal_headroom_mpc_fifo_power_cap_bypass(
                admitted_decode=admitted_decode,
            )
            if fifo_bypass is not None:
                self._mpc_fifo_power_cap_bypass_count += 1
                return fifo_bypass
            self._mpc_feasible_decode_slot_count += 1
            if admitted_prefill:
                self._mpc_decode_preserving_bypass_count += 1
            item, decision, _score = max(
                admitted_decode,
                key=self._thermal_headroom_mpc_candidate_key,
            )
            selected_schedule = ScheduledPhase(item=item, decision=decision)
            serving_power_cap_schedule = (
                self._thermal_headroom_mpc_serving_power_cap_candidate(
                    selected=selected_schedule,
                    context="admitted_decode",
                )
            )
            if serving_power_cap_schedule is not None:
                self._mpc_serving_power_cap_schedule_count += 1
                return serving_power_cap_schedule
            return selected_schedule

        if admitted_prefill:
            item, decision, score = max(
                admitted_prefill,
                key=self._thermal_headroom_mpc_candidate_key,
            )
            selected_item = item
            selected_decision = decision
            selected_score = score
            selected_is_target_candidate = False
            target_candidate = self._thermal_headroom_mpc_prefill_target_candidate(
                item=item,
                decision=decision,
                score=score,
            )
            if target_candidate is not None and (
                self._thermal_headroom_mpc_candidate_key(target_candidate)
                > self._thermal_headroom_mpc_candidate_key((item, decision, score))
            ):
                selected_item, selected_decision, selected_score = target_candidate
                selected_is_target_candidate = True

            blocked_decode_bypass = (
                self._thermal_headroom_mpc_blocked_decode_power_cap_bypass(
                    selected_prefill=(
                        selected_item,
                        selected_decision,
                        selected_score,
                    ),
                    delayed=delayed,
                )
            )
            if blocked_decode_bypass is not None:
                self._mpc_blocked_decode_power_cap_bypass_count += 1
                if blocked_decode_bypass.decision is not None:
                    self._record_decision_for_item(
                        blocked_decode_bypass.item,
                        blocked_decode_bypass.decision,
                    )
                return blocked_decode_bypass

            decode_recovery_schedule = (
                self._thermal_headroom_mpc_decode_cooling_recovery_schedule(
                    selected_prefill=(
                        selected_item,
                        selected_decision,
                        selected_score,
                    ),
                    delayed=delayed,
                )
            )
            if decode_recovery_schedule is not None:
                self._mpc_decode_cooling_recovery_schedule_count += 1
                if decode_recovery_schedule.decision is not None:
                    self._record_decision_for_item(
                        decode_recovery_schedule.item,
                        decode_recovery_schedule.decision,
                    )
                return decode_recovery_schedule

            selected_schedule = ScheduledPhase(
                item=selected_item,
                decision=selected_decision,
            )
            serving_power_cap_schedule = (
                self._thermal_headroom_mpc_serving_power_cap_candidate(
                    selected=selected_schedule,
                    context="admitted_prefill",
                )
            )
            if serving_power_cap_schedule is not None:
                self._mpc_serving_power_cap_schedule_count += 1
                return serving_power_cap_schedule

            if selected_is_target_candidate:
                self._replace_ready_item(item, selected_item)
                if selected_decision.metadata.get("mpc_prefill_marginal_candidate"):
                    self._mpc_prefill_marginal_candidate_win_count += 1
                else:
                    self._mpc_prefill_target_candidate_win_count += 1
                if selected_item.prompt_tokens > item.prompt_tokens:
                    self._mpc_ready_prefill_chunk_growth_count += 1
                else:
                    self._mpc_ready_prefill_chunk_shrink_count += 1
                self._record_decision_for_item(selected_item, selected_decision)
                return selected_schedule
            return selected_schedule

        if not delayed:
            fallback_item = self.ready[0]
            fallback_decision = self._decide(fallback_item)
            return ScheduledPhase(item=fallback_item, decision=fallback_decision)

        item, decision, _score = max(
            delayed,
            key=self._thermal_headroom_mpc_delayed_candidate_key,
        )
        return ScheduledPhase(
            item=item,
            decision=decision,
            delay_sec=max(0.0, decision.delay_ms / 1000.0),
        )

    def _thermal_headroom_mpc_serving_power_cap_candidate(
        self,
        *,
        selected: ScheduledPhase,
        context: str,
    ) -> ScheduledPhase | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_serving_power_cap_candidate:
            return None
        if (
            scheduler.thermal_headroom_mpc_serving_power_cap_max_schedules > 0
            and self._mpc_serving_power_cap_schedule_count
            >= scheduler.thermal_headroom_mpc_serving_power_cap_max_schedules
        ):
            return None
        if not self.ready:
            return None

        candidate_item = min(self.ready, key=_cheapest_phase_sort_key)
        candidate_decision = self._decide_power_cap_only(candidate_item, record=False)
        self._mpc_serving_power_cap_candidate_count += 1
        if candidate_decision.decision != "admit":
            return None

        selected_decision = selected.decision
        if (
            candidate_item == selected.item
            and selected_decision is not None
            and selected_decision.decision == "admit"
            and self._decision_uses_power_cap(candidate_decision)
            == self._decision_uses_power_cap(selected_decision)
        ):
            return None

        self._mpc_serving_power_cap_admissible_count += 1
        stall_terms = self._thermal_headroom_mpc_serving_power_cap_stall_terms(
            candidate_item=candidate_item,
            selected=selected,
        )
        if (
            scheduler.thermal_headroom_mpc_serving_power_cap_stall_gate
            and not stall_terms["passes"]
        ):
            self._mpc_serving_power_cap_stall_reject_count += 1
            if stall_terms["base_passes"]:
                self._mpc_serving_power_cap_magnitude_reject_count += 1
            return None
        (
            candidate_utility_per_debt,
            candidate_utility,
            candidate_debt_cost,
        ) = self._thermal_headroom_mpc_utility_per_debt(
            candidate_item,
            candidate_decision,
        )
        selected_utility_per_debt = 0.0
        selected_utility = 0.0
        selected_debt_cost = 0.0
        if selected_decision is not None and selected_decision.decision == "admit":
            (
                selected_utility_per_debt,
                selected_utility,
                selected_debt_cost,
            ) = self._thermal_headroom_mpc_utility_per_debt(
                selected.item,
                selected_decision,
            )

        extra_debt_c_s = max(0.0, candidate_debt_cost - selected_debt_cost)
        max_extra_debt_c_s = (
            scheduler.thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s
        )
        if extra_debt_c_s > max_extra_debt_c_s:
            self._mpc_serving_power_cap_debt_reject_count += 1
            return None

        min_utility_ratio = (
            scheduler.thermal_headroom_mpc_serving_power_cap_min_utility_ratio
        )
        if (
            min_utility_ratio > 0
            and selected_utility_per_debt > 0
            and candidate_utility_per_debt
            < selected_utility_per_debt * min_utility_ratio
        ):
            self._mpc_serving_power_cap_utility_reject_count += 1
            return None

        candidate_decision.metadata["mpc_serving_power_cap_candidate"] = True
        candidate_decision.metadata["mpc_serving_power_cap_context"] = context
        candidate_decision.metadata["mpc_serving_power_cap_selected"] = True
        candidate_decision.metadata["mpc_serving_power_cap_selected_job_id"] = (
            selected.item.job_id
        )
        candidate_decision.metadata["mpc_serving_power_cap_candidate_utility"] = (
            candidate_utility
        )
        candidate_decision.metadata[
            "mpc_serving_power_cap_candidate_utility_per_debt"
        ] = candidate_utility_per_debt
        candidate_decision.metadata["mpc_serving_power_cap_candidate_debt_cost_c_s"] = (
            candidate_debt_cost
        )
        candidate_decision.metadata["mpc_serving_power_cap_selected_utility"] = (
            selected_utility
        )
        candidate_decision.metadata[
            "mpc_serving_power_cap_selected_utility_per_debt"
        ] = selected_utility_per_debt
        candidate_decision.metadata["mpc_serving_power_cap_selected_debt_cost_c_s"] = (
            selected_debt_cost
        )
        candidate_decision.metadata["mpc_serving_power_cap_extra_debt_c_s"] = (
            extra_debt_c_s
        )
        candidate_decision.metadata["mpc_serving_power_cap_max_extra_debt_c_s"] = (
            max_extra_debt_c_s
        )
        candidate_decision.metadata["mpc_serving_power_cap_min_utility_ratio"] = (
            min_utility_ratio
        )
        candidate_decision.metadata["mpc_serving_power_cap_stall_gate"] = (
            scheduler.thermal_headroom_mpc_serving_power_cap_stall_gate
        )
        candidate_decision.metadata["mpc_serving_power_cap_stall_passes"] = (
            stall_terms["passes"]
        )
        candidate_decision.metadata["mpc_serving_power_cap_stall_base_passes"] = (
            stall_terms["base_passes"]
        )
        candidate_decision.metadata["mpc_serving_power_cap_prevents_decode_stall"] = (
            stall_terms["prevents_decode_stall"]
        )
        candidate_decision.metadata[
            "mpc_serving_power_cap_candidate_decode_deadline_pressure"
        ] = stall_terms["candidate_decode_deadline_pressure"]
        candidate_decision.metadata[
            "mpc_serving_power_cap_min_decode_deadline_pressure"
        ] = scheduler.thermal_headroom_mpc_serving_power_cap_min_decode_deadline_pressure
        candidate_decision.metadata[
            "mpc_serving_power_cap_selected_duration_sec"
        ] = stall_terms["selected_duration_sec"]
        candidate_decision.metadata[
            "mpc_serving_power_cap_min_selected_duration_sec"
        ] = scheduler.thermal_headroom_mpc_serving_power_cap_min_selected_duration_sec
        candidate_decision.metadata["mpc_serving_power_cap_ready_decode_count"] = (
            stall_terms["ready_decode_count"]
        )
        candidate_decision.metadata[
            "mpc_serving_power_cap_avoided_decode_tokens"
        ] = stall_terms["avoided_decode_tokens"]
        candidate_decision.metadata[
            "mpc_serving_power_cap_min_avoided_decode_tokens"
        ] = scheduler.thermal_headroom_mpc_serving_power_cap_min_avoided_decode_tokens
        candidate_decision.metadata[
            "mpc_serving_power_cap_selected_slack_consumed_sec"
        ] = stall_terms["selected_slack_consumed_sec"]
        candidate_decision.metadata[
            "mpc_serving_power_cap_min_avoided_slack_sec"
        ] = scheduler.thermal_headroom_mpc_serving_power_cap_min_avoided_slack_sec
        candidate_decision.metadata[
            "mpc_serving_power_cap_avoided_stall_score"
        ] = stall_terms["avoided_stall_score"]
        self._record_decision_for_item(candidate_item, candidate_decision)
        return ScheduledPhase(item=candidate_item, decision=candidate_decision)

    def _thermal_headroom_mpc_serving_power_cap_stall_terms(
        self,
        *,
        candidate_item: PhaseWorkItem,
        selected: ScheduledPhase,
    ) -> dict[str, float | bool]:
        scheduler = self.config.scheduler
        candidate_decode_deadline_pressure = (
            self._thermal_headroom_mpc_deadline_pressure(candidate_item)
            if candidate_item.phase_type == "decode"
            else 0.0
        )
        selected_duration_sec = (
            self._scheduled_phase_duration_sec(selected)
            if selected.decision is not None
            else 0.0
        )
        ready_decode_count = self._ready_decode_count()
        prevents_decode_stall = (
            candidate_item.phase_type == "decode"
            and selected.item.phase_type != "decode"
            and ready_decode_count > 0
        )
        avoided_decode_tokens = 0.0
        selected_slack_consumed_sec = 0.0
        if prevents_decode_stall and selected_duration_sec > 0:
            thermal = self.config.thermal
            candidate_chunk_tokens = float(
                candidate_item.output_tokens
                or self._remaining_decode_tokens(candidate_item)
            )
            selected_capacity_tokens = (
                selected_duration_sec * thermal.decode_tokens_per_sec
            )
            avoided_decode_tokens = min(
                max(0.0, candidate_chunk_tokens),
                max(0.0, selected_capacity_tokens),
            )
            selected_slack_consumed_sec = min(
                selected_duration_sec,
                max(0.0, self._slo_slack_sec(candidate_item.request_id)),
            )
        avoided_stall_score = (
            avoided_decode_tokens * (1.0 + candidate_decode_deadline_pressure)
        ) + (
            selected_slack_consumed_sec * self.config.thermal.decode_tokens_per_sec
        )
        base_passes = (
            prevents_decode_stall
            and candidate_decode_deadline_pressure
            >= scheduler.thermal_headroom_mpc_serving_power_cap_min_decode_deadline_pressure
            and selected_duration_sec
            >= scheduler.thermal_headroom_mpc_serving_power_cap_min_selected_duration_sec
        )
        passes = (
            base_passes
            and avoided_decode_tokens
            >= scheduler.thermal_headroom_mpc_serving_power_cap_min_avoided_decode_tokens
            and selected_slack_consumed_sec
            >= scheduler.thermal_headroom_mpc_serving_power_cap_min_avoided_slack_sec
        )
        return {
            "passes": passes,
            "base_passes": base_passes,
            "prevents_decode_stall": prevents_decode_stall,
            "candidate_decode_deadline_pressure": candidate_decode_deadline_pressure,
            "selected_duration_sec": selected_duration_sec,
            "ready_decode_count": float(ready_decode_count),
            "avoided_decode_tokens": avoided_decode_tokens,
            "selected_slack_consumed_sec": selected_slack_consumed_sec,
            "avoided_stall_score": avoided_stall_score,
        }

    def _scheduled_phase_duration_sec(self, scheduled: ScheduledPhase) -> float:
        decision = scheduled.decision
        if decision is not None and self._decision_uses_power_cap(decision):
            return _metadata_float(
                decision.metadata,
                "power_capped_duration_sec",
                fallback=self._phase_duration_sec(scheduled.item),
            )
        return self._phase_duration_sec(scheduled.item)

    def _thermal_headroom_mpc_fifo_power_cap_bypass(
        self,
        *,
        admitted_decode: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> ScheduledPhase | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_fifo_power_cap_bypass:
            return None
        if (
            scheduler.thermal_headroom_mpc_fifo_power_cap_max_bypasses > 0
            and self._mpc_fifo_power_cap_bypass_count
            >= scheduler.thermal_headroom_mpc_fifo_power_cap_max_bypasses
        ):
            return None
        if not admitted_decode or not self.ready:
            return None

        fifo_item = min(self.ready, key=_fifo_sort_key)
        if fifo_item.phase_type != "prefill":
            return None

        ready_decode_count = self._ready_decode_count()
        if (
            scheduler.thermal_headroom_mpc_fifo_power_cap_max_ready_decodes > 0
            and ready_decode_count
            > scheduler.thermal_headroom_mpc_fifo_power_cap_max_ready_decodes
        ):
            return None

        deadline_pressure = self._thermal_headroom_mpc_deadline_pressure(fifo_item)
        if (
            deadline_pressure
            < scheduler.thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure
        ):
            return None

        best_decode_pressure = max(
            self._thermal_headroom_mpc_deadline_pressure(item)
            for item, _decision, _score in admitted_decode
        )
        max_decode_deadline_pressure = (
            scheduler.thermal_headroom_mpc_fifo_power_cap_max_decode_deadline_pressure
        )
        if (
            max_decode_deadline_pressure > 0
            and best_decode_pressure > max_decode_deadline_pressure
        ):
            return None

        decision = self._decide_power_cap_only(fifo_item)
        if decision.decision != "admit" or not self._decision_uses_power_cap(decision):
            return None

        (
            bypass_utility_per_debt,
            bypass_utility,
            bypass_debt_cost,
        ) = self._thermal_headroom_mpc_utility_per_debt(
            fifo_item,
            decision,
        )
        best_decode_item, best_decode_decision, _best_decode_score = max(
            admitted_decode,
            key=lambda candidate: self._thermal_headroom_mpc_utility_per_debt(
                candidate[0],
                candidate[1],
            )[0],
        )
        (
            best_decode_utility_per_debt,
            best_decode_utility,
            best_decode_debt_cost,
        ) = self._thermal_headroom_mpc_utility_per_debt(
            best_decode_item,
            best_decode_decision,
        )
        min_utility_ratio = (
            scheduler.thermal_headroom_mpc_fifo_power_cap_min_utility_ratio
        )
        if (
            min_utility_ratio > 0
            and bypass_utility_per_debt
            < best_decode_utility_per_debt * min_utility_ratio
        ):
            return None

        decision.metadata["mpc_fifo_power_cap_bypass"] = True
        decision.metadata["mpc_fifo_power_cap_deadline_pressure"] = deadline_pressure
        decision.metadata["mpc_fifo_power_cap_utility_per_debt"] = (
            bypass_utility_per_debt
        )
        decision.metadata["mpc_fifo_power_cap_utility"] = bypass_utility
        decision.metadata["mpc_fifo_power_cap_debt_cost_c_s"] = bypass_debt_cost
        decision.metadata["mpc_fifo_power_cap_best_decode_utility_per_debt"] = (
            best_decode_utility_per_debt
        )
        decision.metadata["mpc_fifo_power_cap_best_decode_utility"] = (
            best_decode_utility
        )
        decision.metadata["mpc_fifo_power_cap_best_decode_debt_cost_c_s"] = (
            best_decode_debt_cost
        )
        decision.metadata["mpc_fifo_power_cap_min_utility_ratio"] = min_utility_ratio
        decision.metadata["mpc_fifo_power_cap_best_decode_deadline_pressure"] = (
            best_decode_pressure
        )
        decision.metadata["mpc_fifo_power_cap_max_decode_deadline_pressure"] = (
            max_decode_deadline_pressure
        )
        decision.metadata["mpc_fifo_power_cap_ready_decode_count"] = ready_decode_count
        decision.metadata["mpc_fifo_power_cap_max_ready_decodes"] = (
            scheduler.thermal_headroom_mpc_fifo_power_cap_max_ready_decodes
        )
        return ScheduledPhase(item=fifo_item, decision=decision)

    def _thermal_headroom_mpc_blocked_decode_power_cap_bypass(
        self,
        *,
        selected_prefill: tuple[PhaseWorkItem, ControlDecision, float],
        delayed: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> ScheduledPhase | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_blocked_decode_power_cap_bypass:
            return None
        if (
            scheduler.thermal_headroom_mpc_blocked_decode_power_cap_max_bypasses > 0
            and self._mpc_blocked_decode_power_cap_bypass_count
            >= scheduler.thermal_headroom_mpc_blocked_decode_power_cap_max_bypasses
        ):
            return None

        delayed_decodes = [
            (item, decision, score)
            for item, decision, score in delayed
            if item.phase_type == "decode"
        ]
        if not delayed_decodes:
            return None
        self._mpc_blocked_decode_power_cap_candidate_count += len(delayed_decodes)

        prefill_item, prefill_decision, prefill_score = selected_prefill
        (
            prefill_utility_per_debt,
            prefill_utility,
            prefill_debt_cost,
        ) = self._thermal_headroom_mpc_utility_per_debt(
            prefill_item,
            prefill_decision,
        )
        best_decode: tuple[
            PhaseWorkItem,
            ControlDecision,
            float,
            float,
            float,
            float,
            str,
        ] | None = None
        for item, delayed_decision, _score in delayed_decodes:
            power_cap_decision = self._decide_power_cap_only(item, record=False)
            if power_cap_decision.decision != "admit":
                continue
            self._mpc_blocked_decode_power_cap_admissible_count += 1
            (
                decode_utility_per_debt,
                decode_utility,
                decode_debt_cost,
            ) = self._thermal_headroom_mpc_utility_per_debt(
                item,
                power_cap_decision,
            )
            candidate = (
                item,
                power_cap_decision,
                decode_utility_per_debt,
                decode_utility,
                decode_debt_cost,
                self._thermal_headroom_mpc_deadline_pressure(item),
                delayed_decision.reason,
            )
            if best_decode is None or candidate[2:6] > best_decode[2:6]:
                best_decode = candidate

        if best_decode is None:
            return None

        (
            decode_item,
            decode_decision,
            decode_utility_per_debt,
            decode_utility,
            decode_debt_cost,
            decode_deadline_pressure,
            delayed_reason,
        ) = best_decode
        min_ratio = (
            scheduler.thermal_headroom_mpc_blocked_decode_power_cap_min_utility_ratio
        )
        if decode_utility_per_debt < prefill_utility_per_debt * min_ratio:
            self._mpc_blocked_decode_power_cap_utility_reject_count += 1
            return None

        decode_decision.metadata["mpc_blocked_decode_power_cap_bypass"] = True
        decode_decision.metadata["mpc_blocked_decode_original_delay_reason"] = (
            delayed_reason
        )
        decode_decision.metadata["mpc_blocked_decode_utility_per_debt"] = (
            decode_utility_per_debt
        )
        decode_decision.metadata["mpc_blocked_decode_utility"] = decode_utility
        decode_decision.metadata["mpc_blocked_decode_debt_cost"] = decode_debt_cost
        decode_decision.metadata["mpc_blocked_decode_deadline_pressure"] = (
            decode_deadline_pressure
        )
        decode_decision.metadata["mpc_blocked_decode_selected_prefill_job_id"] = (
            prefill_item.job_id
        )
        decode_decision.metadata["mpc_blocked_decode_selected_prefill_score"] = (
            prefill_score
        )
        decode_decision.metadata["mpc_blocked_decode_prefill_utility_per_debt"] = (
            prefill_utility_per_debt
        )
        decode_decision.metadata["mpc_blocked_decode_prefill_utility"] = (
            prefill_utility
        )
        decode_decision.metadata["mpc_blocked_decode_prefill_debt_cost"] = (
            prefill_debt_cost
        )
        decode_decision.metadata["mpc_blocked_decode_min_utility_ratio"] = min_ratio
        return ScheduledPhase(item=decode_item, decision=decode_decision)

    def _thermal_headroom_mpc_decode_cooling_recovery_schedule(
        self,
        *,
        selected_prefill: tuple[PhaseWorkItem, ControlDecision, float],
        delayed: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> ScheduledPhase | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_decode_cooling_recovery:
            return None
        max_delay_ms = scheduler.thermal_headroom_mpc_decode_cooling_recovery_max_delay_ms
        if max_delay_ms <= 0:
            return None
        if (
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_max_schedules > 0
            and self._mpc_decode_cooling_recovery_schedule_count
            >= scheduler.thermal_headroom_mpc_decode_cooling_recovery_max_schedules
        ):
            return None

        delayed_decodes = [
            (item, decision, score)
            for item, decision, score in delayed
            if item.phase_type == "decode"
        ]
        if not delayed_decodes:
            return None
        self._mpc_decode_cooling_recovery_candidate_count += len(delayed_decodes)

        prefill_item, prefill_decision, prefill_score = selected_prefill
        prefill_utility_per_debt, prefill_utility, prefill_debt_cost = (
            self._thermal_headroom_mpc_utility_per_debt(
                prefill_item,
                prefill_decision,
            )
        )
        best_recovery: tuple[
            PhaseWorkItem,
            ControlDecision,
            float,
            float,
            float,
            float,
            str,
        ] | None = None
        for item, delayed_decision, _score in delayed_decodes:
            plan = self._thermal_headroom_mpc_decode_cooling_recovery_plan(
                item,
                delayed_decodes=delayed_decodes,
            )
            if plan is None:
                continue
            self._mpc_decode_cooling_recovery_feasible_count += 1
            decision = ControlDecision(
                decision="delay",
                delay_ms=int(round(plan["delay_sec"] * 1000.0)),
                reason="mpc cooling recovery for blocked decode",
                metadata={
                    "decision_model": "thermal_headroom_mpc",
                    "phase_key": "decode",
                    "workload_class": "decode",
                    "request_id": item.request_id,
                    "token_count": item.token_count,
                    "current_temp_c": self.thermal_model.temp_c,
                    "mpc_decode_cooling_recovery": True,
                    "mpc_decode_cooling_recovery_delay_sec": plan["delay_sec"],
                    "mpc_decode_cooling_recovery_future_power_w": plan["power_w"],
                    "mpc_decode_cooling_recovery_batch_planning": bool(
                        plan["batch_planning"]
                    ),
                    "mpc_decode_cooling_recovery_batch_size": plan["batch_size"],
                    "mpc_decode_cooling_recovery_batch_tokens": plan["batch_tokens"],
                    "mpc_decode_cooling_recovery_future_duration_sec": plan[
                        "duration_sec"
                    ],
                    "mpc_decode_cooling_recovery_future_speed_scale": plan[
                        "speed_scale"
                    ],
                    "mpc_decode_cooling_recovery_start_temp_c": plan[
                        "start_temp_c"
                    ],
                    "mpc_decode_cooling_recovery_predicted_temp_c": plan[
                        "predicted_temp_c"
                    ],
                    "mpc_decode_cooling_recovery_effective_predicted_temp_c": plan[
                        "effective_predicted_temp_c"
                    ],
                    "mpc_decode_cooling_recovery_safe_limit_c": plan[
                        "safe_limit_c"
                    ],
                    "mpc_decode_cooling_recovery_predicted_debt_growth_c_s": plan[
                        "predicted_debt_growth_c_s"
                    ],
                    "mpc_decode_cooling_recovery_delay_cost_c_s": plan[
                        "delay_cost_c_s"
                    ],
                    "mpc_decode_cooling_recovery_utility_per_cost": plan[
                        "utility_per_cost"
                    ],
                    "mpc_decode_cooling_recovery_utility": plan["utility"],
                    "mpc_decode_cooling_recovery_cost_c_s": plan["cost_c_s"],
                    "mpc_decode_cooling_recovery_power_capped_execution": bool(
                        plan["power_capped_execution"]
                    ),
                    "mpc_decode_cooling_recovery_original_delay_reason": (
                        delayed_decision.reason
                    ),
                },
            )
            candidate = (
                item,
                decision,
                plan["utility_per_cost"],
                plan["utility"],
                plan["cost_c_s"],
                self._thermal_headroom_mpc_deadline_pressure(item),
                delayed_decision.reason,
            )
            if best_recovery is None or candidate[2:6] > best_recovery[2:6]:
                best_recovery = candidate

        if best_recovery is None:
            return None

        (
            decode_item,
            recovery_decision,
            recovery_utility_per_cost,
            recovery_utility,
            recovery_cost_c_s,
            _decode_deadline_pressure,
            _delayed_reason,
        ) = best_recovery
        min_ratio = (
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_min_utility_ratio
        )
        if recovery_utility_per_cost < prefill_utility_per_debt * min_ratio:
            self._mpc_decode_cooling_recovery_utility_reject_count += 1
            return None

        recovery_batch_size = int(
            round(
                float(
                    recovery_decision.metadata[
                        "mpc_decode_cooling_recovery_batch_size"
                    ]
                )
            )
        )
        self._mpc_decode_cooling_recovery_batch_size_sum += recovery_batch_size
        self._mpc_decode_cooling_recovery_max_batch_size = max(
            self._mpc_decode_cooling_recovery_max_batch_size,
            recovery_batch_size,
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_selected"] = True
        recovery_decision.metadata["mpc_decode_cooling_recovery_selected_prefill_job_id"] = (
            prefill_item.job_id
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_selected_prefill_score"] = (
            prefill_score
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_prefill_utility_per_debt"] = (
            prefill_utility_per_debt
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_prefill_utility"] = (
            prefill_utility
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_prefill_debt_cost"] = (
            prefill_debt_cost
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_min_utility_ratio"] = (
            min_ratio
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_selected_utility"] = (
            recovery_utility
        )
        recovery_decision.metadata["mpc_decode_cooling_recovery_selected_cost_c_s"] = (
            recovery_cost_c_s
        )
        return ScheduledPhase(
            item=decode_item,
            decision=recovery_decision,
            delay_sec=max(0.0, recovery_decision.delay_ms / 1000.0),
        )

    def _thermal_headroom_mpc_decode_cooling_recovery_plan(
        self,
        item: PhaseWorkItem,
        *,
        delayed_decodes: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> dict[str, float] | None:
        scheduler = self.config.scheduler
        max_delay_sec = (
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_max_delay_ms
            / 1000.0
        )
        step_sec = (
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_step_ms / 1000.0
        )
        if max_delay_sec <= 0 or step_sec <= 0:
            return None

        step_count = max(1, math.ceil(max_delay_sec / step_sec))
        for step_index in range(1, step_count + 1):
            delay_sec = min(max_delay_sec, step_index * step_sec)
            plan = self._thermal_headroom_mpc_decode_plan_after_idle(
                item=item,
                delayed_decodes=delayed_decodes,
                delay_sec=delay_sec,
            )
            if plan is None:
                continue
            slack_sec = self._slo_slack_sec(item.request_id)
            if slack_sec <= delay_sec + plan["duration_sec"]:
                continue
            return plan
        return None

    def _thermal_headroom_mpc_decode_plan_after_idle(
        self,
        *,
        item: PhaseWorkItem,
        delayed_decodes: list[tuple[PhaseWorkItem, ControlDecision, float]],
        delay_sec: float,
    ) -> dict[str, float] | None:
        thermal = self.config.thermal
        scheduler = self.config.scheduler
        state = self._system_state()
        _temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        start_temp_c = self.thermal_model.predict_temp_after(
            duration_sec=delay_sec,
            power_w=thermal.idle_power_w,
        )
        safe_limit_c = thermal.safe_temp_limit_c + (state.uncertainty_c or 0.0)
        full_power_w = self._phase_power_w(item)
        idle_power_w = thermal.idle_power_w
        batch_items = self._thermal_headroom_mpc_decode_cooling_recovery_batch_items(
            item=item,
            delayed_decodes=delayed_decodes,
        )
        if not batch_items:
            return None
        batch_size = len(batch_items)
        batch_tokens = sum(batch_item.output_tokens for batch_item in batch_items)
        batch_planning = float(
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_batch_planning
        )
        full_execution_power_w = (
            self._decode_batch_power_w(batch_size)
            if scheduler.thermal_headroom_mpc_decode_cooling_recovery_batch_planning
            else full_power_w
        )
        active_power_w = full_execution_power_w - idle_power_w
        if active_power_w <= 0:
            return None

        def projection(power_w: float) -> dict[str, float]:
            if scheduler.thermal_headroom_mpc_decode_cooling_recovery_batch_planning:
                duration_sec = self._decode_batch_duration_sec(batch_items)
                speed_scale = 1.0
            else:
                duration_sec, speed_scale = self._phase_duration_sec_at_power(
                    item=item,
                    power_w=power_w,
                )
            predicted_temp_c = self.thermal_model.predict_temp_after(
                duration_sec=duration_sec,
                power_w=power_w,
                start_temp_c=start_temp_c,
            )
            effective_predicted_temp_c = (
                predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
            )
            predicted_debt_growth_c_s = (
                self._thermal_headroom_mpc_phase_debt_growth_c_s(
                    effective_current_temp_c=(
                        start_temp_c + sensor_lag_adjustment_c + model_margin_c
                    ),
                    effective_phase_predicted_temp_c=effective_predicted_temp_c,
                    duration_sec=duration_sec,
                )
            )
            return {
                "power_w": power_w,
                "duration_sec": duration_sec,
                "speed_scale": speed_scale,
                "predicted_temp_c": predicted_temp_c,
                "effective_predicted_temp_c": effective_predicted_temp_c,
                "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
            }

        best = projection(full_execution_power_w)
        power_capped_execution = 0.0
        if best["effective_predicted_temp_c"] > safe_limit_c:
            if not scheduler.thermal_headroom_mpc_power_capping:
                return None
            min_power_w = idle_power_w + (
                active_power_w * scheduler.thermal_headroom_mpc_power_cap_min_fraction
            )
            min_projection = projection(min_power_w)
            if min_projection["effective_predicted_temp_c"] > safe_limit_c:
                return None
            low_w = min_power_w
            high_w = full_power_w
            best = min_projection
            for _ in range(32):
                mid_w = (low_w + high_w) / 2.0
                candidate = projection(mid_w)
                if candidate["effective_predicted_temp_c"] <= safe_limit_c:
                    best = candidate
                    low_w = mid_w
                else:
                    high_w = mid_w
            power_capped_execution = 1.0

        utility = self._thermal_headroom_mpc_decode_recovery_utility(
            item=item,
            metadata={
                "thermal_feasible_decode_batch_size": float(batch_size),
                "predicted_debt_growth_c_s": best["predicted_debt_growth_c_s"],
                "queue_pressure": self._thermal_headroom_mpc_queue_pressure(item),
            },
        )
        delay_cost_c_s = (
            scheduler.thermal_headroom_mpc_decode_cooling_recovery_delay_cost_c_s_per_sec
            * delay_sec
            * max(1.0, float(len(self.ready)))
        )
        debt_cost_c_s = max(
            scheduler.thermal_headroom_mpc_fifo_power_cap_debt_epsilon_c_s,
            best["predicted_debt_growth_c_s"],
        )
        cost_c_s = debt_cost_c_s + delay_cost_c_s
        return {
            **best,
            "delay_sec": delay_sec,
            "start_temp_c": start_temp_c,
            "safe_limit_c": safe_limit_c,
            "batch_planning": batch_planning,
            "batch_size": float(batch_size),
            "batch_tokens": float(batch_tokens),
            "power_capped_execution": power_capped_execution,
            "delay_cost_c_s": delay_cost_c_s,
            "debt_cost_c_s": debt_cost_c_s,
            "cost_c_s": cost_c_s,
            "utility": utility,
            "utility_per_cost": utility / max(1e-9, cost_c_s),
        }

    def _thermal_headroom_mpc_decode_cooling_recovery_batch_items(
        self,
        *,
        item: PhaseWorkItem,
        delayed_decodes: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> list[PhaseWorkItem]:
        if not self.config.scheduler.thermal_headroom_mpc_decode_cooling_recovery_batch_planning:
            return [item]
        candidates = [
            delayed_item
            for delayed_item, _decision, _score in delayed_decodes
            if delayed_item.phase_type == "decode"
        ]
        if item not in candidates:
            candidates.append(item)
        batch: list[PhaseWorkItem] = []
        for candidate in sorted(candidates, key=self._decode_batch_sort_key):
            if len(batch) >= self.config.thermal.max_decode_batch_size:
                break
            batch.append(candidate)
        if item in batch:
            return batch
        return [item, *batch[: max(0, self.config.thermal.max_decode_batch_size - 1)]]

    def _thermal_headroom_mpc_decode_recovery_utility(
        self,
        *,
        item: PhaseWorkItem,
        metadata: dict[str, float],
    ) -> float:
        return max(
            0.0,
            self._thermal_headroom_mpc_max_weight_phase_value(item, metadata)
            + self._thermal_headroom_mpc_deadline_pressure(item)
            + metadata.get("queue_pressure", 0.0),
        )

    def _thermal_headroom_mpc_sparse_fifo_power_cap_schedule(
        self,
    ) -> ScheduledPhase | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_sparse_fifo_power_cap_mode:
            return None
        if scheduler.thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps <= 0:
            return None
        now_sec = self.thermal_model.time_sec
        if now_sec < scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec:
            return None
        if not self.ready:
            return None
        observed_arrival_rate_rps = self._thermal_headroom_mpc_observed_arrival_rate_rps(
            observation_sec=scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec,
        )
        if (
            observed_arrival_rate_rps
            > scheduler.thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps
        ):
            return None
        if (
            scheduler.thermal_headroom_mpc_sparse_fifo_max_ready_items > 0
            and len(self.ready)
            > scheduler.thermal_headroom_mpc_sparse_fifo_max_ready_items
        ):
            return None

        fifo_item = min(self.ready, key=_fifo_sort_key)
        full_speed_decision = self._thermal_headroom_mpc_sparse_fifo_full_speed_decision(
            fifo_item,
            observed_arrival_rate_rps=observed_arrival_rate_rps,
        )
        if full_speed_decision is not None:
            return ScheduledPhase(item=fifo_item, decision=full_speed_decision)

        decision = self._decide_power_cap_only(fifo_item)
        decision.metadata["mpc_sparse_fifo_power_cap_mode"] = True
        decision.metadata["mpc_sparse_fifo_observed_arrival_rate_rps"] = (
            observed_arrival_rate_rps
        )
        decision.metadata["mpc_sparse_fifo_arrival_cursor"] = self._arrival_cursor
        decision.metadata["mpc_sparse_fifo_observation_sec"] = (
            scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
        )
        decision.metadata["mpc_sparse_fifo_max_arrival_rate_rps"] = (
            scheduler.thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps
        )
        decision.metadata["mpc_sparse_fifo_ready_items"] = len(self.ready)
        decision.metadata["mpc_sparse_fifo_max_ready_items"] = (
            scheduler.thermal_headroom_mpc_sparse_fifo_max_ready_items
        )
        return ScheduledPhase(
            item=fifo_item,
            decision=decision,
            delay_sec=max(0.0, decision.delay_ms / 1000.0),
        )

    def _thermal_headroom_mpc_sparse_fifo_full_speed_decision(
        self,
        item: PhaseWorkItem,
        *,
        observed_arrival_rate_rps: float,
    ) -> ControlDecision | None:
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_sparse_fifo_full_speed_when_safe:
            return None

        state = self._system_state()
        job = self._job_descriptor(item)
        thermal = self.config.thermal
        (
            temp_slope_c_per_sec,
            sensor_lag_adjustment_c,
            model_margin_c,
        ) = self._thermal_headroom_mpc_effective_temp_terms(state)
        phase_predicted_temp_c = self._phase_predicted_temp_c(item)
        effective_phase_predicted_temp_c = (
            phase_predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        effective_current_temp_c = (
            self.thermal_model.temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        predicted_power_w = self._phase_power_w(item)
        phase_duration_sec = self._phase_duration_sec(item)
        predicted_debt_growth_c_s = self._thermal_headroom_mpc_phase_debt_growth_c_s(
            effective_current_temp_c=effective_current_temp_c,
            effective_phase_predicted_temp_c=effective_phase_predicted_temp_c,
            duration_sec=phase_duration_sec,
        )
        safe_full_speed_limit_c = (
            thermal.safe_temp_limit_c
            - scheduler.thermal_headroom_mpc_sparse_fifo_full_speed_margin_c
        )
        comparison_temp_c = effective_phase_predicted_temp_c
        if scheduler.thermal_headroom_mpc_sparse_fifo_full_speed_temp_source == "raw":
            comparison_temp_c = phase_predicted_temp_c
        metadata = {
            "decision_model": "thermal_headroom_mpc_sparse_fifo_full_speed",
            "phase_predicted_temp_c": phase_predicted_temp_c,
            "effective_phase_predicted_temp_c": effective_phase_predicted_temp_c,
            "full_speed_comparison_temp_c": comparison_temp_c,
            "full_speed_temp_source": (
                scheduler.thermal_headroom_mpc_sparse_fifo_full_speed_temp_source
            ),
            "current_temp_c": state.current_temp_c,
            "effective_current_temp_c": effective_current_temp_c,
            "temperature_slope_c_per_sec": temp_slope_c_per_sec,
            "sensor_lag_adjustment_c": sensor_lag_adjustment_c,
            "model_margin_c": model_margin_c,
            "predicted_power_w": predicted_power_w,
            "phase_duration_sec": phase_duration_sec,
            "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
            "power_capped_execution": False,
            "current_temp_headroom_c": thermal.safe_temp_limit_c
            - self.thermal_model.temp_c,
            "predicted_temp_headroom_c": thermal.safe_temp_limit_c
            - effective_phase_predicted_temp_c,
            "workload_class": item.phase_type,
            "phase_key": item.phase_type,
            "request_id": item.request_id,
            "token_count": item.token_count,
            "mpc_sparse_fifo_power_cap_mode": True,
            "mpc_sparse_fifo_full_speed": True,
            "mpc_sparse_fifo_full_speed_limit_c": safe_full_speed_limit_c,
            "mpc_sparse_fifo_observed_arrival_rate_rps": observed_arrival_rate_rps,
            "mpc_sparse_fifo_arrival_cursor": self._arrival_cursor,
            "mpc_sparse_fifo_ready_items": len(self.ready),
            "mpc_sparse_fifo_observation_sec": (
                scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
            ),
            "mpc_sparse_fifo_max_arrival_rate_rps": (
                scheduler.thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps
            ),
        }
        if state.throttle_active:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_max_delay_ms,
                reason="mpc sparse FIFO full-speed already throttling",
                metadata=metadata,
            )
        elif comparison_temp_c <= safe_full_speed_limit_c:
            decision = ControlDecision(
                decision="admit",
                reason="mpc sparse FIFO full-speed action fits thermal envelope",
                metadata=metadata,
            )
        else:
            return None

        self.decisions.append(
            record_decision(
                policy_name=self.policy.name,
                state=state,
                job=job,
                decision=decision,
            )
        )
        return decision

    def _thermal_headroom_mpc_observed_arrival_rate_rps(
        self,
        *,
        observation_sec: float,
    ) -> float:
        if self._arrival_cursor <= 0:
            return 0.0
        first_arrival_sec = self.request_trace[0].arrival_sec
        last_arrival_sec = self.request_trace[self._arrival_cursor - 1].arrival_sec
        observed_span_sec = max(
            observation_sec,
            last_arrival_sec - first_arrival_sec,
            1e-9,
        )
        return self._arrival_cursor / observed_span_sec

    def _thermal_headroom_mpc_utility_per_debt(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision,
    ) -> tuple[float, float, float]:
        metadata = decision.metadata
        phase_value = self._thermal_headroom_mpc_max_weight_phase_value(
            item,
            metadata,
        )
        deadline_pressure = self._thermal_headroom_mpc_deadline_pressure(item)
        queue_pressure = _metadata_float(
            metadata,
            "queue_pressure",
            fallback=self._thermal_headroom_mpc_queue_pressure(item),
        )
        utility = max(0.0, phase_value + deadline_pressure + queue_pressure)
        debt_growth = _metadata_float(
            metadata,
            "predicted_debt_growth_c_s",
            fallback=0.0,
        )
        if self._decision_uses_power_cap(decision):
            debt_growth = _metadata_float(
                metadata,
                "power_capped_predicted_debt_growth_c_s",
                fallback=debt_growth,
            )
        debt_cost = max(
            self.config.scheduler.thermal_headroom_mpc_fifo_power_cap_debt_epsilon_c_s,
            debt_growth,
        )
        return utility / debt_cost, utility, debt_cost

    def _thermal_headroom_mpc_candidate_key(
        self,
        candidate: tuple[PhaseWorkItem, ControlDecision, float],
    ) -> tuple[float, float, int]:
        item, _decision, score = candidate
        return score, -item.ready_sec, -item.sequence

    def _thermal_headroom_mpc_prefill_target_candidate(
        self,
        *,
        item: PhaseWorkItem,
        decision: ControlDecision,
        score: float,
    ) -> tuple[PhaseWorkItem, ControlDecision, float] | None:
        scheduler = self.config.scheduler
        if scheduler.thermal_headroom_mpc_prefill_target_mode == "marginal":
            return self._thermal_headroom_mpc_prefill_marginal_candidate(
                item=item,
                decision=decision,
                score=score,
            )
        if scheduler.thermal_headroom_mpc_prefill_target_mode != "candidate":
            return None
        if item.phase_type != "prefill":
            return None
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return None
        target_tokens = self._thermal_headroom_mpc_target_prefill_chunk_tokens(
            spec=runtime.spec,
            completed_tokens=runtime.prefill_tokens_completed,
            fallback_chunk_tokens=item.prompt_tokens,
        )
        if target_tokens is None or target_tokens == item.prompt_tokens:
            return None

        target_item = replace(item, prompt_tokens=target_tokens)
        target_decision = self._decide(target_item, record=False)
        if target_decision.decision == "delay":
            return None

        target_score = self._thermal_headroom_mpc_score(
            target_item,
            target_decision,
        )
        self._mpc_prefill_target_candidate_count += 1
        target_decision.metadata["mpc_prefill_target_candidate"] = True
        target_decision.metadata["mpc_prefill_target_original_tokens"] = item.prompt_tokens
        target_decision.metadata["mpc_prefill_target_tokens"] = target_tokens
        target_decision.metadata["mpc_prefill_target_score"] = target_score
        target_decision.metadata["mpc_prefill_target_mode"] = (
            scheduler.thermal_headroom_mpc_prefill_target_mode
        )
        return target_item, target_decision, target_score

    def _thermal_headroom_mpc_prefill_marginal_candidate(
        self,
        *,
        item: PhaseWorkItem,
        decision: ControlDecision,
        score: float,
    ) -> tuple[PhaseWorkItem, ControlDecision, float] | None:
        scheduler = self.config.scheduler
        if item.phase_type != "prefill":
            return None
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return None
        if (
            self._ready_decode_count()
            > scheduler.thermal_headroom_mpc_prefill_target_max_ready_decodes
        ):
            return None
        if not self._thermal_headroom_mpc_prefill_target_arrival_gate_allows():
            return None

        state = self._system_state()
        _debt_signal_c_s, debt_recovery_pressure = (
            self._thermal_headroom_mpc_debt_recovery_pressure(state)
        )
        if (
            debt_recovery_pressure
            > scheduler.thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure
        ):
            return None

        base_terms = self._thermal_headroom_mpc_prefill_marginal_terms(
            item=item,
            decision=decision,
        )
        base_objective = base_terms["objective"]
        baseline_duration_sec = base_terms["duration_sec"]
        baseline_decode_unlock_eta_sec = base_terms["decode_unlock_eta_sec"]
        baseline_chunk_tokens = item.prompt_tokens
        best_candidate: tuple[PhaseWorkItem, ControlDecision, float, float] | None = None
        evaluated_count = 0
        for token_count in self._thermal_headroom_mpc_prefill_marginal_chunk_candidates(
            spec=runtime.spec,
            completed_tokens=runtime.prefill_tokens_completed,
            baseline_chunk_tokens=item.prompt_tokens,
        ):
            if token_count == item.prompt_tokens:
                continue
            candidate_item = replace(item, prompt_tokens=token_count)
            candidate_decision = self._decide(candidate_item, record=False)
            if candidate_decision.decision == "delay":
                continue
            evaluated_count += 1
            candidate_objective = (
                self._thermal_headroom_mpc_prefill_marginal_objective(
                    item=candidate_item,
                    decision=candidate_decision,
                    baseline_duration_sec=baseline_duration_sec,
                    baseline_decode_unlock_eta_sec=baseline_decode_unlock_eta_sec,
                    baseline_chunk_tokens=baseline_chunk_tokens,
                )
            )
            candidate_score = self._thermal_headroom_mpc_score(
                candidate_item,
                candidate_decision,
            )
            if best_candidate is None or (
                candidate_objective,
                candidate_score,
                token_count,
            ) > (
                best_candidate[3],
                best_candidate[2],
                best_candidate[0].prompt_tokens,
            ):
                best_candidate = (
                    candidate_item,
                    candidate_decision,
                    candidate_score,
                    candidate_objective,
                )

        if evaluated_count:
            self._mpc_prefill_marginal_candidate_count += evaluated_count
        if best_candidate is None:
            return None

        target_item, target_decision, target_score, target_objective = best_candidate
        objective_delta = target_objective - base_objective
        if objective_delta <= 0:
            return None

        target_decision.metadata["mpc_prefill_marginal_candidate"] = True
        target_decision.metadata["mpc_prefill_marginal_original_tokens"] = (
            item.prompt_tokens
        )
        target_decision.metadata["mpc_prefill_marginal_tokens"] = (
            target_item.prompt_tokens
        )
        target_decision.metadata["mpc_prefill_marginal_base_objective"] = base_objective
        target_decision.metadata["mpc_prefill_marginal_objective"] = target_objective
        target_decision.metadata["mpc_prefill_marginal_delta"] = objective_delta
        target_decision.metadata["mpc_prefill_marginal_score"] = target_score
        target_terms = self._thermal_headroom_mpc_prefill_marginal_terms(
            item=target_item,
            decision=target_decision,
            baseline_duration_sec=baseline_duration_sec,
            baseline_decode_unlock_eta_sec=baseline_decode_unlock_eta_sec,
            baseline_chunk_tokens=baseline_chunk_tokens,
        )
        target_decision.metadata["mpc_prefill_marginal_base_denominator"] = (
            base_terms["denominator"]
        )
        target_decision.metadata["mpc_prefill_marginal_denominator"] = (
            target_terms["denominator"]
        )
        target_decision.metadata["mpc_prefill_marginal_occupancy_cost"] = (
            target_terms["occupancy_cost"]
        )
        target_decision.metadata["mpc_prefill_marginal_decode_opportunity_cost"] = (
            target_terms["decode_opportunity_cost"]
        )
        target_decision.metadata["mpc_prefill_marginal_decode_slot_equivalents"] = (
            target_terms["decode_slot_equivalents"]
        )
        target_decision.metadata["mpc_prefill_marginal_opportunity_duration_sec"] = (
            target_terms["opportunity_duration_sec"]
        )
        target_decision.metadata["mpc_prefill_marginal_decode_unlock_eta_sec"] = (
            target_terms["decode_unlock_eta_sec"]
        )
        target_decision.metadata["mpc_prefill_marginal_base_decode_unlock_eta_sec"] = (
            baseline_decode_unlock_eta_sec
        )
        target_decision.metadata["mpc_prefill_marginal_decode_unlock_delay_sec"] = (
            target_terms["decode_unlock_delay_sec"]
        )
        target_decision.metadata["mpc_prefill_marginal_opportunity_pressure"] = (
            target_terms["opportunity_pressure"]
        )
        target_decision.metadata["mpc_prefill_marginal_decode_batch_ready_tokens"] = (
            target_terms["decode_batch_ready_tokens"]
        )
        target_decision.metadata[
            "mpc_prefill_marginal_decode_batch_self_delayed_tokens"
        ] = target_terms["decode_batch_self_delayed_tokens"]
        target_decision.metadata["mpc_prefill_marginal_decode_batch_size"] = (
            target_terms["decode_batch_size"]
        )
        target_decision.metadata[
            "mpc_prefill_marginal_decode_batch_efficiency_loss"
        ] = target_terms["decode_batch_efficiency_loss"]
        target_decision.metadata[
            "mpc_prefill_marginal_decode_batch_deadline_pressure"
        ] = target_terms["decode_batch_deadline_pressure"]
        promoted_score = score + min(4.0, objective_delta)
        return target_item, target_decision, promoted_score

    def _thermal_headroom_mpc_prefill_target_arrival_gate_allows(self) -> bool:
        scheduler = self.config.scheduler
        max_arrival_rate_rps = (
            scheduler.thermal_headroom_mpc_prefill_target_max_arrival_rate_rps
        )
        if max_arrival_rate_rps <= 0:
            return True
        if (
            self.thermal_model.time_sec
            < scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
        ):
            return False
        observed_arrival_rate_rps = (
            self._thermal_headroom_mpc_observed_arrival_rate_rps(
                observation_sec=scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec,
            )
        )
        return observed_arrival_rate_rps <= max_arrival_rate_rps

    def _thermal_headroom_mpc_prefill_marginal_chunk_candidates(
        self,
        *,
        spec: RequestSpec,
        completed_tokens: int,
        baseline_chunk_tokens: int,
    ) -> list[int]:
        remaining_tokens = max(0, spec.prompt_tokens - completed_tokens)
        if remaining_tokens <= 0:
            return []
        active_chunk_tokens = self._active_prefill_chunk_tokens() or baseline_chunk_tokens
        min_chunk_tokens = min(
            remaining_tokens,
            max(1, self.config.scheduler.thermal_headroom_mpc_min_prefill_chunk_tokens),
        )
        candidates = {
            min_chunk_tokens,
            min(remaining_tokens, max(1, active_chunk_tokens)),
            min(remaining_tokens, max(1, baseline_chunk_tokens)),
            remaining_tokens,
        }
        for multiplier in (2, 3, 4):
            candidates.add(
                min(remaining_tokens, max(1, active_chunk_tokens * multiplier)),
            )
        target_chunk_tokens = (
            self.config.scheduler.thermal_headroom_mpc_prefill_target_chunk_tokens
        )
        if target_chunk_tokens is not None:
            candidates.add(min(remaining_tokens, max(1, target_chunk_tokens)))
        return sorted(token_count for token_count in candidates if token_count > 0)

    def _thermal_headroom_mpc_prefill_marginal_objective(
        self,
        *,
        item: PhaseWorkItem,
        decision: ControlDecision,
        baseline_duration_sec: float | None = None,
        baseline_decode_unlock_eta_sec: float | None = None,
        baseline_chunk_tokens: int | None = None,
    ) -> float:
        terms = self._thermal_headroom_mpc_prefill_marginal_terms(
            item=item,
            decision=decision,
            baseline_duration_sec=baseline_duration_sec,
            baseline_decode_unlock_eta_sec=baseline_decode_unlock_eta_sec,
            baseline_chunk_tokens=baseline_chunk_tokens,
        )
        return terms["objective"]

    def _thermal_headroom_mpc_prefill_marginal_terms(
        self,
        *,
        item: PhaseWorkItem,
        decision: ControlDecision,
        baseline_duration_sec: float | None = None,
        baseline_decode_unlock_eta_sec: float | None = None,
        baseline_chunk_tokens: int | None = None,
    ) -> dict[str, float]:
        metadata = decision.metadata
        runtime = self.requests.get(item.request_id)
        remaining_tokens = (
            max(1, runtime.spec.prompt_tokens - runtime.prefill_tokens_completed)
            if runtime is not None
            else max(1, item.prompt_tokens)
        )
        progress_fraction = max(0.0, min(1.0, item.prompt_tokens / remaining_tokens))
        utility_units = float(metadata.get("prefill_deadline_utility_units") or 0.0)
        utility_units += 0.25 * progress_fraction
        predicted_debt_growth_c_s = float(
            metadata.get("predicted_debt_growth_c_s") or 0.0,
        )
        duration_sec = float(
            metadata.get("power_capped_duration_sec")
            or metadata.get("phase_duration_sec")
            or self._phase_duration_sec(item),
        )
        scheduler = self.config.scheduler
        occupancy_cost = (
            scheduler.thermal_headroom_mpc_prefill_marginal_occupancy_cost_c_s_per_sec
            * duration_sec
            * max(1.0, float(len(self.ready)))
        )
        decode_unlock_eta_sec = self._thermal_headroom_mpc_prefill_decode_unlock_eta_sec(
            item=item,
            current_duration_sec=duration_sec,
            future_chunk_tokens=baseline_chunk_tokens or item.prompt_tokens,
        )
        opportunity_mode = (
            scheduler.thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode
        )
        decode_batch_value_terms = {
            "decode_slot_equivalents": 0.0,
            "opportunity_pressure": 0.0,
            "ready_decode_tokens": 0.0,
            "self_delayed_decode_tokens": 0.0,
            "decode_batch_size": 0.0,
            "batch_efficiency_loss": 0.0,
            "deadline_pressure": 0.0,
        }
        if opportunity_mode == "extra_duration":
            opportunity_duration_sec = max(
                0.0,
                duration_sec - (baseline_duration_sec or duration_sec),
            )
            decode_unlock_delay_sec = 0.0
        elif opportunity_mode == "decode_unlock_delta":
            decode_unlock_delay_sec = max(
                0.0,
                decode_unlock_eta_sec
                - (baseline_decode_unlock_eta_sec or decode_unlock_eta_sec),
            )
            opportunity_duration_sec = decode_unlock_delay_sec
        elif opportunity_mode == "decode_batch_value":
            decode_unlock_delay_sec = max(
                0.0,
                decode_unlock_eta_sec
                - (baseline_decode_unlock_eta_sec or decode_unlock_eta_sec),
            )
            decode_batch_value_terms = (
                self._thermal_headroom_mpc_prefill_decode_batch_value_terms(
                    item=item,
                    duration_sec=duration_sec,
                    decode_unlock_delay_sec=decode_unlock_delay_sec,
                )
            )
            opportunity_duration_sec = max(
                decode_unlock_delay_sec,
                duration_sec
                if decode_batch_value_terms["ready_decode_tokens"] > 0.0
                else 0.0,
            )
        else:
            opportunity_duration_sec = duration_sec
            decode_unlock_delay_sec = 0.0
        if opportunity_mode == "decode_batch_value":
            decode_slot_equivalents = decode_batch_value_terms[
                "decode_slot_equivalents"
            ]
            opportunity_pressure = decode_batch_value_terms["opportunity_pressure"]
        else:
            decode_slot_equivalents = (
                self._thermal_headroom_mpc_prefill_decode_slot_equivalents(
                    opportunity_duration_sec,
                )
            )
        if opportunity_mode == "decode_unlock_delta":
            opportunity_pressure = self._thermal_headroom_mpc_prefill_decode_readiness_pressure(
                item,
            )
        elif opportunity_mode != "decode_batch_value":
            opportunity_pressure = (
                float(self._ready_decode_count())
                + (
                    scheduler.thermal_headroom_mpc_prefill_marginal_ready_prefill_weight
                    * float(self._ready_prefill_count(exclude_request_id=item.request_id))
                )
                + (
                    scheduler.thermal_headroom_mpc_prefill_marginal_future_arrival_weight
                    * self._expected_request_arrivals_during(duration_sec)
                )
            )
        decode_opportunity_cost = (
            scheduler.thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot
            * decode_slot_equivalents
            * opportunity_pressure
        )
        denominator = max(
            self.config.scheduler.thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s,
            predicted_debt_growth_c_s + occupancy_cost + decode_opportunity_cost,
        )
        return {
            "objective": utility_units / denominator,
            "utility_units": utility_units,
            "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
            "duration_sec": duration_sec,
            "opportunity_duration_sec": opportunity_duration_sec,
            "decode_unlock_eta_sec": decode_unlock_eta_sec,
            "decode_unlock_delay_sec": decode_unlock_delay_sec,
            "occupancy_cost": occupancy_cost,
            "decode_opportunity_cost": decode_opportunity_cost,
            "decode_slot_equivalents": decode_slot_equivalents,
            "opportunity_pressure": opportunity_pressure,
            "decode_batch_ready_tokens": decode_batch_value_terms[
                "ready_decode_tokens"
            ],
            "decode_batch_self_delayed_tokens": decode_batch_value_terms[
                "self_delayed_decode_tokens"
            ],
            "decode_batch_size": decode_batch_value_terms["decode_batch_size"],
            "decode_batch_efficiency_loss": decode_batch_value_terms[
                "batch_efficiency_loss"
            ],
            "decode_batch_deadline_pressure": decode_batch_value_terms[
                "deadline_pressure"
            ],
            "denominator": denominator,
        }

    def _thermal_headroom_mpc_prefill_decode_unlock_eta_sec(
        self,
        *,
        item: PhaseWorkItem,
        current_duration_sec: float,
        future_chunk_tokens: int,
    ) -> float:
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return current_duration_sec
        remaining_tokens = max(
            0,
            runtime.spec.prompt_tokens - runtime.prefill_tokens_completed,
        )
        remaining_after_current = max(0, remaining_tokens - item.prompt_tokens)
        eta_sec = current_duration_sec
        future_chunk_tokens = max(1, future_chunk_tokens)
        while remaining_after_current > 0:
            chunk_tokens = min(future_chunk_tokens, remaining_after_current)
            eta_sec += self._prefill_duration_sec(chunk_tokens)
            remaining_after_current -= chunk_tokens
        return eta_sec

    def _thermal_headroom_mpc_prefill_decode_readiness_pressure(
        self,
        item: PhaseWorkItem,
    ) -> float:
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return 1.0
        output_chunks = math.ceil(
            max(1, runtime.spec.output_tokens)
            / max(1, self.config.thermal.decode_chunk_tokens),
        )
        batch_fraction = min(
            1.0,
            output_chunks / max(1, self.config.thermal.max_decode_batch_size),
        )
        deadline_pressure = self._thermal_headroom_mpc_deadline_pressure(item)
        return max(0.0, batch_fraction * (1.0 + deadline_pressure))

    def _thermal_headroom_mpc_prefill_decode_batch_value_terms(
        self,
        *,
        item: PhaseWorkItem,
        duration_sec: float,
        decode_unlock_delay_sec: float,
    ) -> dict[str, float]:
        thermal = self.config.thermal
        max_batch = max(1, thermal.max_decode_batch_size)
        ready_decode_items = sorted(
            [ready_item for ready_item in self.ready if ready_item.phase_type == "decode"],
            key=self._decode_batch_sort_key,
        )
        selected_ready_decode_items = ready_decode_items[:max_batch]
        ready_batch_size = len(selected_ready_decode_items)
        ready_decode_tokens = 0.0
        ready_token_weight = 0.0
        weighted_deadline_pressure = 0.0
        if ready_batch_size > 0 and duration_sec > 0:
            ready_throughput_scale = 1.0 + (
                thermal.decode_batch_efficiency * (ready_batch_size - 1)
            )
            ready_capacity_tokens = (
                duration_sec * thermal.decode_tokens_per_sec * ready_throughput_scale
            )
            candidate_ready_tokens = sum(
                float(self._remaining_decode_tokens(ready_item))
                for ready_item in selected_ready_decode_items
            )
            ready_decode_tokens = min(candidate_ready_tokens, ready_capacity_tokens)
            if candidate_ready_tokens > 0:
                for ready_item in selected_ready_decode_items:
                    item_tokens = float(self._remaining_decode_tokens(ready_item))
                    if item_tokens <= 0:
                        continue
                    capped_tokens = ready_decode_tokens * (
                        item_tokens / candidate_ready_tokens
                    )
                    weighted_deadline_pressure += (
                        capped_tokens
                        * self._thermal_headroom_mpc_deadline_pressure(ready_item)
                    )
                    ready_token_weight += capped_tokens

        self_delayed_decode_tokens = 0.0
        if decode_unlock_delay_sec > 0:
            runtime = self.requests.get(item.request_id)
            output_remaining = (
                max(0, runtime.spec.output_tokens - runtime.output_tokens_completed)
                if runtime is not None
                else max(0, item.output_tokens)
            )
            self_capacity_tokens = decode_unlock_delay_sec * thermal.decode_tokens_per_sec
            self_delayed_decode_tokens = min(float(output_remaining), self_capacity_tokens)
            if self_delayed_decode_tokens > 0:
                weighted_deadline_pressure += (
                    self_delayed_decode_tokens
                    * self._thermal_headroom_mpc_deadline_pressure(item)
                )
                ready_token_weight += self_delayed_decode_tokens

        total_decode_tokens = ready_decode_tokens + self_delayed_decode_tokens
        if total_decode_tokens <= 0:
            return {
                "decode_slot_equivalents": 0.0,
                "opportunity_pressure": 0.0,
                "ready_decode_tokens": 0.0,
                "self_delayed_decode_tokens": 0.0,
                "decode_batch_size": 0.0,
                "batch_efficiency_loss": 0.0,
                "deadline_pressure": 0.0,
            }

        batchable_count = ready_batch_size + (
            1 if self_delayed_decode_tokens > 0.0 else 0
        )
        decode_batch_size = float(min(max_batch, max(1, batchable_count)))
        batch_efficiency_loss = 1.0 + (
            thermal.decode_batch_efficiency * max(0.0, decode_batch_size - 1.0)
        )
        deadline_pressure = (
            weighted_deadline_pressure / ready_token_weight
            if ready_token_weight > 0
            else 0.0
        )
        decode_slot_equivalents = total_decode_tokens / max(
            1,
            thermal.decode_chunk_tokens,
        )
        opportunity_pressure = batch_efficiency_loss * (1.0 + deadline_pressure)
        return {
            "decode_slot_equivalents": decode_slot_equivalents,
            "opportunity_pressure": opportunity_pressure,
            "ready_decode_tokens": ready_decode_tokens,
            "self_delayed_decode_tokens": self_delayed_decode_tokens,
            "decode_batch_size": decode_batch_size,
            "batch_efficiency_loss": batch_efficiency_loss,
            "deadline_pressure": deadline_pressure,
        }

    def _thermal_headroom_mpc_prefill_decode_slot_equivalents(
        self,
        duration_sec: float,
    ) -> float:
        if duration_sec <= 0:
            return 0.0
        thermal = self.config.thermal
        single_decode_sec = (
            (thermal.decode_base_ms / 1000.0)
            + (thermal.decode_chunk_tokens / thermal.decode_tokens_per_sec)
        )
        if single_decode_sec <= 0:
            return 0.0
        return (
            duration_sec
            / single_decode_sec
            * max(1, thermal.max_decode_batch_size)
        )

    def _ready_prefill_count(self, *, exclude_request_id: str | None = None) -> int:
        return sum(
            1
            for ready_item in self.ready
            if ready_item.phase_type == "prefill"
            and (
                exclude_request_id is None
                or ready_item.request_id != exclude_request_id
            )
        )

    def _remaining_decode_tokens(self, item: PhaseWorkItem) -> int:
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return max(0, item.output_tokens)
        return max(0, runtime.spec.output_tokens - runtime.output_tokens_completed)

    def _expected_request_arrivals_during(self, duration_sec: float) -> float:
        if duration_sec <= 0:
            return 0.0
        now_sec = self.thermal_model.time_sec
        future_window_end_sec = now_sec + duration_sec
        known_arrivals = sum(
            1
            for spec in self.request_trace[self._arrival_cursor :]
            if now_sec < spec.arrival_sec <= future_window_end_sec
        )
        if known_arrivals:
            return float(known_arrivals)
        observed_rate = self.config.request.arrival_rate_rps
        scheduler = self.config.scheduler
        if (
            self.thermal_model.time_sec
            >= scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
        ):
            observed_rate = self._thermal_headroom_mpc_observed_arrival_rate_rps(
                observation_sec=scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec,
            )
        return max(0.0, observed_rate) * duration_sec

    def _replace_ready_item(
        self,
        old_item: PhaseWorkItem,
        new_item: PhaseWorkItem,
    ) -> None:
        for index, item in enumerate(self.ready):
            if item == old_item:
                self.ready[index] = new_item
                return
        raise ValueError(f"ready item not found: {old_item.job_id}")

    def _thermal_headroom_mpc_delayed_candidate_key(
        self,
        candidate: tuple[PhaseWorkItem, ControlDecision, float],
    ) -> tuple[float, int, float]:
        item, decision, score = candidate
        return score, -decision.delay_ms, -item.ready_sec

    def _run_scheduled_phase(self, scheduled: ScheduledPhase) -> None:
        if (
            scheduled.item.phase_type == "decode"
            and self.config.thermal.max_decode_batch_size > 1
            and not self._decision_uses_power_cap(scheduled.decision)
        ):
            self._run_decode_batch(scheduled.item, scheduled.decision)
            return
        self._run_phase(scheduled.item, scheduled.decision)

    def _decision_uses_power_cap(self, decision: ControlDecision | None) -> bool:
        if decision is None:
            return False
        return bool(decision.metadata.get("power_capped_execution"))

    def _decide(self, item: PhaseWorkItem, *, record: bool = True) -> ControlDecision:
        if self.policy_name == "thermal-headroom-mpc":
            return self._decide_thermal_headroom_mpc(item, record=record)
        if self.policy_name in {"power-cap-only", "sarathi-power-cap"}:
            return self._decide_power_cap_only(item, record=record)
        state = self._system_state()
        job = self._job_descriptor(item)
        decision = self.policy.decide(state, job)
        if record:
            self._record_decision_for_item(
                item,
                decision,
                state=state,
                job=job,
            )
        return decision

    def _record_decision_for_item(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision,
        *,
        state: SystemState | None = None,
        job: JobDescriptor | None = None,
    ) -> None:
        resolved_state = self._system_state() if state is None else state
        resolved_job = self._job_descriptor(item) if job is None else job
        self.decisions.append(
            record_decision(
                policy_name=self.policy.name,
                state=resolved_state,
                job=resolved_job,
                decision=decision,
            )
        )

    def _decide_power_cap_only(
        self,
        item: PhaseWorkItem,
        *,
        record: bool = True,
    ) -> ControlDecision:
        state = self._system_state()
        job = self._job_descriptor(item)
        scheduler = self.config.scheduler
        thermal = self.config.thermal
        uncertainty_c = state.uncertainty_c or 0.0
        phase_predicted_temp_c = self._phase_predicted_temp_c(item)
        predicted_power_w = self._phase_power_w(item)
        phase_duration_sec = self._phase_duration_sec(item)
        temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        effective_current_temp_c = (
            self.thermal_model.temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        effective_phase_predicted_temp_c = (
            phase_predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        predicted_debt_growth_c_s = self._thermal_headroom_mpc_phase_debt_growth_c_s(
            effective_current_temp_c=effective_current_temp_c,
            effective_phase_predicted_temp_c=effective_phase_predicted_temp_c,
            duration_sec=phase_duration_sec,
        )
        safe_action_limit_c = thermal.safe_temp_limit_c + uncertainty_c
        power_allow_budget_c = (
            safe_action_limit_c - sensor_lag_adjustment_c - model_margin_c
        )
        power_cap_plan = self._thermal_headroom_mpc_power_cap_plan(
            item=item,
            temp_budget_c=power_allow_budget_c,
            sensor_lag_adjustment_c=sensor_lag_adjustment_c,
            model_margin_c=model_margin_c,
            debt_penalty_c=0.0,
            debt_recovery_penalty_c=0.0,
            value_credit_c=0.0,
            queue_pressure_credit_c=0.0,
            prefill_utility_credit_c=0.0,
            job_cost_c=0.0,
        )
        metadata = {
            "decision_model": "power_cap_only",
            "phase_predicted_temp_c": phase_predicted_temp_c,
            "effective_phase_predicted_temp_c": effective_phase_predicted_temp_c,
            "current_temp_c": state.current_temp_c,
            "effective_current_temp_c": effective_current_temp_c,
            "temperature_slope_c_per_sec": temp_slope_c_per_sec,
            "sensor_lag_adjustment_c": sensor_lag_adjustment_c,
            "model_margin_c": model_margin_c,
            "predicted_power_w": predicted_power_w,
            "phase_duration_sec": phase_duration_sec,
            "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
            "phase_energy_j": (
                power_cap_plan["energy_j"]
                if power_cap_plan is not None
                else predicted_power_w * phase_duration_sec
            ),
            "power_capped_execution": power_cap_plan is not None,
            "power_capped_power_w": (
                power_cap_plan["power_w"] if power_cap_plan is not None else None
            ),
            "power_capped_duration_sec": (
                power_cap_plan["duration_sec"] if power_cap_plan is not None else None
            ),
            "power_capped_speed_scale": (
                power_cap_plan["speed_scale"] if power_cap_plan is not None else None
            ),
            "power_capped_predicted_temp_c": (
                power_cap_plan["predicted_temp_c"]
                if power_cap_plan is not None
                else None
            ),
            "power_capped_effective_predicted_temp_c": (
                power_cap_plan["effective_predicted_temp_c"]
                if power_cap_plan is not None
                else None
            ),
            "power_capped_energy_j": (
                power_cap_plan["energy_j"] if power_cap_plan is not None else None
            ),
            "power_capped_predicted_debt_growth_c_s": (
                power_cap_plan["predicted_debt_growth_c_s"]
                if power_cap_plan is not None
                else None
            ),
            "thermal_headroom_power_allow_w": self._thermal_headroom_power_allow_w(
                duration_sec=phase_duration_sec,
                temp_budget_c=power_allow_budget_c,
            ),
            "current_temp_headroom_c": thermal.safe_temp_limit_c
            - self.thermal_model.temp_c,
            "predicted_temp_headroom_c": thermal.safe_temp_limit_c
            - effective_phase_predicted_temp_c,
            "workload_class": item.phase_type,
            "phase_key": item.phase_type,
            "request_id": item.request_id,
            "token_count": item.token_count,
        }
        if state.throttle_active:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_max_delay_ms,
                reason="power-cap-only already throttling",
                metadata=metadata,
            )
        elif effective_phase_predicted_temp_c <= safe_action_limit_c:
            decision = ControlDecision(
                decision="admit",
                reason="power-cap-only action fits thermal envelope",
                metadata=metadata,
            )
        elif power_cap_plan is not None:
            decision = ControlDecision(
                decision="admit",
                reason="power-cap-only capped action fits thermal envelope",
                metadata=metadata,
            )
        else:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_max_delay_ms,
                reason="power-cap-only action exceeds thermal envelope",
                metadata=metadata,
            )
        if record:
            self._record_decision_for_item(
                item,
                decision,
                state=state,
                job=job,
            )
        return decision

    def _decide_thermal_headroom_mpc(
        self,
        item: PhaseWorkItem,
        *,
        record: bool = True,
    ) -> ControlDecision:
        state = self._system_state()
        job = self._job_descriptor(item)
        scheduler = self.config.scheduler
        thermal = self.config.thermal
        uncertainty_c = state.uncertainty_c or 0.0
        phase_predicted_temp_c = self._phase_predicted_temp_c(item)
        predicted_power_w = self._phase_power_w(item)
        phase_duration_sec = self._phase_duration_sec(item)
        temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        effective_current_temp_c = (
            self.thermal_model.temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        effective_phase_predicted_temp_c = (
            phase_predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        horizon_predicted_temp_c = state.predicted_temp_c
        debt_penalty_c = scheduler.thermal_credit_debt_penalty_coeff * state.thermal_debt_c_s
        job_cost_c = self._phase_credit_cost_c(item)
        value_credit_c = self._thermal_headroom_mpc_value_credit_c(item)
        soft_debt_guard_debt_c_s = (
            self._thermal_headroom_mpc_soft_debt_guard_debt_c_s(state)
        )
        debt_signal_c_s, debt_recovery_pressure = (
            self._thermal_headroom_mpc_debt_recovery_pressure(state)
        )
        debt_recovery_penalty_c = (
            0.0
            if item.phase_type == "decode"
            else debt_recovery_pressure
            * scheduler.thermal_headroom_mpc_debt_recovery_headroom_c
        )
        queue_pressure = self._thermal_headroom_mpc_queue_pressure(item)
        queue_pressure_credit_c = (
            scheduler.thermal_headroom_mpc_queue_pressure_value_c * queue_pressure
        )
        predicted_debt_growth_c_s = self._thermal_headroom_mpc_phase_debt_growth_c_s(
            effective_current_temp_c=effective_current_temp_c,
            effective_phase_predicted_temp_c=effective_phase_predicted_temp_c,
            duration_sec=phase_duration_sec,
        )
        prefill_utility = self._thermal_headroom_mpc_prefill_utility(
            item=item,
            predicted_debt_growth_c_s=predicted_debt_growth_c_s,
        )
        prefill_utility_credit_c = (
            scheduler.thermal_headroom_mpc_prefill_utility_credit_c
            * prefill_utility["credit_score"]
        )
        action_credit_c = (
            thermal.safe_temp_limit_c
            - effective_phase_predicted_temp_c
            - uncertainty_c
            - debt_penalty_c
            - debt_recovery_penalty_c
            + value_credit_c
            + queue_pressure_credit_c
            + prefill_utility_credit_c
        )
        safe_action_limit_c = thermal.safe_temp_limit_c + uncertainty_c
        power_allow_budget_c = (
            safe_action_limit_c - sensor_lag_adjustment_c - model_margin_c
        )
        thermal_headroom_power_allow_w = self._thermal_headroom_power_allow_w(
            duration_sec=phase_duration_sec,
            temp_budget_c=power_allow_budget_c,
        )
        power_cap_plan = self._thermal_headroom_mpc_power_cap_plan(
            item=item,
            temp_budget_c=power_allow_budget_c,
            sensor_lag_adjustment_c=sensor_lag_adjustment_c,
            model_margin_c=model_margin_c,
            debt_penalty_c=debt_penalty_c,
            debt_recovery_penalty_c=debt_recovery_penalty_c,
            value_credit_c=value_credit_c,
            queue_pressure_credit_c=queue_pressure_credit_c,
            prefill_utility_credit_c=prefill_utility_credit_c,
            job_cost_c=job_cost_c,
        )
        feasible_decode_batch_size = (
            self._thermal_headroom_mpc_feasible_decode_batch_size(item)
            if item.phase_type == "decode"
            else 0
        )
        decode_batch_projection = (
            self._thermal_headroom_mpc_decode_batch_projection(
                self._thermal_headroom_mpc_feasible_decode_batch_items(item)
            )
            if feasible_decode_batch_size > 0
            else {}
        )
        metadata = {
            "decision_model": "thermal_headroom_mpc",
            "phase_predicted_temp_c": phase_predicted_temp_c,
            "effective_phase_predicted_temp_c": effective_phase_predicted_temp_c,
            "horizon_predicted_temp_c": horizon_predicted_temp_c,
            "action_credit_c": action_credit_c,
            "job_cost_c": job_cost_c,
            "value_credit_c": value_credit_c,
            "queue_pressure": queue_pressure,
            "queue_pressure_credit_c": queue_pressure_credit_c,
            "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
            "prefill_future_decode_units": prefill_utility["future_decode_units"],
            "prefill_imminent_decode_units": prefill_utility["imminent_decode_units"],
            "prefill_deadline_urgency": prefill_utility["deadline_urgency"],
            "prefill_batch_join_factor": prefill_utility["batch_join_factor"],
            "prefill_deadline_utility_units": prefill_utility[
                "deadline_utility_units"
            ],
            "prefill_utility_per_debt": prefill_utility["utility_per_debt"],
            "prefill_utility_credit_score": prefill_utility["credit_score"],
            "prefill_utility_score": prefill_utility["score"],
            "prefill_utility_credit_c": prefill_utility_credit_c,
            "debt_penalty_c": debt_penalty_c,
            "debt_recovery_signal_c_s": debt_signal_c_s,
            "debt_recovery_pressure": debt_recovery_pressure,
            "debt_recovery_penalty_c": debt_recovery_penalty_c,
            "debt_recovery_target_c": self._thermal_headroom_mpc_debt_recovery_target_c(
                state
            ),
            "thermal_debt_c_s": state.thermal_debt_c_s,
            "recent_thermal_debt_c_s": state.metadata.get("recent_thermal_debt_c_s"),
            "soft_debt_guard_debt_source": (
                scheduler.thermal_headroom_mpc_soft_debt_guard_debt_source
            ),
            "soft_debt_guard_debt_c_s": soft_debt_guard_debt_c_s,
            "debt_soft_cap_c_s": scheduler.thermal_headroom_mpc_debt_soft_cap_c_s,
            "current_temp_c": state.current_temp_c,
            "effective_current_temp_c": effective_current_temp_c,
            "temperature_slope_c_per_sec": temp_slope_c_per_sec,
            "sensor_lag_adjustment_c": sensor_lag_adjustment_c,
            "model_margin_c": model_margin_c,
            "predicted_power_w": predicted_power_w,
            "phase_duration_sec": phase_duration_sec,
            "phase_energy_j": (
                power_cap_plan["energy_j"]
                if power_cap_plan is not None
                else predicted_power_w * phase_duration_sec
            ),
            "thermal_headroom_power_allow_w": thermal_headroom_power_allow_w,
            "power_capped_execution": power_cap_plan is not None,
            "power_capped_power_w": (
                power_cap_plan["power_w"] if power_cap_plan is not None else None
            ),
            "power_capped_duration_sec": (
                power_cap_plan["duration_sec"] if power_cap_plan is not None else None
            ),
            "power_capped_speed_scale": (
                power_cap_plan["speed_scale"] if power_cap_plan is not None else None
            ),
            "power_capped_predicted_temp_c": (
                power_cap_plan["predicted_temp_c"]
                if power_cap_plan is not None
                else None
            ),
            "power_capped_effective_predicted_temp_c": (
                power_cap_plan["effective_predicted_temp_c"]
                if power_cap_plan is not None
                else None
            ),
            "power_capped_action_credit_c": (
                power_cap_plan["action_credit_c"]
                if power_cap_plan is not None
                else None
            ),
            "power_capped_energy_j": (
                power_cap_plan["energy_j"] if power_cap_plan is not None else None
            ),
            "power_capped_predicted_debt_growth_c_s": (
                power_cap_plan["predicted_debt_growth_c_s"]
                if power_cap_plan is not None
                else None
            ),
            "current_temp_headroom_c": thermal.safe_temp_limit_c
            - self.thermal_model.temp_c,
            "predicted_temp_headroom_c": thermal.safe_temp_limit_c
            - effective_phase_predicted_temp_c,
            "workload_class": item.phase_type,
            "phase_key": item.phase_type,
            "request_id": item.request_id,
            "token_count": item.token_count,
            "unlocks_decode": self._prefill_unlocks_decode(item),
            "ready_decode_count": self._ready_decode_count(),
            "potential_decode_batch_size": self._potential_decode_batch_size(item),
            "thermal_feasible_decode_batch_size": feasible_decode_batch_size,
            "thermal_feasible_decode_batch_predicted_temp_c": (
                decode_batch_projection.get("predicted_temp_c")
            ),
            "thermal_feasible_decode_batch_effective_temp_c": (
                decode_batch_projection.get("effective_predicted_temp_c")
            ),
            "thermal_feasible_decode_batch_power_w": decode_batch_projection.get("power_w"),
            "thermal_feasible_decode_batch_duration_sec": (
                decode_batch_projection.get("duration_sec")
            ),
        }
        if state.throttle_active:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_max_delay_ms,
                reason="mpc already throttling",
                metadata=metadata,
            )
        elif effective_phase_predicted_temp_c > safe_action_limit_c:
            if (
                power_cap_plan is not None
                and power_cap_plan["action_credit_c"] >= job_cost_c
            ):
                decision = ControlDecision(
                    decision="admit",
                    reason="mpc power-capped action fits thermal envelope",
                    metadata=metadata,
                )
            else:
                decision = ControlDecision(
                    decision="delay",
                    delay_ms=scheduler.thermal_credit_max_delay_ms,
                    reason="mpc action exceeds thermal envelope",
                    metadata=metadata,
                )
        elif self._thermal_headroom_mpc_soft_debt_guard(
            item,
            soft_debt_guard_debt_c_s,
        ):
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_min_delay_ms,
                reason="mpc nonfinal prefill soft debt guard",
                metadata=metadata,
            )
        elif action_credit_c >= job_cost_c:
            decision = ControlDecision(
                decision="admit",
                reason="mpc action value fits thermal headroom",
                metadata=metadata,
            )
        elif action_credit_c >= 0:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_min_delay_ms,
                reason="mpc low action credit",
                metadata=metadata,
            )
        else:
            decision = ControlDecision(
                decision="delay",
                delay_ms=scheduler.thermal_credit_max_delay_ms,
                reason="mpc action credit negative",
                metadata=metadata,
            )
        if record:
            self._record_decision_for_item(
                item,
                decision,
                state=state,
                job=job,
            )
        return decision

    def _thermal_headroom_power_allow_w(
        self,
        *,
        duration_sec: float,
        temp_budget_c: float,
    ) -> float:
        if duration_sec <= 0:
            return max(
                self.config.thermal.prefill_power_w,
                self._decode_batch_power_w(self.config.thermal.max_decode_batch_size),
            )

        max_configured_power_w = max(
            self.config.thermal.prefill_power_w,
            self._decode_batch_power_w(self.config.thermal.max_decode_batch_size),
            self.config.thermal.idle_power_w,
        )
        high_w = max_configured_power_w
        if (
            self._predicted_temp_after(duration_sec=duration_sec, power_w=high_w)
            <= temp_budget_c
        ):
            return high_w

        low_w = 0.0
        for _ in range(32):
            mid_w = (low_w + high_w) / 2.0
            if (
                self._predicted_temp_after(duration_sec=duration_sec, power_w=mid_w)
                <= temp_budget_c
            ):
                low_w = mid_w
            else:
                high_w = mid_w
        return low_w

    def _thermal_headroom_mpc_power_cap_plan(
        self,
        *,
        item: PhaseWorkItem,
        temp_budget_c: float,
        sensor_lag_adjustment_c: float,
        model_margin_c: float,
        debt_penalty_c: float,
        debt_recovery_penalty_c: float,
        value_credit_c: float,
        queue_pressure_credit_c: float,
        prefill_utility_credit_c: float,
        job_cost_c: float,
    ) -> dict[str, float] | None:
        del job_cost_c
        scheduler = self.config.scheduler
        if not scheduler.thermal_headroom_mpc_power_capping:
            return None

        full_power_w = self._phase_power_w(item)
        idle_power_w = self.config.thermal.idle_power_w
        active_power_w = full_power_w - idle_power_w
        if active_power_w <= 0:
            return None

        min_power_w = idle_power_w + (
            active_power_w * scheduler.thermal_headroom_mpc_power_cap_min_fraction
        )

        def capped_projection(power_w: float) -> dict[str, float]:
            duration_sec, speed_scale = self._phase_duration_sec_at_power(
                item=item,
                power_w=power_w,
            )
            predicted_temp_c = self._predicted_temp_after(
                duration_sec=duration_sec,
                power_w=power_w,
            )
            effective_predicted_temp_c = (
                predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
            )
            predicted_debt_growth_c_s = (
                self._thermal_headroom_mpc_phase_debt_growth_c_s(
                    effective_current_temp_c=(
                        self.thermal_model.temp_c
                        + sensor_lag_adjustment_c
                        + model_margin_c
                    ),
                    effective_phase_predicted_temp_c=effective_predicted_temp_c,
                    duration_sec=duration_sec,
                )
            )
            action_credit_c = (
                self.config.thermal.safe_temp_limit_c
                - effective_predicted_temp_c
                - self.config.scheduler.uncertainty_margin_c
                - debt_penalty_c
                - debt_recovery_penalty_c
                + value_credit_c
                + queue_pressure_credit_c
                + prefill_utility_credit_c
            )
            return {
                "power_w": power_w,
                "duration_sec": duration_sec,
                "speed_scale": speed_scale,
                "predicted_temp_c": predicted_temp_c,
                "effective_predicted_temp_c": effective_predicted_temp_c,
                "predicted_debt_growth_c_s": predicted_debt_growth_c_s,
                "action_credit_c": action_credit_c,
                "energy_j": power_w * duration_sec,
            }

        min_projection = capped_projection(min_power_w)
        if min_projection["predicted_temp_c"] > temp_budget_c:
            return None

        high_power_w = full_power_w
        best = min_projection
        for _ in range(32):
            mid_power_w = (min_power_w + high_power_w) / 2.0
            projection = capped_projection(mid_power_w)
            if projection["predicted_temp_c"] <= temp_budget_c:
                best = projection
                min_power_w = mid_power_w
            else:
                high_power_w = mid_power_w

        if best["power_w"] >= full_power_w - 1e-6:
            return None
        return best

    def _thermal_headroom_mpc_phase_debt_growth_c_s(
        self,
        *,
        effective_current_temp_c: float,
        effective_phase_predicted_temp_c: float,
        duration_sec: float,
    ) -> float:
        if duration_sec <= 0:
            return 0.0
        threshold_c = self.config.thermal.debt_threshold_c
        current_excess_c = max(0.0, effective_current_temp_c - threshold_c)
        predicted_excess_c = max(0.0, effective_phase_predicted_temp_c - threshold_c)
        return ((current_excess_c + predicted_excess_c) / 2.0) * duration_sec

    def _thermal_headroom_mpc_prefill_utility(
        self,
        *,
        item: PhaseWorkItem,
        predicted_debt_growth_c_s: float,
    ) -> dict[str, float]:
        if item.phase_type != "prefill":
            return {
                "future_decode_units": 0.0,
                "imminent_decode_units": 0.0,
                "deadline_urgency": 0.0,
                "batch_join_factor": 0.0,
                "deadline_utility_units": 0.0,
                "utility_per_debt": 0.0,
                "credit_score": 0.0,
                "score": 0.0,
            }

        runtime = self.requests.get(item.request_id)
        if runtime is None:
            future_decode_units = 1.0
            imminent_decode_units = 1.0
            deadline_urgency = 0.0
        else:
            remaining_prefill_tokens = max(
                1,
                runtime.spec.prompt_tokens - runtime.prefill_tokens_completed,
            )
            if self._prefill_unlocks_decode(item):
                future_decode_units = math.ceil(
                    runtime.spec.output_tokens / self.config.thermal.decode_chunk_tokens
                )
                imminent_decode_units = min(
                    future_decode_units,
                    self.config.thermal.max_decode_batch_size,
                )
            else:
                progress_fraction = min(1.0, item.prompt_tokens / remaining_prefill_tokens)
                future_decode_units = 0.25 * progress_fraction
                imminent_decode_units = future_decode_units
            deadline_urgency = self._thermal_headroom_mpc_prefill_deadline_urgency(
                item,
                runtime=runtime,
            )

        batch_join_factor = self._thermal_headroom_mpc_prefill_batch_join_factor()
        deadline_utility_units = float(imminent_decode_units) * (
            1.0
            + (
                self.config.scheduler.thermal_headroom_mpc_prefill_utility_deadline_weight
                * deadline_urgency
            )
            + (
                self.config.scheduler.thermal_headroom_mpc_prefill_utility_batch_join_weight
                * batch_join_factor
            )
        )

        denominator = max(
            self.config.scheduler.thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s,
            predicted_debt_growth_c_s,
        )
        utility_per_debt = deadline_utility_units / denominator
        return {
            "future_decode_units": float(future_decode_units),
            "imminent_decode_units": float(imminent_decode_units),
            "deadline_urgency": deadline_urgency,
            "batch_join_factor": batch_join_factor,
            "deadline_utility_units": deadline_utility_units,
            "utility_per_debt": utility_per_debt,
            "credit_score": max(0.0, min(1.0, utility_per_debt)),
            "score": max(0.0, min(4.0, utility_per_debt)),
        }

    def _thermal_headroom_mpc_prefill_deadline_urgency(
        self,
        item: PhaseWorkItem,
        *,
        runtime: RequestRuntime,
    ) -> float:
        slo_sec = self.config.request.slo_ms / 1000.0
        if slo_sec <= 0:
            return 0.0

        slack_after_prefill_sec = self._slo_slack_sec(item.request_id) - (
            self._phase_duration_sec(item)
        )
        remaining_decode_tokens = max(
            0,
            runtime.spec.output_tokens - runtime.output_tokens_completed,
        )
        remaining_decode_sec = (
            remaining_decode_tokens / self.config.thermal.decode_tokens_per_sec
        )
        if remaining_decode_sec <= 0:
            remaining_decode_sec = (
                self.config.thermal.decode_chunk_tokens
                / self.config.thermal.decode_tokens_per_sec
            )
        urgency = remaining_decode_sec / max(0.001, slack_after_prefill_sec)
        return max(
            0.0,
            min(
                2.0,
                urgency,
            ),
        )

    def _thermal_headroom_mpc_prefill_batch_join_factor(self) -> float:
        ready_decode_count = self._ready_decode_count()
        if ready_decode_count <= 0:
            return 0.0
        max_batch = max(1, self.config.thermal.max_decode_batch_size)
        partial_batch_size = ready_decode_count % max_batch
        if partial_batch_size == 0:
            return 0.25
        return (max_batch - partial_batch_size) / max_batch

    def _thermal_headroom_mpc_prefill_utility_for_sort(
        self,
        item: PhaseWorkItem,
    ) -> dict[str, float]:
        state = self._system_state()
        _temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        effective_current_temp_c = (
            self.thermal_model.temp_c + sensor_lag_adjustment_c + model_margin_c
        )
        effective_phase_predicted_temp_c = (
            self._phase_predicted_temp_c(item)
            + sensor_lag_adjustment_c
            + model_margin_c
        )
        predicted_debt_growth_c_s = self._thermal_headroom_mpc_phase_debt_growth_c_s(
            effective_current_temp_c=effective_current_temp_c,
            effective_phase_predicted_temp_c=effective_phase_predicted_temp_c,
            duration_sec=self._phase_duration_sec(item),
        )
        return self._thermal_headroom_mpc_prefill_utility(
            item=item,
            predicted_debt_growth_c_s=predicted_debt_growth_c_s,
        )

    def _thermal_headroom_mpc_prefill_utility_enabled(self) -> bool:
        scheduler = self.config.scheduler
        return (
            scheduler.thermal_headroom_mpc_prefill_utility_credit_c > 0
            or scheduler.thermal_headroom_mpc_prefill_utility_score_weight > 0
        )

    def _mixed_prefill_sort_key(
        self,
        item: PhaseWorkItem,
    ) -> tuple[float, int, float, int, int]:
        if (
            self.policy_name == "thermal-headroom-mpc"
            and self._thermal_headroom_mpc_prefill_utility_enabled()
        ):
            utility = self._thermal_headroom_mpc_prefill_utility_for_sort(item)
            unlock_priority = 0 if self._prefill_unlocks_decode(item) else 1
            return (
                -utility["score"],
                unlock_priority,
                self._request_deadline_sec(item.request_id),
                item.sequence,
                item.chunk_index,
            )
        unlock_priority, deadline_sec, sequence, chunk_index = (
            self._prefill_unlock_sort_key(item)
        )
        return 0.0, unlock_priority, deadline_sec, sequence, chunk_index

    def _thermal_headroom_mpc_debt_recovery_pressure(
        self,
        state: SystemState,
    ) -> tuple[float, float]:
        scheduler = self.config.scheduler
        debt_signal_c_s = self._thermal_headroom_mpc_soft_debt_guard_debt_c_s(state)
        if (
            scheduler.thermal_headroom_mpc_debt_recovery_threshold_c_s <= 0
            or scheduler.thermal_headroom_mpc_debt_recovery_headroom_c <= 0
        ):
            return debt_signal_c_s, 0.0
        pressure = (
            debt_signal_c_s
            - scheduler.thermal_headroom_mpc_debt_recovery_threshold_c_s
        ) / scheduler.thermal_headroom_mpc_debt_recovery_max_pressure_c_s
        return debt_signal_c_s, max(0.0, min(1.0, pressure))

    def _thermal_headroom_mpc_debt_recovery_target_c(
        self,
        state: SystemState,
    ) -> float:
        _debt_signal_c_s, pressure = self._thermal_headroom_mpc_debt_recovery_pressure(
            state
        )
        return (
            self.config.thermal.safe_temp_limit_c
            + (state.uncertainty_c or 0.0)
            - (
                pressure
                * self.config.scheduler.thermal_headroom_mpc_debt_recovery_headroom_c
            )
        )

    def _thermal_headroom_mpc_queue_pressure(self, item: PhaseWorkItem) -> float:
        denominator = max(1, self.config.thermal.max_decode_batch_size)
        if item.phase_type == "decode":
            numerator = self._ready_decode_count()
        else:
            numerator = len([ready_item for ready_item in self.ready if ready_item.phase_type == "prefill"])
        return max(0.0, min(1.0, numerator / denominator))

    def _thermal_headroom_mpc_soft_debt_guard(
        self,
        item: PhaseWorkItem,
        guard_debt_c_s: float,
    ) -> bool:
        if item.phase_type != "prefill" or self._prefill_unlocks_decode(item):
            return False
        soft_cap_c_s = self.config.scheduler.thermal_headroom_mpc_debt_soft_cap_c_s
        return soft_cap_c_s > 0 and guard_debt_c_s > soft_cap_c_s

    def _thermal_headroom_mpc_soft_debt_guard_debt_c_s(
        self,
        state: SystemState,
    ) -> float:
        source = self.config.scheduler.thermal_headroom_mpc_soft_debt_guard_debt_source
        if source == "recent":
            recent_debt = state.metadata.get("recent_thermal_debt_c_s")
            return state.thermal_debt_c_s if recent_debt is None else float(recent_debt)
        return state.thermal_debt_c_s

    def _thermal_headroom_mpc_value_credit_c(self, item: PhaseWorkItem) -> float:
        scheduler = self.config.scheduler
        if item.phase_type == "decode":
            return (
                scheduler.thermal_headroom_mpc_decode_value_c
                * self._potential_decode_batch_size(item)
            )

        if self._prefill_unlocks_decode(item):
            future_batch_size = min(
                self.config.thermal.max_decode_batch_size,
                self._ready_decode_count() + 1,
            )
            return (
                scheduler.thermal_headroom_mpc_unlock_prefill_value_c
                + (
                    scheduler.thermal_headroom_mpc_decode_value_c
                    * max(1, future_batch_size)
                )
            )

        value_credit_c = scheduler.thermal_headroom_mpc_nonfinal_prefill_value_c
        if self._ready_decode_count() > 0:
            value_credit_c *= 0.5
        return value_credit_c

    def _thermal_headroom_mpc_score(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision,
    ) -> float:
        if self.config.scheduler.thermal_headroom_mpc_score_mode == "max_weight":
            return self._thermal_headroom_mpc_max_weight_score(item, decision)
        if self.config.scheduler.thermal_headroom_mpc_score_mode == "virtual_queue":
            return self._thermal_headroom_mpc_virtual_queue_score(item, decision)

        scheduler = self.config.scheduler
        if item.phase_type == "decode":
            score = 10.0 + (
                2.0 * self._thermal_headroom_mpc_feasible_decode_batch_size(item)
            )
        elif self._prefill_unlocks_decode(item):
            score = 8.0 + (1.5 * min(
                self.config.thermal.max_decode_batch_size,
                self._ready_decode_count() + 1,
            ))
        else:
            score = 2.0 if self._ready_decode_count() == 0 else 1.0

        slo_sec = self.config.request.slo_ms / 1000.0
        if slo_sec > 0:
            slack_fraction_used = max(
                0.0,
                min(1.0, 1.0 - (self._slo_slack_sec(item.request_id) / slo_sec)),
            )
            score += scheduler.thermal_headroom_mpc_slo_urgency_value_c * slack_fraction_used

        phase_headroom_c = decision.metadata.get("predicted_temp_headroom_c")
        if phase_headroom_c is not None:
            score += max(-5.0, min(5.0, float(phase_headroom_c)))
        action_credit_c = decision.metadata.get("action_credit_c")
        if action_credit_c is not None:
            score += max(-3.0, min(3.0, float(action_credit_c)))
        prefill_utility_score = decision.metadata.get("prefill_utility_score")
        if prefill_utility_score is not None:
            score += (
                scheduler.thermal_headroom_mpc_prefill_utility_score_weight
                * max(0.0, min(4.0, float(prefill_utility_score)))
            )
        score -= min(4.0, self._phase_duration_sec(item))
        if decision.decision == "delay":
            score -= max(0.0, decision.delay_ms / 100.0)
        return score

    def _thermal_headroom_mpc_update_virtual_queues(self) -> None:
        scheduler = self.config.scheduler
        state = self._system_state()
        debt_signal_c_s = self._thermal_headroom_mpc_soft_debt_guard_debt_c_s(state)
        debt_target_c_s = scheduler.thermal_headroom_mpc_vq_debt_target_c_s
        debt_pressure = (
            0.0
            if debt_target_c_s <= 0
            else max(0.0, (debt_signal_c_s - debt_target_c_s) / debt_target_c_s)
        )
        slo_pressure = max(
            0.0,
            self._thermal_headroom_mpc_ready_deadline_pressure()
            - scheduler.thermal_headroom_mpc_vq_slo_target,
        )
        recent_power_w = self._recent_power_w()
        energy_pressure = max(
            0.0,
            (
                recent_power_w - scheduler.thermal_headroom_mpc_vq_energy_target_w
            )
            / scheduler.thermal_headroom_mpc_vq_energy_target_w,
        )

        self._mpc_vq_thermal_debt = self._thermal_headroom_mpc_next_virtual_queue(
            self._mpc_vq_thermal_debt,
            debt_pressure,
        )
        self._mpc_vq_slo = self._thermal_headroom_mpc_next_virtual_queue(
            self._mpc_vq_slo,
            slo_pressure,
        )
        self._mpc_vq_energy = self._thermal_headroom_mpc_next_virtual_queue(
            self._mpc_vq_energy,
            energy_pressure,
        )
        self._mpc_virtual_queue_update_count += 1

    def _thermal_headroom_mpc_next_virtual_queue(
        self,
        current: float,
        increment: float,
    ) -> float:
        scheduler = self.config.scheduler
        return max(
            0.0,
            min(
                scheduler.thermal_headroom_mpc_vq_max,
                (scheduler.thermal_headroom_mpc_vq_decay * current) + increment,
            ),
        )

    def _thermal_headroom_mpc_ready_deadline_pressure(self) -> float:
        if not self.ready:
            return 0.0
        return max(
            self._thermal_headroom_mpc_deadline_pressure(item) for item in self.ready
        )

    def _thermal_headroom_mpc_virtual_queue_score(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision,
    ) -> float:
        scheduler = self.config.scheduler
        metadata = decision.metadata
        phase_value = self._thermal_headroom_mpc_max_weight_phase_value(
            item,
            metadata,
        )
        queue_pressure = float(metadata.get("queue_pressure") or 0.0)
        deadline_pressure = self._thermal_headroom_mpc_deadline_pressure(item)
        predicted_headroom_c = max(
            -5.0,
            min(5.0, float(metadata.get("predicted_temp_headroom_c") or 0.0)),
        )
        predicted_debt_growth_c_s = max(
            0.0,
            float(metadata.get("predicted_debt_growth_c_s") or 0.0),
        )
        debt_pressure = max(
            0.0,
            min(2.0, float(metadata.get("debt_recovery_pressure") or 0.0)),
        )
        debt_cost = predicted_debt_growth_c_s * (1.0 + debt_pressure)
        energy_cost = max(0.0, float(metadata.get("phase_energy_j") or 0.0))
        duration_cost = max(0.0, self._phase_duration_sec(item))

        deadline_weight = (
            scheduler.thermal_headroom_mpc_max_weight_deadline
            + (scheduler.thermal_headroom_mpc_vq_slo_weight * self._mpc_vq_slo)
        )
        debt_weight = (
            scheduler.thermal_headroom_mpc_max_weight_debt
            + (
                scheduler.thermal_headroom_mpc_vq_debt_weight
                * self._mpc_vq_thermal_debt
            )
        )
        energy_weight = (
            scheduler.thermal_headroom_mpc_max_weight_energy
            + (
                scheduler.thermal_headroom_mpc_vq_energy_weight
                * self._mpc_vq_energy
            )
        )

        score = (
            scheduler.thermal_headroom_mpc_max_weight_phase_value * phase_value
            + scheduler.thermal_headroom_mpc_max_weight_queue * queue_pressure
            + deadline_weight * deadline_pressure
            + scheduler.thermal_headroom_mpc_max_weight_headroom * predicted_headroom_c
            - debt_weight * debt_cost
            - energy_weight * energy_cost
            - duration_cost
        )
        if decision.decision == "delay":
            score -= 4.0 + max(0.0, decision.delay_ms / 100.0)

        metadata["virtual_queue_score"] = score
        metadata["virtual_queue_thermal_debt"] = self._mpc_vq_thermal_debt
        metadata["virtual_queue_slo"] = self._mpc_vq_slo
        metadata["virtual_queue_energy"] = self._mpc_vq_energy
        metadata["virtual_queue_deadline_weight"] = deadline_weight
        metadata["virtual_queue_debt_weight"] = debt_weight
        metadata["virtual_queue_energy_weight"] = energy_weight
        metadata["virtual_queue_phase_value"] = phase_value
        metadata["virtual_queue_queue_pressure"] = queue_pressure
        metadata["virtual_queue_deadline_pressure"] = deadline_pressure
        metadata["virtual_queue_debt_cost"] = debt_cost
        metadata["virtual_queue_energy_cost_j"] = energy_cost
        return score

    def _thermal_headroom_mpc_max_weight_score(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision,
    ) -> float:
        scheduler = self.config.scheduler
        metadata = decision.metadata
        phase_value = self._thermal_headroom_mpc_max_weight_phase_value(
            item,
            metadata,
        )
        queue_pressure = float(metadata.get("queue_pressure") or 0.0)
        deadline_pressure = self._thermal_headroom_mpc_deadline_pressure(item)
        predicted_headroom_c = max(
            -5.0,
            min(5.0, float(metadata.get("predicted_temp_headroom_c") or 0.0)),
        )
        predicted_debt_growth_c_s = max(
            0.0,
            float(metadata.get("predicted_debt_growth_c_s") or 0.0),
        )
        debt_pressure = max(
            0.0,
            min(2.0, float(metadata.get("debt_recovery_pressure") or 0.0)),
        )
        debt_cost = predicted_debt_growth_c_s * (1.0 + debt_pressure)
        energy_cost = max(0.0, float(metadata.get("phase_energy_j") or 0.0))
        duration_cost = max(0.0, self._phase_duration_sec(item))

        score = (
            scheduler.thermal_headroom_mpc_max_weight_phase_value * phase_value
            + scheduler.thermal_headroom_mpc_max_weight_queue * queue_pressure
            + scheduler.thermal_headroom_mpc_max_weight_deadline * deadline_pressure
            + scheduler.thermal_headroom_mpc_max_weight_headroom * predicted_headroom_c
            - scheduler.thermal_headroom_mpc_max_weight_debt * debt_cost
            - scheduler.thermal_headroom_mpc_max_weight_energy * energy_cost
            - duration_cost
        )
        if decision.decision == "delay":
            score -= 4.0 + max(0.0, decision.delay_ms / 100.0)

        metadata["max_weight_score"] = score
        metadata["max_weight_phase_value"] = phase_value
        metadata["max_weight_queue_pressure"] = queue_pressure
        metadata["max_weight_deadline_pressure"] = deadline_pressure
        metadata["max_weight_predicted_headroom_c"] = predicted_headroom_c
        metadata["max_weight_debt_cost"] = debt_cost
        metadata["max_weight_energy_cost_j"] = energy_cost
        return score

    def _thermal_headroom_mpc_max_weight_phase_value(
        self,
        item: PhaseWorkItem,
        metadata: dict[str, Any],
    ) -> float:
        if item.phase_type == "decode":
            return max(
                1.0,
                float(metadata.get("thermal_feasible_decode_batch_size") or 1.0),
            )

        if self._prefill_unlocks_decode(item):
            max_batch = max(1, self.config.thermal.max_decode_batch_size)
            imminent_decode_units = float(
                metadata.get("prefill_imminent_decode_units") or 1.0
            )
            deadline_units = float(
                metadata.get("prefill_deadline_utility_units")
                or imminent_decode_units
            )
            return 1.0 + (deadline_units / max_batch)

        active_chunk_tokens = self._active_prefill_chunk_tokens() or item.prompt_tokens
        chunk_progress = item.prompt_tokens / max(1, active_chunk_tokens)
        return 0.25 + max(0.0, min(1.0, chunk_progress))

    def _thermal_headroom_mpc_deadline_pressure(self, item: PhaseWorkItem) -> float:
        slo_sec = self.config.request.slo_ms / 1000.0
        if slo_sec <= 0:
            return 0.0
        slack_sec = self._slo_slack_sec(item.request_id)
        return max(0.0, min(2.0, 1.0 - (slack_sec / slo_sec)))

    def _decode_batch_items(
        self,
        first_item: PhaseWorkItem,
        first_decision: ControlDecision | None,
    ) -> list[tuple[PhaseWorkItem, ControlDecision | None]]:
        batch: list[tuple[PhaseWorkItem, ControlDecision | None]] = [
            (first_item, first_decision)
        ]
        candidates = [
            item
            for item in self.ready
            if item is not first_item and item.phase_type == "decode"
        ]
        for item in sorted(candidates, key=self._decode_batch_sort_key):
            if len(batch) >= self.config.thermal.max_decode_batch_size:
                break
            decision = self._decide(item)
            if decision.decision == "delay":
                continue
            candidate_items = [batch_item for batch_item, _ in batch]
            candidate_items.append(item)
            if (
                self.policy_name == "thermal-headroom-mpc"
                and not self._thermal_headroom_mpc_decode_batch_temp_safe(
                    candidate_items
                )
            ):
                self._mpc_decode_batch_thermal_reject_count += 1
                continue
            if (
                self.policy_name == "thermal-headroom-mpc"
                and not self._thermal_headroom_mpc_decode_batch_recovery_safe(
                    candidate_items
                )
            ):
                self._mpc_decode_batch_debt_recovery_reject_count += 1
                continue
            batch.append((item, decision))
        if self.policy_name == "thermal-headroom-mpc" and len(batch) > 1:
            self._mpc_decode_batch_growth_count += len(batch) - 1
        return batch

    def _decode_batch_sort_key(self, item: PhaseWorkItem) -> tuple[float, int, int]:
        if self.policy_name == "slo-fifo":
            deadline_sec = self.requests[item.request_id].spec.arrival_sec + (
                self.config.request.slo_ms / 1000.0
            )
            return deadline_sec, item.sequence, item.chunk_index
        return item.ready_sec, item.sequence, item.chunk_index

    def _ready_decode_count(self) -> int:
        return sum(1 for item in self.ready if item.phase_type == "decode")

    def _potential_decode_batch_size(self, item: PhaseWorkItem) -> int:
        if item.phase_type != "decode":
            return 0
        return min(self.config.thermal.max_decode_batch_size, self._ready_decode_count())

    def _thermal_headroom_mpc_feasible_decode_batch_size(
        self,
        first_item: PhaseWorkItem,
    ) -> int:
        return len(self._thermal_headroom_mpc_feasible_decode_batch_items(first_item))

    def _thermal_headroom_mpc_feasible_decode_batch_items(
        self,
        first_item: PhaseWorkItem,
    ) -> list[PhaseWorkItem]:
        if first_item.phase_type != "decode":
            return []
        batch = [first_item]
        candidates = [
            item
            for item in self.ready
            if item is not first_item and item.phase_type == "decode"
        ]
        for item in sorted(candidates, key=self._decode_batch_sort_key):
            if len(batch) >= self.config.thermal.max_decode_batch_size:
                break
            candidate_batch = [*batch, item]
            if (
                self._thermal_headroom_mpc_decode_batch_temp_safe(candidate_batch)
                and self._thermal_headroom_mpc_decode_batch_recovery_safe(candidate_batch)
            ):
                batch.append(item)
        return batch

    def _thermal_headroom_mpc_decode_batch_temp_safe(
        self,
        decode_items: list[PhaseWorkItem],
    ) -> bool:
        if not decode_items:
            return False
        projection = self._thermal_headroom_mpc_decode_batch_projection(decode_items)
        return bool(projection["effective_predicted_temp_c"] <= projection["safe_limit_c"])

    def _thermal_headroom_mpc_decode_batch_recovery_safe(
        self,
        decode_items: list[PhaseWorkItem],
    ) -> bool:
        if len(decode_items) <= 1:
            return True
        projection = self._thermal_headroom_mpc_decode_batch_projection(decode_items)
        return bool(
            projection["effective_predicted_temp_c"]
            <= projection["debt_recovery_target_c"]
        )

    def _thermal_headroom_mpc_decode_batch_projection(
        self,
        decode_items: list[PhaseWorkItem],
    ) -> dict[str, float]:
        state = self._system_state()
        _slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        duration_sec = self._decode_batch_duration_sec(decode_items)
        power_w = self._decode_batch_power_w(len(decode_items))
        predicted_temp_c = self._predicted_temp_after(
            duration_sec=duration_sec,
            power_w=power_w,
        )
        return {
            "batch_size": float(len(decode_items)),
            "duration_sec": duration_sec,
            "power_w": power_w,
            "predicted_temp_c": predicted_temp_c,
            "effective_predicted_temp_c": (
                predicted_temp_c + sensor_lag_adjustment_c + model_margin_c
            ),
            "safe_limit_c": (
                self.config.thermal.safe_temp_limit_c + (state.uncertainty_c or 0.0)
            ),
            "debt_recovery_target_c": (
                self._thermal_headroom_mpc_debt_recovery_target_c(state)
            ),
        }

    def _decode_window_sort_key(self, item: PhaseWorkItem) -> tuple[int, float, int, int]:
        if item.phase_type == "decode":
            return 0, item.ready_sec, item.sequence, item.chunk_index
        return self._prefill_unlock_sort_key(item)

    def _prefill_unlock_sort_key(self, item: PhaseWorkItem) -> tuple[int, float, int, int]:
        unlocks_decode = self._prefill_unlocks_decode(item)
        deadline_sec = self._request_deadline_sec(item.request_id)
        return 1 if unlocks_decode else 2, deadline_sec, item.sequence, item.chunk_index

    def _best_decode_unlocking_prefill(
        self,
        items: list[PhaseWorkItem],
    ) -> PhaseWorkItem | None:
        unlocking = [item for item in items if self._prefill_unlocks_decode(item)]
        if not unlocking:
            return None
        return min(unlocking, key=self._prefill_unlock_sort_key)

    def _best_prefill_investment(
        self,
        items: list[PhaseWorkItem],
    ) -> PhaseWorkItem | None:
        return self._best_decode_unlocking_prefill(items) or min(
            items,
            key=self._prefill_unlock_sort_key,
            default=None,
        )

    def _prefill_unlocks_decode(self, item: PhaseWorkItem) -> bool:
        if item.phase_type != "prefill":
            return False
        runtime = self.requests.get(item.request_id)
        if runtime is None:
            return True
        return runtime.prefill_tokens_completed + item.prompt_tokens >= runtime.spec.prompt_tokens

    def _oldest_decode_slo_slack_sec(self, items: list[PhaseWorkItem]) -> float:
        if not items:
            return 0.0
        return min(self._slo_slack_sec(item.request_id) for item in items)

    def _slo_slack_sec(self, request_id: str) -> float:
        runtime = self.requests.get(request_id)
        if runtime is None:
            return self.config.request.slo_ms / 1000.0
        return self._request_deadline_sec(request_id) - self.thermal_model.time_sec

    def _request_deadline_sec(self, request_id: str) -> float:
        runtime = self.requests.get(request_id)
        if runtime is None:
            return self.thermal_model.time_sec + (self.config.request.slo_ms / 1000.0)
        return runtime.spec.arrival_sec + (self.config.request.slo_ms / 1000.0)

    def _phase_predicted_temp_c(self, item: PhaseWorkItem) -> float:
        duration_sec = self._phase_duration_sec(item)
        power_w = self._phase_power_w(item)
        return self._predicted_temp_after(duration_sec=duration_sec, power_w=power_w)

    def _predicted_temp_after(self, *, duration_sec: float, power_w: float) -> float:
        return self.thermal_model.predict_temp_after(
            duration_sec=duration_sec,
            power_w=power_w,
        )

    def _thermal_headroom_mpc_effective_temp_terms(
        self,
        state: SystemState,
    ) -> tuple[float, float, float]:
        scheduler = self.config.scheduler
        temp_slope_c_per_sec = _metadata_float(
            state.metadata,
            "recent_temperature_slope_c_per_sec",
            fallback=_metadata_float(
                state.metadata,
                "temperature_slope_c_per_sec",
                fallback=0.0,
            ),
        )
        sensor_lag_adjustment_c = (
            scheduler.thermal_headroom_mpc_sensor_lag_sec * temp_slope_c_per_sec
        )
        model_margin_c = scheduler.thermal_headroom_mpc_model_margin_c
        return temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c

    def _system_state(self) -> SystemState:
        scheduler = self.config.scheduler
        thermal = self.config.thermal
        samples = _sample_dicts(self.thermal_model.samples)
        event_ts_ns = self.thermal_model.ts_ns
        recent_change = recent_temperature_change_c(
            samples,
            window_sec=scheduler.recent_window_sec,
            end_ts_ns=event_ts_ns,
        )
        slope = (
            recent_change / scheduler.recent_window_sec
            if recent_change is not None and scheduler.recent_window_sec > 0
            else self.thermal_model.last_slope_c_per_sec
        )
        horizon_power_w = self._recent_power_w()
        predicted_temp_c = self.thermal_model.predict_temp_after(
            duration_sec=scheduler.prediction_horizon_sec,
            power_w=horizon_power_w,
        )
        return SystemState(
            ts_ns=event_ts_ns,
            gpu_uuid="GPU-llm-serving-sim",
            current_temp_c=self.thermal_model.temp_c,
            predicted_temp_c=predicted_temp_c,
            uncertainty_c=scheduler.uncertainty_margin_c,
            throttle_active=self.thermal_model.throttle_active,
            thermal_debt_c_s=thermal_debt_c_s(
                samples,
                threshold_c=thermal.debt_threshold_c,
            ),
            metadata={
                "temperature_slope_c_per_sec": slope,
                "recent_thermal_debt_c_s": thermal_debt_c_s(
                    samples,
                    threshold_c=thermal.debt_threshold_c,
                    window_sec=scheduler.debt_window_sec,
                    end_ts_ns=event_ts_ns,
                ),
                "thermal_debt_window_sec": scheduler.debt_window_sec,
                "recent_temperature_change_c": recent_change,
                "recent_temperature_slope_c_per_sec": slope,
                "temperature_response_window_sec": scheduler.recent_window_sec,
                "prediction_model": "rc_exponential",
                "prediction_horizon_sec": scheduler.prediction_horizon_sec,
                "prediction_horizon_power_w": horizon_power_w,
                "predicted_temp_headroom_c": thermal.safe_temp_limit_c - predicted_temp_c,
                "current_temp_headroom_c": (
                    thermal.safe_temp_limit_c - self.thermal_model.temp_c
                ),
            },
        )

    def _recent_power_w(self) -> float:
        for sample in reversed(self.thermal_model.samples):
            if sample.power_draw_w is not None:
                return sample.power_draw_w
        return self.config.thermal.idle_power_w

    def _job_descriptor(self, item: PhaseWorkItem) -> JobDescriptor:
        required_credit_c = self._phase_credit_cost_c(item)
        return JobDescriptor(
            job_id=item.job_id,
            workload_name=self.config.experiment_name,
            workload_class=item.phase_type,
            batch_size=1,
            metadata={
                "phase_key": item.phase_type,
                "phase_job_index": item.chunk_index,
                "previous_phase_class": item.previous_phase_type,
                "previous_phase_key": item.previous_phase_type,
                "required_credit_c": required_credit_c,
                "request_id": item.request_id,
                "token_count": item.token_count,
            },
        )

    def _phase_credit_cost_c(self, item: PhaseWorkItem) -> float:
        scheduler = self.config.scheduler
        if item.phase_type != "prefill":
            return scheduler.thermal_credit_decode_cost_c
        runtime = self.requests.get(item.request_id)
        if runtime is None or runtime.spec.prompt_tokens <= 0:
            return scheduler.thermal_credit_prefill_cost_c
        chunk_fraction = item.prompt_tokens / runtime.spec.prompt_tokens
        return scheduler.thermal_credit_prefill_cost_c * max(0.05, min(1.0, chunk_fraction))

    def _run_phase(self, item: PhaseWorkItem, decision: ControlDecision | None) -> None:
        self.ready.remove(item)
        runtime = self.requests[item.request_id]
        if item.phase_type == "prefill" and runtime.prefill_start_sec is None:
            runtime.prefill_start_sec = self.thermal_model.time_sec

        start_sec = self.thermal_model.time_sec
        phase_duration_sec, phase_power_w, speed_scale = self._phase_execution_plan(
            item,
            decision,
        )
        power_capped_execution = self._decision_uses_power_cap(decision)
        if power_capped_execution:
            self._power_capped_phase_count += 1
            if self.policy_name == "thermal-headroom-mpc":
                self._mpc_power_capped_phase_count += 1
        decision_event_metadata = self._decision_event_metadata(decision)
        self._log_event(
            "job_start",
            job_id=item.job_id,
            workload_name=self.config.experiment_name,
            workload_class=item.phase_type,
            prompt_tokens=item.prompt_tokens or None,
            output_tokens=item.output_tokens or None,
            batch_size=1,
            concurrency=1,
            metadata={
                "request_id": item.request_id,
                "phase_type": item.phase_type,
                "chunk_index": item.chunk_index,
                "phase_key": item.phase_type,
                "previous_phase_type": item.previous_phase_type,
                "scheduler_policy": self.policy_name,
                "admission_decision": decision.decision if decision else None,
                "admission_reason": decision.reason if decision else None,
                "admission_delay_ms": decision.delay_ms if decision else 0,
                "power_capped_execution": power_capped_execution,
                "execution_power_w": phase_power_w,
                "execution_duration_sec": phase_duration_sec,
                "execution_speed_scale": speed_scale,
                **decision_event_metadata,
            },
        )
        self.thermal_model.advance(
            duration_sec=phase_duration_sec,
            power_w=phase_power_w,
            utilization_pct=92.0 if item.phase_type == "prefill" else 58.0,
        )
        latency_ms = (self.thermal_model.time_sec - start_sec) * 1000.0
        self._log_event(
            "job_end",
            job_id=item.job_id,
            workload_name=self.config.experiment_name,
            workload_class=item.phase_type,
            prompt_tokens=item.prompt_tokens or None,
            output_tokens=item.output_tokens or None,
            batch_size=1,
            concurrency=1,
            latency_ms=latency_ms,
            success=True,
            metadata={
                "request_id": item.request_id,
                "phase_type": item.phase_type,
                "chunk_index": item.chunk_index,
                "phase_key": item.phase_type,
                "duration_sec": phase_duration_sec,
                "power_w": phase_power_w,
                "power_capped_execution": power_capped_execution,
                "execution_speed_scale": speed_scale,
                **decision_event_metadata,
            },
        )
        self._complete_phase(item)
        self._admit_arrivals()

    def _decision_event_metadata(
        self,
        decision: ControlDecision | None,
    ) -> dict[str, Any]:
        if decision is None:
            return {}
        metadata = decision.metadata
        copied_prefixes = ("mpc_fifo_power_cap_", "mpc_sparse_fifo_")
        copied_keys = {
            "current_temp_c",
            "predicted_temp_headroom_c",
            "predicted_debt_growth_c_s",
            "power_capped_predicted_temp_c",
            "power_capped_effective_predicted_temp_c",
            "power_capped_predicted_debt_growth_c_s",
        }
        return {
            key: value
            for key, value in metadata.items()
            if key in copied_keys
            or any(key.startswith(prefix) for prefix in copied_prefixes)
        }

    def _phase_execution_plan(
        self,
        item: PhaseWorkItem,
        decision: ControlDecision | None,
    ) -> tuple[float, float, float]:
        if self._decision_uses_power_cap(decision) and decision is not None:
            duration_sec = decision.metadata.get("power_capped_duration_sec")
            power_w = decision.metadata.get("power_capped_power_w")
            speed_scale = decision.metadata.get("power_capped_speed_scale")
            if duration_sec is not None and power_w is not None and speed_scale is not None:
                return float(duration_sec), float(power_w), float(speed_scale)
        return self._phase_duration_sec(item), self._phase_power_w(item), 1.0

    def _run_decode_batch(
        self,
        first_item: PhaseWorkItem,
        first_decision: ControlDecision | None,
    ) -> None:
        batch = self._decode_batch_items(first_item, first_decision)
        batch_items = [item for item, _decision in batch]
        batch_decisions = {item.job_id: decision for item, decision in batch}
        mixed_prefill_batch = self._mixed_prefill_batch(batch_items)
        mixed_prefill_items = [item for item, _decision in mixed_prefill_batch]
        mixed_prefill_decisions = {
            item.job_id: decision for item, decision in mixed_prefill_batch
        }
        mixed_items = [*batch_items, *mixed_prefill_items]
        batch_ids = [item.job_id for item in batch_items]
        mixed_batch_ids = [item.job_id for item in mixed_items]
        batch_size = len(batch_items)
        self._decode_batch_sizes.append(batch_size)
        if mixed_prefill_items:
            self._mixed_batch_sizes.append(len(mixed_items))
            self._mixed_prefill_counts.append(len(mixed_prefill_items))
        for item in mixed_items:
            self.ready.remove(item)
        for item in mixed_prefill_items:
            runtime = self.requests[item.request_id]
            if runtime.prefill_start_sec is None:
                runtime.prefill_start_sec = self.thermal_model.time_sec

        start_sec = self.thermal_model.time_sec
        phase_duration_sec = self._mixed_batch_duration_sec(
            decode_items=batch_items,
            prefill_items=mixed_prefill_items,
        )
        phase_power_w = self._mixed_batch_power_w(
            decode_items=batch_items,
            prefill_items=mixed_prefill_items,
        )
        total_batch_size = len(mixed_items)
        for item in batch_items:
            decision = batch_decisions[item.job_id]
            self._log_event(
                "job_start",
                job_id=item.job_id,
                workload_name=self.config.experiment_name,
                workload_class=item.phase_type,
                output_tokens=item.output_tokens or None,
                batch_size=total_batch_size,
                concurrency=total_batch_size,
                metadata={
                    "request_id": item.request_id,
                    "phase_type": item.phase_type,
                    "chunk_index": item.chunk_index,
                    "phase_key": item.phase_type,
                    "previous_phase_type": item.previous_phase_type,
                    "scheduler_policy": self.policy_name,
                    "admission_decision": decision.decision if decision else None,
                    "admission_reason": decision.reason if decision else None,
                    "admission_delay_ms": decision.delay_ms if decision else 0,
                    "decode_batch_size": batch_size,
                    "decode_batch_job_ids": batch_ids,
                    "mixed_batch_size": total_batch_size,
                    "mixed_batch_job_ids": mixed_batch_ids,
                    "mixed_prefill_count": len(mixed_prefill_items),
                },
            )
        for item in mixed_prefill_items:
            decision = mixed_prefill_decisions[item.job_id]
            self._log_event(
                "job_start",
                job_id=item.job_id,
                workload_name=self.config.experiment_name,
                workload_class=item.phase_type,
                prompt_tokens=item.prompt_tokens or None,
                batch_size=total_batch_size,
                concurrency=total_batch_size,
                metadata={
                    "request_id": item.request_id,
                    "phase_type": item.phase_type,
                    "chunk_index": item.chunk_index,
                    "phase_key": item.phase_type,
                    "previous_phase_type": item.previous_phase_type,
                    "scheduler_policy": self.policy_name,
                    "admission_decision": decision.decision if decision else None,
                    "admission_reason": decision.reason if decision else None,
                    "admission_delay_ms": decision.delay_ms if decision else 0,
                    "decode_batch_size": batch_size,
                    "decode_batch_job_ids": batch_ids,
                    "mixed_batch_size": total_batch_size,
                    "mixed_batch_job_ids": mixed_batch_ids,
                    "mixed_prefill_count": len(mixed_prefill_items),
                },
            )

        self.thermal_model.advance(
            duration_sec=phase_duration_sec,
            power_w=phase_power_w,
            utilization_pct=min(97.0, 52.0 + batch_size * 8.0 + len(mixed_prefill_items) * 12.0),
        )
        latency_ms = (self.thermal_model.time_sec - start_sec) * 1000.0
        for item in mixed_items:
            self._log_event(
                "job_end",
                job_id=item.job_id,
                workload_name=self.config.experiment_name,
                workload_class=item.phase_type,
                prompt_tokens=item.prompt_tokens or None,
                output_tokens=item.output_tokens or None,
                batch_size=total_batch_size,
                concurrency=total_batch_size,
                latency_ms=latency_ms,
                success=True,
                metadata={
                    "request_id": item.request_id,
                    "phase_type": item.phase_type,
                    "chunk_index": item.chunk_index,
                    "phase_key": item.phase_type,
                    "duration_sec": phase_duration_sec,
                    "power_w": phase_power_w,
                    "decode_batch_size": batch_size,
                    "decode_batch_job_ids": batch_ids,
                    "mixed_batch_size": total_batch_size,
                    "mixed_batch_job_ids": mixed_batch_ids,
                    "mixed_prefill_count": len(mixed_prefill_items),
                },
            )
        for item in mixed_prefill_items:
            self._complete_phase(item)
        for item in batch_items:
            self._complete_phase(item)
        self._admit_arrivals()

    def _mixed_prefill_batch(
        self,
        decode_items: list[PhaseWorkItem],
    ) -> list[tuple[PhaseWorkItem, ControlDecision | None]]:
        if self.policy_name not in _PHASE_WINDOW_POLICY_NAMES:
            return []
        open_slots = self.config.thermal.max_decode_batch_size - len(decode_items)
        open_slots = min(
            open_slots,
            self.config.scheduler.thermal_credit_window_max_mixed_prefill_items,
        )
        if open_slots <= 0:
            return []

        selected: list[tuple[PhaseWorkItem, ControlDecision | None]] = []
        prefill_candidates = [
            item for item in self.ready if item.phase_type == "prefill"
        ]
        for item in sorted(prefill_candidates, key=self._mixed_prefill_sort_key):
            if len(selected) >= open_slots:
                break
            candidate_prefills = [selected_item for selected_item, _ in selected]
            candidate_prefills.append(item)
            if not self._decode_slack_allows_mixed_batch(
                decode_items=decode_items,
                prefill_items=candidate_prefills,
            ):
                continue
            if not self._mixed_batch_temp_safe(
                decode_items=decode_items,
                prefill_items=candidate_prefills,
            ):
                continue
            if not self._mixed_prefill_value_ok(
                decode_items=decode_items,
                prefill_items=candidate_prefills,
            ):
                continue
            decision = self._decide(item)
            if decision.decision == "delay":
                continue
            selected.append((item, decision))
        return selected

    def _decode_slack_allows_mixed_batch(
        self,
        *,
        decode_items: list[PhaseWorkItem],
        prefill_items: list[PhaseWorkItem],
    ) -> bool:
        if not decode_items or not prefill_items:
            return False
        decode_duration_sec = self._decode_batch_duration_sec(decode_items)
        mixed_duration_sec = self._mixed_batch_duration_sec(
            decode_items=decode_items,
            prefill_items=prefill_items,
        )
        extra_delay_sec = max(0.0, mixed_duration_sec - decode_duration_sec)
        min_slack_sec = self.config.scheduler.thermal_credit_min_delay_ms / 1000.0
        return self._oldest_decode_slo_slack_sec(decode_items) > (
            extra_delay_sec + min_slack_sec
        )

    def _mixed_batch_temp_safe(
        self,
        *,
        decode_items: list[PhaseWorkItem],
        prefill_items: list[PhaseWorkItem],
    ) -> bool:
        predicted_temp_c = self._predicted_temp_after(
            duration_sec=self._mixed_batch_duration_sec(
                decode_items=decode_items,
                prefill_items=prefill_items,
            ),
            power_w=self._mixed_batch_power_w(
                decode_items=decode_items,
                prefill_items=prefill_items,
            ),
        )
        return predicted_temp_c <= (
            self.config.thermal.safe_temp_limit_c
            + self.config.scheduler.uncertainty_margin_c
        )

    def _mixed_prefill_value_ok(
        self,
        *,
        decode_items: list[PhaseWorkItem],
        prefill_items: list[PhaseWorkItem],
    ) -> bool:
        if any(self._prefill_unlocks_decode(item) for item in prefill_items):
            return True
        decode_duration_sec = self._decode_batch_duration_sec(decode_items)
        if decode_duration_sec <= 0:
            return False
        prefill_duration_sec = sum(
            self._phase_duration_sec(item) for item in prefill_items
        )
        headroom_c = max(
            0.0,
            self.config.thermal.safe_temp_limit_c - self.thermal_model.temp_c,
        )
        headroom_bonus_c = max(
            0.0,
            headroom_c
            - self.config.scheduler.thermal_credit_window_headroom_ratio_bonus_floor_c,
        )
        effective_ratio = (
            self.config.scheduler.thermal_credit_window_nonfinal_prefill_decode_ratio
            + (
                headroom_bonus_c
                * self.config.scheduler.thermal_credit_window_headroom_ratio_bonus_per_c
            )
        )
        return prefill_duration_sec <= (
            decode_duration_sec
            * effective_ratio
        )

    def _phase_duration_sec(self, item: PhaseWorkItem) -> float:
        thermal = self.config.thermal
        if item.phase_type == "prefill":
            duration_sec = self._prefill_duration_sec(item.prompt_tokens)
        else:
            duration_sec = (
                (thermal.decode_base_ms / 1000.0)
                + (item.output_tokens / thermal.decode_tokens_per_sec)
            )
        if self.thermal_model.throttle_active:
            return duration_sec * thermal.throttle_slowdown_factor
        return duration_sec

    def _phase_duration_sec_at_power(
        self,
        *,
        item: PhaseWorkItem,
        power_w: float,
    ) -> tuple[float, float]:
        thermal = self.config.thermal
        scheduler = self.config.scheduler
        full_power_w = self._phase_power_w(item)
        active_full_w = max(1e-9, full_power_w - thermal.idle_power_w)
        active_power_w = max(0.0, power_w - thermal.idle_power_w)
        active_fraction = max(
            scheduler.thermal_headroom_mpc_power_cap_min_fraction,
            min(1.0, active_power_w / active_full_w),
        )
        speed_scale = active_fraction ** (
            scheduler.thermal_headroom_mpc_power_cap_speed_exponent
        )
        speed_scale = max(1e-6, min(1.0, speed_scale))

        if item.phase_type == "prefill":
            base_sec = thermal.prefill_base_ms / 1000.0
            work_sec = item.prompt_tokens / thermal.prefill_tokens_per_sec
        else:
            base_sec = thermal.decode_base_ms / 1000.0
            work_sec = item.output_tokens / thermal.decode_tokens_per_sec
        duration_sec = base_sec + (work_sec / speed_scale)
        if self.thermal_model.throttle_active:
            duration_sec *= thermal.throttle_slowdown_factor
        return duration_sec, speed_scale

    def _prefill_duration_sec(self, token_count: int) -> float:
        thermal = self.config.thermal
        duration_sec = (
            (thermal.prefill_base_ms / 1000.0)
            + (token_count / thermal.prefill_tokens_per_sec)
        )
        if self.thermal_model.throttle_active:
            return duration_sec * thermal.throttle_slowdown_factor
        return duration_sec

    def _phase_power_w(self, item: PhaseWorkItem) -> float:
        if item.phase_type == "prefill":
            return self.config.thermal.prefill_power_w
        return self.config.thermal.decode_power_w

    def _decode_batch_duration_sec(self, items: list[PhaseWorkItem]) -> float:
        thermal = self.config.thermal
        batch_size = len(items)
        total_output_tokens = sum(item.output_tokens for item in items)
        throughput_scale = 1.0 + (thermal.decode_batch_efficiency * (batch_size - 1))
        duration_sec = (
            (thermal.decode_base_ms / 1000.0)
            + (total_output_tokens / (thermal.decode_tokens_per_sec * throughput_scale))
        )
        if self.thermal_model.throttle_active:
            return duration_sec * thermal.throttle_slowdown_factor
        return duration_sec

    def _decode_batch_power_w(self, batch_size: int) -> float:
        thermal = self.config.thermal
        return thermal.decode_power_w + (
            max(0, batch_size - 1) * thermal.decode_batch_extra_power_w
        )

    def _mixed_batch_duration_sec(
        self,
        *,
        decode_items: list[PhaseWorkItem],
        prefill_items: list[PhaseWorkItem],
    ) -> float:
        decode_duration_sec = self._decode_batch_duration_sec(decode_items)
        if not prefill_items:
            return decode_duration_sec
        prefill_duration_sec = sum(
            self._phase_duration_sec(item) for item in prefill_items
        )
        overlapped_sec = min(decode_duration_sec, prefill_duration_sec)
        serial_sec = max(decode_duration_sec, prefill_duration_sec)
        return serial_sec + (
            (1.0 - self.config.thermal.mixed_batch_overlap_fraction) * overlapped_sec
        )

    def _mixed_batch_power_w(
        self,
        *,
        decode_items: list[PhaseWorkItem],
        prefill_items: list[PhaseWorkItem],
    ) -> float:
        decode_power_w = self._decode_batch_power_w(len(decode_items))
        if not prefill_items:
            return decode_power_w
        prefill_power_w = self.config.thermal.prefill_power_w
        return max(decode_power_w, prefill_power_w) + (
            self.config.thermal.mixed_batch_extra_power_fraction
            * min(decode_power_w, prefill_power_w)
        )

    def _complete_phase(self, item: PhaseWorkItem) -> None:
        runtime = self.requests[item.request_id]
        spec = runtime.spec
        if item.phase_type == "prefill":
            runtime.prefill_tokens_completed += item.prompt_tokens
            self._prefill_chunk_sizes.append(item.prompt_tokens)
            if runtime.prefill_tokens_completed < spec.prompt_tokens:
                self._push_ready(
                    PhaseWorkItem(
                        request_id=item.request_id,
                        phase_type="prefill",
                        ready_sec=self.thermal_model.time_sec,
                        sequence=self._next_sequence(),
                        prompt_tokens=self._next_prefill_chunk_tokens(
                            spec=spec,
                            completed_tokens=runtime.prefill_tokens_completed,
                        ),
                        chunk_index=item.chunk_index + 1,
                        previous_phase_type="prefill",
                    )
                )
                return

            chunk_tokens = min(self.config.thermal.decode_chunk_tokens, spec.output_tokens)
            if chunk_tokens <= 0:
                self._complete_request(runtime)
                return
            self._push_ready(
                PhaseWorkItem(
                    request_id=item.request_id,
                    phase_type="decode",
                    ready_sec=self.thermal_model.time_sec,
                    sequence=self._next_sequence(),
                    output_tokens=chunk_tokens,
                    chunk_index=0,
                    previous_phase_type="prefill",
                )
            )
            return

        runtime.output_tokens_completed += item.output_tokens
        if runtime.first_token_sec is None:
            runtime.first_token_sec = self.thermal_model.time_sec
        if runtime.output_tokens_completed >= spec.output_tokens:
            self._complete_request(runtime)
            return
        next_chunk = min(
            self.config.thermal.decode_chunk_tokens,
            spec.output_tokens - runtime.output_tokens_completed,
        )
        self._push_ready(
            PhaseWorkItem(
                request_id=item.request_id,
                phase_type="decode",
                ready_sec=self.thermal_model.time_sec,
                sequence=self._next_sequence(),
                output_tokens=next_chunk,
                chunk_index=item.chunk_index + 1,
                previous_phase_type="decode",
            )
        )

    def _complete_request(self, runtime: RequestRuntime) -> None:
        runtime.completion_sec = self.thermal_model.time_sec
        latency_ms = (runtime.completion_sec - runtime.spec.arrival_sec) * 1000.0
        ttft_ms = (
            (runtime.first_token_sec - runtime.spec.arrival_sec) * 1000.0
            if runtime.first_token_sec is not None
            else None
        )
        self._log_event(
            "request_end",
            job_id=runtime.spec.request_id,
            workload_name=self.config.experiment_name,
            workload_class="llm-request",
            prompt_tokens=runtime.spec.prompt_tokens,
            output_tokens=runtime.spec.output_tokens,
            latency_ms=latency_ms,
            success=True,
            metadata={
                "arrival_sec": runtime.spec.arrival_sec,
                "completion_sec": runtime.completion_sec,
                "ttft_ms": ttft_ms,
                "met_slo": latency_ms <= self.config.request.slo_ms,
            },
        )

    def _idle(self, duration_sec: float) -> None:
        if duration_sec <= 0:
            return
        self.thermal_model.advance(
            duration_sec=duration_sec,
            power_w=self.config.thermal.idle_power_w,
            utilization_pct=0.0,
        )

    def _push_ready(self, item: PhaseWorkItem) -> None:
        self.ready.append(item)

    def _refresh_ready_prefill_chunks(self) -> None:
        allow_shrink = (
            self.policy_name == "thermal-headroom-mpc"
            and self.config.scheduler.thermal_headroom_mpc_adaptive_prefill_chunking
        )
        allow_growth = (
            self.policy_name == "thermal-headroom-mpc"
            and self.config.scheduler.thermal_headroom_mpc_prefill_target_chunk_tokens
            is not None
            and self.config.scheduler.thermal_headroom_mpc_prefill_target_mode == "gate"
        )
        for index, item in enumerate(self.ready):
            if item.phase_type != "prefill":
                continue
            runtime = self.requests.get(item.request_id)
            if runtime is None:
                continue
            refreshed_tokens = self._next_prefill_chunk_tokens(
                spec=runtime.spec,
                completed_tokens=runtime.prefill_tokens_completed,
            )
            if refreshed_tokens <= 0 or refreshed_tokens == item.prompt_tokens:
                continue
            if allow_shrink:
                if refreshed_tokens < item.prompt_tokens:
                    self._mpc_ready_prefill_chunk_shrink_count += 1
                    self.ready[index] = replace(item, prompt_tokens=refreshed_tokens)
                elif allow_growth and refreshed_tokens > item.prompt_tokens:
                    self._mpc_ready_prefill_chunk_growth_count += 1
                    self.ready[index] = replace(item, prompt_tokens=refreshed_tokens)
                continue
            if refreshed_tokens > item.prompt_tokens:
                if allow_growth:
                    self._mpc_ready_prefill_chunk_growth_count += 1
                self.ready[index] = replace(item, prompt_tokens=refreshed_tokens)

    def _next_prefill_chunk_tokens(
        self,
        *,
        spec: RequestSpec,
        completed_tokens: int,
    ) -> int:
        remaining_tokens = max(0, spec.prompt_tokens - completed_tokens)
        if remaining_tokens <= 0:
            return 0
        active_chunk_size = self._active_prefill_chunk_tokens()
        if active_chunk_size is None:
            return remaining_tokens
        target_mode = self.config.scheduler.thermal_headroom_mpc_prefill_target_mode
        if self.policy_name == "thermal-headroom-mpc" and target_mode == "gate":
            target_chunk_tokens = self._thermal_headroom_mpc_target_prefill_chunk_tokens(
                spec=spec,
                completed_tokens=completed_tokens,
                fallback_chunk_tokens=active_chunk_size,
            )
            if target_chunk_tokens is not None:
                return target_chunk_tokens
        if (
            self.policy_name == "thermal-headroom-mpc"
            and self.config.scheduler.thermal_headroom_mpc_adaptive_prefill_chunking
        ):
            return self._thermal_headroom_mpc_adaptive_prefill_chunk_tokens(
                spec=spec,
                completed_tokens=completed_tokens,
                fallback_chunk_tokens=active_chunk_size,
            )
        if self.policy_name in _PHASE_WINDOW_POLICY_NAMES:
            return self._adaptive_prefill_chunk_tokens(
                spec=spec,
                completed_tokens=completed_tokens,
                fallback_chunk_tokens=active_chunk_size,
            )
        return min(active_chunk_size, remaining_tokens)

    def _thermal_headroom_mpc_target_prefill_chunk_tokens(
        self,
        *,
        spec: RequestSpec,
        completed_tokens: int,
        fallback_chunk_tokens: int,
    ) -> int | None:
        scheduler = self.config.scheduler
        target_chunk_tokens = scheduler.thermal_headroom_mpc_prefill_target_chunk_tokens
        if target_chunk_tokens is None:
            return None

        remaining_tokens = max(0, spec.prompt_tokens - completed_tokens)
        if remaining_tokens <= 0:
            return 0
        fallback_ceiling = min(fallback_chunk_tokens, remaining_tokens)
        target_ceiling = min(target_chunk_tokens, remaining_tokens)
        if target_ceiling <= fallback_ceiling:
            return target_ceiling

        if (
            self._ready_decode_count()
            > scheduler.thermal_headroom_mpc_prefill_target_max_ready_decodes
        ):
            return None

        max_arrival_rate_rps = (
            scheduler.thermal_headroom_mpc_prefill_target_max_arrival_rate_rps
        )
        if max_arrival_rate_rps > 0:
            if (
                self.thermal_model.time_sec
                < scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
            ):
                return None
            observed_arrival_rate_rps = (
                self._thermal_headroom_mpc_observed_arrival_rate_rps(
                    observation_sec=(
                        scheduler.thermal_headroom_mpc_sparse_fifo_observation_sec
                    ),
                )
            )
            if observed_arrival_rate_rps > max_arrival_rate_rps:
                return None

        state = self._system_state()
        _debt_signal_c_s, debt_recovery_pressure = (
            self._thermal_headroom_mpc_debt_recovery_pressure(state)
        )
        if (
            debt_recovery_pressure
            > scheduler.thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure
        ):
            return None

        _temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        temp_budget_c = (
            self.config.thermal.safe_temp_limit_c
            + (state.uncertainty_c or 0.0)
            - scheduler.thermal_headroom_mpc_prefill_target_temp_margin_c
            - sensor_lag_adjustment_c
            - model_margin_c
        )

        def allowed(token_count: int) -> bool:
            if token_count <= 0:
                return False
            return (
                self._predicted_temp_after(
                    duration_sec=self._prefill_duration_sec(token_count),
                    power_w=self.config.thermal.prefill_power_w,
                )
                <= temp_budget_c
            )

        if allowed(target_ceiling):
            return target_ceiling

        low = fallback_ceiling + 1
        high = target_ceiling - 1
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if allowed(mid):
                best = mid
                low = mid + 1
            else:
                high = mid - 1

        if best > fallback_ceiling:
            return best
        return None

    def _adaptive_prefill_chunk_tokens(
        self,
        *,
        spec: RequestSpec,
        completed_tokens: int,
        fallback_chunk_tokens: int,
    ) -> int:
        remaining_tokens = max(0, spec.prompt_tokens - completed_tokens)
        if remaining_tokens <= 0:
            return 0
        if remaining_tokens <= fallback_chunk_tokens:
            return remaining_tokens

        available_credit_c = self._thermal_credit_available_c()
        safe_limit_c = (
            self.config.thermal.safe_temp_limit_c
            + self.config.scheduler.uncertainty_margin_c
        )

        def allowed(token_count: int) -> bool:
            if token_count <= 0:
                return False
            duration_sec = self._prefill_duration_sec(token_count)
            predicted_temp_c = self._predicted_temp_after(
                duration_sec=duration_sec,
                power_w=self.config.thermal.prefill_power_w,
            )
            return (
                predicted_temp_c <= safe_limit_c
                and available_credit_c >= self._prefill_credit_cost_c(spec, token_count)
            )

        if allowed(remaining_tokens):
            return remaining_tokens

        low = 1
        high = remaining_tokens - 1
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if allowed(mid):
                best = mid
                low = mid + 1
            else:
                high = mid - 1

        if best > 0:
            return best
        return min(fallback_chunk_tokens, remaining_tokens)

    def _thermal_headroom_mpc_adaptive_prefill_chunk_tokens(
        self,
        *,
        spec: RequestSpec,
        completed_tokens: int,
        fallback_chunk_tokens: int,
    ) -> int:
        remaining_tokens = max(0, spec.prompt_tokens - completed_tokens)
        if remaining_tokens <= 0:
            return 0

        scheduler = self.config.scheduler
        fallback_ceiling = min(fallback_chunk_tokens, remaining_tokens)
        min_chunk_tokens = min(
            remaining_tokens,
            fallback_ceiling,
            scheduler.thermal_headroom_mpc_min_prefill_chunk_tokens,
        )
        min_chunk_tokens = max(1, min_chunk_tokens)

        state = self._system_state()
        _temp_slope_c_per_sec, sensor_lag_adjustment_c, model_margin_c = (
            self._thermal_headroom_mpc_effective_temp_terms(state)
        )
        safe_target_c = self.config.thermal.safe_temp_limit_c + (
            state.uncertainty_c or 0.0
        )
        raw_temp_budget_c = (
            safe_target_c
            - scheduler.thermal_headroom_mpc_prefill_chunk_headroom_margin_c
            - sensor_lag_adjustment_c
            - model_margin_c
        )
        _debt_signal_c_s, debt_recovery_pressure = (
            self._thermal_headroom_mpc_debt_recovery_pressure(state)
        )
        can_grow = (
            self._ready_decode_count() == 0
            and debt_recovery_pressure <= 0.05
        )
        high = remaining_tokens if can_grow else fallback_ceiling
        high = max(min_chunk_tokens, high)

        def allowed(token_count: int) -> bool:
            if token_count <= 0:
                return False
            predicted_temp_c = self._predicted_temp_after(
                duration_sec=self._prefill_duration_sec(token_count),
                power_w=self.config.thermal.prefill_power_w,
            )
            return predicted_temp_c <= raw_temp_budget_c

        if allowed(high):
            return high

        low = min_chunk_tokens
        search_high = high - 1
        best = 0
        while low <= search_high:
            mid = (low + search_high) // 2
            if allowed(mid):
                best = mid
                low = mid + 1
            else:
                search_high = mid - 1

        if best > 0:
            return best
        return min_chunk_tokens

    def _thermal_credit_available_c(self) -> float:
        state = self._system_state()
        predicted_temp_c = state.predicted_temp_c
        if predicted_temp_c is None:
            predicted_temp_c = self.thermal_model.temp_c
        debt_penalty_c = (
            self.config.scheduler.thermal_credit_debt_penalty_coeff
            * state.thermal_debt_c_s
        )
        return (
            self.config.thermal.safe_temp_limit_c
            - predicted_temp_c
            - (state.uncertainty_c or 0.0)
            - debt_penalty_c
        )

    def _prefill_credit_cost_c(self, spec: RequestSpec, token_count: int) -> float:
        if spec.prompt_tokens <= 0:
            return self.config.scheduler.thermal_credit_prefill_cost_c
        chunk_fraction = token_count / spec.prompt_tokens
        return self.config.scheduler.thermal_credit_prefill_cost_c * max(
            0.05,
            min(1.0, chunk_fraction),
        )

    def _active_prefill_chunk_tokens(self) -> int | None:
        if self.policy_name not in {
            "power-cap-only",
            "sarathi-like",
            "sarathi-power-cap",
            *_PHASE_WINDOW_POLICY_NAMES,
        }:
            return None
        return self.config.thermal.prefill_chunk_tokens

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _slo_fifo_sort_key(self, item: PhaseWorkItem) -> tuple[float, float, int]:
        runtime = self.requests[item.request_id]
        deadline_sec = runtime.spec.arrival_sec + (self.config.request.slo_ms / 1000.0)
        return deadline_sec, item.ready_sec, item.sequence

    def _log_event(self, event_type: str, **kwargs: Any) -> None:
        self.events.append(
            WorkloadEvent(
                ts_ns=self.thermal_model.ts_ns,
                event_type=event_type,
                **kwargs,
            )
        )

    def _completed_request_count(self) -> int:
        return sum(1 for runtime in self.requests.values() if runtime.completion_sec is not None)

    def _unfinished_request_count(self) -> int:
        return len(self.requests) - self._completed_request_count()

    def _summary(self) -> dict[str, Any]:
        runtimes = list(self.requests.values())
        completed = [
            runtime for runtime in runtimes if runtime.completion_sec is not None
        ]
        latency_ms = [
            (runtime.completion_sec - runtime.spec.arrival_sec) * 1000.0
            for runtime in completed
            if runtime.completion_sec is not None
        ]
        ttft_ms = [
            (runtime.first_token_sec - runtime.spec.arrival_sec) * 1000.0
            for runtime in completed
            if runtime.first_token_sec is not None
        ]
        useful_completed = [
            runtime
            for runtime in completed
            if runtime.completion_sec is not None
            and (runtime.completion_sec - runtime.spec.arrival_sec) * 1000.0
            <= self.config.request.slo_ms
        ]
        samples = _sample_dicts(self.thermal_model.samples)
        makespan_sec = max(self.thermal_model.time_sec, 1e-9)
        completed_output_tokens = sum(runtime.spec.output_tokens for runtime in completed)
        useful_output_tokens = sum(runtime.spec.output_tokens for runtime in useful_completed)
        completed_total_tokens = sum(
            runtime.spec.prompt_tokens + runtime.spec.output_tokens
            for runtime in completed
        )
        max_temp_c = max(
            (sample.temperature_gpu_c or 0.0 for sample in self.thermal_model.samples),
            default=None,
        )
        hotspot_excess_values = [
            max(0.0, float(sample.temperature_gpu_c) - self.config.thermal.debt_threshold_c)
            for sample in self.thermal_model.samples
            if sample.temperature_gpu_c is not None
        ]
        avg_hotspot_excess_c = _average(hotspot_excess_values) or 0.0
        max_hotspot_excess_c = max(hotspot_excess_values, default=0.0)
        effective_pue = self._effective_facility_pue(
            avg_hotspot_excess_c=avg_hotspot_excess_c
        )
        effective_wue_l_per_kwh = self._effective_facility_wue_l_per_kwh(
            avg_hotspot_excess_c=avg_hotspot_excess_c
        )
        facility_energy_j = self.thermal_model.energy_j * effective_pue
        facility_energy_kwh = facility_energy_j / 3_600_000.0
        it_energy_kwh = self.thermal_model.energy_j / 3_600_000.0
        facility_water_l = it_energy_kwh * effective_wue_l_per_kwh
        risk_temp_c = (
            self.config.thermal.throttle_temp_c
            - self.config.thermal.throttle_risk_margin_c
        )
        throttle_risk_sample_count = sum(
            1
            for sample in self.thermal_model.samples
            if sample.temperature_gpu_c is not None
            and sample.temperature_gpu_c >= risk_temp_c
        )
        throttle_sample_count = sum(
            1 for sample in self.thermal_model.samples if sample.throttle_active
        )
        throttle_residency_sec = (
            throttle_sample_count * self.config.thermal.sample_interval_sec
        )
        throttle_risk_residency_sec = (
            throttle_risk_sample_count * self.config.thermal.sample_interval_sec
        )
        delayed_decisions = [
            decision for decision in self.decisions if decision.decision == "delay"
        ]
        return {
            "policy_name": self.policy_name,
            "request_count": len(runtimes),
            "completed_request_count": len(completed),
            "unfinished_request_count": len(runtimes) - len(completed),
            "good_request_count": len(useful_completed),
            "slo_ms": self.config.request.slo_ms,
            "arrival_window_sec": self.config.request.duration_sec,
            "makespan_sec": makespan_sec,
            "goodput_requests_per_sec": len(useful_completed) / makespan_sec,
            "completed_requests_per_sec": len(completed) / makespan_sec,
            "goodput_output_tokens_per_sec": useful_output_tokens / makespan_sec,
            "completed_output_tokens_per_sec": completed_output_tokens / makespan_sec,
            "completed_output_tokens": completed_output_tokens,
            "completed_total_tokens": completed_total_tokens,
            "serving": {
                "prefill_chunk_tokens": self._active_prefill_chunk_tokens(),
                "prefill_chunk_count": len(self._prefill_chunk_sizes),
                "avg_prefill_chunk_tokens": _average(
                    [float(value) for value in self._prefill_chunk_sizes]
                ),
                "max_decode_batch_size": self.config.thermal.max_decode_batch_size,
                "decode_batch_count": len(self._decode_batch_sizes),
                "avg_decode_batch_size": _average(
                    [float(value) for value in self._decode_batch_sizes]
                ),
                "max_observed_decode_batch_size": (
                    max(self._decode_batch_sizes) if self._decode_batch_sizes else 0
                ),
                "mixed_batch_count": len(self._mixed_batch_sizes),
                "avg_mixed_batch_size": _average(
                    [float(value) for value in self._mixed_batch_sizes]
                ),
                "mixed_prefill_chunk_count": sum(self._mixed_prefill_counts),
                "avg_mixed_prefill_count": _average(
                    [float(value) for value in self._mixed_prefill_counts]
                ),
                "mixed_batch_overlap_fraction": (
                    self.config.thermal.mixed_batch_overlap_fraction
                ),
                "mixed_batch_extra_power_fraction": (
                    self.config.thermal.mixed_batch_extra_power_fraction
                ),
            },
            "latency_ms": {
                "count": len(latency_ms),
                "avg": _average(latency_ms),
                "p50": _percentile(latency_ms, 50),
                "p95": _percentile(latency_ms, 95),
                "p99": _percentile(latency_ms, 99),
                "max": max(latency_ms) if latency_ms else None,
            },
            "ttft_ms": {
                "count": len(ttft_ms),
                "avg": _average(ttft_ms),
                "p95": _percentile(ttft_ms, 95),
                "p99": _percentile(ttft_ms, 99),
            },
            "thermal": {
                "max_temp_c": max_temp_c,
                "thermal_debt_c_s": thermal_debt_c_s(
                    samples,
                    threshold_c=self.config.thermal.debt_threshold_c,
                ),
                "thermal_debt_threshold_c": self.config.thermal.debt_threshold_c,
                "avg_hotspot_excess_c": avg_hotspot_excess_c,
                "max_hotspot_excess_c": max_hotspot_excess_c,
                "throttle_temp_c": self.config.thermal.throttle_temp_c,
                "throttle_hysteresis_c": (
                    self.config.thermal.throttle_hysteresis_c
                ),
                "throttle_release_temp_c": (
                    self.config.thermal.throttle_temp_c
                    - self.config.thermal.throttle_hysteresis_c
                ),
                "throttle_sample_count": throttle_sample_count,
                "throttle_residency_sec": throttle_residency_sec,
                "throttle_risk_sample_count": throttle_risk_sample_count,
                "throttle_risk_temp_c": risk_temp_c,
                "throttle_risk_residency_sec": throttle_risk_residency_sec,
            },
            "energy": {
                "energy_j": self.thermal_model.energy_j,
                "joules_per_completed_request": (
                    self.thermal_model.energy_j / len(completed) if completed else None
                ),
                "joules_per_good_request": (
                    self.thermal_model.energy_j / len(useful_completed)
                    if useful_completed
                    else None
                ),
                "joules_per_output_token": (
                    self.thermal_model.energy_j / completed_output_tokens
                    if completed_output_tokens
                    else None
                ),
                "joules_per_total_token": (
                    self.thermal_model.energy_j / completed_total_tokens
                    if completed_total_tokens
                    else None
                ),
            },
            "facility": {
                "base_pue": self.config.thermal.facility_pue,
                "effective_pue": effective_pue,
                "base_wue_l_per_kwh": self.config.thermal.facility_wue_l_per_kwh,
                "effective_wue_l_per_kwh": effective_wue_l_per_kwh,
                "ambient_ref_c": self.config.thermal.facility_ambient_ref_c,
                "ambient_excess_c": self._facility_ambient_excess_c(),
                "avg_hotspot_excess_c": avg_hotspot_excess_c,
                "facility_energy_j": facility_energy_j,
                "facility_energy_kwh": facility_energy_kwh,
                "water_l": facility_water_l,
                "facility_joules_per_output_token": (
                    facility_energy_j / completed_output_tokens
                    if completed_output_tokens
                    else None
                ),
                "water_l_per_output_token": (
                    facility_water_l / completed_output_tokens
                    if completed_output_tokens
                    else None
                ),
                "water_ml_per_output_token": (
                    (facility_water_l * 1000.0) / completed_output_tokens
                    if completed_output_tokens
                    else None
                ),
                "good_output_tokens_per_facility_kwh": (
                    useful_output_tokens / facility_energy_kwh
                    if facility_energy_kwh > 0
                    else None
                ),
                "completed_output_tokens_per_facility_kwh": (
                    completed_output_tokens / facility_energy_kwh
                    if facility_energy_kwh > 0
                    else None
                ),
                "good_output_tokens_per_liter": (
                    useful_output_tokens / facility_water_l
                    if facility_water_l > 0
                    else None
                ),
                "completed_output_tokens_per_liter": (
                    completed_output_tokens / facility_water_l
                    if facility_water_l > 0
                    else None
                ),
                "good_requests_per_facility_kwh": (
                    len(useful_completed) / facility_energy_kwh
                    if facility_energy_kwh > 0
                    else None
                ),
                "good_requests_per_liter": (
                    len(useful_completed) / facility_water_l
                    if facility_water_l > 0
                    else None
                ),
            },
            "controller": {
                "decision_count": len(self.decisions),
                "delayed_decision_count": len(delayed_decisions),
                "controller_delay_ms": sum(
                    int(decision.delay_ms or 0) for decision in delayed_decisions
                ),
                "mpc_feasible_decode_slot_count": self._mpc_feasible_decode_slot_count,
                "mpc_decode_preserving_bypass_count": (
                    self._mpc_decode_preserving_bypass_count
                ),
                "mpc_decode_batch_growth_count": self._mpc_decode_batch_growth_count,
                "mpc_decode_batch_thermal_reject_count": (
                    self._mpc_decode_batch_thermal_reject_count
                ),
                "mpc_decode_batch_debt_recovery_reject_count": (
                    self._mpc_decode_batch_debt_recovery_reject_count
                ),
                "mpc_blocked_decode_power_cap_bypass_count": (
                    self._mpc_blocked_decode_power_cap_bypass_count
                ),
                "mpc_blocked_decode_power_cap_candidate_count": (
                    self._mpc_blocked_decode_power_cap_candidate_count
                ),
                "mpc_blocked_decode_power_cap_admissible_count": (
                    self._mpc_blocked_decode_power_cap_admissible_count
                ),
                "mpc_blocked_decode_power_cap_utility_reject_count": (
                    self._mpc_blocked_decode_power_cap_utility_reject_count
                ),
                "mpc_decode_cooling_recovery_candidate_count": (
                    self._mpc_decode_cooling_recovery_candidate_count
                ),
                "mpc_decode_cooling_recovery_feasible_count": (
                    self._mpc_decode_cooling_recovery_feasible_count
                ),
                "mpc_decode_cooling_recovery_utility_reject_count": (
                    self._mpc_decode_cooling_recovery_utility_reject_count
                ),
                "mpc_decode_cooling_recovery_schedule_count": (
                    self._mpc_decode_cooling_recovery_schedule_count
                ),
                "mpc_decode_cooling_recovery_avg_batch_size": (
                    (
                        self._mpc_decode_cooling_recovery_batch_size_sum
                        / self._mpc_decode_cooling_recovery_schedule_count
                    )
                    if self._mpc_decode_cooling_recovery_schedule_count
                    else None
                ),
                "mpc_decode_cooling_recovery_max_batch_size": (
                    self._mpc_decode_cooling_recovery_max_batch_size
                ),
                "mpc_ready_prefill_chunk_shrink_count": (
                    self._mpc_ready_prefill_chunk_shrink_count
                ),
                "mpc_ready_prefill_chunk_growth_count": (
                    self._mpc_ready_prefill_chunk_growth_count
                ),
                "mpc_prefill_target_candidate_count": (
                    self._mpc_prefill_target_candidate_count
                ),
                "mpc_prefill_target_candidate_win_count": (
                    self._mpc_prefill_target_candidate_win_count
                ),
                "mpc_prefill_marginal_candidate_count": (
                    self._mpc_prefill_marginal_candidate_count
                ),
                "mpc_prefill_marginal_candidate_win_count": (
                    self._mpc_prefill_marginal_candidate_win_count
                ),
                "mpc_virtual_queue_update_count": (
                    self._mpc_virtual_queue_update_count
                ),
                "mpc_virtual_queue_thermal_debt": self._mpc_vq_thermal_debt,
                "mpc_virtual_queue_slo": self._mpc_vq_slo,
                "mpc_virtual_queue_energy": self._mpc_vq_energy,
                "mpc_fifo_power_cap_bypass_count": (
                    self._mpc_fifo_power_cap_bypass_count
                ),
                "mpc_serving_power_cap_candidate_count": (
                    self._mpc_serving_power_cap_candidate_count
                ),
                "mpc_serving_power_cap_admissible_count": (
                    self._mpc_serving_power_cap_admissible_count
                ),
                "mpc_serving_power_cap_utility_reject_count": (
                    self._mpc_serving_power_cap_utility_reject_count
                ),
                "mpc_serving_power_cap_debt_reject_count": (
                    self._mpc_serving_power_cap_debt_reject_count
                ),
                "mpc_serving_power_cap_stall_reject_count": (
                    self._mpc_serving_power_cap_stall_reject_count
                ),
                "mpc_serving_power_cap_magnitude_reject_count": (
                    self._mpc_serving_power_cap_magnitude_reject_count
                ),
                "mpc_serving_power_cap_schedule_count": (
                    self._mpc_serving_power_cap_schedule_count
                ),
                "mpc_sparse_fifo_power_cap_schedule_count": (
                    self._mpc_sparse_fifo_power_cap_schedule_count
                ),
                "mpc_sparse_fifo_full_speed_schedule_count": (
                    self._mpc_sparse_fifo_full_speed_schedule_count
                ),
                "power_capped_phase_count": self._power_capped_phase_count,
                "mpc_power_capped_phase_count": (
                    self._mpc_power_capped_phase_count
                ),
            },
        }

    def _facility_ambient_excess_c(self) -> float:
        return max(
            0.0,
            self.config.thermal.ambient_temp_c
            - self.config.thermal.facility_ambient_ref_c,
        )

    def _effective_facility_pue(self, *, avg_hotspot_excess_c: float) -> float:
        thermal = self.config.thermal
        return (
            thermal.facility_pue
            + (
                self._facility_ambient_excess_c()
                * thermal.facility_pue_per_c_above_ref
            )
            + (avg_hotspot_excess_c * thermal.facility_pue_per_hotspot_c)
        )

    def _effective_facility_wue_l_per_kwh(
        self,
        *,
        avg_hotspot_excess_c: float,
    ) -> float:
        thermal = self.config.thermal
        return (
            thermal.facility_wue_l_per_kwh
            + (
                self._facility_ambient_excess_c()
                * thermal.facility_wue_per_c_above_ref_l_per_kwh
            )
            + (avg_hotspot_excess_c * thermal.facility_wue_per_hotspot_c_l_per_kwh)
        )


def _sample_dicts(samples: Iterable[GpuSample]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        rows.append(
            {
                "ts_ns": sample.ts_ns,
                "temperature_gpu_c": sample.temperature_gpu_c,
                "power_draw_w": sample.power_draw_w,
                "throttle_active": int(bool(sample.throttle_active)),
            }
        )
    return rows


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _metadata_float(
    metadata: dict[str, Any],
    key: str,
    *,
    fallback: float,
) -> float:
    value = metadata.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return fallback


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return ordered[index]


def _fifo_sort_key(item: PhaseWorkItem) -> tuple[float, int]:
    return item.ready_sec, item.sequence


def _thermal_credit_fallback_sort_key(item: PhaseWorkItem) -> tuple[float, int, float, int]:
    phase_priority = 0 if item.phase_type == "decode" else 1
    return phase_priority, item.sequence, item.ready_sec, item.chunk_index


def _cheapest_phase_sort_key(item: PhaseWorkItem) -> tuple[int, int, float, int]:
    phase_priority = 0 if item.phase_type == "decode" else 1
    return phase_priority, item.sequence, item.ready_sec, item.chunk_index


def _normalize_policy_name(policy_name: str) -> str:
    normalized = policy_name.strip().lower().replace("_", "-")
    if normalized in {"fifo", "no-control", "fifo-no-control", "noop"}:
        return "fifo"
    if normalized in {"slo-fifo", "edf", "earliest-deadline-first"}:
        return "slo-fifo"
    if normalized in {"cheapest-phase-first", "shortest-phase-first", "decode-first"}:
        return "cheapest-phase-first"
    if normalized in {"sarathi-like", "sarathi", "chunked-prefill"}:
        return "sarathi-like"
    if normalized in {
        "sarathi-power-cap",
        "sarathi-powercap",
        "chunked-prefill-power-cap",
        "decode-first-power-cap",
    }:
        return "sarathi-power-cap"
    if normalized in {"power-cap-only", "powercap-only", "dvfs-only"}:
        return "power-cap-only"
    if normalized in {"temp-aware", "temperature-aware", "temperature-aware-admission"}:
        return "temp-aware"
    if normalized in {"reactive", "reactive-threshold"}:
        return "reactive-threshold"
    if normalized in {"thermal-credit", "thermal-credit-window", "tc-window"}:
        return normalized
    if normalized in {
        "thermal-headroom-mpc",
        "headroom-mpc",
        "thermal-mpc",
        "mpc",
    }:
        return "thermal-headroom-mpc"
    raise ValueError(f"Unsupported LLM serving policy: {policy_name}")


def _build_serving_policy(
    policy_name: str,
    config: LlmServingExperimentConfig,
) -> ControlPolicy:
    if policy_name == "fifo":
        return _NoControlPolicy()
    if policy_name == "slo-fifo":
        return _NoControlPolicy()
    if policy_name == "cheapest-phase-first":
        return _NoControlPolicy()
    if policy_name == "sarathi-like":
        return _NoControlPolicy()
    if policy_name == "sarathi-power-cap":
        return _PowerCapOnlyPolicy(name="sarathi-power-cap")
    if policy_name == "power-cap-only":
        return _PowerCapOnlyPolicy()
    if policy_name == "temp-aware":
        return _TemperatureAwareAdmissionPolicy(
            safe_temp_limit_c=config.thermal.safe_temp_limit_c,
            delay_ms=config.scheduler.temp_aware_delay_ms,
        )
    if policy_name == "reactive-threshold":
        return build_policy("reactive-threshold", _policy_config(policy_name, config))
    if policy_name in {"thermal-credit", "thermal-credit-window"}:
        return build_policy("thermal-credit", _policy_config(policy_name, config))
    if policy_name == "thermal-headroom-mpc":
        return _ThermalHeadroomMpcPolicy()
    raise ValueError(f"Unsupported LLM serving policy: {policy_name}")


def _policy_config(policy_name: str, config: LlmServingExperimentConfig) -> dict[str, Any]:
    scheduler = config.scheduler
    thermal = config.thermal
    if policy_name == "reactive-threshold":
        defaults: dict[str, Any] = {
            "reactive_threshold": {
                "temp_limit_c": thermal.safe_temp_limit_c,
                "delay_ms": scheduler.reactive_delay_ms,
            }
        }
    elif policy_name in {"thermal-credit", "thermal-credit-window"}:
        defaults = {
            "thermal_credit": {
                "safe_temp_limit_c": thermal.safe_temp_limit_c,
                "default_job_cost_c": scheduler.thermal_credit_prefill_cost_c,
                "debt_penalty_coeff": scheduler.thermal_credit_debt_penalty_coeff,
                "min_delay_ms": scheduler.thermal_credit_min_delay_ms,
                "max_delay_ms": scheduler.thermal_credit_max_delay_ms,
                "debt_threshold_c": thermal.debt_threshold_c,
                "debt_window_sec": scheduler.debt_window_sec,
                "job_costs": {
                    "prefill": scheduler.thermal_credit_prefill_cost_c,
                    "decode": scheduler.thermal_credit_decode_cost_c,
                },
            }
        }
    else:
        defaults = {}

    return _merge_policy_config(defaults, scheduler.policy_config)


def _merge_policy_config(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in defaults.items()
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def generate_request_trace(config: LlmServingExperimentConfig) -> list[RequestSpec]:
    rng = random.Random(config.random_seed)
    request_config = config.request
    requests: list[RequestSpec] = []
    now_sec = 0.0
    while now_sec < request_config.duration_sec:
        if request_config.max_requests is not None and len(requests) >= request_config.max_requests:
            break
        now_sec += rng.expovariate(request_config.arrival_rate_rps)
        if now_sec >= request_config.duration_sec:
            break
        requests.append(
            RequestSpec(
                request_id=f"req-{len(requests):05d}",
                arrival_sec=now_sec,
                prompt_tokens=rng.randint(
                    request_config.prompt_tokens_min,
                    request_config.prompt_tokens_max,
                ),
                output_tokens=rng.randint(
                    request_config.output_tokens_min,
                    request_config.output_tokens_max,
                ),
            )
        )
    return requests


def _write_run_to_db(
    *,
    config: LlmServingExperimentConfig,
    policy_name: str,
    simulator: _LlmServingSimulator,
) -> str:
    with connect(config.output_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=f"{config.experiment_name}_{policy_name}",
            config={
                "experiment": config.model_dump(mode="json"),
                "policy_name": policy_name,
                "control_mode": "llm-serving-simulation",
            },
            notes="LLM-style serving thermal-credit simulation",
        )
        conn.execute(
            "UPDATE runs SET started_at_ns = ? WHERE run_id = ?",
            (simulator.base_ns, run_id),
        )
        insert_gpu_samples(conn, run_id, simulator.thermal_model.samples)
        insert_workload_events(conn, run_id, simulator.events)
        insert_controller_decisions(conn, run_id, simulator.decisions)
        finalize_run(conn, run_id, simulator.thermal_model.ts_ns)
        conn.commit()
        return run_id


def _write_policy_report(
    *,
    out_dir: Path,
    summary: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "serving_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    latency = summary["latency_ms"]
    thermal = summary["thermal"]
    energy = summary["energy"]
    facility = summary["facility"]
    controller = summary["controller"]
    serving = summary["serving"]
    lines = [
        f"# LLM Serving Simulation: {summary['policy_name']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests arrived | {summary['request_count']} |",
        f"| Requests completed | {summary['completed_request_count']} |",
        f"| Good requests within SLO | {summary['good_request_count']} |",
        f"| Goodput | {summary['goodput_requests_per_sec']:.3f} req/s |",
        f"| Useful output throughput | {summary['goodput_output_tokens_per_sec']:.3f} tok/s |",
        f"| p95 latency proxy | {_format_optional(latency['p95'])} ms |",
        f"| p99 latency proxy | {_format_optional(latency['p99'])} ms |",
        f"| Max temp | {_format_optional(thermal['max_temp_c'])} C |",
        f"| Thermal debt | {thermal['thermal_debt_c_s']:.3f} C*s |",
        f"| Throttle residency | {thermal['throttle_residency_sec']:.3f} s |",
        f"| Throttle-risk samples | {thermal['throttle_risk_sample_count']} |",
        f"| Throttle-risk residency | {thermal['throttle_risk_residency_sec']:.3f} s |",
        f"| Energy | {energy['energy_j']:.3f} J |",
        f"| Joules/request | {_format_optional(energy['joules_per_completed_request'])} |",
        f"| Joules/output token | {_format_optional(energy['joules_per_output_token'])} |",
        "| Facility joules/output token | "
        f"{_format_optional(facility['facility_joules_per_output_token'])} |",
        "| Water/output token | "
        f"{_format_optional(facility['water_ml_per_output_token'])} mL |",
        f"| Avg decode batch size | {_format_optional(serving['avg_decode_batch_size'])} |",
        f"| Max observed decode batch size | {serving['max_observed_decode_batch_size']} |",
        f"| Mixed decode+prefill batches | {serving['mixed_batch_count']} |",
        f"| Mixed prefill chunks | {serving['mixed_prefill_chunk_count']} |",
        f"| Controller delayed decisions | {controller['delayed_decision_count']} |",
        f"| Controller delay | {controller['controller_delay_ms']} ms |",
        f"| Power-capped phases | {controller.get('power_capped_phase_count', 0)} |",
        "| MPC FIFO power-cap bypasses | "
        f"{controller.get('mpc_fifo_power_cap_bypass_count', 0)} |",
        "| MPC serving power-cap candidates | "
        f"{controller.get('mpc_serving_power_cap_candidate_count', 0)} |",
        "| MPC serving power-cap admissible | "
        f"{controller.get('mpc_serving_power_cap_admissible_count', 0)} |",
        "| MPC serving power-cap schedules | "
        f"{controller.get('mpc_serving_power_cap_schedule_count', 0)} |",
        "| MPC serving power-cap utility rejects | "
        f"{controller.get('mpc_serving_power_cap_utility_reject_count', 0)} |",
        "| MPC serving power-cap debt rejects | "
        f"{controller.get('mpc_serving_power_cap_debt_reject_count', 0)} |",
        "| MPC serving power-cap stall rejects | "
        f"{controller.get('mpc_serving_power_cap_stall_reject_count', 0)} |",
        "| MPC serving power-cap magnitude rejects | "
        f"{controller.get('mpc_serving_power_cap_magnitude_reject_count', 0)} |",
        "| MPC blocked decode power-cap bypasses | "
        f"{controller.get('mpc_blocked_decode_power_cap_bypass_count', 0)} |",
        "| MPC blocked decode power-cap candidates | "
        f"{controller.get('mpc_blocked_decode_power_cap_candidate_count', 0)} |",
        "| MPC blocked decode power-cap admissible | "
        f"{controller.get('mpc_blocked_decode_power_cap_admissible_count', 0)} |",
        "| MPC blocked decode power-cap utility rejects | "
        f"{controller.get('mpc_blocked_decode_power_cap_utility_reject_count', 0)} |",
        "| MPC decode cooling recovery candidates | "
        f"{controller.get('mpc_decode_cooling_recovery_candidate_count', 0)} |",
        "| MPC decode cooling recovery feasible | "
        f"{controller.get('mpc_decode_cooling_recovery_feasible_count', 0)} |",
        "| MPC decode cooling recovery schedules | "
        f"{controller.get('mpc_decode_cooling_recovery_schedule_count', 0)} |",
        "| MPC decode cooling recovery avg batch | "
        f"{_format_optional(controller.get('mpc_decode_cooling_recovery_avg_batch_size'))} |",
        "| MPC decode cooling recovery max batch | "
        f"{controller.get('mpc_decode_cooling_recovery_max_batch_size', 0)} |",
        "| MPC decode cooling recovery utility rejects | "
        f"{controller.get('mpc_decode_cooling_recovery_utility_reject_count', 0)} |",
        "| MPC sparse FIFO power-cap schedules | "
        f"{controller.get('mpc_sparse_fifo_power_cap_schedule_count', 0)} |",
        "| MPC sparse FIFO full-speed schedules | "
        f"{controller.get('mpc_sparse_fifo_full_speed_schedule_count', 0)} |",
        "| MPC feasible decode slots | "
        f"{controller.get('mpc_feasible_decode_slot_count', 0)} |",
        "| MPC decode-preserving bypasses | "
        f"{controller.get('mpc_decode_preserving_bypass_count', 0)} |",
        "| MPC decode batch growth actions | "
        f"{controller.get('mpc_decode_batch_growth_count', 0)} |",
        "| MPC decode batch thermal rejects | "
        f"{controller.get('mpc_decode_batch_thermal_reject_count', 0)} |",
        "| MPC decode batch debt-recovery rejects | "
        f"{controller.get('mpc_decode_batch_debt_recovery_reject_count', 0)} |",
    ]
    (out_dir / "serving_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _write_comparison_report(
    *,
    out_dir: Path,
    policy_results: list[LlmServingPolicyResult],
) -> dict[str, Any]:
    rows = [result.summary for result in policy_results]
    by_policy = {row["policy_name"]: row for row in rows}
    reference = by_policy.get("reactive-threshold") or rows[0]
    comparison_rows = []
    for row in rows:
        comparison_rows.append(
            {
                "policy_name": row["policy_name"],
                "goodput_requests_per_sec": row["goodput_requests_per_sec"],
                "goodput_delta_vs_reference_pct": _pct_delta(
                    row["goodput_requests_per_sec"],
                    reference["goodput_requests_per_sec"],
                ),
                "goodput_output_tokens_per_sec": row["goodput_output_tokens_per_sec"],
                "completed_request_count": row["completed_request_count"],
                "good_request_count": row["good_request_count"],
                "p95_latency_ms": row["latency_ms"]["p95"],
                "p99_latency_ms": row["latency_ms"]["p99"],
                "thermal_debt_c_s": row["thermal"]["thermal_debt_c_s"],
                "thermal_debt_delta_vs_reference_c_s": (
                    row["thermal"]["thermal_debt_c_s"]
                    - reference["thermal"]["thermal_debt_c_s"]
                ),
                "max_temp_c": row["thermal"]["max_temp_c"],
                "throttle_risk_sample_count": row["thermal"][
                    "throttle_risk_sample_count"
                ],
                "throttle_residency_sec": row["thermal"]["throttle_residency_sec"],
                "throttle_risk_residency_sec": row["thermal"][
                    "throttle_risk_residency_sec"
                ],
                "joules_per_output_token": row["energy"]["joules_per_output_token"],
                "joules_per_output_token_delta_vs_reference_pct": _pct_delta(
                    row["energy"]["joules_per_output_token"],
                    reference["energy"]["joules_per_output_token"],
                ),
            }
        )
    comparison = {
        "reference_policy": reference["policy_name"],
        "rows": comparison_rows,
        "hypothesis_result": _hypothesis_result(by_policy),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "serving_comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_comparison_markdown(out_dir, comparison)
    _plot_comparison(out_dir, comparison_rows)
    return comparison


def _hypothesis_result(by_policy: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidate = (
        by_policy.get("thermal-headroom-mpc")
        or by_policy.get("thermal-credit-window")
        or by_policy.get("thermal-credit")
    )
    reactive = by_policy.get("reactive-threshold")
    fifo = by_policy.get("fifo")
    if candidate is None or reactive is None:
        return {
            "verdict": "inconclusive",
            "reason": (
                "a thermal-aware candidate and reactive-threshold policy were not both run"
            ),
        }
    goodput_gain_vs_reactive = _pct_delta(
        candidate["goodput_requests_per_sec"],
        reactive["goodput_requests_per_sec"],
    )
    thermal_debt_delta = (
        candidate["thermal"]["thermal_debt_c_s"]
        - reactive["thermal"]["thermal_debt_c_s"]
    )
    fifo_max_temp = fifo["thermal"]["max_temp_c"] if fifo else None
    if (
        goodput_gain_vs_reactive is not None
        and goodput_gain_vs_reactive > 2.0
        and thermal_debt_delta <= max(1.0, reactive["thermal"]["thermal_debt_c_s"] * 0.05)
    ):
        verdict = "supports"
        reason = (
            "the thermal-aware candidate improves useful throughput over the reactive baseline "
            "without materially increasing thermal debt in this simulated trace"
        )
    else:
        verdict = "not-supported"
        reason = (
            "the thermal-aware candidate did not beat the reactive baseline on useful throughput "
            "under the configured thermal-debt guardrail"
        )
    return {
        "verdict": verdict,
        "reason": reason,
        "candidate_policy": candidate["policy_name"],
        "goodput_gain_vs_reactive_pct": goodput_gain_vs_reactive,
        "thermal_debt_delta_vs_reactive_c_s": thermal_debt_delta,
        "fifo_max_temp_c": fifo_max_temp,
    }


def _write_comparison_markdown(out_dir: Path, comparison: dict[str, Any]) -> None:
    lines = [
        "# LLM Serving Policy Comparison",
        "",
        f"Reference policy: `{comparison['reference_policy']}`",
        "",
        "| Policy | Goodput req/s | Goodput vs ref % | Useful tok/s | Good req | "
        "p95 ms | p99 ms | Max C | Debt C*s | Debt vs ref | "
        "Throttle s | Risk s | J/output tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison["rows"]:
        lines.append(
            "| {policy_name} | {goodput_requests_per_sec:.3f} | "
            "{goodput_delta_vs_reference_pct:.3f} | "
            "{goodput_output_tokens_per_sec:.3f} | {good_request_count} | "
            "{p95_latency_ms:.3f} | {p99_latency_ms:.3f} | {max_temp_c:.3f} | "
            "{thermal_debt_c_s:.3f} | {thermal_debt_delta_vs_reference_c_s:.3f} | "
            "{throttle_residency_sec:.3f} | {throttle_risk_residency_sec:.3f} | "
            "{joules_per_output_token:.3f} |".format(
                **{
                    **row,
                    "goodput_delta_vs_reference_pct": row[
                        "goodput_delta_vs_reference_pct"
                    ]
                    or 0.0,
                    "p95_latency_ms": row["p95_latency_ms"] or 0.0,
                    "p99_latency_ms": row["p99_latency_ms"] or 0.0,
                    "max_temp_c": row["max_temp_c"] or 0.0,
                    "joules_per_output_token": row["joules_per_output_token"] or 0.0,
                }
            )
        )
    result = comparison["hypothesis_result"]
    lines.extend(
        [
            "",
            "## Hypothesis Result",
            "",
            f"- Verdict: `{result['verdict']}`",
            f"- Reason: {result['reason']}",
            f"- Candidate policy: `{result.get('candidate_policy', 'n/a')}`",
            f"- Candidate goodput gain vs reactive: {_format_optional(result.get('goodput_gain_vs_reactive_pct'))}%",
            f"- Candidate thermal debt delta vs reactive: {_format_optional(result.get('thermal_debt_delta_vs_reactive_c_s'))} C*s",
        ]
    )
    (out_dir / "serving_comparison.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _plot_comparison(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    labels = [row["policy_name"] for row in rows]
    fields = [
        ("goodput_requests_per_sec", "Goodput", "req/s", "serving_goodput.png"),
        ("thermal_debt_c_s", "Thermal debt", "C*s", "serving_thermal_debt.png"),
        ("p95_latency_ms", "p95 latency proxy", "ms", "serving_p95_latency.png"),
        (
            "joules_per_output_token",
            "Energy per output token",
            "J/token",
            "serving_joules_per_token.png",
        ),
    ]
    for metric_field, title, y_label, filename in fields:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
        ax.bar(labels, [row[metric_field] or 0.0 for row in rows])
        ax.set_title(title)
        ax.set_ylabel(y_label)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / filename)
        plt.close(fig)


def _pct_delta(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None:
        return None
    if reference == 0:
        if value == 0:
            return 0.0
        return math.inf if value > 0 else -math.inf
    return ((value / reference) - 1.0) * 100.0


def _format_optional(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def run_llm_serving_experiment(
    config: LlmServingExperimentConfig,
) -> LlmServingExperimentResult:
    request_trace = generate_request_trace(config)
    if not request_trace:
        raise ValueError("LLM serving simulation generated no requests")

    config.output_db.parent.mkdir(parents=True, exist_ok=True)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    policy_results: list[LlmServingPolicyResult] = []
    for policy_index, raw_policy_name in enumerate(config.policies):
        policy_name = _normalize_policy_name(raw_policy_name)
        base_ns = 1_700_000_000_000_000_000 + policy_index * 10_000_000_000
        simulator = _LlmServingSimulator(
            config=config,
            policy_name=policy_name,
            request_trace=request_trace,
            base_ns=base_ns,
        )
        summary = simulator.run()
        run_id = _write_run_to_db(
            config=config,
            policy_name=policy_name,
            simulator=simulator,
        )
        policy_out_dir = config.out_dir / policy_name
        analyze_run(
            db_path=config.output_db,
            run_id=run_id,
            out_dir=policy_out_dir,
            debt_threshold_c=config.thermal.debt_threshold_c,
        )
        summary = {"run_id": run_id, **summary}
        _write_policy_report(out_dir=policy_out_dir, summary=summary)
        policy_results.append(
            LlmServingPolicyResult(
                policy_name=policy_name,
                run_id=run_id,
                report_dir=policy_out_dir,
                summary=summary,
            )
        )

    comparison = _write_comparison_report(
        out_dir=config.out_dir,
        policy_results=policy_results,
    )
    return LlmServingExperimentResult(
        db_path=config.output_db,
        out_dir=config.out_dir,
        policy_results=policy_results,
        comparison=comparison,
    )
