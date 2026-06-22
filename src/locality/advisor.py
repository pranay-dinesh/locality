from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from locality.analysis.report import analyze_run
from locality.analysis.robustness import summarize_comparisons
from locality.collector import collect_to_sqlite
from locality.config import (
    AdvisorCandidate,
    AdvisorClaimReportConfig,
    AdvisorConfig,
    AdvisorCurrentComparison,
    AdvisorDossierConfig,
    AdvisorDossierVerificationConfig,
    AdvisorEvidenceBundleConfig,
    AdvisorEvidenceSuiteConfig,
    AdvisorLocalBundleConfig,
    AdvisorMatrixBundleConfig,
    AdvisorRecommendation,
    AdvisorServingStudyConfig,
    AdvisorStudyBriefConfig,
)
from locality.experiments.llm_serving_matrix import run_llm_serving_matrix
from locality.telemetry.providers import ProviderSelectionError, select_provider
from locality.telemetry.storage import connect, fetch_gpu_samples, get_run


_METRIC_KEYS = [
    "goodput_requests_per_sec",
    "useful_tokens_per_sec",
    "p95_latency_ms",
    "p99_latency_ms",
    "thermal_debt_c_s",
    "max_temp_c",
    "throttle_residency_sec",
    "throttle_risk_residency_sec",
    "throttle_sample_count",
    "throttle_thermal_sample_count",
    "throttle_power_sample_count",
    "throttle_hw_slowdown_sample_count",
    "joules_per_output_token",
    "facility_joules_per_output_token",
    "joules_per_request",
    "water_ml_per_output_token",
    "good_output_tokens_per_liter",
    "request_count",
    "completed_request_count",
    "good_request_count",
    "success_rate",
    "duration_sec",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "workflow_count",
    "llm_calls_per_workflow",
    "tool_wait_ratio",
    "repeated_prefix_ratio",
    "prefill_decode_ratio",
    "cache_reuse_opportunity",
    "cache_reuse_score",
    "static_context_tokens_estimated",
    "cacheable_prefix_tokens_estimated",
    "cache_layout_opportunity_tokens",
    "cache_layout_opportunity_ratio",
    "mixed_prefill_signal",
    "short_priority_dispatch_signal",
    "long_prefill_request_count",
    "short_followup_request_count",
    "short_followup_competing_prefill_count",
    "response_cache_hit_ratio",
    "response_cache_duplicate_key_ratio",
    "response_cache_duplicate_observation_count",
    "response_cache_avoided_gpu_call_count",
    "response_cache_dedup_signal",
    "context_raw_history_tokens_estimated",
    "context_compacted_tokens_estimated",
    "context_compaction_saved_tokens_estimated",
    "context_compaction_opportunity_tokens",
    "context_compaction_ratio",
    "context_compaction_signal",
    "session_affinity_value",
    "agent_locality_lease_observation_count",
    "agent_locality_lease_active_count",
    "agent_locality_lease_new_count",
    "agent_locality_lease_reused_count",
    "agent_locality_lease_expired_count",
    "agent_locality_lease_active_ratio",
    "agent_locality_lease_reuse_ratio",
    "agent_locality_lease_score_mean",
    "agent_locality_lease_ms_median",
    "agent_locality_session_worker_switch_count",
    "agent_locality_avg_workers_per_session",
    "agent_locality_worker_count",
    "agent_locality_candidate_signal",
    "task_p95_ms",
    "task_p99_ms",
    "joules_per_task",
    "thermal_debt_per_task",
    "serving_context_count",
    "serving_goodput_requests_per_sec",
    "serving_useful_tokens_per_sec",
    "serving_p95_latency_ms",
    "serving_p99_latency_ms",
    "serving_p95_ttft_ms",
    "serving_p95_tpot_ms",
    "serving_cache_hit_ratio",
    "serving_context_time_overlap_sec",
    "serving_context_time_overlap_ratio",
    "cache_hit_ratio",
    "cache_hit_count",
    "cache_miss_count",
    "session_count",
    "artifact_count",
    "cache_event_count",
    "artifact_store_count",
    "artifact_match_count",
    "artifact_eviction_count",
    "artifact_restore_count",
    "artifact_transfer_count",
    "artifact_promote_count",
    "artifact_pin_count",
    "artifact_unpin_count",
    "evictions_per_session",
    "restores_per_session",
    "transfers_per_session",
    "bytes_transferred",
    "restore_latency_p95_ms",
    "transfer_latency_p95_ms",
    "session_bind_count",
    "worker_count",
    "gpu_pool_count",
    "session_worker_spread",
    "session_gpu_pool_spread",
    "residency_gpu_count",
    "residency_cpu_count",
    "residency_ssd_count",
    "residency_remote_count",
    "telemetry_window_sample_count",
    "telemetry_window_max_temp_c",
    "telemetry_window_avg_power_w",
    "telemetry_window_energy_delta_j",
    "telemetry_window_joules_per_task",
    "telemetry_window_throttle_sample_count",
    "telemetry_window_thermal_throttle_sample_count",
    "telemetry_window_power_throttle_sample_count",
]


_ADAPTER_SCAFFOLD = [
    {
        "engine": "agent_trace",
        "status": "implemented-read-only",
        "surfaces": ["JSONL spans", "JSON span lists"],
        "notes": "Derives workflow-family, cache/locality, tool-wait, and task-p95 metrics.",
    },
    {
        "engine": "vllm",
        "status": "implemented-read-only",
        "surfaces": [
            "Prometheus metrics",
            "vllm bench serve",
            "vllm bench latency",
            "request trace JSONL",
        ],
        "notes": "Consumes benchmark JSON, request traces, and Prometheus/OpenMetrics snapshots without importing vLLM.",
    },
    {
        "engine": "sglang",
        "status": "implemented-read-only",
        "surfaces": [
            "--enable-metrics",
            "request dump/replay",
            "benchmark folders",
            "request trace JSONL",
        ],
        "notes": "Consumes benchmark JSON, request traces, and Prometheus/OpenMetrics snapshots without importing SGLang.",
    },
]


_DIRECTORY_SOURCE_FILENAMES = (
    "matrix_summary.json",
    "comparison.json",
    "serving_summary.json",
    "summary.json",
    "benchmark.json",
    "vllm_benchmark.json",
    "vllm_bench.json",
    "sglang_benchmark.json",
    "metrics.prom",
    "metrics.txt",
    "prometheus_metrics.txt",
    "dcgm_metrics.prom",
    "dcgm_metrics.txt",
    "dcgm_metrics.openmetrics",
    "dcgm_exporter.prom",
    "dcgm_telemetry.csv",
    "gpu_telemetry.csv",
    "gpu_metrics.csv",
    "nvml_telemetry.csv",
    "nvidia_smi.csv",
    "serving_requests.jsonl",
    "serving_requests.json",
    "vllm_requests.jsonl",
    "vllm_requests.json",
    "vllm_request_dump.jsonl",
    "vllm_request_dump.json",
    "sglang_requests.jsonl",
    "sglang_requests.json",
    "sglang_request_dump.jsonl",
    "sglang_request_dump.json",
    "request_trace.jsonl",
    "request_trace.json",
    "request_dump.jsonl",
    "request_dump.json",
    "request_log.jsonl",
    "request_log.json",
    "cache_events.jsonl",
    "cache_events.json",
    "agent_trace.jsonl",
    "agent_trace.json",
)


_ADVISOR_ARTIFACT_FILENAMES = (
    "advisor_summary.json",
    "advisor_summary.md",
    "suitability_matrix.csv",
    "advisor_scores.png",
    "advisor_thermal_tradeoff.png",
)

_AGENT_TRACE_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "workflow_id": (
        "workflow_id",
        "task_id",
        "trace_id",
        "traceid",
        "conversation_id",
        "run_id",
    ),
    "session_id": (
        "session_id",
        "sessionid",
        "thread_id",
        "threadid",
        "conversation_id",
        "user_session_id",
    ),
    "step_id": ("step_id", "span_id", "spanid", "observation_id", "observationid", "id", "name"),
    "parent_step_id": (
        "parent_step_id",
        "parent_span_id",
        "parentspanid",
        "parent_observation_id",
        "parentobservationid",
    ),
    "span_kind": (
        "span_kind",
        "kind",
        "type",
        "observation_type",
        "observationtype",
        "openinference_span_kind",
        "gen_ai_operation_name",
    ),
    "workflow_family": ("workflow_family", "workflowfamily", "task_family"),
    "agent_name": ("agent_name", "agent", "graph_name"),
    "tool_name": ("tool_name", "tool", "name"),
    "model_id": (
        "model_id",
        "modelid",
        "model",
        "model_name",
        "modelname",
        "llm_model_name",
        "gen_ai_request_model",
    ),
    "engine": ("engine", "backend", "framework", "server", "provider", "system"),
    "gpu_pool": (
        "gpu_pool",
        "gpupool",
        "gpu_pool_id",
        "instance_id",
        "node_id",
        "resource_attributes_gpu_pool",
    ),
    "start_time": (
        "start_time",
        "starttime",
        "start_time_unix_nano",
        "timestamp",
        "start",
        "created_at",
        "createdat",
    ),
    "end_time": ("end_time", "endtime", "end_time_unix_nano", "end", "updated_at", "updatedat"),
    "duration_ms": (
        "duration_ms",
        "durationms",
        "latency_ms",
        "latencyms",
        "elapsed_ms",
        "e2e_latency_ms",
    ),
    "duration_sec": ("duration_sec", "durationsec", "latency_sec", "latencysec", "elapsed_sec"),
    "prompt_tokens": (
        "prompt_tokens",
        "prompttokens",
        "input_tokens",
        "inputtokens",
        "llm_token_count_prompt",
        "llm_usage_prompt_tokens",
        "gen_ai_usage_input_tokens",
    ),
    "output_tokens": (
        "output_tokens",
        "outputtokens",
        "completion_tokens",
        "completiontokens",
        "llm_token_count_completion",
        "llm_usage_completion_tokens",
        "gen_ai_usage_output_tokens",
    ),
    "total_tokens": ("total_tokens", "llm_usage_total_tokens"),
    "prefix_key": ("prefix_hash", "prefix_key", "cache_key", "context_hash", "kv_cache_key"),
    "cache_hits": ("prefix_cache_hits", "cache_hits", "kv_cache_hits"),
    "cache_misses": ("prefix_cache_misses", "cache_misses", "kv_cache_misses"),
    "static_context_position": (
        "static_context_position",
        "prompt_layout",
        "context_layout",
        "attributes.prompt.static_context_position",
    ),
    "static_context_tokens_estimated": (
        "static_context_tokens_estimated",
        "static_context_tokens",
        "long_static_context_tokens_estimated",
        "attributes.prompt.static_context_tokens_estimated",
    ),
    "cacheable_prefix_tokens_estimated": (
        "cacheable_prefix_tokens_estimated",
        "stable_prefix_tokens_estimated",
        "cacheable_prefix_tokens",
        "attributes.prompt.cacheable_prefix_tokens_estimated",
    ),
    "fanout_variant": (
        "fanout_variant",
        "agent_fanout_variant",
        "attributes.agent.fanout_variant",
    ),
    "batch_window_sec": (
        "batch_window_sec",
        "agent_batch_window_sec",
        "attributes.agent.batch_window_sec",
    ),
    "request_class": (
        "request_class",
        "agent_request_class",
        "attributes.agent.request_class",
    ),
    "scheduler_probe": (
        "scheduler_probe",
        "agent_scheduler_probe",
        "attributes.agent.scheduler_probe",
    ),
    "scheduler_variant": (
        "scheduler_variant",
        "agent_scheduler_variant",
        "attributes.agent.scheduler_variant",
    ),
    "dispatch_policy": (
        "dispatch_policy",
        "agent_dispatch_policy",
        "attributes.agent.dispatch_policy",
    ),
    "scheduled_delay_sec": (
        "scheduled_delay_sec",
        "agent_scheduled_delay_sec",
        "attributes.agent.scheduled_delay_sec",
    ),
    "actual_dispatch_offset_ms": (
        "actual_dispatch_offset_ms",
        "agent_actual_dispatch_offset_ms",
        "attributes.agent.actual_dispatch_offset_ms",
    ),
    "competing_long_prefill_count": (
        "competing_long_prefill_count",
        "agent_competing_long_prefill_count",
        "attributes.agent.competing_long_prefill_count",
    ),
    "routing_policy": (
        "routing_policy",
        "affinity_policy",
        "agent_routing_policy",
        "agent_affinity_policy",
        "attributes.agent.routing_policy",
        "attributes.agent.affinity_policy",
    ),
    "upstream_id": (
        "upstream_id",
        "selected_upstream_id",
        "agent_upstream_id",
        "attributes.agent.upstream_id",
    ),
    "observed_worker_id": (
        "observed_worker_id",
        "worker_id",
        "agent_observed_worker_id",
        "attributes.agent.observed_worker_id",
    ),
    "agent_locality_lease_active": (
        "agent_locality_lease_active",
        "attributes.agent.locality_lease.active",
    ),
    "agent_locality_lease_reused": (
        "agent_locality_lease_reused",
        "attributes.agent.locality_lease.reused",
    ),
    "agent_locality_lease_new": (
        "agent_locality_lease_new",
        "attributes.agent.locality_lease.new",
    ),
    "agent_locality_lease_expired": (
        "agent_locality_lease_expired",
        "attributes.agent.locality_lease.expired",
    ),
    "agent_locality_lease_ms": (
        "agent_locality_lease_ms",
        "affinity_lease_ms",
        "attributes.agent.locality_lease.ms",
    ),
    "agent_locality_lease_expires_at_ms": (
        "agent_locality_lease_expires_at_ms",
        "attributes.agent.locality_lease.expires_at_ms",
    ),
    "agent_locality_lease_score": (
        "agent_locality_lease_score",
        "attributes.agent.locality_lease.score",
    ),
    "agent_locality_lease_reason": (
        "agent_locality_lease_reason",
        "attributes.agent.locality_lease.reason",
    ),
    "agent_locality_routing_time_ms": (
        "agent_locality_routing_time_ms",
        "routing_time_ms",
        "attributes.agent.locality_routing_time_ms",
    ),
    "agent_locality_tool_wait_expected_ms": (
        "agent_locality_tool_wait_expected_ms",
        "tool_wait_expected_ms",
        "attributes.agent.locality_tool_wait_expected_ms",
    ),
    "agent_locality_context_compaction_saved_tokens": (
        "agent_locality_context_compaction_saved_tokens",
        "context_compaction_saved_tokens_estimated",
        "attributes.agent.locality_context_compaction_saved_tokens",
    ),
    "response_cache_policy": (
        "response_cache_policy",
        "agent_response_cache_policy",
        "attributes.agent.response_cache_policy",
    ),
    "response_cache_key": (
        "response_cache_key",
        "agent_response_cache_key",
        "attributes.agent.response_cache_key",
    ),
    "response_cache_hit": (
        "response_cache_hit",
        "agent_response_cache_hit",
        "attributes.agent.response_cache_hit",
    ),
    "gpu_call_required": (
        "gpu_call_required",
        "agent_gpu_call_required",
        "attributes.agent.gpu_call_required",
    ),
    "duplicate_request_observed": (
        "duplicate_request_observed",
        "agent_duplicate_request_observed",
        "attributes.agent.duplicate_request_observed",
    ),
    "context_policy": (
        "context_policy",
        "agent_context_policy",
        "history_policy",
        "agent_history_policy",
        "attributes.agent.context_policy",
    ),
    "raw_history_tokens_estimated": (
        "raw_history_tokens_estimated",
        "history_tokens_estimated",
        "full_history_tokens_estimated",
        "attributes.agent.raw_history_tokens_estimated",
    ),
    "compacted_context_tokens_estimated": (
        "compacted_context_tokens_estimated",
        "compacted_history_tokens_estimated",
        "summary_context_tokens_estimated",
        "attributes.agent.compacted_context_tokens_estimated",
    ),
    "context_compaction_ratio": (
        "context_compaction_ratio",
        "history_compaction_ratio",
        "attributes.agent.context_compaction_ratio",
    ),
    "context_compaction_opportunity_tokens": (
        "context_compaction_opportunity_tokens",
        "context_waste_tokens_estimated",
        "history_waste_tokens_estimated",
        "attributes.agent.context_compaction_opportunity_tokens",
    ),
    "prefill_ms": ("prefill_ms", "prefill_duration_ms"),
    "decode_ms": ("decode_ms", "decode_duration_ms"),
    "energy_j": ("energy_j", "joules", "gpu_energy_j"),
    "thermal_debt_c_s": ("thermal_debt_c_s", "thermal_debt_delta_c_s"),
    "success": ("status", "status_code", "otel_status_code", "error_type", "exception_type"),
}

_AGENT_TRACE_RECOMMENDED_FIELDS = (
    "workflow_id",
    "session_id",
    "span_kind",
    "model_id",
    "engine",
    "gpu_pool",
    "start_time",
    "end_time",
    "prompt_tokens",
    "output_tokens",
    "prefix_key",
    "cache_hits",
    "prefill_ms",
    "decode_ms",
)

_CACHE_EVENT_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "ts", "observed_at"),
    "event_type": (
        "event_type",
        "event_name",
        "event",
        "name",
        "cache_event",
        "cache_event_name",
        "attributes.event.name",
        "attributes.cache.event",
    ),
    "session_id": (
        "session_id",
        "session",
        "attributes.session.id",
        "attributes.session_id",
    ),
    "workflow_id": (
        "workflow_id",
        "workflow",
        "workflow_family",
        "attributes.workflow.id",
        "attributes.workflow_id",
        "attributes.workflow.family",
    ),
    "trajectory_id": (
        "trajectory_id",
        "trace_id",
        "attributes.trajectory.id",
        "attributes.trajectory_id",
    ),
    "request_id": (
        "request_id",
        "attributes.request.id",
        "attributes.request_id",
    ),
    "worker_id": (
        "worker_id",
        "worker",
        "attributes.worker.id",
        "attributes.worker_id",
    ),
    "node_id": ("node_id", "node", "attributes.node.id", "attributes.node_id"),
    "gpu_uuid": ("gpu_uuid", "attributes.gpu.uuid", "attributes.gpu_uuid"),
    "gpu_pool": (
        "gpu_pool",
        "gpu_pool_id",
        "attributes.gpu.pool",
        "attributes.gpu_pool",
    ),
    "engine": (
        "engine",
        "backend",
        "framework",
        "attributes.engine.name",
        "attributes.engine",
    ),
    "model_id": (
        "model_id",
        "model",
        "model_name",
        "attributes.gen_ai.request.model",
        "attributes.llm.model_name",
    ),
    "artifact_type": (
        "artifact_type",
        "attributes.cache.artifact_type",
        "attributes.cache.type",
    ),
    "artifact_id": (
        "artifact_id",
        "cache_key",
        "kv_cache_key",
        "attributes.cache.artifact_id",
    ),
    "prefix_hash": (
        "prefix_hash",
        "prefix_key",
        "attributes.cache.prefix_hash",
        "attributes.prefix.hash",
    ),
    "parent_hash": ("parent_hash", "attributes.cache.parent_hash"),
    "content_hash": ("content_hash", "attributes.cache.content_hash"),
    "tenant_salt": ("tenant_salt", "attributes.cache.tenant_salt"),
    "trust_group": ("trust_group", "attributes.cache.trust_group"),
    "residency": (
        "residency",
        "attributes.cache.residency",
        "attributes.cache.current_residency",
    ),
    "previous_residency": (
        "previous_residency",
        "attributes.cache.previous_residency",
    ),
    "target_residency": (
        "target_residency",
        "attributes.cache.target_residency",
    ),
    "bytes": (
        "bytes",
        "byte_count",
        "size_bytes",
        "attributes.cache.bytes",
        "attributes.cache.size_bytes",
    ),
    "latency_ms": (
        "latency_ms",
        "duration_ms",
        "elapsed_ms",
        "attributes.cache.latency_ms",
    ),
    "hit": ("hit", "cache_hit", "attributes.cache.hit"),
    "miss": ("miss", "cache_miss", "attributes.cache.miss"),
    "reason": ("reason", "attributes.cache.reason"),
}

_CACHE_EVENT_RECOMMENDED_FIELDS = (
    "timestamp",
    "event_type",
    "session_id",
    "workflow_id",
    "worker_id",
    "gpu_pool",
    "artifact_type",
    "artifact_id",
    "residency",
    "bytes",
    "latency_ms",
    "hit",
    "miss",
    "reason",
)

_CACHE_EVENT_TYPES = (
    "SessionOpened",
    "SessionBound",
    "SessionClosed",
    "ArtifactStored",
    "ArtifactMatched",
    "ArtifactPromoted",
    "ArtifactEvicted",
    "ArtifactTransferred",
    "ArtifactRestored",
    "ArtifactPinned",
    "ArtifactUnpinned",
)

_TELEMETRY_SOURCE_NAME_TOKENS = (
    "dcgm",
    "nvml",
    "nvidia_smi",
    "nvidia-smi",
    "gpu_telemetry",
    "gpu_metrics",
    "gpu_samples",
)

_TELEMETRY_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": (
        "timestamp",
        "time",
        "ts",
        "datetime",
        "observed_at",
        "collected_at",
        "sample_time",
        "timestamp_ms",
        "timestamp_ns",
    ),
    "hostname": ("hostname", "host", "node", "node_id", "instance"),
    "gpu_index": ("gpu_index", "index", "gpu", "device", "minor_number"),
    "gpu_uuid": ("gpu_uuid", "uuid", "gpu_uuid_str", "device_uuid"),
    "gpu_name": ("gpu_name", "name", "device_name", "model_name"),
    "gpu_pool": ("gpu_pool", "pool", "gpu_pool_id", "instance_id", "node_id"),
    "temperature_gpu_c": (
        "temperature_gpu_c",
        "temperature_gpu",
        "gpu_temperature_c",
        "temperature_c",
        "temp_c",
        "dcgm_fi_dev_gpu_temp",
    ),
    "power_draw_w": (
        "power_draw_w",
        "power_w",
        "power_draw",
        "power_usage_w",
        "dcgm_fi_dev_power_usage",
    ),
    "power_limit_w": (
        "power_limit_w",
        "power_limit",
        "enforced_power_limit_w",
        "dcgm_fi_dev_power_mgmt_limit",
    ),
    "energy_j": (
        "energy_j",
        "total_energy_j",
        "gpu_energy_j",
        "energy_mj",
        "total_energy_mj",
        "dcgm_fi_dev_total_energy_consumption",
    ),
    "utilization_gpu_pct": (
        "utilization_gpu_pct",
        "utilization_gpu",
        "gpu_utilization_pct",
        "gpu_util_pct",
        "utilization_gpu_percent",
        "dcgm_fi_dev_gpu_util",
    ),
    "utilization_memory_pct": (
        "utilization_memory_pct",
        "memory_utilization_pct",
        "memory_util_pct",
        "utilization_memory_percent",
        "dcgm_fi_dev_mem_copy_util",
    ),
    "memory_used_mb": (
        "memory_used_mb",
        "fb_memory_used_mb",
        "memory_used_mib",
        "dcgm_fi_dev_fb_used",
    ),
    "memory_total_mb": (
        "memory_total_mb",
        "fb_memory_total_mb",
        "memory_total_mib",
        "dcgm_fi_dev_fb_total",
    ),
    "sm_clock_mhz": ("sm_clock_mhz", "graphics_clock_mhz", "dcgm_fi_dev_sm_clock"),
    "memory_clock_mhz": ("memory_clock_mhz", "mem_clock_mhz", "dcgm_fi_dev_mem_clock"),
    "throttle_active": (
        "throttle_active",
        "throttled",
        "clocks_throttle_reasons_active",
        "dcgm_fi_dev_clocks_throttle_reasons",
    ),
    "throttle_reason_hw_thermal": (
        "throttle_reason_hw_thermal",
        "hw_thermal_slowdown",
        "clocks_throttle_reasons_hw_thermal_slowdown",
    ),
    "throttle_reason_sw_thermal": (
        "throttle_reason_sw_thermal",
        "sw_thermal_slowdown",
        "clocks_throttle_reasons_sw_thermal_slowdown",
    ),
    "throttle_reason_sw_power_cap": (
        "throttle_reason_sw_power_cap",
        "sw_power_cap",
        "clocks_throttle_reasons_sw_power_cap",
    ),
    "throttle_reason_hw_power_brake": (
        "throttle_reason_hw_power_brake",
        "hw_power_brake",
        "clocks_throttle_reasons_hw_power_brake_slowdown",
    ),
}


_PROMETHEUS_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+|)|[-+]?Inf|NaN)"
    r"(?:\s+([-+]?\d+(?:\.\d*)?|\.\d+))?$"
)


def run_advisor_report(config: AdvisorConfig) -> dict[str, Any]:
    """Build a read-only suitability report from existing Locality artifacts."""

    if not config.sources:
        raise ValueError("At least one advisor source is required")

    candidates: list[AdvisorCandidate] = []
    load_warnings: list[str] = []
    for source in config.sources:
        source_candidates, source_warnings = _load_source(source)
        candidates.extend(source_candidates)
        load_warnings.extend(source_warnings)

    if not candidates:
        raise ValueError("No advisor candidates could be parsed from the configured sources")

    telemetry_context: dict[str, Any] | None = None
    if config.telemetry_db is not None:
        telemetry_context = _load_telemetry_context(
            db_path=config.telemetry_db,
            run_id=config.telemetry_run_id,
        )
        telemetry_samples = _load_telemetry_samples(
            db_path=config.telemetry_db,
            run_id=config.telemetry_run_id,
        )
        _attach_agent_telemetry_windows(candidates, telemetry_samples)
        for candidate in candidates:
            candidate.hardware_metadata["telemetry_context"] = telemetry_context

    _attach_agent_telemetry_artifacts(candidates)
    _attach_agent_serving_context(candidates)
    _strip_runtime_telemetry_samples(candidates)
    _derive_cost_and_facility_metrics(candidates, config)
    _score_candidates(candidates, config)
    recommendations = _recommend(candidates)
    ordered_candidates = _ordered_candidates(candidates)
    current_policy, current_policy_source, current_comparisons = _current_vs_recommended(
        candidates, config
    )
    diagnostics = _advisor_diagnostics(ordered_candidates)
    agent_trace_import_diagnostics = _agent_trace_import_diagnostics_from_candidates(
        ordered_candidates
    )
    cache_event_import_diagnostics = _cache_event_import_diagnostics_from_candidates(
        ordered_candidates
    )

    summary: dict[str, Any] = {
        "config": config.model_dump(mode="json"),
        "candidate_count": len(ordered_candidates),
        "eligible_count": sum(1 for candidate in ordered_candidates if candidate.eligible),
        "risk_mode": config.risk_mode,
        "current_policy": current_policy,
        "current_policy_source": current_policy_source,
        "source_count": len(config.sources),
        "warnings": load_warnings,
        "telemetry_context": telemetry_context,
        "adapter_scaffold": _ADAPTER_SCAFFOLD,
        "agent_trace_import_diagnostics": agent_trace_import_diagnostics,
        "cache_event_import_diagnostics": cache_event_import_diagnostics,
        "candidates": [candidate.model_dump(mode="json") for candidate in ordered_candidates],
        "recommendations": [
            recommendation.model_dump(mode="json") for recommendation in recommendations
        ],
        "current_vs_recommended": [
            comparison.model_dump(mode="json") for comparison in current_comparisons
        ],
        "diagnostics": diagnostics,
    }

    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(config.out_dir, summary)
    _write_csv(config.out_dir, ordered_candidates)
    _write_markdown(config.out_dir, summary)
    _write_plots(config.out_dir, ordered_candidates)
    return summary


def run_advisor_evidence_bundle(
    config: AdvisorEvidenceBundleConfig,
) -> dict[str, Any]:
    """Build a shareable read-only evidence bundle around an advisor report."""

    if not config.sources:
        raise ValueError("At least one advisor source is required")

    report_dir_name = config.advisor_report_dir_name or "advisor_report"
    report_dir = config.out_dir / report_dir_name
    advisor_config = AdvisorConfig(
        sources=config.sources,
        out_dir=report_dir,
        telemetry_db=config.telemetry_db,
        telemetry_run_id=config.telemetry_run_id,
        cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
        facility_pue=config.facility_pue,
        facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
        slo_ms=config.slo_ms,
        current_policy=config.current_policy,
        risk_mode=config.risk_mode,
        weights=config.weights,
    )
    advisor_summary = run_advisor_report(advisor_config)
    bundle = _build_evidence_bundle_summary(
        config=config,
        report_dir=report_dir,
        advisor_summary=advisor_summary,
    )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_bundle_json(config.out_dir, bundle)
    _write_bundle_markdown(config.out_dir, bundle)
    return bundle


def run_advisor_local_bundle(
    config: AdvisorLocalBundleConfig,
) -> dict[str, Any]:
    """Collect local telemetry, analyze it, and emit an advisor evidence bundle."""

    config.out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_db = config.telemetry_db or (config.out_dir / "local_telemetry.sqlite")
    analysis_dir = config.out_dir / config.analysis_dir_name

    try:
        provider_selection = select_provider(config.provider)
    except ProviderSelectionError as exc:
        raise ValueError(str(exc)) from exc
    provider = provider_selection.provider
    if not provider.is_available():
        raise ValueError(f"Provider unavailable: {provider.name}")

    collect_result = collect_to_sqlite(
        db_path=telemetry_db,
        run_name=config.run_name,
        provider=provider,
        interval_sec=config.interval_sec,
        duration_sec=config.duration_sec,
        config={
            "workflow": "advisor_local_bundle",
            "provider": config.provider,
            "interval_sec": config.interval_sec,
            "duration_sec": config.duration_sec,
            "sources": [str(source) for source in config.sources],
        },
        notes="Generated by locality advisor local-bundle.",
    )
    analysis_summary = analyze_run(
        db_path=telemetry_db,
        run_id=collect_result.run_id,
        out_dir=analysis_dir,
        debt_threshold_c=config.debt_threshold_c,
    )
    bundle_sources = [*config.sources] if config.sources else [analysis_dir / "summary.json"]
    bundle_config = AdvisorEvidenceBundleConfig(
        sources=bundle_sources,
        out_dir=config.out_dir,
        title=config.title,
        telemetry_db=telemetry_db,
        telemetry_run_id=collect_result.run_id,
        cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
        facility_pue=config.facility_pue,
        facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
        slo_ms=config.slo_ms,
        current_policy=config.current_policy,
        risk_mode=config.risk_mode,
        weights=config.weights,
    )
    bundle = run_advisor_evidence_bundle(bundle_config)
    local_context = {
        "provider_requested": config.provider,
        "provider_used": provider.name,
        "provider_notice": provider_selection.notice,
        "telemetry_db": str(telemetry_db),
        "telemetry_run_id": collect_result.run_id,
        "gpu_sample_count": collect_result.gpu_sample_count,
        "interrupted": collect_result.interrupted,
        "analysis_dir": str(analysis_dir),
        "analysis_summary": str(analysis_dir / "summary.json"),
        "analysis_metrics": analysis_summary.get("metrics", {}),
    }
    bundle["local_context"] = local_context
    _write_bundle_json(config.out_dir, bundle)
    _write_bundle_markdown(config.out_dir, bundle)
    return bundle


def run_advisor_matrix_bundle(
    config: AdvisorMatrixBundleConfig,
) -> dict[str, Any]:
    """Run an LLM serving matrix and package its advisor evidence bundle."""

    config.out_dir.mkdir(parents=True, exist_ok=True)
    matrix_report_dir = config.out_dir / (config.matrix_report_dir_name or "matrix_report")
    matrix_config = config.matrix.model_copy(
        update={"out_dir": matrix_report_dir},
        deep=True,
    )
    matrix_result = run_llm_serving_matrix(matrix_config)
    bundle_config = AdvisorEvidenceBundleConfig(
        sources=[matrix_result.out_dir, *config.extra_sources],
        out_dir=config.out_dir,
        title=config.title,
        telemetry_db=config.telemetry_db,
        telemetry_run_id=config.telemetry_run_id,
        cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
        facility_pue=config.facility_pue,
        facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
        slo_ms=config.slo_ms,
        current_policy=config.current_policy,
        risk_mode=config.risk_mode,
        weights=config.weights,
    )
    bundle = run_advisor_evidence_bundle(bundle_config)
    bundle["matrix_context"] = {
        "matrix_report_dir": str(matrix_result.out_dir),
        "matrix_summary": str(matrix_result.out_dir / "matrix_summary.json"),
        "scenario_count": matrix_result.scenario_count,
        "run_count": matrix_result.run_count,
        "verdict": matrix_result.verdict,
        "policies": matrix_config.policies,
        "scenario_mode": matrix_config.scenario_mode,
    }
    _write_bundle_json(config.out_dir, bundle)
    _write_bundle_markdown(config.out_dir, bundle)
    return bundle


def run_advisor_claim_report(config: AdvisorClaimReportConfig) -> dict[str, Any]:
    """Synthesize cautious external-facing claims from advisor evidence bundles."""

    if not config.bundles:
        raise ValueError("At least one evidence bundle is required")

    loaded_bundles = [_load_evidence_bundle(path) for path in config.bundles]
    loaded_robustness_reports = [
        _load_robustness_report(path) for path in config.robustness_reports
    ]
    report = {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "bundle_count": len(loaded_bundles),
        "robustness_report_count": len(loaded_robustness_reports),
        "bundle_summaries": [_claim_bundle_summary(bundle) for bundle in loaded_bundles],
        "robustness_summaries": [
            _claim_robustness_summary(robustness_report)
            for robustness_report in loaded_robustness_reports
        ],
        "claims": _claim_rows(
            loaded_bundles,
            robustness_reports=loaded_robustness_reports,
            min_score_delta=config.min_score_delta,
            min_confidence=config.min_confidence,
        ),
        "cautions": _claim_cautions(loaded_bundles),
    }

    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_claim_report_json(config.out_dir, report)
    _write_claim_report_markdown(config.out_dir, report)
    return report


def run_advisor_dossier(config: AdvisorDossierConfig) -> dict[str, Any]:
    """Create a shareable study dossier from a claim report and evidence bundles."""

    claim_report = _load_claim_report(config.claim_report)
    bundle_paths = config.bundles or _bundle_paths_from_claim_report(claim_report)
    if not bundle_paths:
        raise ValueError("At least one evidence bundle is required for a dossier")

    bundles = [_load_evidence_bundle(path) for path in bundle_paths]
    dossier = _build_advisor_dossier_summary(
        config=config,
        claim_report=claim_report,
        bundles=bundles,
        bundle_paths=bundle_paths,
    )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_dossier_json(config.out_dir, dossier)
    _write_dossier_markdown(config.out_dir, dossier)
    return dossier


def run_advisor_dossier_verification(
    config: AdvisorDossierVerificationConfig,
) -> dict[str, Any]:
    """Verify dossier provenance, artifact availability, and claim consistency."""

    dossier = _load_dossier_summary(config.dossier)
    verification = _build_dossier_verification_summary(
        config=config,
        dossier=dossier,
    )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_dossier_verification_json(config.out_dir, verification)
    _write_dossier_verification_markdown(config.out_dir, verification)
    return verification


def run_advisor_evidence_suite(
    config: AdvisorEvidenceSuiteConfig,
) -> dict[str, Any]:
    """Run matrix, optional local telemetry, and claim synthesis as one workflow."""

    config.out_dir.mkdir(parents=True, exist_ok=True)
    matrix_bundle_dir = config.out_dir / config.matrix_bundle_dir_name
    matrix_bundle = run_advisor_matrix_bundle(
        AdvisorMatrixBundleConfig(
            matrix=config.matrix,
            extra_sources=config.extra_sources,
            out_dir=matrix_bundle_dir,
            title=f"{config.title} - Matrix Bundle",
            cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
            facility_pue=config.facility_pue,
            facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
            slo_ms=config.slo_ms,
            current_policy=config.current_policy,
            risk_mode=config.risk_mode,
            weights=config.weights,
        )
    )

    claim_bundles = [matrix_bundle_dir]
    local_bundle: dict[str, Any] | None = None
    if config.include_local:
        matrix_report_source = Path(str(matrix_bundle["matrix_context"]["matrix_report_dir"]))
        local_bundle_dir = config.out_dir / config.local_bundle_dir_name
        local_bundle = run_advisor_local_bundle(
            AdvisorLocalBundleConfig(
                sources=[matrix_report_source, *config.extra_sources],
                out_dir=local_bundle_dir,
                title=f"{config.title} - Local Bundle",
                provider=config.local_provider,
                interval_sec=config.local_interval_sec,
                duration_sec=config.local_duration_sec,
                run_name=config.local_run_name,
                debt_threshold_c=config.local_debt_threshold_c,
                cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
                facility_pue=config.facility_pue,
                facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
                slo_ms=config.slo_ms,
                current_policy=config.current_policy,
                risk_mode=config.risk_mode,
                weights=config.weights,
            )
        )
        claim_bundles.append(local_bundle_dir)

    claim_report_dir = config.out_dir / config.claim_report_dir_name
    claim_report = run_advisor_claim_report(
        AdvisorClaimReportConfig(
            bundles=claim_bundles,
            out_dir=claim_report_dir,
            title=f"{config.title} - Claim Report",
            min_score_delta=config.claim_min_score_delta,
            min_confidence=config.claim_min_confidence,
        )
    )

    suite = _build_evidence_suite_summary(
        config=config,
        matrix_bundle=matrix_bundle,
        local_bundle=local_bundle,
        claim_report=claim_report,
        claim_bundles=claim_bundles,
    )
    _write_suite_json(config.out_dir, suite)
    _write_suite_markdown(config.out_dir, suite)
    return suite


def run_advisor_serving_study(
    config: AdvisorServingStudyConfig,
) -> dict[str, Any]:
    """Build a serving-comparison-first evidence packet in one workflow."""

    if not config.comparisons:
        raise ValueError("At least one comparison report is required")

    config.out_dir.mkdir(parents=True, exist_ok=True)
    robustness_dir = config.out_dir / config.robustness_dir_name
    serving_bundle_dir = config.out_dir / config.serving_bundle_dir_name
    claim_report_dir = config.out_dir / config.claim_report_dir_name
    dossier_dir = config.out_dir / config.dossier_dir_name
    verification_dir = config.out_dir / config.verification_dir_name

    robustness = summarize_comparisons(
        comparison_paths=config.comparisons,
        out_dir=robustness_dir,
        matched_threshold_c=config.matched_threshold_c,
        post_warmup_threshold_c=config.post_warmup_threshold_c,
    )
    serving_bundle = run_advisor_evidence_bundle(
        AdvisorEvidenceBundleConfig(
            sources=config.comparisons,
            out_dir=serving_bundle_dir,
            title=f"{config.title} - Serving Evidence Bundle",
            telemetry_db=config.telemetry_db,
            telemetry_run_id=config.telemetry_run_id,
            cost_per_gpu_hour_usd=config.cost_per_gpu_hour_usd,
            facility_pue=config.facility_pue,
            facility_wue_l_per_kwh=config.facility_wue_l_per_kwh,
            slo_ms=config.slo_ms,
            current_policy=config.current_policy,
            risk_mode=config.risk_mode,
            weights=config.weights,
        )
    )
    claim_bundles = [serving_bundle_dir, *config.bundles]
    claim_report = run_advisor_claim_report(
        AdvisorClaimReportConfig(
            bundles=claim_bundles,
            robustness_reports=[robustness_dir],
            out_dir=claim_report_dir,
            title=f"{config.title} - Claim Report",
            min_score_delta=config.claim_min_score_delta,
            min_confidence=config.claim_min_confidence,
        )
    )
    dossier = run_advisor_dossier(
        AdvisorDossierConfig(
            claim_report=claim_report_dir,
            bundles=claim_bundles,
            out_dir=dossier_dir,
            title=f"{config.title} - Evidence Dossier",
        )
    )
    verification = run_advisor_dossier_verification(
        AdvisorDossierVerificationConfig(
            dossier=dossier_dir,
            out_dir=verification_dir,
            title=f"{config.title} - Dossier Verification",
        )
    )

    study = _build_serving_study_summary(
        config=config,
        robustness=robustness,
        serving_bundle=serving_bundle,
        claim_report=claim_report,
        dossier=dossier,
        verification=verification,
    )
    _write_serving_study_json(config.out_dir, study)
    _write_serving_study_markdown(config.out_dir, study)
    return study


def run_advisor_study_brief(config: AdvisorStudyBriefConfig) -> dict[str, Any]:
    """Write a concise human-facing brief from a verified advisor study."""

    study = _load_serving_study_summary(config.study)
    claim_report = _load_optional_study_json(study, "claim_report_json")
    robustness = _load_optional_study_json(study, "comparison_robustness_json")
    verification = _load_optional_study_json(study, "dossier_verification_json")
    brief = _build_study_brief(
        config=config,
        study=study,
        claim_report=claim_report,
        robustness=robustness,
        verification=verification,
    )
    config.out_dir.mkdir(parents=True, exist_ok=True)
    _write_study_brief_json(config.out_dir, brief)
    _write_study_brief_markdown(config.out_dir, brief)
    return brief


def _directory_source_paths(source: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for filename in _DIRECTORY_SOURCE_FILENAMES:
        path = source / filename
        if path.exists() and path not in seen:
            paths.append(path)
            seen.add(path)
    for path in sorted(source.glob("*.jsonl")):
        if path not in seen:
            paths.append(path)
            seen.add(path)
    for path in sorted(source.glob("*.csv")):
        if path not in seen and _looks_like_gpu_telemetry_source(path):
            paths.append(path)
            seen.add(path)
    return paths


def _load_source(source: Path) -> tuple[list[AdvisorCandidate], list[str]]:
    if source.is_dir():
        candidates: list[AdvisorCandidate] = []
        warnings: list[str] = []
        for path in _directory_source_paths(source):
            source_candidates, source_warnings = _load_source(path)
            candidates.extend(source_candidates)
            warnings.extend(source_warnings)
        if candidates:
            return candidates, warnings
        raise ValueError(f"No supported advisor source found in directory: {source}")

    if not source.exists():
        raise FileNotFoundError(f"Advisor source does not exist: {source}")

    if source.suffix.lower() == ".jsonl" and _looks_like_serving_request_source(source):
        return _serving_request_candidates_from_events(
            source,
            _load_jsonl_events(source),
            input_format="jsonl",
        ), []

    if source.suffix.lower() == ".jsonl" and _looks_like_cache_event_source(source):
        return _cache_event_candidates_from_events(
            source,
            _load_jsonl_events(source),
            input_format="jsonl",
        ), []

    if source.suffix.lower() == ".jsonl":
        return _agent_trace_candidates_from_events(
            source,
            _load_jsonl_events(source),
            input_format="jsonl",
        ), []

    if source.suffix.lower() == ".csv" and _looks_like_gpu_telemetry_source(source):
        return _telemetry_artifact_candidates_from_csv(source), []

    if source.suffix.lower() in {".prom", ".txt", ".openmetrics"}:
        samples = _parse_prometheus_text(source.read_text(encoding="utf-8"))
        if _looks_like_gpu_telemetry_prometheus_samples(source, samples):
            return _telemetry_artifact_candidates_from_prometheus(source, samples), []
        return _prometheus_candidates_from_samples(source, samples), []

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Advisor source is not valid JSON: {source}") from exc
    if isinstance(payload, list) and _looks_like_serving_request_source(source):
        return _serving_request_candidates_from_events(
            source,
            payload,
            input_format="json-list",
        ), []
    if isinstance(payload, list) and _looks_like_cache_event_source(source):
        return _cache_event_candidates_from_events(
            source,
            payload,
            input_format="json-list",
        ), []
    if isinstance(payload, list):
        return _agent_trace_candidates_from_events(source, payload, input_format="json-list"), []
    if not isinstance(payload, dict):
        raise ValueError(f"Advisor source must contain a JSON object: {source}")

    cache_events = _cache_events_from_payload(
        payload,
        include_generic_events=_looks_like_cache_event_source(source),
    )
    if cache_events is not None:
        return _cache_event_candidates_from_events(
            source,
            cache_events,
            input_format="json",
        ), []
    serving_events = _serving_request_events_from_payload(
        payload,
        include_generic_lists=_looks_like_serving_request_source(source),
    )
    if serving_events is not None:
        return _serving_request_candidates_from_events(
            source,
            serving_events,
            input_format="json",
        ), []
    agent_events = _agent_trace_events_from_payload(payload)
    if agent_events is not None:
        return _agent_trace_candidates_from_events(source, agent_events, input_format="json"), []
    if source.name == "comparison.json" and isinstance(payload.get("runs"), list):
        return _external_serving_comparison_candidates(source, payload), []
    if isinstance(payload.get("rows"), list):
        return _matrix_candidates(source, payload), []
    if payload.get("policy_name") is not None and isinstance(payload.get("serving"), dict):
        return [_serving_candidate(source, payload)], []
    if isinstance(payload.get("metrics"), dict) and payload.get("run_id") is not None:
        return [_analysis_candidate(source, payload)], []
    benchmark = _live_engine_benchmark_candidate(source, payload)
    if benchmark is not None:
        return [benchmark], []
    return [], [f"Unsupported source shape skipped: {source}"]


def _matrix_candidates(source: Path, payload: dict[str, Any]) -> list[AdvisorCandidate]:
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return []

    candidates: list[AdvisorCandidate] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        policy_name = _required_string(row.get("policy_name"), fallback="unknown-policy")
        scenario_id = _required_string(row.get("scenario_id"), fallback=f"row-{index:04d}")
        token_mix = _required_string(
            row.get("token_mix") or row.get("token_mix_name"),
            fallback="unknown-mix",
        )
        workload_label = f"{scenario_id}:{token_mix}"
        metrics = _flat_metrics(row)
        config_metadata = _selected_metadata(
            row,
            [
                "scenario_id",
                "arrival_rate_rps",
                "slo_ms",
                "safe_temp_limit_c",
                "ambient_temp_c",
                "scenario_prefill_chunk_tokens",
                "prefill_chunk_tokens",
                "decode_chunk_tokens",
                "max_decode_batch_size",
                "thermal_credit_max_delay_ms",
                "token_mix",
                "token_mix_name",
            ],
        )
        candidates.append(
            AdvisorCandidate(
                candidate_id=f"{source.stem}:matrix:{index:04d}:{policy_name}",
                source=str(source),
                source_type="matrix_summary",
                workload_label=workload_label,
                engine_label=policy_name,
                policy_name=policy_name,
                config_metadata=config_metadata,
                metrics=metrics,
            )
        )
    return candidates


def _external_serving_comparison_candidates(
    source: Path,
    payload: dict[str, Any],
) -> list[AdvisorCandidate]:
    runs = payload.get("runs")
    if not isinstance(runs, list):
        return []
    reference_label = _string_value(payload.get("reference_label"), fallback=None)
    candidates: list[AdvisorCandidate] = []
    for index, row in enumerate(runs):
        if not isinstance(row, dict):
            continue
        label = _required_string(row.get("label"), fallback=f"run-{index:04d}")
        run_id = _required_string(row.get("run_id"), fallback=label)
        scheduler = _string_value(row.get("external_serving_scheduler"), fallback=None)
        completed = _float_value(
            row.get("llm_completed_request_count") or row.get("completed_jobs")
        )
        request_count = _float_value(row.get("llm_request_count") or row.get("completed_jobs"))
        metrics: dict[str, float | None] = {
            "goodput_requests_per_sec": _float_value(
                row.get("llm_requests_per_sec") or row.get("jobs_per_sec")
            ),
            "p95_latency_ms": _float_value(
                row.get("llm_request_p95_latency_ms") or row.get("p95_latency_ms")
            ),
            "p99_latency_ms": _float_value(
                row.get("llm_request_p99_latency_ms") or row.get("p99_latency_ms")
            ),
            "thermal_debt_c_s": _float_value(row.get("thermal_debt_c_s")),
            "max_temp_c": _float_value(row.get("max_temp_c")),
            "throttle_sample_count": _float_value(row.get("throttle_sample_count")),
            "throttle_thermal_sample_count": _float_value(row.get("throttle_thermal_sample_count")),
            "throttle_power_sample_count": _float_value(row.get("throttle_power_sample_count")),
            "throttle_hw_slowdown_sample_count": _float_value(
                row.get("throttle_hw_slowdown_sample_count")
            ),
            "joules_per_request": _float_value(
                row.get("joules_per_llm_request_estimate") or row.get("joules_per_job_estimate")
            ),
            "request_count": request_count,
            "completed_request_count": completed,
            "good_request_count": completed,
            "success_rate": _ratio(completed, request_count),
            "duration_sec": _float_value(row.get("duration_sec")),
        }
        candidates.append(
            AdvisorCandidate(
                candidate_id=f"{source.stem}:external-serving:{index:04d}:{label}",
                source=str(source),
                source_type="external_serving_comparison",
                workload_label=source.parent.name,
                engine_label=label,
                policy_name=label,
                config_metadata={
                    "run_id": run_id,
                    "run_name": row.get("run_name"),
                    "label": label,
                    "reference_label": reference_label,
                    "scheduler": scheduler,
                    "work_conserving_admission": row.get(
                        "external_serving_work_conserving_admission"
                    ),
                    "work_conserving_admission_mode": row.get(
                        "external_serving_work_conserving_admission_mode"
                    ),
                    "occurrence": row.get("occurrence"),
                    "first_job_start_temp_c": row.get("first_job_start_temp_c"),
                    "first_admission_decision_temp_c": row.get("first_admission_decision_temp_c"),
                    "scheduler_reorder_count": row.get("external_serving_scheduler_reorder_count"),
                    "scheduler_delay_bypass_count": row.get(
                        "external_serving_scheduler_delay_bypass_count"
                    ),
                    "scheduler_delay_ms_slept": row.get(
                        "external_serving_scheduler_delay_ms_slept"
                    ),
                    "scheduler_work_conserving_admit_count": row.get(
                        "external_serving_scheduler_work_conserving_admit_count"
                    ),
                },
                metrics=metrics,
            )
        )
    return candidates


def _serving_candidate(source: Path, payload: dict[str, Any]) -> AdvisorCandidate:
    flat = _flatten_payload(payload)
    policy_name = _required_string(payload.get("policy_name"), fallback=source.stem)
    request_count = _float_value(payload.get("request_count"))
    completed_request_count = _float_value(payload.get("completed_request_count"))
    good_request_count = _float_value(payload.get("good_request_count"))
    time_window = _serving_time_window_metadata(flat)
    metrics: dict[str, float | None] = {
        "goodput_requests_per_sec": _float_value(payload.get("goodput_requests_per_sec")),
        "useful_tokens_per_sec": _float_value(payload.get("goodput_output_tokens_per_sec")),
        "p95_latency_ms": _nested_float(payload, "latency_ms", "p95"),
        "p99_latency_ms": _nested_float(payload, "latency_ms", "p99"),
        "thermal_debt_c_s": _nested_float(payload, "thermal", "thermal_debt_c_s"),
        "max_temp_c": _nested_float(payload, "thermal", "max_temp_c"),
        "throttle_residency_sec": _nested_float(payload, "thermal", "throttle_residency_sec"),
        "throttle_risk_residency_sec": _nested_float(
            payload,
            "thermal",
            "throttle_risk_residency_sec",
        ),
        "throttle_sample_count": _nested_float(payload, "thermal", "throttle_sample_count"),
        "throttle_thermal_sample_count": _nested_float(
            payload,
            "thermal",
            "throttle_thermal_sample_count",
        ),
        "throttle_power_sample_count": _nested_float(
            payload,
            "thermal",
            "throttle_power_sample_count",
        ),
        "throttle_hw_slowdown_sample_count": _nested_float(
            payload,
            "thermal",
            "throttle_hw_slowdown_sample_count",
        ),
        "joules_per_output_token": _nested_float(payload, "energy", "joules_per_output_token"),
        "facility_joules_per_output_token": _nested_float(
            payload,
            "facility",
            "facility_joules_per_output_token",
        ),
        "joules_per_request": _nested_float(payload, "energy", "joules_per_completed_request"),
        "water_ml_per_output_token": _nested_float(
            payload,
            "facility",
            "water_ml_per_output_token",
        ),
        "good_output_tokens_per_liter": _nested_float(
            payload,
            "facility",
            "good_output_tokens_per_liter",
        ),
        "request_count": request_count,
        "completed_request_count": completed_request_count,
        "good_request_count": good_request_count,
        "success_rate": _ratio(good_request_count or completed_request_count, request_count),
    }
    return AdvisorCandidate(
        candidate_id=f"{source.stem}:serving:{policy_name}",
        source=str(source),
        source_type="serving_summary",
        workload_label=_required_string(payload.get("run_id"), fallback=source.stem),
        engine_label=policy_name,
        policy_name=policy_name,
        config_metadata={
            "run_id": payload.get("run_id"),
            "request_count": payload.get("request_count"),
            **time_window,
        },
        metrics=metrics,
    )


def _analysis_candidate(source: Path, payload: dict[str, Any]) -> AdvisorCandidate:
    metrics_payload = payload.get("metrics")
    metrics_dict = metrics_payload if isinstance(metrics_payload, dict) else {}
    external_llm = payload.get("external_llm_requests")
    external_llm_dict = external_llm if isinstance(external_llm, dict) else {}
    run_id = _required_string(payload.get("run_id"), fallback=source.stem)
    completed = _float_value(
        external_llm_dict.get("completed_request_count") or metrics_dict.get("completed_job_count")
    )
    request_count = _float_value(
        external_llm_dict.get("request_count") or metrics_dict.get("workload_event_count")
    )
    duration_sec = _float_value(metrics_dict.get("duration_sec"))
    raw_external_llm_latency = external_llm_dict.get("latency_ms")
    external_llm_latency: dict[str, Any] = (
        raw_external_llm_latency if isinstance(raw_external_llm_latency, dict) else {}
    )
    external_serving = payload.get("external_serving")
    external_serving_dict = external_serving if isinstance(external_serving, dict) else {}
    scheduler = _string_value(external_serving_dict.get("scheduler"), fallback=None)
    run_name = _required_string(payload.get("run_name"), fallback=run_id)
    metrics: dict[str, float | None] = {
        "goodput_requests_per_sec": _float_value(external_llm_dict.get("requests_per_sec"))
        or _safe_rate(completed, duration_sec),
        "useful_tokens_per_sec": _float_value(external_llm_dict.get("output_tokens_per_sec")),
        "p95_latency_ms": _nested_float(external_llm_latency, "p95")
        or _nested_float(metrics_dict, "latency_ms", "p95"),
        "p99_latency_ms": _nested_float(external_llm_latency, "p99")
        or _nested_float(metrics_dict, "latency_ms", "p99"),
        "thermal_debt_c_s": _float_value(metrics_dict.get("thermal_debt_c_s")),
        "max_temp_c": _nested_float(metrics_dict, "temperature_gpu_c", "max"),
        "throttle_sample_count": _float_value(metrics_dict.get("throttle_sample_count")),
        "throttle_thermal_sample_count": _float_value(
            metrics_dict.get("throttle_thermal_sample_count")
        ),
        "throttle_power_sample_count": _float_value(
            metrics_dict.get("throttle_power_sample_count")
        ),
        "throttle_hw_slowdown_sample_count": _float_value(
            metrics_dict.get("throttle_hw_slowdown_sample_count")
        ),
        "request_count": request_count,
        "completed_request_count": completed,
        "good_request_count": _float_value(external_llm_dict.get("good_request_count")),
        "success_rate": _ratio(completed, request_count),
        "duration_sec": duration_sec,
    }
    return AdvisorCandidate(
        candidate_id=f"{source.stem}:analysis:{run_id}",
        source=str(source),
        source_type="analysis_summary",
        workload_label=run_id,
        engine_label=run_name,
        policy_name=run_name,
        model_id=_string_value(external_llm_dict.get("model_id"), fallback=None),
        config_metadata={
            "run_id": run_id,
            "run_name": payload.get("run_name"),
            "hostname": payload.get("hostname"),
            "scheduler": scheduler,
            "scheduler_reorder_count": external_serving_dict.get("scheduler_reorder_count"),
            "scheduler_delay_bypass_count": external_serving_dict.get(
                "scheduler_delay_bypass_count"
            ),
            "scheduler_delay_ms_slept": external_serving_dict.get("scheduler_delay_ms_slept"),
        },
        metrics=metrics,
    )


def _live_engine_benchmark_candidate(
    source: Path,
    payload: dict[str, Any],
) -> AdvisorCandidate | None:
    flat = _flatten_payload(payload)
    if not _looks_like_live_engine_payload(source, payload, flat):
        return None

    request_count = _first_flat_metric(
        flat,
        [
            "request_count",
            "num_requests",
            "total_requests",
            "completed",
            "completed_requests",
            "successful_requests",
        ],
    )
    failed_count = _first_flat_metric(flat, ["failed", "errored", "error_count", "failed_requests"])
    completed_request_count = _first_flat_metric(
        flat,
        ["completed_request_count", "completed_requests", "successful_requests", "completed"],
    )
    if completed_request_count is None and request_count is not None and failed_count is not None:
        completed_request_count = max(0.0, request_count - failed_count)

    engine = _engine_label_from_payload(source, payload, flat)
    model_id = _first_flat_string(flat, ["model_id", "model", "model_name", "served_model_name"])
    time_window = _serving_time_window_metadata(flat)
    workload_label = (
        _first_flat_string(flat, ["workload_label", "benchmark_name", "dataset_name"])
        or model_id
        or source.stem
    )
    policy_name = _first_flat_string(flat, ["policy_name", "scheduler", "backend"]) or engine
    p95_latency = _first_flat_metric(
        flat,
        [
            "p95_latency_ms",
            "latency_p95_ms",
            "p95_e2e_latency_ms",
            "p95_request_latency_ms",
            "e2e_latency_p95_ms",
            "percentile_latency_ms_p95",
            "request_latency_ms_p95",
        ],
    )
    p99_latency = _first_flat_metric(
        flat,
        [
            "p99_latency_ms",
            "latency_p99_ms",
            "p99_e2e_latency_ms",
            "p99_request_latency_ms",
            "e2e_latency_p99_ms",
            "percentile_latency_ms_p99",
            "request_latency_ms_p99",
        ],
    )
    p95_latency = p95_latency or _seconds_to_ms(
        _first_flat_metric(
            flat,
            [
                "p95_latency_s",
                "latency_p95_s",
                "p95_e2e_latency_s",
                "p95_request_latency_s",
            ],
        )
    )
    p99_latency = p99_latency or _seconds_to_ms(
        _first_flat_metric(
            flat,
            [
                "p99_latency_s",
                "latency_p99_s",
                "p99_e2e_latency_s",
                "p99_request_latency_s",
            ],
        )
    )

    metrics: dict[str, float | None] = {
        "goodput_requests_per_sec": _first_flat_metric(
            flat,
            [
                "goodput_requests_per_sec",
                "request_throughput",
                "requests_per_second",
                "requests_per_sec",
                "rps",
            ],
        ),
        "useful_tokens_per_sec": _first_flat_metric(
            flat,
            [
                "useful_tokens_per_sec",
                "goodput_output_tokens_per_sec",
                "output_throughput",
                "output_tokens_per_sec",
                "generation_throughput",
                "tokens_per_second",
                "token_throughput",
            ],
        ),
        "p95_latency_ms": p95_latency,
        "p99_latency_ms": p99_latency,
        "p95_ttft_ms": _first_flat_metric(flat, ["p95_ttft_ms", "ttft_p95_ms"]),
        "p99_ttft_ms": _first_flat_metric(flat, ["p99_ttft_ms", "ttft_p99_ms"]),
        "p95_tpot_ms": _first_flat_metric(flat, ["p95_tpot_ms", "tpot_p95_ms"]),
        "p99_tpot_ms": _first_flat_metric(flat, ["p99_tpot_ms", "tpot_p99_ms"]),
        "thermal_debt_c_s": _first_flat_metric(flat, ["thermal_debt_c_s"]),
        "max_temp_c": _first_flat_metric(flat, ["max_temp_c", "temperature_gpu_c_max"]),
        "throttle_residency_sec": _first_flat_metric(flat, ["throttle_residency_sec"]),
        "throttle_risk_residency_sec": _first_flat_metric(flat, ["throttle_risk_residency_sec"]),
        "throttle_sample_count": _first_flat_metric(flat, ["throttle_sample_count"]),
        "throttle_thermal_sample_count": _first_flat_metric(
            flat,
            ["throttle_thermal_sample_count", "thermal_throttle_sample_count"],
        ),
        "throttle_power_sample_count": _first_flat_metric(
            flat,
            ["throttle_power_sample_count", "power_throttle_sample_count"],
        ),
        "throttle_hw_slowdown_sample_count": _first_flat_metric(
            flat,
            ["throttle_hw_slowdown_sample_count", "hw_slowdown_sample_count"],
        ),
        "joules_per_output_token": _first_flat_metric(
            flat,
            ["joules_per_output_token", "joules_per_token", "energy_per_output_token_j"],
        ),
        "facility_joules_per_output_token": _first_flat_metric(
            flat,
            ["facility_joules_per_output_token"],
        ),
        "joules_per_request": _first_flat_metric(
            flat,
            ["joules_per_request", "joules_per_completed_request"],
        ),
        "water_ml_per_output_token": _first_flat_metric(flat, ["water_ml_per_output_token"]),
        "good_output_tokens_per_liter": _first_flat_metric(
            flat,
            ["good_output_tokens_per_liter"],
        ),
        "request_count": request_count,
        "completed_request_count": completed_request_count,
        "good_request_count": _first_flat_metric(flat, ["good_request_count"])
        or completed_request_count,
        "success_rate": _ratio(completed_request_count, request_count),
        "duration_sec": _first_flat_metric(flat, ["duration_sec", "benchmark_duration_sec"]),
    }
    return AdvisorCandidate(
        candidate_id=f"{source.stem}:live-engine:{engine}",
        source=str(source),
        source_type="live_engine_benchmark",
        workload_label=_required_string(workload_label, fallback=source.stem),
        engine_label=engine,
        policy_name=policy_name,
        model_id=model_id,
        config_metadata={
            "adapter": "live-engine-json",
            "engine": engine,
            "source_filename": source.name,
            "safe_temp_limit_c": _first_flat_metric(flat, ["safe_temp_limit_c"]),
            "gpu_name": _first_flat_string(flat, ["gpu_name", "gpu"]),
            "gpu_pool": _first_flat_string(
                flat,
                ["gpu_pool", "gpu_pool_id", "instance_id", "node_id"],
            ),
            **time_window,
        },
        metrics=metrics,
    )


def _prometheus_candidates(source: Path) -> list[AdvisorCandidate]:
    samples = _parse_prometheus_text(source.read_text(encoding="utf-8"))
    return _prometheus_candidates_from_samples(source, samples)


def _prometheus_candidates_from_samples(
    source: Path,
    samples: list[dict[str, Any]],
) -> list[AdvisorCandidate]:
    if not samples:
        return []
    engine = _engine_label_from_metric_names(source, [sample["name"] for sample in samples])
    metrics = _prometheus_metrics(samples)
    return [
        AdvisorCandidate(
            candidate_id=f"{source.stem}:prometheus:{engine}",
            source=str(source),
            source_type="prometheus_snapshot",
            workload_label=source.stem,
            engine_label=engine,
            policy_name=engine,
            config_metadata={
                "adapter": "prometheus-openmetrics",
                "sample_count": len(samples),
                "source_filename": source.name,
            },
            metrics=metrics,
        )
    ]


def _load_jsonl_events(source: Path) -> list[Any]:
    events: list[Any] = []
    for line_number, raw_line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Agent trace JSONL is invalid at {source}:{line_number}") from exc
    return events


def _agent_trace_events_from_payload(payload: dict[str, Any]) -> list[Any] | None:
    for key in [
        "events",
        "spans",
        "observations",
        "agent_trace",
        "agent_spans",
        "traces",
    ]:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return None


def _looks_like_serving_request_source(source: Path) -> bool:
    name = source.name.lower()
    return any(
        token in name
        for token in (
            "serving_requests",
            "request_trace",
            "request_metrics",
            "engine_requests",
            "vllm_requests",
            "vllm_request_dump",
            "sglang_requests",
            "sglang_request_dump",
            "request_dump",
            "request_log",
            "benchmark_requests",
        )
    )


def _looks_like_cache_event_source(source: Path) -> bool:
    name = source.name.lower()
    return any(
        token in name
        for token in (
            "cache_events",
            "cache_event",
            "session_events",
            "session_cache",
            "memory_artifact",
        )
    )


def _looks_like_gpu_telemetry_source(source: Path) -> bool:
    name = source.name.lower()
    return any(token in name for token in _TELEMETRY_SOURCE_NAME_TOKENS)


def _looks_like_gpu_telemetry_prometheus_samples(
    source: Path,
    samples: list[dict[str, Any]],
) -> bool:
    if _looks_like_gpu_telemetry_source(source):
        return True
    metric_names = " ".join(str(sample.get("name") or "") for sample in samples).lower()
    return any(
        token in metric_names
        for token in (
            "dcgm_fi_dev_",
            "nvidia_gpu_",
            "nvml_",
            "gpu_temperature",
            "gpu_power",
        )
    )


def _serving_request_events_from_payload(
    payload: dict[str, Any],
    *,
    include_generic_lists: bool,
) -> list[Any] | None:
    keys = [
        "serving_requests",
        "request_trace",
        "request_metrics",
        "engine_requests",
        "request_logs",
        "vllm_requests",
        "vllm_request_dump",
        "sglang_requests",
        "sglang_request_dump",
        "request_dump",
        "request_log",
        "benchmark_requests",
    ]
    if include_generic_lists:
        keys.extend(["requests", "request_logs", "traces", "events", "records"])
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return None


def _cache_events_from_payload(
    payload: dict[str, Any],
    *,
    include_generic_events: bool,
) -> list[Any] | None:
    for key in [
        "cache_events",
        "cache_session_events",
        "session_events",
        "memory_artifact_events",
        "artifact_events",
    ]:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    if include_generic_events:
        for key in ["events", "spans", "traces"]:
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return None


def _telemetry_artifact_candidates_from_csv(source: Path) -> list[AdvisorCandidate]:
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except csv.Error as exc:
        raise ValueError(f"GPU telemetry CSV is invalid: {source}") from exc
    samples = [
        sample
        for index, row in enumerate(rows)
        for sample in [_normalize_telemetry_csv_row(row, source=source, index=index)]
        if sample is not None
    ]
    return _telemetry_artifact_candidates(
        source,
        samples,
        input_format="csv",
        adapter="dcgm-nvml-csv",
    )


def _telemetry_artifact_candidates_from_prometheus(
    source: Path,
    samples: list[dict[str, Any]],
) -> list[AdvisorCandidate]:
    normalized_samples = _normalize_telemetry_prometheus_samples(samples)
    return _telemetry_artifact_candidates(
        source,
        normalized_samples,
        input_format="prometheus-openmetrics",
        adapter="dcgm-prometheus-openmetrics",
    )


def _telemetry_artifact_candidates(
    source: Path,
    samples: list[dict[str, Any]],
    *,
    input_format: str,
    adapter: str,
) -> list[AdvisorCandidate]:
    if not samples:
        raise ValueError(f"No GPU telemetry samples could be parsed from source: {source}")

    summary = _telemetry_artifact_summary(samples)
    hardware_metadata = {
        "adapter": adapter,
        "input_format": input_format,
        "source_filename": source.name,
        "sample_count": len(samples),
        "timed_sample_count": sum(1 for sample in samples if sample.get("ts_ns") is not None),
        "gpu_uuids": sorted(set(_non_empty_event_values(samples, "gpu_uuid"))),
        "gpu_names": sorted(set(_non_empty_event_values(samples, "gpu_name"))),
        "gpu_pools": sorted(set(_non_empty_event_values(samples, "gpu_pool"))),
        "start_s": summary["observed_start_s"],
        "end_s": summary["observed_end_s"],
        "max_temp_c": summary["max_temp_c"],
        "avg_power_w": summary["avg_power_w"],
        "max_power_w": summary["max_power_w"],
        "energy_delta_j": summary["energy_delta_j"],
        "avg_gpu_utilization_pct": summary["avg_gpu_utilization_pct"],
        "avg_memory_utilization_pct": summary["avg_memory_utilization_pct"],
        "max_memory_used_mb": summary["max_memory_used_mb"],
        "_telemetry_samples": samples,
    }
    metrics: dict[str, float | None] = {
        "goodput_requests_per_sec": 0.0,
        "duration_sec": summary["duration_sec"],
        "max_temp_c": summary["max_temp_c"],
        "throttle_sample_count": summary["throttle_sample_count"],
        "throttle_thermal_sample_count": summary["throttle_thermal_sample_count"],
        "throttle_power_sample_count": summary["throttle_power_sample_count"],
    }
    return [
        AdvisorCandidate(
            candidate_id=f"{source.stem}:telemetry-artifact",
            source=str(source),
            source_type="telemetry_artifact",
            workload_label="gpu-telemetry",
            engine_label="gpu-telemetry",
            policy_name="read-only-telemetry",
            config_metadata={
                "adapter": adapter,
                "input_format": input_format,
                "source_filename": source.name,
                "observed_start_s": summary["observed_start_s"],
                "observed_end_s": summary["observed_end_s"],
                "observed_duration_sec": summary["duration_sec"],
            },
            hardware_metadata=hardware_metadata,
            metrics=metrics,
        )
    ]


def _normalize_telemetry_csv_row(
    row: dict[str, Any],
    *,
    source: Path,
    index: int,
) -> dict[str, Any] | None:
    flat = _flatten_payload(row)
    sample = _normalize_telemetry_flat_payload(flat)
    if sample is None:
        return None
    sample["source_index"] = index
    sample["source_filename"] = source.name
    return sample


def _normalize_telemetry_prometheus_samples(
    samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int | None, str, str], dict[str, Any]] = {}
    for sample in samples:
        raw_name = str(sample.get("name") or "")
        field = _telemetry_field_from_metric_name(raw_name)
        if field is None:
            continue
        value = _float_value(sample.get("value"))
        if value is None or math.isinf(value):
            continue
        labels = sample.get("labels")
        labels = labels if isinstance(labels, dict) else {}
        timestamp_ns = _prometheus_sample_timestamp_ns(sample)
        gpu_uuid = _first_label_string(
            labels,
            ["UUID", "uuid", "gpu_uuid", "GPU_UUID", "device_uuid"],
        )
        gpu_pool = _first_label_string(
            labels,
            ["gpu_pool", "pool", "instance", "instance_id", "node", "Hostname", "hostname"],
        )
        key = (timestamp_ns, gpu_uuid or "", gpu_pool or "")
        grouped.setdefault(
            key,
            {
                "ts_ns": timestamp_ns,
                "hostname": _first_label_string(labels, ["Hostname", "hostname", "host"]),
                "gpu_index": _first_label_string(labels, ["gpu", "GPU", "device", "minor_number"]),
                "gpu_uuid": gpu_uuid,
                "gpu_name": _first_label_string(labels, ["modelName", "model_name", "gpu_name"]),
                "gpu_pool": gpu_pool,
            },
        )
        grouped[key][field] = (
            _telemetry_energy_value_j(raw_name, value) if field == "energy_j" else value
        )
    normalized: list[dict[str, Any]] = []
    for payload in grouped.values():
        normalized_sample = _normalize_telemetry_flat_payload(payload)
        if normalized_sample is not None:
            normalized.append(normalized_sample)
    return normalized


def _normalize_telemetry_flat_payload(flat: dict[str, Any]) -> dict[str, Any] | None:
    timestamp_alias = _matched_flat_alias(flat, "timestamp")
    timestamp_value = _first_flat_value(flat, list(_TELEMETRY_FIELD_ALIASES["timestamp"]))
    ts_ns = _telemetry_timestamp_ns(timestamp_value, field_hint=timestamp_alias)
    ts_ns_alternates = _telemetry_timestamp_alternate_ns(timestamp_value, primary_ts_ns=ts_ns)
    power_draw_w = _first_flat_metric(flat, list(_TELEMETRY_FIELD_ALIASES["power_draw_w"]))
    temperature_gpu_c = _first_flat_metric(
        flat,
        list(_TELEMETRY_FIELD_ALIASES["temperature_gpu_c"]),
    )
    energy_raw = _first_flat_metric(flat, list(_TELEMETRY_FIELD_ALIASES["energy_j"]))
    energy_j = (
        _telemetry_energy_value_j(_matched_flat_alias(flat, "energy_j") or "", energy_raw)
        if energy_raw is not None
        else None
    )
    throttle_active = _telemetry_bool(
        _first_flat_value(flat, list(_TELEMETRY_FIELD_ALIASES["throttle_active"]))
    )
    throttle_reason_hw_thermal = _first_flat_bool(
        flat,
        list(_TELEMETRY_FIELD_ALIASES["throttle_reason_hw_thermal"]),
    )
    throttle_reason_sw_thermal = _first_flat_bool(
        flat,
        list(_TELEMETRY_FIELD_ALIASES["throttle_reason_sw_thermal"]),
    )
    throttle_reason_sw_power_cap = _first_flat_bool(
        flat,
        list(_TELEMETRY_FIELD_ALIASES["throttle_reason_sw_power_cap"]),
    )
    throttle_reason_hw_power_brake = _first_flat_bool(
        flat,
        list(_TELEMETRY_FIELD_ALIASES["throttle_reason_hw_power_brake"]),
    )
    if throttle_active is None:
        throttle_active = any(
            bool(value)
            for value in (
                throttle_reason_hw_thermal,
                throttle_reason_sw_thermal,
                throttle_reason_sw_power_cap,
                throttle_reason_hw_power_brake,
            )
        )
    if (
        ts_ns is None
        and power_draw_w is None
        and temperature_gpu_c is None
        and energy_j is None
        and not throttle_active
    ):
        return None
    normalized: dict[str, Any] = {
        "ts_ns": ts_ns,
        "hostname": _first_flat_string(flat, list(_TELEMETRY_FIELD_ALIASES["hostname"])),
        "provider": "telemetry-artifact",
        "gpu_index": _first_flat_string(flat, list(_TELEMETRY_FIELD_ALIASES["gpu_index"])),
        "gpu_uuid": _first_flat_string(flat, list(_TELEMETRY_FIELD_ALIASES["gpu_uuid"])),
        "gpu_name": _first_flat_string(flat, list(_TELEMETRY_FIELD_ALIASES["gpu_name"])),
        "gpu_pool": _first_flat_string(flat, list(_TELEMETRY_FIELD_ALIASES["gpu_pool"])),
        "temperature_gpu_c": temperature_gpu_c,
        "power_draw_w": power_draw_w,
        "power_limit_w": _first_flat_metric(flat, list(_TELEMETRY_FIELD_ALIASES["power_limit_w"])),
        "energy_j": energy_j,
        "utilization_gpu_pct": _first_flat_metric(
            flat,
            list(_TELEMETRY_FIELD_ALIASES["utilization_gpu_pct"]),
        ),
        "utilization_memory_pct": _first_flat_metric(
            flat,
            list(_TELEMETRY_FIELD_ALIASES["utilization_memory_pct"]),
        ),
        "memory_used_mb": _first_flat_metric(
            flat,
            list(_TELEMETRY_FIELD_ALIASES["memory_used_mb"]),
        ),
        "memory_total_mb": _first_flat_metric(
            flat,
            list(_TELEMETRY_FIELD_ALIASES["memory_total_mb"]),
        ),
        "sm_clock_mhz": _first_flat_metric(flat, list(_TELEMETRY_FIELD_ALIASES["sm_clock_mhz"])),
        "memory_clock_mhz": _first_flat_metric(
            flat,
            list(_TELEMETRY_FIELD_ALIASES["memory_clock_mhz"]),
        ),
        "throttle_active": throttle_active,
        "throttle_reason_hw_thermal": bool(throttle_reason_hw_thermal),
        "throttle_reason_sw_thermal": bool(throttle_reason_sw_thermal),
        "throttle_reason_sw_power_cap": bool(throttle_reason_sw_power_cap),
        "throttle_reason_hw_power_brake": bool(throttle_reason_hw_power_brake),
    }
    if ts_ns_alternates:
        normalized["ts_ns_alternates"] = ts_ns_alternates
    return normalized


def _telemetry_field_from_metric_name(name: str) -> str | None:
    key = _metric_key(name)
    if "gpu_temp" in key or "temperature" in key:
        return "temperature_gpu_c"
    if "power_usage" in key or ("power" in key and "limit" not in key):
        return "power_draw_w"
    if "power_mgmt_limit" in key or ("power" in key and "limit" in key):
        return "power_limit_w"
    if "total_energy_consumption" in key or "energy" in key:
        return "energy_j"
    if "gpu_util" in key:
        return "utilization_gpu_pct"
    if "mem_copy_util" in key or "memory_util" in key:
        return "utilization_memory_pct"
    if "fb_used" in key or "memory_used" in key:
        return "memory_used_mb"
    if "fb_total" in key or "memory_total" in key:
        return "memory_total_mb"
    if "sm_clock" in key:
        return "sm_clock_mhz"
    if "mem_clock" in key:
        return "memory_clock_mhz"
    if "clocks_throttle_reasons" in key or "throttle" in key:
        return "throttle_active"
    return None


def _telemetry_timestamp_ns(value: Any, *, field_hint: str | None = None) -> int | None:
    if value is None:
        return None
    alias = _metric_key(field_hint or "")
    number = _float_value(value)
    if number is not None:
        if "ns" in alias or abs(number) > 1_000_000_000_000_000:
            return int(number)
        if "ms" in alias or abs(number) > 1_000_000_000_000:
            return int(number * 1_000_000)
        return int(number * 1_000_000_000)
    seconds = _timestamp_seconds(value)
    return int(seconds * 1_000_000_000) if seconds is not None else None


def _telemetry_timestamp_alternate_ns(
    value: Any,
    *,
    primary_ts_ns: int | None,
) -> list[int]:
    if not isinstance(value, str):
        return []
    alternates: list[int] = []
    for timestamp_format in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            ts_ns = int(
                datetime.strptime(value.strip(), timestamp_format)
                .replace(tzinfo=UTC)
                .timestamp()
                * 1_000_000_000
            )
        except ValueError:
            continue
        if primary_ts_ns is None or ts_ns != primary_ts_ns:
            alternates.append(ts_ns)
        break
    return alternates


def _prometheus_sample_timestamp_ns(sample: dict[str, Any]) -> int | None:
    timestamp_ms = _float_value(sample.get("timestamp_ms"))
    if timestamp_ms is None:
        return None
    return int(timestamp_ms * 1_000_000)


def _telemetry_energy_value_j(metric_name: str, value: float) -> float:
    key = _metric_key(metric_name)
    if "mj" in key or "total_energy_consumption" in key:
        return value / 1000.0
    return value


def _telemetry_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    number = _float_value(value)
    if number is not None:
        return number != 0.0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "on", "active", "throttled"}:
            return True
        if normalized in {"false", "no", "off", "inactive", "none"}:
            return False
    return bool(value)


def _matched_flat_alias(flat: dict[str, Any], field: str) -> str | None:
    normalized = {_metric_key(alias) for alias in _TELEMETRY_FIELD_ALIASES[field]}
    for alias in _TELEMETRY_FIELD_ALIASES[field]:
        key = _metric_key(alias)
        if key in flat and flat[key] not in (None, ""):
            return alias
    for key, value in flat.items():
        if _flat_key_matches(key, normalized) and value not in (None, ""):
            return key
    return None


def _first_label_string(labels: dict[Any, Any], aliases: list[str]) -> str | None:
    for alias in aliases:
        value = labels.get(alias)
        if value is not None and str(value):
            return str(value)
    return None


def _telemetry_artifact_summary(samples: list[dict[str, Any]]) -> dict[str, float | None]:
    start_s = _min_optional_float(
        [_divide(_float_value(sample.get("ts_ns")), 1_000_000_000.0) for sample in samples]
    )
    end_s = _max_optional_float(
        [_divide(_float_value(sample.get("ts_ns")), 1_000_000_000.0) for sample in samples]
    )
    energy_values = [
        float(sample["energy_j"]) for sample in samples if sample.get("energy_j") is not None
    ]
    energy_delta_j = max(energy_values) - min(energy_values) if len(energy_values) >= 2 else None
    return {
        "observed_start_s": start_s,
        "observed_end_s": end_s,
        "duration_sec": end_s - start_s if start_s is not None and end_s is not None else None,
        "max_temp_c": _max_sample(samples, "temperature_gpu_c"),
        "avg_power_w": _avg_sample(samples, "power_draw_w"),
        "max_power_w": _max_sample(samples, "power_draw_w"),
        "energy_delta_j": energy_delta_j,
        "avg_gpu_utilization_pct": _avg_sample(samples, "utilization_gpu_pct"),
        "avg_memory_utilization_pct": _avg_sample(samples, "utilization_memory_pct"),
        "max_memory_used_mb": _max_sample(samples, "memory_used_mb"),
        "throttle_sample_count": float(
            sum(1 for sample in samples if bool(sample.get("throttle_active")))
        ),
        "throttle_thermal_sample_count": float(
            sum(
                1
                for sample in samples
                if bool(sample.get("throttle_reason_hw_thermal"))
                or bool(sample.get("throttle_reason_sw_thermal"))
            )
        ),
        "throttle_power_sample_count": float(
            sum(
                1
                for sample in samples
                if bool(sample.get("throttle_reason_sw_power_cap"))
                or bool(sample.get("throttle_reason_hw_power_brake"))
            )
        ),
    }


def _serving_request_candidates_from_events(
    source: Path,
    events: list[Any],
    *,
    input_format: str,
) -> list[AdvisorCandidate]:
    requests = [
        request
        for index, event in enumerate(events)
        if isinstance(event, dict)
        for request in [_normalize_serving_request_event(event, source=source, index=index)]
        if request is not None
    ]
    if not requests:
        raise ValueError(f"No serving request events could be parsed from source: {source}")

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for request in requests:
        key = (
            str(request["engine"]),
            str(request["model_id"]),
            str(request["gpu_pool"]),
        )
        groups.setdefault(key, []).append(request)

    candidates: list[AdvisorCandidate] = []
    for index, ((engine, model_id, gpu_pool), group) in enumerate(sorted(groups.items())):
        request_count = float(len(group))
        completed_count = float(sum(1 for item in group if item["success"]))
        output_tokens = sum(float(item["output_tokens"]) for item in group)
        prompt_tokens = sum(float(item["prompt_tokens"]) for item in group)
        latency_ms = [float(item["duration_ms"]) for item in group if item["duration_ms"] > 0]
        ttft_ms = [float(item["ttft_ms"]) for item in group if item["ttft_ms"] > 0]
        tpot_ms = [float(item["tpot_ms"]) for item in group if item["tpot_ms"] > 0]
        start_s = _min_optional_float([item["start_s"] for item in group])
        end_s = _max_optional_float([item["end_s"] for item in group])
        observed_duration_sec = (
            end_s - start_s
            if start_s is not None and end_s is not None and end_s > start_s
            else _divide(sum(float(item["duration_ms"]) for item in group), 1000.0)
        )
        cache_hits = sum(float(item["cache_hit_count"]) for item in group)
        cache_misses = sum(float(item["cache_miss_count"]) for item in group)
        cache_hit_ratio = _ratio(cache_hits, cache_hits + cache_misses)
        thermal_debt_c_s = sum(float(item["thermal_debt_c_s"]) for item in group)
        joules_total = sum(float(item["joules"]) for item in group)
        engine_label = _agent_candidate_engine_label(engine, model_id, gpu_pool)
        request_workload_label = _most_common_string(
            [item["workload_label"] for item in group],
            source.stem,
        )
        static_context_position = _most_common_string(
            [
                item["static_context_position"]
                for item in group
                if item["static_context_position"] != "unknown"
            ],
            "unknown",
        )
        static_context_tokens_estimated = _max_optional_float(
            [item["static_context_tokens_estimated"] for item in group]
        )
        cacheable_prefix_tokens_estimated = _max_optional_float(
            [item["cacheable_prefix_tokens_estimated"] for item in group]
        )
        cache_layout_opportunity_tokens = None
        if (
            static_context_position not in {"unknown", "stable-prefix"}
            and static_context_tokens_estimated is not None
            and static_context_tokens_estimated > 0
        ):
            cache_layout_opportunity_tokens = static_context_tokens_estimated
        prompt_tokens_per_request = _divide(prompt_tokens, request_count)
        metrics: dict[str, float | None] = {
            "request_count": request_count,
            "completed_request_count": completed_count,
            "good_request_count": completed_count,
            "success_rate": _ratio(completed_count, request_count),
            "duration_sec": observed_duration_sec,
            "goodput_requests_per_sec": _safe_rate(completed_count, observed_duration_sec),
            "useful_tokens_per_sec": _safe_rate(output_tokens, observed_duration_sec),
            "p95_latency_ms": _percentile(latency_ms, 0.95),
            "p99_latency_ms": _percentile(latency_ms, 0.99),
            "p95_ttft_ms": _percentile(ttft_ms, 0.95),
            "p99_ttft_ms": _percentile(ttft_ms, 0.99),
            "p95_tpot_ms": _percentile(tpot_ms, 0.95),
            "p99_tpot_ms": _percentile(tpot_ms, 0.99),
            "cache_hit_ratio": cache_hit_ratio,
            "cache_hit_count": cache_hits,
            "cache_miss_count": cache_misses,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
            "cache_layout_opportunity_tokens": cache_layout_opportunity_tokens,
            "cache_layout_opportunity_ratio": _divide(
                cache_layout_opportunity_tokens,
                prompt_tokens_per_request,
            ),
            "joules_per_request": _divide(joules_total, completed_count),
            "thermal_debt_c_s": _divide(thermal_debt_c_s, completed_count),
        }
        candidates.append(
            AdvisorCandidate(
                candidate_id=f"{source.stem}:serving-requests:{index:04d}:{_metric_key(engine_label)}",
                source=str(source),
                source_type="serving_request_trace",
                workload_label=f"serving-context:{request_workload_label}",
                engine_label=engine_label,
                policy_name=engine,
                model_id=None if model_id == "unknown-model" else model_id,
                config_metadata={
                    "adapter": "serving-request-trace",
                    "input_format": input_format,
                    "engine": engine,
                    "model_id": model_id,
                    "gpu_pool": gpu_pool,
                    "static_context_position": static_context_position,
                    "observed_start_s": start_s,
                    "observed_end_s": end_s,
                    "observed_duration_sec": observed_duration_sec,
                    "request_count": request_count,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "cache_hit_count": cache_hits,
                    "cache_miss_count": cache_misses,
                    "request_workload_label": request_workload_label,
                    "source_filename": source.name,
                },
                metrics=metrics,
            )
        )
    return candidates


def _cache_event_candidates_from_events(
    source: Path,
    events: list[Any],
    *,
    input_format: str,
) -> list[AdvisorCandidate]:
    cache_events = [
        parsed
        for index, event in enumerate(events)
        if isinstance(event, dict)
        for parsed in [_normalize_cache_event(event, source=source, index=index)]
        if parsed is not None
    ]
    if not cache_events:
        raise ValueError(f"No cache/session events could be parsed from source: {source}")

    import_diagnostic = _cache_event_import_diagnostic(
        source=source,
        events=events,
        cache_events=cache_events,
        input_format=input_format,
    )

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for event in cache_events:
        key = (
            str(event["workload_label"]),
            str(event["engine"]),
            str(event["model_id"]),
        )
        groups.setdefault(key, []).append(event)

    candidates: list[AdvisorCandidate] = []
    for index, ((workload_label, engine, model_id), group) in enumerate(sorted(groups.items())):
        metrics = _cache_event_metrics(group)
        gpu_pools = sorted(set(_non_empty_event_values(group, "gpu_pool")))
        gpu_pool = (
            gpu_pools[0]
            if len(gpu_pools) == 1
            else "multiple-pools"
            if len(gpu_pools) > 1
            else "unknown-pool"
        )
        start_s = _min_optional_float([event["timestamp_s"] for event in group])
        end_s = _max_optional_float([event["timestamp_s"] for event in group])
        if start_s is not None and end_s is not None and end_s >= start_s:
            metrics["duration_sec"] = end_s - start_s
        engine_label = _agent_candidate_engine_label(engine, model_id, gpu_pool)
        candidates.append(
            AdvisorCandidate(
                candidate_id=f"{source.stem}:cache-events:{index:04d}:{_metric_key(engine_label)}",
                source=str(source),
                source_type="cache_events",
                workload_label=workload_label,
                engine_label=engine_label,
                policy_name=engine,
                model_id=None if model_id == "unknown-model" else model_id,
                config_metadata={
                    "adapter": "cache-events",
                    "input_format": input_format,
                    "workflow_id": workload_label,
                    "workflow_family": workload_label,
                    "engine": engine,
                    "model_id": model_id,
                    "gpu_pool": gpu_pool,
                    "source_filename": source.name,
                    "observed_start_s": start_s,
                    "observed_end_s": end_s,
                    "cache_event_import_diagnostic": import_diagnostic,
                    "sample_event_types": sorted(set(_non_empty_event_values(group, "event_type")))[
                        :12
                    ],
                },
                metrics=metrics,
            )
        )
    return candidates


def _normalize_cache_event(
    event: dict[str, Any],
    *,
    source: Path,
    index: int,
) -> dict[str, Any] | None:
    flat = _flatten_payload(event)
    event_type = _cache_event_type(flat)
    if event_type is None:
        return None
    workflow_id = _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["workflow_id"]))
    trajectory_id = _first_flat_string(
        flat,
        list(_CACHE_EVENT_FIELD_ALIASES["trajectory_id"]),
    )
    session_id = _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["session_id"]))
    workload_label = workflow_id or trajectory_id or session_id or source.stem
    worker_id = _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["worker_id"]))
    node_id = _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["node_id"]))
    return {
        "event_type": event_type,
        "timestamp_s": _timestamp_seconds(
            _first_flat_value(flat, list(_CACHE_EVENT_FIELD_ALIASES["timestamp"]))
        ),
        "session_id": session_id,
        "workflow_id": workflow_id,
        "trajectory_id": trajectory_id,
        "request_id": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["request_id"]),
        ),
        "worker_id": worker_id or node_id,
        "node_id": node_id,
        "gpu_uuid": _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["gpu_uuid"])),
        "gpu_pool": _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["gpu_pool"])),
        "engine": _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["engine"]))
        or "cache-events",
        "model_id": _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["model_id"]))
        or "unknown-model",
        "artifact_type": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["artifact_type"]),
        ),
        "artifact_id": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["artifact_id"]),
        ),
        "prefix_hash": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["prefix_hash"]),
        ),
        "parent_hash": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["parent_hash"]),
        ),
        "content_hash": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["content_hash"]),
        ),
        "tenant_salt": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["tenant_salt"]),
        ),
        "trust_group": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["trust_group"]),
        ),
        "residency": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["residency"]),
        ),
        "previous_residency": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["previous_residency"]),
        ),
        "target_residency": _first_flat_string(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["target_residency"]),
        ),
        "bytes": _first_flat_metric(flat, list(_CACHE_EVENT_FIELD_ALIASES["bytes"])),
        "latency_ms": _first_flat_metric(
            flat,
            list(_CACHE_EVENT_FIELD_ALIASES["latency_ms"]),
        ),
        "hit": _first_flat_bool(flat, list(_CACHE_EVENT_FIELD_ALIASES["hit"])),
        "miss": _first_flat_bool(flat, list(_CACHE_EVENT_FIELD_ALIASES["miss"])),
        "reason": _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["reason"])),
        "workload_label": workload_label,
        "source_index": index,
    }


def _cache_event_type(flat: dict[str, Any]) -> str | None:
    raw = _first_flat_string(flat, list(_CACHE_EVENT_FIELD_ALIASES["event_type"]))
    if raw is None:
        return None
    compact = re.sub(r"[^a-z0-9]+", "", raw.lower())
    for event_type in _CACHE_EVENT_TYPES:
        if compact == re.sub(r"[^a-z0-9]+", "", event_type.lower()):
            return event_type
    if "session" in compact or "artifact" in compact or "cache" in compact:
        return raw
    return None


def _first_flat_bool(flat: dict[str, Any], keys: list[str]) -> bool | None:
    value = _first_flat_value(flat, keys)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = _metric_key(value)
        if normalized in {"true", "yes", "y", "1", "hit"}:
            return True
        if normalized in {"false", "no", "n", "0", "miss"}:
            return False
    return None


def _cache_event_metrics(events: list[dict[str, Any]]) -> dict[str, float | None]:
    session_ids = _non_empty_event_values(events, "session_id")
    artifact_keys: list[str] = []
    for event in events:
        artifact_key = _cache_artifact_key(event)
        if artifact_key is not None:
            artifact_keys.append(artifact_key)
    session_count = float(len(set(session_ids)))
    artifact_count = float(len(set(artifact_keys)))
    cache_event_count = float(len(events))
    cache_hit_count = _cache_hit_count(events)
    cache_miss_count = _cache_miss_count(events)
    artifact_store_count = _cache_event_count(events, "ArtifactStored")
    artifact_match_count = _cache_event_count(events, "ArtifactMatched")
    artifact_eviction_count = _cache_event_count(events, "ArtifactEvicted")
    artifact_restore_count = _cache_event_count(events, "ArtifactRestored")
    artifact_transfer_count = _cache_event_count(events, "ArtifactTransferred")
    artifact_promote_count = _cache_event_count(events, "ArtifactPromoted")
    artifact_pin_count = _cache_event_count(events, "ArtifactPinned")
    artifact_unpin_count = _cache_event_count(events, "ArtifactUnpinned")
    restore_latencies = [
        latency
        for event in events
        for latency in [_float_value(event.get("latency_ms"))]
        if event.get("event_type") == "ArtifactRestored" and latency is not None
    ]
    transfer_latencies = [
        latency
        for event in events
        for latency in [_float_value(event.get("latency_ms"))]
        if event.get("event_type") == "ArtifactTransferred" and latency is not None
    ]
    residency_counts = _cache_residency_counts(events)
    repeated_artifact_ratio = _ratio(
        float(_repeated_value_count(artifact_keys)),
        float(len(artifact_keys)),
    )
    cache_hit_ratio = _ratio(cache_hit_count, cache_hit_count + cache_miss_count)
    cache_reuse_score = cache_hit_ratio
    if cache_reuse_score is None:
        cache_reuse_score = _ratio(artifact_match_count, artifact_count)
    return {
        "session_count": session_count,
        "artifact_count": artifact_count,
        "cache_event_count": cache_event_count,
        "cache_hit_count": cache_hit_count,
        "cache_miss_count": cache_miss_count,
        "cache_hit_ratio": cache_hit_ratio,
        "artifact_store_count": artifact_store_count,
        "artifact_match_count": artifact_match_count,
        "artifact_eviction_count": artifact_eviction_count,
        "artifact_restore_count": artifact_restore_count,
        "artifact_transfer_count": artifact_transfer_count,
        "artifact_promote_count": artifact_promote_count,
        "artifact_pin_count": artifact_pin_count,
        "artifact_unpin_count": artifact_unpin_count,
        "evictions_per_session": _divide(artifact_eviction_count, session_count),
        "restores_per_session": _divide(artifact_restore_count, session_count),
        "transfers_per_session": _divide(artifact_transfer_count, session_count),
        "bytes_transferred": sum(
            float(event.get("bytes") or 0.0)
            for event in events
            if event.get("event_type") == "ArtifactTransferred"
        ),
        "restore_latency_p95_ms": _percentile(restore_latencies, 0.95),
        "transfer_latency_p95_ms": _percentile(transfer_latencies, 0.95),
        "session_bind_count": _cache_event_count(events, "SessionBound"),
        "worker_count": float(len(set(_non_empty_event_values(events, "worker_id")))),
        "gpu_pool_count": float(len(set(_non_empty_event_values(events, "gpu_pool")))),
        "session_worker_spread": _average_distinct_per_session(events, "worker_id"),
        "session_gpu_pool_spread": _average_distinct_per_session(events, "gpu_pool"),
        "residency_gpu_count": residency_counts["gpu"],
        "residency_cpu_count": residency_counts["cpu"],
        "residency_ssd_count": residency_counts["ssd"],
        "residency_remote_count": residency_counts["remote"],
        "repeated_prefix_ratio": repeated_artifact_ratio,
        "cache_reuse_score": cache_reuse_score,
        "session_affinity_value": _bounded_average([cache_reuse_score, repeated_artifact_ratio]),
        "success_rate": 1.0,
    }


def _cache_event_import_diagnostic(
    *,
    source: Path,
    events: list[Any],
    cache_events: list[dict[str, Any]],
    input_format: str,
) -> dict[str, Any]:
    dict_events = [event for event in events if isinstance(event, dict)]
    coverage: dict[str, dict[str, Any]] = {
        field: {"observed_count": 0, "inferred_count": 0, "aliases": set()}
        for field in _CACHE_EVENT_FIELD_ALIASES
    }
    for event in dict_events:
        flat = _flatten_payload(event)
        for field, aliases in _CACHE_EVENT_FIELD_ALIASES.items():
            matched_aliases = _matched_flat_aliases(flat, aliases)
            if not matched_aliases:
                continue
            coverage[field]["observed_count"] += 1
            coverage[field]["aliases"].update(matched_aliases)

    parsed_count = len(cache_events)
    for field in ["workflow_id", "session_id", "worker_id", "engine", "model_id"]:
        if field in coverage:
            coverage[field]["inferred_count"] = max(
                0,
                parsed_count - int(coverage[field]["observed_count"]),
            )

    observed_counts = {field: int(item["observed_count"]) for field, item in coverage.items()}
    inferred_counts = {field: int(item["inferred_count"]) for field, item in coverage.items()}
    normalized_coverage = {
        field: {
            "observed_count": observed_counts[field],
            "inferred_count": inferred_counts[field],
            "aliases": sorted(str(alias) for alias in item["aliases"]),
        }
        for field, item in coverage.items()
    }
    recognized_fields = sorted(field for field, count in observed_counts.items() if count > 0)
    inferred_fields = sorted(field for field, count in inferred_counts.items() if count > 0)
    missing_recommended_fields = sorted(
        field for field in _CACHE_EVENT_RECOMMENDED_FIELDS if observed_counts.get(field, 0) == 0
    )
    return {
        "source": str(source),
        "input_format": input_format,
        "event_count": len(dict_events),
        "parsed_event_count": parsed_count,
        "recognized_fields": recognized_fields,
        "inferred_fields": inferred_fields,
        "missing_recommended_fields": missing_recommended_fields,
        "field_coverage": normalized_coverage,
    }


def _cache_hit_count(events: list[dict[str, Any]]) -> float:
    count = 0
    for event in events:
        hit = event.get("hit")
        miss = event.get("miss")
        if hit is True:
            count += 1
        elif event.get("event_type") == "ArtifactMatched" and miss is not True:
            count += 1
    return float(count)


def _cache_miss_count(events: list[dict[str, Any]]) -> float:
    count = 0
    for event in events:
        miss = event.get("miss")
        event_type = str(event.get("event_type") or "")
        if miss is True or "miss" in _metric_key(event_type):
            count += 1
    return float(count)


def _cache_event_count(events: list[dict[str, Any]], event_type: str) -> float:
    return float(sum(1 for event in events if event.get("event_type") == event_type))


def _cache_artifact_key(event: dict[str, Any]) -> str | None:
    for key in ["artifact_id", "prefix_hash", "content_hash", "parent_hash"]:
        value = event.get(key)
        if value is not None and str(value):
            return str(value)
    return None


def _non_empty_event_values(events: list[dict[str, Any]], key: str) -> list[str]:
    values: list[str] = []
    for event in events:
        value = event.get(key)
        if value is None:
            continue
        text = str(value)
        if text:
            values.append(text)
    return values


def _average_distinct_per_session(
    events: list[dict[str, Any]],
    value_key: str,
) -> float | None:
    per_session: dict[str, set[str]] = {}
    for event in events:
        session_id = event.get("session_id")
        value = event.get(value_key)
        if session_id is None or value is None:
            continue
        session_text = str(session_id)
        value_text = str(value)
        if not session_text or not value_text:
            continue
        per_session.setdefault(session_text, set()).add(value_text)
    if not per_session:
        return None
    return sum(float(len(values)) for values in per_session.values()) / float(len(per_session))


def _cache_residency_counts(events: list[dict[str, Any]]) -> dict[str, float]:
    counts = {"gpu": 0.0, "cpu": 0.0, "ssd": 0.0, "remote": 0.0}
    for event in events:
        residency = (
            event.get("target_residency")
            or event.get("residency")
            or event.get("previous_residency")
        )
        category = _cache_residency_category(residency)
        if category is not None:
            counts[category] += 1.0
    return counts


def _cache_residency_category(value: Any) -> str | None:
    if value is None:
        return None
    key = _metric_key(str(value))
    if any(token in key for token in ("gpu", "hbm", "vram", "cuda")):
        return "gpu"
    if any(token in key for token in ("cpu", "host", "dram")):
        return "cpu"
    if any(token in key for token in ("ssd", "disk", "nvme")):
        return "ssd"
    if any(token in key for token in ("remote", "object", "network", "s3")):
        return "remote"
    return None


def _normalize_serving_request_event(
    event: dict[str, Any],
    *,
    source: Path,
    index: int,
) -> dict[str, Any] | None:
    flat = _flatten_payload(event)
    start_s = _timestamp_seconds(
        _first_flat_value(
            flat,
            [
                "start_time",
                "start_time_unix_nano",
                "timestamp",
                "start",
                "arrival_time",
                "arrived_at",
                "started_at",
                "started_time",
                "created_at",
                "queued_at",
                "request_start_time",
                "prefill_start_time",
            ],
        )
    )
    end_s = _timestamp_seconds(
        _first_flat_value(
            flat,
            [
                "end_time",
                "end_time_unix_nano",
                "end",
                "finished_at",
                "finished_time",
                "completed_at",
                "ended_at",
                "ended_time",
                "request_end_time",
                "decode_end_time",
            ],
        )
    )
    duration_ms = _first_flat_exact_metric(
        flat,
        [
            "duration_ms",
            "e2e_latency_ms",
            "request_latency_ms",
            "latency_ms",
            "total_latency_ms",
            "elapsed_time_ms",
        ],
    )
    if duration_ms is None:
        duration_ms = _seconds_to_ms(
            _first_flat_exact_metric(
                flat,
                [
                    "duration_s",
                    "e2e_latency_s",
                    "request_latency_s",
                    "latency_s",
                    "total_latency_s",
                    "elapsed_time_s",
                ],
            )
        )
    if duration_ms is None and start_s is not None and end_s is not None and end_s >= start_s:
        duration_ms = (end_s - start_s) * 1000.0
    if duration_ms is None:
        duration_ms = _first_flat_metric(
            flat,
            [
                "e2e_latency_ms",
                "request_latency_ms",
                "total_latency_ms",
                "elapsed_time_ms",
            ],
        )
    if duration_ms is None:
        duration_ms = _seconds_to_ms(
            _first_flat_metric(
                flat,
                [
                    "e2e_latency_s",
                    "request_latency_s",
                    "total_latency_s",
                    "elapsed_time_s",
                ],
            )
        )
    ttft_ms = _first_flat_metric(
        flat,
        [
            "ttft_ms",
            "time_to_first_token_ms",
            "first_token_latency_ms",
            "first_token_time_ms",
            "prefill_latency_ms",
        ],
    )
    if ttft_ms is None:
        ttft_ms = _seconds_to_ms(_first_flat_metric(flat, ["ttft_s", "time_to_first_token_s"]))
    tpot_ms = _first_flat_metric(
        flat,
        ["tpot_ms", "time_per_output_token_ms", "inter_token_latency_ms"],
    )
    if tpot_ms is None:
        tpot_ms = _seconds_to_ms(_first_flat_metric(flat, ["tpot_s", "time_per_output_token_s"]))
    engine = _first_flat_string(
        flat,
        ["engine", "backend", "framework", "server", "gen_ai_system", "runtime"],
    ) or _serving_engine_from_source(source)
    model_id = (
        _first_flat_string(
            flat,
            [
                "model_id",
                "model",
                "model_name",
                "served_model",
                "served_model_name",
                "gen_ai_request_model",
            ],
        )
        or "unknown-model"
    )
    gpu_pool = _first_flat_string(
        flat,
        [
            "gpu_pool",
            "gpu_pool_id",
            "instance_id",
            "node_id",
            "worker_id",
            "replica",
            "pod",
        ],
    )
    if gpu_pool is None:
        gpu_pool = "unknown-pool"
    cache_hits, cache_misses = _serving_request_cache_counts(flat)
    if (
        duration_ms is None
        and start_s is None
        and end_s is None
        and ttft_ms is None
        and tpot_ms is None
    ):
        return None
    prompt_tokens = (
        _first_flat_metric(
            flat,
            [
                "prompt_tokens",
                "input_tokens",
                "num_prompt_tokens",
                "prompt_len",
                "input_len",
                "llm_token_count_prompt",
                "gen_ai_usage_input_tokens",
            ],
        )
        or 0.0
    )
    output_tokens = (
        _first_flat_metric(
            flat,
            [
                "output_tokens",
                "completion_tokens",
                "generated_tokens",
                "num_generated_tokens",
                "num_output_tokens",
                "output_len",
                "completion_len",
                "llm_token_count_completion",
                "gen_ai_usage_output_tokens",
            ],
        )
        or 0.0
    )
    static_context_position = (
        _first_flat_string(
            flat,
            [
                "static_context_position",
                "prompt_layout",
                "context_layout",
                "payload_metadata.static_context_position",
            ],
        )
        or "unknown"
    )
    static_context_tokens_estimated = _first_flat_metric(
        flat,
        [
            "static_context_tokens_estimated",
            "static_context_tokens",
            "payload_metadata.static_context_tokens_estimated",
        ],
    )
    cacheable_prefix_tokens_estimated = _first_flat_metric(
        flat,
        [
            "cacheable_prefix_tokens_estimated",
            "stable_prefix_tokens_estimated",
            "payload_metadata.cacheable_prefix_tokens_estimated",
        ],
    )
    return {
        "request_id": _first_flat_string(flat, ["request_id", "id", "span_id"])
        or f"{source.stem}-{index:04d}",
        "workload_label": _first_flat_string(
            flat,
            ["workload_label", "workflow_family", "dataset_name", "benchmark_name"],
        )
        or source.stem,
        "engine": engine,
        "model_id": model_id,
        "gpu_pool": gpu_pool,
        "start_s": start_s,
        "end_s": end_s,
        "duration_ms": duration_ms or 0.0,
        "ttft_ms": ttft_ms or 0.0,
        "tpot_ms": tpot_ms or 0.0,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "static_context_position": static_context_position,
        "static_context_tokens_estimated": static_context_tokens_estimated,
        "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
        "cache_hit_count": cache_hits,
        "cache_miss_count": cache_misses,
        "joules": _first_flat_metric(flat, ["energy_j", "joules", "gpu_energy_j"]) or 0.0,
        "thermal_debt_c_s": _first_flat_metric(
            flat,
            ["thermal_debt_c_s", "thermal_debt_delta_c_s"],
        )
        or 0.0,
        "success": _agent_success(flat),
    }


def _serving_engine_from_source(source: Path) -> str:
    key = _metric_key(source.stem)
    if "vllm" in key:
        return "vllm"
    if "sglang" in key:
        return "sglang"
    return "serving-engine"


def _serving_request_cache_counts(flat: dict[str, Any]) -> tuple[float, float]:
    hits = _first_flat_metric(
        flat,
        [
            "prefix_cache_hit",
            "prefix_cache_hits",
            "prefix_cache_hit_count",
            "prefix_cache_num_hits",
            "cache_hit",
            "cache_hit_count",
            "cache_hits",
            "kv_cache_hit",
            "kv_cache_hits",
            "kv_cache_hit_count",
        ],
    )
    misses = _first_flat_metric(
        flat,
        [
            "prefix_cache_miss",
            "prefix_cache_misses",
            "prefix_cache_miss_count",
            "prefix_cache_num_misses",
            "cache_miss",
            "cache_miss_count",
            "cache_misses",
            "kv_cache_miss",
            "kv_cache_misses",
            "kv_cache_miss_count",
        ],
    )
    hit_flag = _first_flat_bool(
        flat,
        [
            "prefix_cache_hit",
            "cache_hit",
            "kv_cache_hit",
            "used_prefix_cache",
        ],
    )
    miss_flag = _first_flat_bool(
        flat,
        [
            "prefix_cache_miss",
            "cache_miss",
            "kv_cache_miss",
        ],
    )
    if hits is None:
        if hit_flag is True or miss_flag is False:
            hits = 1.0
        elif miss_flag is True:
            hits = 0.0
    if misses is None:
        if miss_flag is True or hit_flag is False:
            misses = 1.0
        elif hit_flag is True:
            misses = 0.0
    return hits or 0.0, misses or 0.0


def _agent_trace_candidates_from_events(
    source: Path,
    events: list[Any],
    *,
    input_format: str,
) -> list[AdvisorCandidate]:
    spans = [
        span
        for index, event in enumerate(events)
        if isinstance(event, dict)
        for span in [_normalize_agent_trace_span(event, source=source, index=index)]
        if span is not None
    ]
    if not spans:
        raise ValueError(f"No agent trace spans could be parsed from source: {source}")

    import_diagnostic = _agent_trace_import_diagnostic(
        source=source,
        events=events,
        spans=spans,
        input_format=input_format,
    )

    workflows: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        workflows.setdefault(str(span["workflow_id"]), []).append(span)

    workflow_summaries = [
        _summarize_agent_workflow(workflow_id, workflow_spans)
        for workflow_id, workflow_spans in workflows.items()
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for workflow in workflow_summaries:
        key = (
            str(workflow["workflow_family"]),
            str(workflow["engine"]),
            str(workflow["model_id"]),
            str(workflow["gpu_pool"]),
        )
        groups.setdefault(key, []).append(workflow)

    candidates: list[AdvisorCandidate] = []
    for index, ((workflow_family, engine, model_id, gpu_pool), group) in enumerate(
        sorted(groups.items()),
    ):
        span_count = sum(int(item["span_count"]) for item in group)
        workflow_count = len(group)
        llm_call_count = sum(float(item["llm_call_count"]) for item in group)
        tool_wait_ms = sum(float(item["tool_wait_ms"]) for item in group)
        workflow_duration_ms = sum(float(item["duration_ms"]) for item in group)
        prefix_keys = [str(prefix_key) for item in group for prefix_key in item["prefix_keys"]]
        prefix_total = float(len(prefix_keys))
        repeated_prefix_total = float(_repeated_value_count(prefix_keys))
        prompt_tokens = sum(float(item["prompt_tokens"]) for item in group)
        output_tokens = sum(float(item["output_tokens"]) for item in group)
        static_context_position = _most_common_string(
            [
                item["static_context_position"]
                for item in group
                if item["static_context_position"] != "unknown"
            ],
            "unknown",
        )
        static_context_tokens_estimated = _max_optional_float(
            [item["static_context_tokens_estimated"] for item in group]
        )
        cacheable_prefix_tokens_estimated = _max_optional_float(
            [item["cacheable_prefix_tokens_estimated"] for item in group]
        )
        cache_layout_opportunity_tokens = _max_optional_float(
            [item["cache_layout_opportunity_tokens"] for item in group]
        )
        fanout_variant = _most_common_string(
            [item["fanout_variant"] for item in group if item["fanout_variant"] != "unknown"],
            "unknown",
        )
        batch_window_sec = _max_optional_float([item["batch_window_sec"] for item in group])
        request_classes = [str(item["request_class"]) for item in group]
        scheduler_probe = _most_common_string(
            [
                item["scheduler_probe"]
                for item in group
                if item["scheduler_probe"] != "unknown"
            ],
            "unknown",
        )
        scheduler_variant = _most_common_string(
            [
                item["scheduler_variant"]
                for item in group
                if item["scheduler_variant"] != "unknown"
            ],
            "unknown",
        )
        dispatch_policy = _most_common_string(
            [
                item["dispatch_policy"]
                for item in group
                if item["dispatch_policy"] != "unknown"
            ],
            "unknown",
        )
        routing_policy = _most_common_string(
            [
                item["routing_policy"]
                for item in group
                if item["routing_policy"] != "unknown"
            ],
            "unknown",
        )
        session_worker_observations = [
            observation
            for item in group
            for observation in item["session_worker_observations"]
        ]
        agent_locality_session_worker_switch_count = float(
            _agent_session_worker_switch_count(session_worker_observations)
        )
        agent_locality_avg_workers_per_session = _agent_avg_workers_per_session(
            session_worker_observations
        )
        agent_locality_worker_count = float(
            len(
                {
                    str(observation["worker_id"])
                    for observation in session_worker_observations
                    if observation.get("worker_id")
                }
            )
        )
        agent_locality_lease_observation_count = sum(
            float(item["agent_locality_lease_observation_count"]) for item in group
        )
        agent_locality_lease_active_count = sum(
            float(item["agent_locality_lease_active_count"]) for item in group
        )
        agent_locality_lease_new_count = sum(
            float(item["agent_locality_lease_new_count"]) for item in group
        )
        agent_locality_lease_reused_count = sum(
            float(item["agent_locality_lease_reused_count"]) for item in group
        )
        agent_locality_lease_expired_count = sum(
            float(item["agent_locality_lease_expired_count"]) for item in group
        )
        agent_locality_lease_scores = [
            float(score)
            for item in group
            for score in item["agent_locality_lease_scores"]
        ]
        agent_locality_lease_ms_values = [
            float(value)
            for item in group
            for value in item["agent_locality_lease_ms_values"]
        ]
        agent_locality_lease_reasons = [
            str(reason)
            for item in group
            for reason in item["agent_locality_lease_reasons"]
        ]
        agent_locality_lease_score_mean = (
            sum(agent_locality_lease_scores) / len(agent_locality_lease_scores)
            if agent_locality_lease_scores
            else None
        )
        agent_locality_lease_ms_median = (
            float(median(agent_locality_lease_ms_values))
            if agent_locality_lease_ms_values
            else None
        )
        agent_locality_lease_active_ratio = _ratio(
            agent_locality_lease_active_count,
            agent_locality_lease_observation_count,
        )
        agent_locality_lease_reuse_ratio = _ratio(
            agent_locality_lease_reused_count,
            agent_locality_lease_active_count,
        )
        long_prefill_request_count = float(
            sum(1 for request_class in request_classes if request_class == "long-prefill")
        )
        short_followup_request_count = float(
            sum(1 for request_class in request_classes if request_class == "short-followup")
        )
        short_followup_competing_prefill_count = float(
            sum(
                1
                for item in group
                if item["request_class"] == "short-followup"
                and (item["competing_long_prefill_count"] or 0.0) > 0.0
            )
        )
        response_cache_policy = _most_common_string(
            [
                item["response_cache_policy"]
                for item in group
                if item["response_cache_policy"] != "unknown"
            ],
            "unknown",
        )
        response_cache_keys = [
            str(cache_key)
            for item in group
            for cache_key in item["response_cache_keys"]
        ]
        response_cache_observation_count = float(len(response_cache_keys))
        response_cache_duplicate_observation_count = float(
            _repeated_value_count(response_cache_keys)
        )
        response_cache_hit_count = sum(
            float(item["response_cache_hit_count"]) for item in group
        )
        gpu_call_required_count = sum(
            float(item["gpu_call_required_count"]) for item in group
        )
        duplicate_request_observed_count = sum(
            float(item["duplicate_request_observed_count"]) for item in group
        )
        response_cache_hit_ratio = _ratio(
            response_cache_hit_count,
            response_cache_observation_count,
        )
        response_cache_duplicate_key_ratio = _ratio(
            response_cache_duplicate_observation_count,
            response_cache_observation_count,
        )
        response_cache_avoided_gpu_call_count = max(
            0.0,
            response_cache_observation_count - gpu_call_required_count,
        )
        context_policy = _most_common_string(
            [
                item["context_policy"]
                for item in group
                if item["context_policy"] != "unknown"
            ],
            "unknown",
        )
        context_raw_history_tokens_estimated = sum(
            float(item["context_raw_history_tokens_estimated"] or 0.0)
            for item in group
        )
        context_compacted_tokens_estimated = sum(
            float(item["context_compacted_tokens_estimated"] or 0.0)
            for item in group
        )
        context_compaction_saved_tokens_estimated = sum(
            float(item["context_compaction_saved_tokens_estimated"] or 0.0)
            for item in group
        )
        context_compaction_opportunity_tokens = sum(
            float(item["context_compaction_opportunity_tokens"] or 0.0)
            for item in group
        )
        context_compaction_ratio = _divide(
            context_compacted_tokens_estimated,
            context_raw_history_tokens_estimated,
        )
        prefill_ms = sum(float(item["prefill_ms"]) for item in group)
        decode_ms = sum(float(item["decode_ms"]) for item in group)
        cache_hits = sum(float(item["cache_hit_count"]) for item in group)
        cache_misses = sum(float(item["cache_miss_count"]) for item in group)
        success_count = sum(1 for item in group if item["success"])
        task_durations = [float(item["duration_ms"]) for item in group if item["duration_ms"] > 0]
        group_start = _min_optional_float([item["start_s"] for item in group])
        group_end = _max_optional_float([item["end_s"] for item in group])
        observed_duration_sec = (
            group_end - group_start
            if group_start is not None and group_end is not None and group_end > group_start
            else workflow_duration_ms / 1000.0
        )
        repeated_prefix_ratio = _ratio(repeated_prefix_total, prefix_total)
        direct_cache_score = _ratio(cache_hits, cache_hits + cache_misses)
        cache_reuse_score = (
            direct_cache_score if direct_cache_score is not None else repeated_prefix_ratio
        )
        multi_workflow_session_ratio = _agent_multi_workflow_session_ratio(group)
        session_affinity_value = _bounded_average(
            [
                repeated_prefix_ratio,
                cache_reuse_score,
                multi_workflow_session_ratio,
            ]
        )
        agent_locality_value_signal = (
            (session_affinity_value or 0.0) >= 0.35
            or (repeated_prefix_ratio or 0.0) >= 0.25
            or (cacheable_prefix_tokens_estimated or 0.0) >= 256.0
            or context_compaction_saved_tokens_estimated >= 256.0
        )
        agent_locality_candidate_signal = (
            1.0
            if (
                agent_locality_lease_active_count > 0.0
                or (
                    agent_locality_session_worker_switch_count > 0.0
                    and agent_locality_value_signal
                )
            )
            else 0.0
        )
        prefill_decode_ratio = (
            _divide(prefill_ms, decode_ms)
            if prefill_ms > 0 or decode_ms > 0
            else _divide(prompt_tokens, output_tokens)
        )
        prompt_tokens_per_llm_call = _divide(prompt_tokens, llm_call_count)
        cache_layout_opportunity_ratio = _divide(
            cache_layout_opportunity_tokens,
            prompt_tokens_per_llm_call,
        )
        fanout_sequential_signal = (
            1.0
            if fanout_variant == "sequential" and llm_call_count >= 4.0 and tool_wait_ms > 0.0
            else 0.0
        )
        mixed_prefill_signal = (
            1.0
            if (
                scheduler_probe == "mixed-prefill"
                and long_prefill_request_count > 0.0
                and short_followup_request_count > 0.0
            )
            else 0.0
        )
        short_priority_dispatch_signal = (
            1.0
            if (
                mixed_prefill_signal >= 1.0
                and dispatch_policy in {"long-first", "unknown"}
                and short_followup_competing_prefill_count > 0.0
            )
            else 0.0
        )
        response_cache_dedup_signal = (
            1.0
            if (
                response_cache_duplicate_observation_count >= 2.0
                and (response_cache_hit_ratio is None or response_cache_hit_ratio <= 0.25)
                and response_cache_policy in {"baseline", "none", "no-cache", "unknown"}
            )
            else 0.0
        )
        context_compaction_signal = (
            1.0
            if (
                context_compaction_opportunity_tokens >= 512.0
                and context_policy in {
                    "full-history",
                    "raw-history",
                    "baseline",
                    "none",
                    "no-compaction",
                    "unknown",
                }
            )
            else 0.0
        )
        task_p95_ms = _percentile(task_durations, 0.95)
        task_p99_ms = _percentile(task_durations, 0.99)
        joules_per_task = _divide(
            sum(float(item["joules"]) for item in group),
            workflow_count,
        )
        thermal_debt_per_task = _divide(
            sum(float(item["thermal_debt_c_s"]) for item in group),
            workflow_count,
        )
        engine_label = _agent_candidate_engine_label(engine, model_id, gpu_pool)
        metrics: dict[str, float | None] = {
            "workflow_count": float(workflow_count),
            "llm_calls_per_workflow": _divide(llm_call_count, workflow_count),
            "tool_wait_ratio": _ratio(tool_wait_ms, workflow_duration_ms),
            "repeated_prefix_ratio": repeated_prefix_ratio,
            "prefill_decode_ratio": prefill_decode_ratio,
            "cache_reuse_opportunity": repeated_prefix_ratio,
            "cache_reuse_score": cache_reuse_score,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
            "cache_layout_opportunity_tokens": cache_layout_opportunity_tokens,
            "cache_layout_opportunity_ratio": cache_layout_opportunity_ratio,
            "fanout_sequential_signal": fanout_sequential_signal,
            "batch_window_sec": batch_window_sec,
            "mixed_prefill_signal": mixed_prefill_signal,
            "short_priority_dispatch_signal": short_priority_dispatch_signal,
            "long_prefill_request_count": long_prefill_request_count,
            "short_followup_request_count": short_followup_request_count,
            "short_followup_competing_prefill_count": (
                short_followup_competing_prefill_count
            ),
            "response_cache_hit_ratio": response_cache_hit_ratio,
            "response_cache_duplicate_key_ratio": response_cache_duplicate_key_ratio,
            "response_cache_duplicate_observation_count": (
                response_cache_duplicate_observation_count
            ),
            "response_cache_avoided_gpu_call_count": response_cache_avoided_gpu_call_count,
            "response_cache_dedup_signal": response_cache_dedup_signal,
            "context_raw_history_tokens_estimated": (
                context_raw_history_tokens_estimated
            ),
            "context_compacted_tokens_estimated": context_compacted_tokens_estimated,
            "context_compaction_saved_tokens_estimated": (
                context_compaction_saved_tokens_estimated
            ),
            "context_compaction_opportunity_tokens": (
                context_compaction_opportunity_tokens
            ),
            "context_compaction_ratio": context_compaction_ratio,
            "context_compaction_signal": context_compaction_signal,
            "session_affinity_value": session_affinity_value,
            "agent_locality_lease_observation_count": (
                agent_locality_lease_observation_count
            ),
            "agent_locality_lease_active_count": agent_locality_lease_active_count,
            "agent_locality_lease_new_count": agent_locality_lease_new_count,
            "agent_locality_lease_reused_count": agent_locality_lease_reused_count,
            "agent_locality_lease_expired_count": agent_locality_lease_expired_count,
            "agent_locality_lease_active_ratio": agent_locality_lease_active_ratio,
            "agent_locality_lease_reuse_ratio": agent_locality_lease_reuse_ratio,
            "agent_locality_lease_score_mean": agent_locality_lease_score_mean,
            "agent_locality_lease_ms_median": agent_locality_lease_ms_median,
            "agent_locality_session_worker_switch_count": (
                agent_locality_session_worker_switch_count
            ),
            "agent_locality_avg_workers_per_session": (
                agent_locality_avg_workers_per_session
            ),
            "agent_locality_worker_count": agent_locality_worker_count,
            "agent_locality_candidate_signal": agent_locality_candidate_signal,
            "task_p95_ms": task_p95_ms,
            "task_p99_ms": task_p99_ms,
            "p95_latency_ms": task_p95_ms,
            "p99_latency_ms": task_p99_ms,
            "goodput_requests_per_sec": _safe_rate(float(workflow_count), observed_duration_sec),
            "request_count": float(workflow_count),
            "completed_request_count": float(success_count),
            "good_request_count": float(success_count),
            "success_rate": _ratio(float(success_count), float(workflow_count)),
            "duration_sec": observed_duration_sec if observed_duration_sec > 0 else None,
            "joules_per_task": joules_per_task,
            "joules_per_request": joules_per_task,
            "thermal_debt_per_task": thermal_debt_per_task,
            "thermal_debt_c_s": thermal_debt_per_task,
        }
        candidates.append(
            AdvisorCandidate(
                candidate_id=f"{source.stem}:agent-trace:{index:04d}:{_metric_key(engine_label)}",
                source=str(source),
                source_type="agent_trace",
                workload_label=workflow_family,
                engine_label=engine_label,
                policy_name=engine_label,
                model_id=None if model_id == "unknown-model" else model_id,
                config_metadata={
                    "adapter": "agent-trace",
                    "input_format": input_format,
                    "workflow_family": workflow_family,
                    "workflow_family_detection": "explicit-or-heuristic",
                    "workflow_count": workflow_count,
                    "span_count": span_count,
                    "engine": engine,
                    "model_id": model_id,
                    "gpu_pool": gpu_pool,
                    "static_context_position": static_context_position,
                    "fanout_variant": fanout_variant,
                    "batch_window_sec": batch_window_sec,
                    "scheduler_probe": scheduler_probe,
                    "scheduler_variant": scheduler_variant,
                    "dispatch_policy": dispatch_policy,
                    "routing_policy": routing_policy,
                    "agent_locality_lease_reason_counts": _count_strings(
                        agent_locality_lease_reasons
                    ),
                    "response_cache_policy": response_cache_policy,
                    "response_cache_observation_count": response_cache_observation_count,
                    "response_cache_hit_count": response_cache_hit_count,
                    "gpu_call_required_count": gpu_call_required_count,
                    "duplicate_request_observed_count": duplicate_request_observed_count,
                    "context_policy": context_policy,
                    "context_raw_history_tokens_estimated": (
                        context_raw_history_tokens_estimated
                    ),
                    "context_compacted_tokens_estimated": (
                        context_compacted_tokens_estimated
                    ),
                    "context_compaction_opportunity_tokens": (
                        context_compaction_opportunity_tokens
                    ),
                    "trace_start_s": group_start,
                    "trace_end_s": group_end,
                    "source_filename": source.name,
                    "session_count": len({str(item["session_id"]) for item in group}),
                    "agent_trace_import_diagnostic": import_diagnostic,
                },
                metrics=metrics,
            )
        )
    return candidates


def _agent_trace_import_diagnostic(
    *,
    source: Path,
    events: list[Any],
    spans: list[dict[str, Any]],
    input_format: str,
) -> dict[str, Any]:
    dict_events = [event for event in events if isinstance(event, dict)]
    coverage: dict[str, dict[str, Any]] = {
        field: {"observed_count": 0, "inferred_count": 0, "aliases": set()}
        for field in _AGENT_TRACE_FIELD_ALIASES
    }

    for event in dict_events:
        flat = _flatten_payload(event)
        for field, aliases in _AGENT_TRACE_FIELD_ALIASES.items():
            matched_aliases = _matched_flat_aliases(flat, aliases)
            if not matched_aliases:
                continue
            coverage[field]["observed_count"] += 1
            coverage[field]["aliases"].update(matched_aliases)

    parsed_count = len(spans)
    inferable_defaults = {
        "workflow_id",
        "session_id",
        "step_id",
        "span_kind",
        "workflow_family",
        "model_id",
        "engine",
        "gpu_pool",
        "success",
    }
    for field in inferable_defaults:
        if field in coverage:
            coverage[field]["inferred_count"] = max(
                0,
                parsed_count - int(coverage[field]["observed_count"]),
            )

    duration_observed = int(coverage["duration_ms"]["observed_count"]) + int(
        coverage["duration_sec"]["observed_count"]
    )
    start_end_observed = min(
        int(coverage["start_time"]["observed_count"]),
        int(coverage["end_time"]["observed_count"]),
    )
    coverage["duration_ms"]["inferred_count"] = max(
        0,
        min(parsed_count, start_end_observed) - duration_observed,
    )

    observed_counts = {field: int(item["observed_count"]) for field, item in coverage.items()}
    inferred_counts = {field: int(item["inferred_count"]) for field, item in coverage.items()}
    normalized_coverage = {
        field: {
            "observed_count": observed_counts[field],
            "inferred_count": inferred_counts[field],
            "aliases": sorted(str(alias) for alias in item["aliases"]),
        }
        for field, item in coverage.items()
    }
    recognized_fields = sorted(field for field, count in observed_counts.items() if count > 0)
    inferred_fields = sorted(field for field, count in inferred_counts.items() if count > 0)
    missing_recommended_fields = sorted(
        field for field in _AGENT_TRACE_RECOMMENDED_FIELDS if observed_counts.get(field, 0) == 0
    )
    return {
        "source": str(source),
        "input_format": input_format,
        "event_count": len(dict_events),
        "parsed_span_count": parsed_count,
        "recognized_fields": recognized_fields,
        "inferred_fields": inferred_fields,
        "missing_recommended_fields": missing_recommended_fields,
        "field_coverage": normalized_coverage,
    }


def _normalize_agent_trace_span(
    event: dict[str, Any],
    *,
    source: Path,
    index: int,
) -> dict[str, Any] | None:
    flat = _flatten_payload(event)
    span_kind = _agent_span_kind(flat)
    workflow_id = (
        _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["workflow_id"]),
        )
        or source.stem
    )
    session_id = (
        _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["session_id"]),
        )
        or workflow_id
    )
    step_id = (
        _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["step_id"]),
        )
        or f"span-{index:04d}"
    )
    start_s = _timestamp_seconds(
        _first_flat_value(flat, list(_AGENT_TRACE_FIELD_ALIASES["start_time"]))
    )
    end_s = _timestamp_seconds(
        _first_flat_value(flat, list(_AGENT_TRACE_FIELD_ALIASES["end_time"]))
    )
    duration_ms = _agent_duration_ms(flat, start_s=start_s, end_s=end_s)
    if duration_ms is None and start_s is None and end_s is None and span_kind == "unknown":
        return None
    success = _agent_success(flat)
    prompt_tokens = (
        _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["prompt_tokens"]),
        )
        or 0.0
    )
    output_tokens = (
        _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["output_tokens"]),
        )
        or 0.0
    )
    return {
        "workflow_id": workflow_id,
        "session_id": session_id,
        "step_id": step_id,
        "source_index": index,
        "parent_step_id": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["parent_step_id"]),
        ),
        "span_kind": span_kind,
        "workflow_family": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["workflow_family"]),
        ),
        "agent_name": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_name"]),
        ),
        "tool_name": _first_flat_string(flat, list(_AGENT_TRACE_FIELD_ALIASES["tool_name"])),
        "model_id": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["model_id"]),
        )
        or "unknown-model",
        "engine": _first_flat_string(flat, list(_AGENT_TRACE_FIELD_ALIASES["engine"]))
        or "agent-trace",
        "gpu_pool": _first_flat_string(flat, list(_AGENT_TRACE_FIELD_ALIASES["gpu_pool"]))
        or "unknown-pool",
        "start_s": start_s,
        "end_s": end_s,
        "duration_ms": duration_ms or 0.0,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["total_tokens"]),
        )
        or prompt_tokens + output_tokens,
        "prefix_key": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["prefix_key"]),
        ),
        "static_context_position": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["static_context_position"]),
        ),
        "static_context_tokens_estimated": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["static_context_tokens_estimated"]),
        ),
        "cacheable_prefix_tokens_estimated": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["cacheable_prefix_tokens_estimated"]),
        ),
        "fanout_variant": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["fanout_variant"]),
        ),
        "batch_window_sec": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["batch_window_sec"]),
        ),
        "request_class": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["request_class"]),
        ),
        "scheduler_probe": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["scheduler_probe"]),
        ),
        "scheduler_variant": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["scheduler_variant"]),
        ),
        "dispatch_policy": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["dispatch_policy"]),
        ),
        "scheduled_delay_sec": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["scheduled_delay_sec"]),
        ),
        "actual_dispatch_offset_ms": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["actual_dispatch_offset_ms"]),
        ),
        "competing_long_prefill_count": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["competing_long_prefill_count"]),
        )
        or 0.0,
        "routing_policy": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["routing_policy"]),
        ),
        "upstream_id": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["upstream_id"]),
        ),
        "observed_worker_id": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["observed_worker_id"]),
        ),
        "agent_locality_lease_active": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_active"]),
        ),
        "agent_locality_lease_reused": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_reused"]),
        ),
        "agent_locality_lease_new": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_new"]),
        ),
        "agent_locality_lease_expired": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_expired"]),
        ),
        "agent_locality_lease_ms": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_ms"]),
        ),
        "agent_locality_lease_expires_at_ms": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_expires_at_ms"]),
        ),
        "agent_locality_lease_score": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_score"]),
        ),
        "agent_locality_lease_reason": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_lease_reason"]),
        ),
        "agent_locality_routing_time_ms": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_routing_time_ms"]),
        ),
        "agent_locality_tool_wait_expected_ms": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["agent_locality_tool_wait_expected_ms"]),
        ),
        "agent_locality_context_compaction_saved_tokens": _first_flat_metric(
            flat,
            list(
                _AGENT_TRACE_FIELD_ALIASES[
                    "agent_locality_context_compaction_saved_tokens"
                ]
            ),
        ),
        "response_cache_policy": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["response_cache_policy"]),
        ),
        "response_cache_key": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["response_cache_key"]),
        ),
        "response_cache_hit": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["response_cache_hit"]),
        ),
        "gpu_call_required": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["gpu_call_required"]),
        ),
        "duplicate_request_observed": _first_flat_bool(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["duplicate_request_observed"]),
        ),
        "context_policy": _first_flat_string(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["context_policy"]),
        ),
        "raw_history_tokens_estimated": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["raw_history_tokens_estimated"]),
        ),
        "compacted_context_tokens_estimated": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["compacted_context_tokens_estimated"]),
        ),
        "context_compaction_ratio": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["context_compaction_ratio"]),
        ),
        "context_compaction_opportunity_tokens": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["context_compaction_opportunity_tokens"]),
        )
        or 0.0,
        "cache_hit_count": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["cache_hits"]),
        )
        or 0.0,
        "cache_miss_count": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["cache_misses"]),
        )
        or 0.0,
        "prefill_ms": _first_flat_metric(flat, list(_AGENT_TRACE_FIELD_ALIASES["prefill_ms"]))
        or 0.0,
        "decode_ms": _first_flat_metric(flat, list(_AGENT_TRACE_FIELD_ALIASES["decode_ms"])) or 0.0,
        "joules": _first_flat_metric(flat, list(_AGENT_TRACE_FIELD_ALIASES["energy_j"])) or 0.0,
        "thermal_debt_c_s": _first_flat_metric(
            flat,
            list(_AGENT_TRACE_FIELD_ALIASES["thermal_debt_c_s"]),
        )
        or 0.0,
        "success": success,
    }


def _summarize_agent_workflow(
    workflow_id: str,
    spans: list[dict[str, Any]],
) -> dict[str, Any]:
    start_s = _min_optional_float([span["start_s"] for span in spans])
    end_s = _max_optional_float([span["end_s"] for span in spans])
    duration_ms = (
        (end_s - start_s) * 1000.0
        if start_s is not None and end_s is not None and end_s > start_s
        else sum(float(span["duration_ms"]) for span in spans)
    )
    llm_spans = [span for span in spans if span["span_kind"] == "llm"]
    tool_spans = [
        span for span in spans if span["span_kind"] in {"tool", "retrieval", "embedding", "wait"}
    ]
    prefix_keys = [str(span["prefix_key"]) for span in llm_spans if span.get("prefix_key")]
    repeated_prefix_count = _repeated_value_count(prefix_keys)
    explicit_family = next(
        (str(span["workflow_family"]) for span in spans if span.get("workflow_family")),
        None,
    )
    prompt_tokens = sum(float(span["prompt_tokens"]) for span in llm_spans)
    output_tokens = sum(float(span["output_tokens"]) for span in llm_spans)
    tool_wait_ms = sum(float(span["duration_ms"]) for span in tool_spans)
    static_context_position = _most_common_string(
        [span["static_context_position"] for span in llm_spans if span["static_context_position"]],
        "unknown",
    )
    static_context_tokens_estimated = _max_optional_float(
        [span["static_context_tokens_estimated"] for span in llm_spans]
    )
    cacheable_prefix_tokens_estimated = _max_optional_float(
        [span["cacheable_prefix_tokens_estimated"] for span in llm_spans]
    )
    fanout_variant = _most_common_string(
        [span["fanout_variant"] for span in llm_spans if span["fanout_variant"]],
        "unknown",
    )
    batch_window_sec = _max_optional_float([span["batch_window_sec"] for span in llm_spans])
    request_class = _most_common_string(
        [span["request_class"] for span in llm_spans if span["request_class"]],
        "unknown",
    )
    scheduler_probe = _most_common_string(
        [span["scheduler_probe"] for span in llm_spans if span["scheduler_probe"]],
        "unknown",
    )
    scheduler_variant = _most_common_string(
        [span["scheduler_variant"] for span in llm_spans if span["scheduler_variant"]],
        "unknown",
    )
    dispatch_policy = _most_common_string(
        [span["dispatch_policy"] for span in llm_spans if span["dispatch_policy"]],
        "unknown",
    )
    scheduled_delay_sec = _max_optional_float(
        [span["scheduled_delay_sec"] for span in llm_spans]
    )
    actual_dispatch_offset_ms = _max_optional_float(
        [span["actual_dispatch_offset_ms"] for span in llm_spans]
    )
    competing_long_prefill_count = _max_optional_float(
        [span["competing_long_prefill_count"] for span in llm_spans]
    )
    routing_policy = _most_common_string(
        [span["routing_policy"] for span in llm_spans if span["routing_policy"]],
        "unknown",
    )
    session_worker_observations = [
        {
            "session_id": span["session_id"],
            "worker_id": span.get("observed_worker_id") or span.get("upstream_id"),
            "start_s": span["start_s"],
            "source_index": span["source_index"],
            "step_id": span["step_id"],
        }
        for span in llm_spans
        if span.get("observed_worker_id") or span.get("upstream_id")
    ]
    agent_locality_lease_observation_count = sum(
        1.0
        for span in llm_spans
        if _agent_locality_lease_observed(span)
    )
    agent_locality_lease_active_count = sum(
        1.0 for span in llm_spans if span.get("agent_locality_lease_active") is True
    )
    agent_locality_lease_new_count = sum(
        1.0 for span in llm_spans if span.get("agent_locality_lease_new") is True
    )
    agent_locality_lease_reused_count = sum(
        1.0 for span in llm_spans if span.get("agent_locality_lease_reused") is True
    )
    agent_locality_lease_expired_count = sum(
        1.0 for span in llm_spans if span.get("agent_locality_lease_expired") is True
    )
    agent_locality_lease_scores = [
        float(span["agent_locality_lease_score"])
        for span in llm_spans
        if span.get("agent_locality_lease_score") is not None
    ]
    agent_locality_lease_ms_values = [
        float(span["agent_locality_lease_ms"])
        for span in llm_spans
        if span.get("agent_locality_lease_ms") is not None
    ]
    agent_locality_lease_reasons = [
        str(span["agent_locality_lease_reason"])
        for span in llm_spans
        if span.get("agent_locality_lease_reason")
    ]
    response_cache_policy = _most_common_string(
        [
            span["response_cache_policy"]
            for span in llm_spans
            if span["response_cache_policy"]
        ],
        "unknown",
    )
    response_cache_keys = [
        str(span["response_cache_key"])
        for span in llm_spans
        if span.get("response_cache_key")
    ]
    response_cache_hit_count = sum(
        1.0 for span in llm_spans if span.get("response_cache_hit") is True
    )
    gpu_call_required_count = sum(
        1.0 for span in llm_spans if span.get("gpu_call_required") is True
    )
    duplicate_request_observed_count = sum(
        1.0 for span in llm_spans if span.get("duplicate_request_observed") is True
    )
    context_policy = _most_common_string(
        [span["context_policy"] for span in llm_spans if span["context_policy"]],
        "unknown",
    )
    context_raw_history_tokens_estimated = sum(
        float(span["raw_history_tokens_estimated"] or 0.0) for span in llm_spans
    )
    context_compacted_tokens_estimated = sum(
        float(span["compacted_context_tokens_estimated"] or 0.0)
        for span in llm_spans
    )
    explicit_context_opportunity_tokens = sum(
        float(span["context_compaction_opportunity_tokens"] or 0.0)
        for span in llm_spans
    )
    inferred_context_saved_tokens = max(
        0.0,
        context_raw_history_tokens_estimated - context_compacted_tokens_estimated,
    )
    context_compaction_saved_tokens_estimated = (
        explicit_context_opportunity_tokens
        if explicit_context_opportunity_tokens > 0.0
        else inferred_context_saved_tokens
    )
    uncompacted_context_policy = context_policy in {
        "full-history",
        "raw-history",
        "baseline",
        "none",
        "no-compaction",
        "unknown",
    }
    context_compaction_opportunity_tokens = (
        context_compaction_saved_tokens_estimated
        if uncompacted_context_policy
        else 0.0
    )
    context_compaction_ratio = _divide(
        context_compacted_tokens_estimated,
        context_raw_history_tokens_estimated,
    )
    cache_layout_opportunity_tokens = None
    if (
        static_context_position not in {"unknown", "stable-prefix"}
        and static_context_tokens_estimated is not None
        and static_context_tokens_estimated > 0
    ):
        cache_layout_opportunity_tokens = static_context_tokens_estimated
    workflow_family = explicit_family or _classify_agent_workflow(
        llm_call_count=len(llm_spans),
        tool_wait_ratio=_ratio(tool_wait_ms, duration_ms),
        repeated_prefix_ratio=_ratio(float(repeated_prefix_count), float(len(prefix_keys))),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )
    return {
        "workflow_id": workflow_id,
        "session_id": _most_common_string(
            [span["session_id"] for span in spans], "unknown-session"
        ),
        "workflow_family": workflow_family,
        "engine": _most_common_string(
            [span["engine"] for span in llm_spans or spans], "agent-trace"
        ),
        "model_id": _most_common_string([span["model_id"] for span in llm_spans], "unknown-model"),
        "gpu_pool": _most_common_string(
            [span["gpu_pool"] for span in llm_spans or spans], "unknown-pool"
        ),
        "span_count": len(spans),
        "llm_call_count": len(llm_spans),
        "tool_wait_ms": tool_wait_ms,
        "duration_ms": duration_ms,
        "start_s": start_s,
        "end_s": end_s,
        "prefix_observation_count": len(prefix_keys),
        "repeated_prefix_count": repeated_prefix_count,
        "prefix_keys": prefix_keys,
        "static_context_position": static_context_position,
        "static_context_tokens_estimated": static_context_tokens_estimated,
        "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
        "cache_layout_opportunity_tokens": cache_layout_opportunity_tokens,
        "fanout_variant": fanout_variant,
        "batch_window_sec": batch_window_sec,
        "request_class": request_class,
        "scheduler_probe": scheduler_probe,
        "scheduler_variant": scheduler_variant,
        "dispatch_policy": dispatch_policy,
        "scheduled_delay_sec": scheduled_delay_sec,
        "actual_dispatch_offset_ms": actual_dispatch_offset_ms,
        "competing_long_prefill_count": competing_long_prefill_count,
        "routing_policy": routing_policy,
        "session_worker_observations": session_worker_observations,
        "agent_locality_lease_observation_count": (
            agent_locality_lease_observation_count
        ),
        "agent_locality_lease_active_count": agent_locality_lease_active_count,
        "agent_locality_lease_new_count": agent_locality_lease_new_count,
        "agent_locality_lease_reused_count": agent_locality_lease_reused_count,
        "agent_locality_lease_expired_count": agent_locality_lease_expired_count,
        "agent_locality_lease_scores": agent_locality_lease_scores,
        "agent_locality_lease_ms_values": agent_locality_lease_ms_values,
        "agent_locality_lease_reasons": agent_locality_lease_reasons,
        "response_cache_policy": response_cache_policy,
        "response_cache_keys": response_cache_keys,
        "response_cache_hit_count": response_cache_hit_count,
        "gpu_call_required_count": gpu_call_required_count,
        "duplicate_request_observed_count": duplicate_request_observed_count,
        "context_policy": context_policy,
        "context_raw_history_tokens_estimated": (
            context_raw_history_tokens_estimated
        ),
        "context_compacted_tokens_estimated": context_compacted_tokens_estimated,
        "context_compaction_saved_tokens_estimated": (
            context_compaction_saved_tokens_estimated
        ),
        "context_compaction_opportunity_tokens": (
            context_compaction_opportunity_tokens
        ),
        "context_compaction_ratio": context_compaction_ratio,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "prefill_ms": sum(float(span["prefill_ms"]) for span in llm_spans),
        "decode_ms": sum(float(span["decode_ms"]) for span in llm_spans),
        "cache_hit_count": sum(float(span["cache_hit_count"]) for span in llm_spans),
        "cache_miss_count": sum(float(span["cache_miss_count"]) for span in llm_spans),
        "joules": sum(float(span["joules"]) for span in spans),
        "thermal_debt_c_s": sum(float(span["thermal_debt_c_s"]) for span in spans),
        "success": all(bool(span["success"]) for span in spans),
    }


def _agent_span_kind(flat: dict[str, Any]) -> str:
    raw = _first_flat_string(
        flat,
        list(_AGENT_TRACE_FIELD_ALIASES["span_kind"]),
    )
    if raw is None:
        return "unknown"
    value = _metric_key(raw)
    if value in {"llm", "chat", "completion", "generate", "generation"} or "llm" in value:
        return "llm"
    if "tool" in value or "function" in value:
        return "tool"
    if "retrieval" in value or "retriever" in value or "vector" in value:
        return "retrieval"
    if "embedding" in value:
        return "embedding"
    if "wait" in value:
        return "wait"
    return value or "unknown"


def _agent_duration_ms(
    flat: dict[str, Any],
    *,
    start_s: float | None,
    end_s: float | None,
) -> float | None:
    duration_ms = _first_flat_metric(
        flat,
        list(_AGENT_TRACE_FIELD_ALIASES["duration_ms"]),
    )
    if duration_ms is not None:
        return duration_ms
    duration_sec = _first_flat_metric(
        flat,
        list(_AGENT_TRACE_FIELD_ALIASES["duration_sec"]),
    )
    if duration_sec is not None:
        return duration_sec * 1000.0
    if start_s is not None and end_s is not None and end_s >= start_s:
        return (end_s - start_s) * 1000.0
    return None


def _agent_success(flat: dict[str, Any]) -> bool:
    status = _first_flat_string(
        flat,
        ["status", "status_code", "otel_status_code"],
    )
    if status is not None and _metric_key(status) in {"error", "failed", "failure"}:
        return False
    if _first_flat_string(flat, ["error_type", "exception_type"]) is not None:
        return False
    success_value = _first_flat_value(flat, ["success", "ok"])
    if isinstance(success_value, bool):
        return success_value
    if isinstance(success_value, str) and success_value:
        return _metric_key(success_value) not in {"false", "0", "no", "failed", "error"}
    return True


def _classify_agent_workflow(
    *,
    llm_call_count: int,
    tool_wait_ratio: float | None,
    repeated_prefix_ratio: float | None,
    prompt_tokens: float,
    output_tokens: float,
) -> str:
    tool_ratio = tool_wait_ratio or 0.0
    prefix_ratio = repeated_prefix_ratio or 0.0
    token_ratio = _divide(prompt_tokens, output_tokens) or 0.0
    if llm_call_count >= 4 and tool_ratio >= 0.20:
        return "tool-heavy-agent"
    if prefix_ratio >= 0.50 and prompt_tokens >= 4000:
        return "long-context-cache-agent"
    if prefix_ratio >= 0.50:
        return "cache-reuse-agent"
    if tool_ratio >= 0.30:
        return "tool-heavy-agent"
    if llm_call_count >= 3:
        return "multi-call-agent"
    if token_ratio >= 4.0:
        return "prefill-heavy-agent"
    return "single-turn-or-light-agent"


def _agent_candidate_engine_label(engine: str, model_id: str, gpu_pool: str) -> str:
    parts = [engine]
    if model_id != "unknown-model":
        parts.append(model_id)
    if gpu_pool != "unknown-pool":
        parts.append(gpu_pool)
    return " / ".join(parts)


def _agent_multi_workflow_session_ratio(group: list[dict[str, Any]]) -> float | None:
    session_workflows: dict[str, set[str]] = {}
    for workflow in group:
        session_workflows.setdefault(str(workflow["session_id"]), set()).add(
            str(workflow["workflow_id"])
        )
    if not group:
        return None
    multi_workflow_count = sum(
        1
        for workflow in group
        if len(session_workflows.get(str(workflow["session_id"]), set())) > 1
    )
    return multi_workflow_count / len(group)


def _agent_locality_lease_observed(span: dict[str, Any]) -> bool:
    return any(
        span.get(key) is not None
        for key in (
            "agent_locality_lease_active",
            "agent_locality_lease_reused",
            "agent_locality_lease_new",
            "agent_locality_lease_expired",
            "agent_locality_lease_ms",
            "agent_locality_lease_expires_at_ms",
            "agent_locality_lease_score",
            "agent_locality_lease_reason",
        )
    )


def _agent_session_worker_switch_count(observations: list[dict[str, Any]]) -> int:
    previous_by_session: dict[str, str] = {}
    switch_count = 0
    for observation in sorted(observations, key=_agent_worker_observation_sort_key):
        session_id = str(observation.get("session_id") or "unknown-session")
        worker_id = str(observation.get("worker_id") or "")
        if not worker_id:
            continue
        previous_worker = previous_by_session.get(session_id)
        if previous_worker is not None and previous_worker != worker_id:
            switch_count += 1
        previous_by_session[session_id] = worker_id
    return switch_count


def _agent_avg_workers_per_session(observations: list[dict[str, Any]]) -> float | None:
    workers_by_session: dict[str, set[str]] = {}
    for observation in observations:
        session_id = str(observation.get("session_id") or "unknown-session")
        worker_id = str(observation.get("worker_id") or "")
        if worker_id:
            workers_by_session.setdefault(session_id, set()).add(worker_id)
    if not workers_by_session:
        return None
    return sum(len(workers) for workers in workers_by_session.values()) / len(
        workers_by_session
    )


def _agent_worker_observation_sort_key(
    observation: dict[str, Any],
) -> tuple[float, int, str]:
    start_s = _float_value(observation.get("start_s"))
    source_index = _float_value(observation.get("source_index"))
    return (
        start_s if start_s is not None else math.inf,
        int(source_index or 0),
        str(observation.get("step_id") or ""),
    )


def _count_strings(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _repeated_value_count(values: list[str]) -> int:
    repeated = 0
    seen: set[str] = set()
    for value in values:
        if value in seen:
            repeated += 1
        seen.add(value)
    return repeated


def _build_evidence_bundle_summary(
    *,
    config: AdvisorEvidenceBundleConfig,
    report_dir: Path,
    advisor_summary: dict[str, Any],
) -> dict[str, Any]:
    artifact_paths = {
        artifact_name.replace(".", "_"): str(report_dir / artifact_name)
        for artifact_name in _ADVISOR_ARTIFACT_FILENAMES
        if (report_dir / artifact_name).exists()
    }
    bundle: dict[str, Any] = {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "advisor_report_dir": str(report_dir),
        "artifact_paths": {
            **artifact_paths,
            "evidence_bundle_json": str(config.out_dir / "evidence_bundle.json"),
            "evidence_bundle_md": str(config.out_dir / "evidence_bundle.md"),
        },
        "source_inventory": [_source_inventory(source) for source in config.sources],
        "advisor": {
            "candidate_count": advisor_summary["candidate_count"],
            "eligible_count": advisor_summary["eligible_count"],
            "risk_mode": advisor_summary["risk_mode"],
            "current_policy": advisor_summary.get("current_policy"),
            "current_policy_source": advisor_summary.get("current_policy_source"),
            "source_type_counts": _candidate_source_type_counts(advisor_summary["candidates"]),
            "top_candidates": advisor_summary["candidates"][:10],
            "recommendations": advisor_summary["recommendations"],
            "current_vs_recommended": advisor_summary["current_vs_recommended"][:10],
            "diagnostics": advisor_summary.get("diagnostics", [])[:10],
            "agent_trace_import_diagnostics": advisor_summary.get(
                "agent_trace_import_diagnostics",
                [],
            ),
            "cache_event_import_diagnostics": advisor_summary.get(
                "cache_event_import_diagnostics",
                [],
            ),
            "telemetry_context": advisor_summary.get("telemetry_context"),
            "warnings": advisor_summary.get("warnings", []),
        },
    }
    matrix_contexts = _infer_matrix_contexts(config.sources)
    if matrix_contexts:
        bundle["matrix_context"] = matrix_contexts[0]
        bundle["matrix_contexts"] = matrix_contexts
    bundle["validation_checks"] = _bundle_validation_checks(bundle)
    bundle["limitations"] = _bundle_limitations(bundle)
    return bundle


def _candidate_source_type_counts(candidates: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        source_type = str(candidate.get("source_type") or "unknown")
        counts[source_type] = counts.get(source_type, 0) + 1
    return counts


def _agent_trace_import_diagnostics_from_candidates(
    candidates: list[AdvisorCandidate],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        if candidate.source_type != "agent_trace":
            continue
        diagnostic = candidate.config_metadata.get("agent_trace_import_diagnostic")
        if not isinstance(diagnostic, dict):
            continue
        key = (
            str(diagnostic.get("source") or candidate.source),
            str(diagnostic.get("input_format") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        diagnostics.append(diagnostic)
    return diagnostics


def _cache_event_import_diagnostics_from_candidates(
    candidates: list[AdvisorCandidate],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        if candidate.source_type != "cache_events":
            continue
        diagnostic = candidate.config_metadata.get("cache_event_import_diagnostic")
        if not isinstance(diagnostic, dict):
            continue
        key = (
            str(diagnostic.get("source") or candidate.source),
            str(diagnostic.get("input_format") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        diagnostics.append(diagnostic)
    return diagnostics


def _infer_matrix_contexts(sources: list[Path]) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for source in sources:
        summary_path = _matrix_summary_path_from_source(source)
        if summary_path is None:
            continue
        resolved = summary_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        context = _matrix_context_from_summary(summary_path)
        if context is not None:
            contexts.append(context)
    return contexts


def _matrix_summary_path_from_source(source: Path) -> Path | None:
    if source.is_dir():
        candidate = source / "matrix_summary.json"
        return candidate if candidate.exists() else None
    if source.name == "matrix_summary.json" and source.exists():
        return source
    return None


def _matrix_context_from_summary(summary_path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    rows = _dict_list(payload.get("rows"))
    raw_overall = payload.get("overall")
    overall: dict[str, Any] = raw_overall if isinstance(raw_overall, dict) else {}
    raw_config = payload.get("config")
    config: dict[str, Any] = raw_config if isinstance(raw_config, dict) else {}
    policies = config.get("policies")
    if not isinstance(policies, list):
        policies = sorted(
            {str(row["policy_name"]) for row in rows if row.get("policy_name") is not None}
        )
    scenario_count = _float_value(overall.get("scenario_count"))
    if scenario_count is None:
        scenario_count = float(
            len({str(row["scenario_id"]) for row in rows if row.get("scenario_id") is not None})
        )
    return {
        "matrix_report_dir": str(summary_path.parent),
        "matrix_summary": str(summary_path),
        "scenario_count": int(scenario_count),
        "run_count": len(rows),
        "verdict": overall.get("verdict"),
        "policies": [str(policy) for policy in policies],
        "scenario_mode": config.get("scenario_mode"),
    }


def _source_inventory(source: Path) -> dict[str, Any]:
    inventory: dict[str, Any] = {
        "path": str(source),
        "resolved_path": str(source.resolve()),
        "exists": source.exists(),
        "is_directory": source.is_dir(),
    }
    if not source.exists():
        inventory["kind"] = "missing"
        return inventory
    if source.is_dir():
        discovered = [path.name for path in _directory_source_paths(source)]
        inventory.update(
            {
                "kind": "directory",
                "discovered_supported_files": discovered,
                "supported_file_count": len(discovered),
            }
        )
        return inventory
    inventory.update(
        {
            "kind": _source_kind(source),
            "size_bytes": source.stat().st_size,
            "suffix": source.suffix.lower(),
        }
    )
    return inventory


def _load_evidence_bundle(path: Path) -> dict[str, Any]:
    bundle_path = path / "evidence_bundle.json" if path.is_dir() else path
    if not bundle_path.exists():
        raise FileNotFoundError(f"Evidence bundle does not exist: {bundle_path}")
    try:
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evidence bundle is not valid JSON: {bundle_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Evidence bundle must be a JSON object: {bundle_path}")
    payload.setdefault("bundle_path", str(bundle_path))
    return payload


def _load_robustness_report(path: Path) -> dict[str, Any]:
    report_path = path / "comparison_robustness.json" if path.is_dir() else path
    if not report_path.exists():
        raise FileNotFoundError(f"Robustness report does not exist: {report_path}")
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Robustness report is not valid JSON: {report_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Robustness report must be a JSON object: {report_path}")
    payload.setdefault("robustness_report_path", str(report_path))
    return payload


def _claim_bundle_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    advisor = _advisor(bundle)
    raw_telemetry_context = advisor.get("telemetry_context")
    telemetry_context = raw_telemetry_context if isinstance(raw_telemetry_context, dict) else None
    matrix_contexts = _bundle_matrix_contexts(bundle)
    matrix_context = matrix_contexts[0] if matrix_contexts else None
    local_context = (
        bundle.get("local_context") if isinstance(bundle.get("local_context"), dict) else None
    )
    return {
        "title": bundle.get("title"),
        "bundle_path": bundle.get("bundle_path"),
        "candidate_count": advisor.get("candidate_count"),
        "eligible_count": advisor.get("eligible_count"),
        "risk_mode": advisor.get("risk_mode"),
        "has_matrix_context": matrix_context is not None,
        "has_local_context": local_context is not None,
        "has_telemetry_context": telemetry_context is not None,
        "gpu_names": (
            telemetry_context.get("gpu_names", []) if isinstance(telemetry_context, dict) else []
        ),
        "validation_statuses": {
            check.get("name"): check.get("status")
            for check in _dict_list(bundle.get("validation_checks"))
        },
    }


def _claim_robustness_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary_rows = _dict_list(report.get("summary"))
    top_row = summary_rows[0] if summary_rows else {}
    return {
        "path": report.get("robustness_report_path"),
        "comparison_count": report.get("comparison_count"),
        "top_policy": top_row.get("label"),
        "top_policy_report_count": top_row.get("report_count"),
        "top_policy_paired_n": top_row.get("paired_n"),
        "top_policy_llm_requests_per_sec_delta_pct": top_row.get(
            "llm_requests_per_sec_delta_pct_weighted_mean"
        ),
        "top_policy_p95_latency_delta_pct": top_row.get(
            "llm_request_p95_latency_delta_pct_weighted_mean"
        ),
        "top_policy_thermal_debt_delta_c_s": top_row.get("thermal_debt_delta_c_s_weighted_mean"),
        "top_policy_joules_per_request_delta_pct": top_row.get(
            "joules_per_llm_request_delta_pct_weighted_mean"
        ),
    }


def _claim_rows(
    bundles: list[dict[str, Any]],
    *,
    robustness_reports: list[dict[str, Any]],
    min_score_delta: float,
    min_confidence: float,
) -> list[dict[str, Any]]:
    rows = [
        _bundle_integrity_claim(bundles),
        _production_safe_candidate_claim(bundles),
        _matrix_replication_claim(bundles),
        _current_vs_recommended_claim(
            bundles,
            min_score_delta=min_score_delta,
            min_confidence=min_confidence,
        ),
        _energy_recommendation_claim(bundles, min_confidence=min_confidence),
        _local_telemetry_claim(bundles),
        _external_serving_evidence_claim(bundles),
        _thermal_risk_exposure_claim(bundles),
        _breakthrough_guardrail_claim(bundles),
    ]
    if robustness_reports:
        rows.insert(8, _external_serving_robustness_claim(robustness_reports))
    return rows


def _bundle_integrity_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    required = {
        "candidate_configurations_parsed",
        "recommendations_generated",
        "source_inventory_present",
        "advisor_artifacts_written",
    }
    passed = 0
    total = len(bundles) * len(required)
    failing: list[str] = []
    for bundle in bundles:
        checks = _validation_statuses(bundle)
        for name in required:
            if checks.get(name) == "pass":
                passed += 1
            else:
                failing.append(f"{bundle.get('title')}: {name}={checks.get(name)}")
    status = "supported" if passed == total else "partial" if passed else "not_supported"
    return {
        "claim": "Evidence bundles are structurally complete and reproducible.",
        "status": status,
        "evidence": f"{passed}/{total} required validation checks passed.",
        "rationale": "; ".join(failing[:4]) if failing else "All required bundle checks passed.",
    }


def _production_safe_candidate_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    strict_bundles = [
        bundle for bundle in bundles if _advisor(bundle).get("risk_mode") != "balanced"
    ]
    if not strict_bundles:
        return {
            "claim": "Production-safe mode found at least one eligible configuration.",
            "status": "needs_evidence",
            "evidence": "No bundle used a strict risk mode.",
            "rationale": "Run with thermal-safe, slo-safe, or production-safe to test eligibility.",
        }
    eligible = [
        bundle
        for bundle in strict_bundles
        if _float_value(_advisor(bundle).get("eligible_count")) not in (None, 0.0)
    ]
    status = (
        "supported"
        if len(eligible) == len(strict_bundles)
        else "partial"
        if eligible
        else "not_supported"
    )
    return {
        "claim": "Strict risk-mode recommendations have eligible candidates.",
        "status": status,
        "evidence": f"{len(eligible)}/{len(strict_bundles)} strict bundles had eligible candidates.",
        "rationale": "Eligibility means the candidate was not blocked by configured SLO/thermal gates.",
    }


def _matrix_replication_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    matrix_summaries = _load_matrix_summaries_from_bundles(bundles)
    if not matrix_summaries:
        return {
            "claim": "Replicated matrix evidence supports a phase-aware thermal scheduling advantage.",
            "status": "needs_evidence",
            "evidence": "No readable matrix_summary.json was attached to an evidence bundle.",
            "rationale": "Run locality advisor matrix-bundle or evidence-suite with a replicated matrix config.",
        }

    supporting: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    total_comparisons = 0
    total_scenarios = 0
    for item in matrix_summaries:
        overall = item["overall"]
        scenario_count = int(_float_value(overall.get("scenario_count")) or 0)
        support_rate = _float_value(overall.get("support_rate"))
        support_low = _float_value(overall.get("support_rate_ci95_low"))
        hard_count = int(_float_value(overall.get("hard_baseline_comparison_count")) or 0)
        predictive_count = int(
            _float_value(overall.get("predictive_headroom_comparison_count")) or 0
        )
        comparison_count = max(hard_count, predictive_count, scenario_count)
        total_scenarios += scenario_count
        total_comparisons += comparison_count

        verdict = str(overall.get("verdict") or item["context"].get("verdict") or "")
        strong_support = (
            verdict == "supports"
            and comparison_count >= 10
            and (support_rate or 0.0) >= 0.60
            and (support_low or 0.0) >= 0.50
        )
        weak_support = verdict == "supports" or (support_rate is not None and support_rate >= 0.50)
        if strong_support:
            supporting.append(item)
        elif weak_support:
            partial.append(item)

    if supporting:
        best = max(
            supporting,
            key=lambda item: _float_value(item["overall"].get("support_rate")) or 0.0,
        )
        overall = best["overall"]
        return {
            "claim": "Replicated matrix evidence supports a phase-aware thermal scheduling advantage.",
            "status": "supported",
            "evidence": (
                f"{overall.get('support_count')}/{overall.get('scenario_count')} "
                f"scenarios supported, support rate "
                f"{_format_rate(overall.get('support_rate'))} "
                f"(95% CI lower {_format_rate(overall.get('support_rate_ci95_low'))}); "
                f"{total_comparisons} total matrix comparison(s) across "
                f"{len(matrix_summaries)} matrix bundle(s)."
            ),
            "rationale": str(overall.get("reason") or overall.get("evidence_strength_reason")),
        }

    if partial:
        best = max(
            partial,
            key=lambda item: _float_value(item["overall"].get("support_rate")) or 0.0,
        )
        overall = best["overall"]
        return {
            "claim": "Replicated matrix evidence supports a phase-aware thermal scheduling advantage.",
            "status": "partial",
            "evidence": (
                f"Best matrix signal: verdict={overall.get('verdict')}, "
                f"support rate {_format_rate(overall.get('support_rate'))} "
                f"(95% CI lower {_format_rate(overall.get('support_rate_ci95_low'))}) "
                f"over {overall.get('scenario_count')} scenario(s)."
            ),
            "rationale": "Evidence points in the right direction but is not yet replicated or confident enough.",
        }

    return {
        "claim": "Replicated matrix evidence supports a phase-aware thermal scheduling advantage.",
        "status": "not_supported",
        "evidence": (
            f"{len(matrix_summaries)} matrix summary file(s) were readable, "
            f"covering {total_scenarios} scenario(s), but none met support thresholds."
        ),
        "rationale": "Treat this as falsifying or inconclusive for the tested workload envelope.",
    }


def _load_matrix_summaries_from_bundles(
    bundles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for bundle in bundles:
        for context in _bundle_matrix_contexts(bundle):
            summary_path = context.get("matrix_summary")
            if not isinstance(summary_path, str) or not summary_path:
                continue
            path = _resolve_bundle_relative_path(bundle, summary_path)
            if path is None or not path.exists():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            overall = payload.get("overall")
            if not isinstance(overall, dict):
                continue
            summaries.append(
                {
                    "path": str(path),
                    "context": context,
                    "overall": overall,
                }
            )
    return summaries


def _bundle_matrix_contexts(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    context = bundle.get("matrix_context")
    if isinstance(context, dict):
        contexts.append(context)
    raw_contexts = bundle.get("matrix_contexts")
    if isinstance(raw_contexts, list):
        contexts.extend(item for item in raw_contexts if isinstance(item, dict))

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in contexts:
        key = str(item.get("matrix_summary") or id(item))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _resolve_bundle_relative_path(bundle: dict[str, Any], raw_path: str) -> Path | None:
    path = Path(raw_path)
    if path.exists():
        return path
    bundle_path = bundle.get("bundle_path")
    if isinstance(bundle_path, str):
        base = Path(bundle_path).parent
        candidate = base / path
        if candidate.exists():
            return candidate
        if not path.is_absolute():
            for parent in [base, *base.parents]:
                candidate = parent / path
                if candidate.exists():
                    return candidate
    return path if path.is_absolute() else None


def _format_rate(value: Any) -> str:
    number = _float_value(value)
    if number is None:
        return "n/a"
    return f"{number:.3f}"


def _format_interval(low: Any, high: Any) -> str:
    low_value = _float_value(low)
    high_value = _float_value(high)
    if low_value is None or high_value is None:
        return "n/a"
    return f"[{low_value:.3f}, {high_value:.3f}]"


def _current_vs_recommended_claim(
    bundles: list[dict[str, Any]],
    *,
    min_score_delta: float,
    min_confidence: float,
) -> dict[str, Any]:
    comparisons = [
        comparison
        for bundle in bundles
        for comparison in _dict_list(_advisor(bundle).get("current_vs_recommended"))
    ]
    if not comparisons:
        return {
            "claim": "A recommended configuration improves over the declared current policy.",
            "status": "needs_evidence",
            "evidence": "No current-vs-recommended comparisons were available.",
            "rationale": "Pass --current-policy or include an inferable current/baseline label.",
        }
    winners = [
        comparison
        for comparison in comparisons
        if bool(comparison.get("recommended_eligible"))
        and (_float_value(comparison.get("score_delta")) or 0.0) >= min_score_delta
        and (_float_value(comparison.get("confidence")) or 0.0) >= min_confidence
    ]
    if winners:
        best = max(
            winners,
            key=lambda item: _float_value(item.get("score_delta")) or 0.0,
        )
        return {
            "claim": "A recommended configuration improves over the declared current policy.",
            "status": "supported",
            "evidence": (
                f"Best eligible comparison: {best.get('current_policy')} -> "
                f"{best.get('recommended_policy')} on {best.get('workload_label')} "
                f"({best.get('score_delta'):+.1f} score points, confidence "
                f"{best.get('confidence'):.3f})."
            ),
            "rationale": str(best.get("rationale")),
        }
    status = "not_supported" if comparisons else "needs_evidence"
    return {
        "claim": "A recommended configuration improves over the declared current policy.",
        "status": status,
        "evidence": (
            f"{len(comparisons)} comparisons existed, but none cleared "
            f"+{min_score_delta:.1f} score and {min_confidence:.2f} confidence."
        ),
        "rationale": "This may mean the current policy is already best for the tested workload or evidence is too weak.",
    }


def _energy_recommendation_claim(
    bundles: list[dict[str, Any]],
    *,
    min_confidence: float,
) -> dict[str, Any]:
    energy_recommendations = [
        recommendation
        for bundle in bundles
        for recommendation in _dict_list(_advisor(bundle).get("recommendations"))
        if recommendation.get("recommendation_type") == "best_energy_per_token"
    ]
    if not energy_recommendations:
        return {
            "claim": "The advisor identifies an energy-sensitive configuration.",
            "status": "needs_evidence",
            "evidence": "No best_energy_per_token recommendation was generated.",
            "rationale": "Include joules/token or facility joules/token metrics.",
        }
    confident = [
        recommendation
        for recommendation in energy_recommendations
        if (_float_value(recommendation.get("confidence")) or 0.0) >= min_confidence
    ]
    pool = confident or energy_recommendations
    selected = min(
        pool,
        key=lambda item: _recommendation_delta_value(item) or math.inf,
    )
    selected_delta = _recommendation_delta_value(selected)
    status = (
        "supported"
        if confident and selected_delta is not None and selected_delta < 0
        else "partial"
    )
    return {
        "claim": "The advisor identifies an energy-sensitive configuration.",
        "status": status,
        "evidence": (
            f"{selected.get('target')} via {selected.get('expected_delta')} "
            f"at confidence {selected.get('confidence'):.3f}."
        ),
        "rationale": str(selected.get("rationale")),
    }


def _local_telemetry_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    telemetry_bundles = [
        bundle for bundle in bundles if isinstance(_advisor(bundle).get("telemetry_context"), dict)
    ]
    if not telemetry_bundles:
        return {
            "claim": "At least one evidence bundle is grounded in local GPU telemetry.",
            "status": "needs_evidence",
            "evidence": "No bundle had telemetry_context.",
            "rationale": "Run locality advisor local-bundle or pass --telemetry-db.",
        }
    gpu_names = sorted(
        {
            str(name)
            for bundle in telemetry_bundles
            for name in (_advisor(bundle).get("telemetry_context") or {}).get("gpu_names", [])
        }
    )
    return {
        "claim": "At least one evidence bundle is grounded in local GPU telemetry.",
        "status": "supported",
        "evidence": f"{len(telemetry_bundles)} bundle(s), GPUs: {', '.join(gpu_names) or 'unknown'}.",
        "rationale": "Telemetry context attaches observed temperature, power, throttle, and GPU identity facts.",
    }


def _external_serving_evidence_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    external_bundles = [
        bundle for bundle in bundles if _bundle_has_external_serving_evidence(bundle)
    ]
    if not external_bundles:
        return {
            "claim": "The evidence includes controlled external-serving prefill/decode runs.",
            "status": "needs_evidence",
            "evidence": "No evidence bundle included external-serving comparison candidates.",
            "rationale": "Run a controlled external-serving comparison and bundle its comparison.json.",
        }

    candidate_count = 0
    best_comparison: dict[str, Any] | None = None
    for bundle in external_bundles:
        source_counts = _advisor(bundle).get("source_type_counts")
        if isinstance(source_counts, dict):
            candidate_count += int(
                _float_value(source_counts.get("external_serving_comparison")) or 0
            )
        else:
            candidate_count += sum(
                1
                for candidate in _dict_list(_advisor(bundle).get("top_candidates"))
                if candidate.get("source_type") == "external_serving_comparison"
            )
        for comparison in _dict_list(_advisor(bundle).get("current_vs_recommended")):
            score_delta = _float_value(comparison.get("score_delta")) or 0.0
            if best_comparison is None or score_delta > (
                _float_value(best_comparison.get("score_delta")) or 0.0
            ):
                best_comparison = comparison

    if best_comparison is not None:
        evidence = (
            f"{len(external_bundles)} bundle(s), {candidate_count} candidate run(s); "
            f"best comparison {best_comparison.get('current_policy')} -> "
            f"{best_comparison.get('recommended_policy')} on "
            f"{best_comparison.get('workload_label')} "
            f"({best_comparison.get('score_delta'):+.1f} score points)."
        )
    else:
        evidence = f"{len(external_bundles)} bundle(s), {candidate_count} candidate run(s)."
    return {
        "claim": "The evidence includes controlled external-serving prefill/decode runs.",
        "status": "supported",
        "evidence": evidence,
        "rationale": (
            "External-serving comparison evidence includes request-level latency, "
            "throughput, thermal debt, and energy/request estimates from local runs."
        ),
    }


def _bundle_has_external_serving_evidence(bundle: dict[str, Any]) -> bool:
    source_counts = _advisor(bundle).get("source_type_counts")
    if (
        isinstance(source_counts, dict)
        and (_float_value(source_counts.get("external_serving_comparison")) or 0.0) > 0
    ):
        return True
    if any(
        candidate.get("source_type") == "external_serving_comparison"
        for candidate in _dict_list(_advisor(bundle).get("top_candidates"))
    ):
        return True
    for inventory in _dict_list(bundle.get("source_inventory")):
        if inventory.get("kind") == "external_serving_comparison":
            return True
        discovered = inventory.get("discovered_supported_files")
        if isinstance(discovered, list) and "comparison.json" in discovered:
            return True
    return False


def _external_serving_robustness_claim(
    robustness_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    rows = [row for report in robustness_reports for row in _dict_list(report.get("summary"))]
    if not rows:
        return {
            "claim": "Repeated external-serving comparisons show a request-level thermal-scheduling signal.",
            "status": "needs_evidence",
            "evidence": "Robustness reports were supplied, but no summary rows were present.",
            "rationale": "Run locality summarize-comparisons over two or more comparison reports.",
        }

    repeated_rows = [row for row in rows if (_float_value(row.get("report_count")) or 0.0) >= 2]
    support_rows = [row for row in repeated_rows if _serving_robustness_supports_signal(row)]
    if support_rows:
        best = max(
            support_rows,
            key=_serving_robustness_rank_key,
        )
        request_delta = _float_value(best.get("llm_requests_per_sec_delta_pct_weighted_mean"))
        debt_delta = _float_value(best.get("thermal_debt_delta_c_s_weighted_mean"))
        temp_delta = _float_value(best.get("max_temp_delta_c_mean"))
        assert request_delta is not None
        assert debt_delta is not None
        assert temp_delta is not None
        return {
            "claim": "Repeated external-serving comparisons show a request-level thermal-scheduling signal.",
            "status": "supported",
            "evidence": (
                f"{best.get('label')} appeared in {best.get('report_count')} report(s): "
                f"request throughput {request_delta:+.3f}% vs reference, "
                f"thermal debt {debt_delta:+.3f} C*s, "
                f"max temperature {temp_delta:+.3f} C; "
                f"throughput-positive reports "
                f"{_serving_robustness_count_text(best, 'llm_throughput_positive_report_count', 'llm_requests_per_sec_report_count')}."
            ),
            "rationale": (
                "This supports a bounded repeated local-serving signal: thermal-aware "
                "scheduling can preserve or improve request throughput with "
                "report-level sign consistency while lowering thermal exposure. "
                "Latency may still trade off and must be reported."
            ),
        }

    best = _select_available_serving_robustness(repeated_rows) or max(
        repeated_rows or rows,
        key=_serving_robustness_rank_key,
    )
    return {
        "claim": "Repeated external-serving comparisons show a request-level thermal-scheduling signal.",
        "status": "partial",
        "evidence": (
            f"Best available repeated row was {best.get('label')} across "
            f"{best.get('report_count')} report(s), with request throughput "
            f"{_format_pct(best.get('llm_requests_per_sec_delta_pct_weighted_mean'))} "
            f"and thermal debt "
            f"{_format_rate(best.get('thermal_debt_delta_c_s_weighted_mean'))} "
            "C*s vs reference; "
            f"throughput-positive reports "
            f"{_serving_robustness_count_text(best, 'llm_throughput_positive_report_count', 'llm_requests_per_sec_report_count')}."
        ),
        "rationale": (
            "The supplied robustness reports did not clear request-throughput, "
            "thermal-debt, max-temperature, and report-level sign-consistency "
            "support gates simultaneously."
        ),
    }


def _thermal_risk_exposure_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    avoid_recommendations = [
        recommendation
        for bundle in bundles
        for recommendation in _dict_list(_advisor(bundle).get("recommendations"))
        if recommendation.get("recommendation_type") == "avoid_config"
    ]
    strict_count = sum(1 for bundle in bundles if _advisor(bundle).get("risk_mode") != "balanced")
    if avoid_recommendations:
        return {
            "claim": "The evidence exposes configurations to avoid because of risk or poor score.",
            "status": "supported",
            "evidence": f"{len(avoid_recommendations)} avoid_config recommendation(s) generated.",
            "rationale": str(avoid_recommendations[0].get("rationale")),
        }
    if strict_count:
        return {
            "claim": "The evidence exposes configurations to avoid because of risk or poor score.",
            "status": "partial",
            "evidence": f"{strict_count} strict bundle(s), but no avoid_config recommendations.",
            "rationale": "The tested candidates may all be eligible or the workload may be too small to expose risk.",
        }
    return {
        "claim": "The evidence exposes configurations to avoid because of risk or poor score.",
        "status": "needs_evidence",
        "evidence": "No strict bundle or avoid_config recommendation.",
        "rationale": "Use production-safe risk mode and a stressor workload.",
    }


def _breakthrough_guardrail_claim(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    supported_winners = [
        comparison
        for bundle in bundles
        for comparison in _dict_list(_advisor(bundle).get("current_vs_recommended"))
        if bool(comparison.get("recommended_eligible"))
        and (_float_value(comparison.get("score_delta")) or 0.0) > 0.0
    ]
    matrix_verdicts = [
        str(context.get("verdict"))
        for bundle in bundles
        for context in _bundle_matrix_contexts(bundle)
    ]
    if supported_winners and any(verdict == "supports" for verdict in matrix_verdicts):
        status = "partial"
        evidence = "At least one positive comparison and a supporting matrix verdict exist."
        rationale = "Still require broader replication before using breakthrough language."
    else:
        status = "not_supported"
        evidence = (
            "Current bundles do not jointly prove a broad breakthrough-level throughput claim."
        )
        rationale = "Use this report to make bounded claims about tested configs, not a general breakthrough claim."
    return {
        "claim": "The evidence proves a broad breakthrough-level throughput result.",
        "status": status,
        "evidence": evidence,
        "rationale": rationale,
    }


def _recommendation_delta_value(recommendation: dict[str, Any]) -> float | None:
    text = str(recommendation.get("expected_delta") or "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if match is None:
        return None
    return _float_value(match.group(0))


def _claim_cautions(bundles: list[dict[str, Any]]) -> list[str]:
    cautions = [
        "Claims are bounded to the provided evidence bundles and their workload labels.",
        "Advisor scores are normalized within workload groups and should not be treated as universal performance numbers.",
    ]
    if any(not isinstance(_advisor(bundle).get("telemetry_context"), dict) for bundle in bundles):
        cautions.append("Some bundles lack local hardware telemetry context.")
    if any(
        _validation_statuses(bundle).get("candidate_metric_confidence") == "warn"
        for bundle in bundles
    ):
        cautions.append("Some candidates have missing metrics that reduce confidence.")
    if not any(_bundle_matrix_contexts(bundle) for bundle in bundles):
        cautions.append(
            "No matrix bundle was included; replication across simulator scenarios is not represented."
        )
    return cautions


def _write_claim_report_json(out_dir: Path, report: dict[str, Any]) -> None:
    (out_dir / "claim_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_claim_report_markdown(out_dir: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# {report['title']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Generated UTC | {report['generated_at_utc']} |",
        f"| Evidence bundles | {report['bundle_count']} |",
        f"| Robustness reports | {report.get('robustness_report_count', 0)} |",
        "",
        "## Claim Summary",
        "",
        "| Claim | Status | Evidence | Rationale |",
        "|---|---:|---|---|",
    ]
    for claim in report["claims"]:
        lines.append("| {claim} | {status} | {evidence} | {rationale} |".format(**claim))

    lines.extend(
        [
            "",
            "## Evidence Bundles",
            "",
            "| Bundle | Candidates | Eligible | Risk mode | Context | GPU |",
            "|---|---:|---:|---|---|---|",
        ]
    )
    for bundle in report["bundle_summaries"]:
        context = (
            ", ".join(
                label
                for label, present in [
                    ("matrix", bundle["has_matrix_context"]),
                    ("local", bundle["has_local_context"]),
                    ("telemetry", bundle["has_telemetry_context"]),
                ]
                if present
            )
            or "advisor"
        )
        gpu_names = ", ".join(bundle.get("gpu_names") or []) or "n/a"
        lines.append(
            "| {title} | {candidate_count} | {eligible_count} | {risk_mode} | "
            "{context} | {gpu_names} |".format(
                title=bundle["title"],
                candidate_count=bundle["candidate_count"],
                eligible_count=bundle["eligible_count"],
                risk_mode=bundle["risk_mode"],
                context=context,
                gpu_names=gpu_names,
            )
        )

    robustness_summaries = _dict_list(report.get("robustness_summaries"))
    if robustness_summaries:
        lines.extend(
            [
                "",
                "## Robustness Reports",
                "",
                "| Report | Comparisons | Top policy | Reports | Req/s delta % | p95 delta % | Debt delta C*s | J/request delta % |",
                "|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for robustness in robustness_summaries:
            lines.append(
                "| {path} | {comparison_count} | {top_policy} | "
                "{top_policy_report_count} | {req_delta} | {p95_delta} | "
                "{debt_delta} | {energy_delta} |".format(
                    **robustness,
                    req_delta=_format_rate(
                        robustness.get("top_policy_llm_requests_per_sec_delta_pct")
                    ),
                    p95_delta=_format_rate(robustness.get("top_policy_p95_latency_delta_pct")),
                    debt_delta=_format_rate(robustness.get("top_policy_thermal_debt_delta_c_s")),
                    energy_delta=_format_rate(
                        robustness.get("top_policy_joules_per_request_delta_pct")
                    ),
                )
            )

    lines.extend(["", "## Cautions", ""])
    for caution in report["cautions"]:
        lines.append(f"- {caution}")

    (out_dir / "claim_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_claim_report(path: Path) -> dict[str, Any]:
    report_path = path / "claim_report.json" if path.is_dir() else path
    if not report_path.exists():
        raise FileNotFoundError(f"Claim report does not exist: {report_path}")
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Claim report is not valid JSON: {report_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Claim report must be a JSON object: {report_path}")
    payload.setdefault("claim_report_path", str(report_path))
    return payload


def _bundle_paths_from_claim_report(claim_report: dict[str, Any]) -> list[Path]:
    raw_config = claim_report.get("config")
    if not isinstance(raw_config, dict):
        return []
    raw_bundles = raw_config.get("bundles")
    if not isinstance(raw_bundles, list):
        return []
    return [Path(str(path)) for path in raw_bundles if path]


def _build_advisor_dossier_summary(
    *,
    config: AdvisorDossierConfig,
    claim_report: dict[str, Any],
    bundles: list[dict[str, Any]],
    bundle_paths: list[Path],
) -> dict[str, Any]:
    claims = _dict_list(claim_report.get("claims"))
    claim_status_counts = _claim_status_counts(claims)
    matrix_evidence = _dossier_matrix_evidence(bundles)
    local_telemetry = _dossier_local_telemetry(bundles)
    bundle_summaries = [_claim_bundle_summary(bundle) for bundle in bundles]
    artifact_manifest = _dossier_artifact_manifest(
        claim_report=claim_report,
        bundles=bundles,
        out_dir=config.out_dir,
    )
    reproduction_commands = _dossier_reproduction_commands(
        config=config,
        claim_report=claim_report,
        bundle_paths=bundle_paths,
    )
    return {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "dossier_verdict": _dossier_verdict(claims),
        "claim_report": {
            "title": claim_report.get("title"),
            "path": claim_report.get("claim_report_path"),
            "generated_at_utc": claim_report.get("generated_at_utc"),
            "bundle_count": claim_report.get("bundle_count"),
            "robustness_report_count": claim_report.get("robustness_report_count", 0),
            "claim_status_counts": claim_status_counts,
            "claims": claims,
            "robustness_summaries": claim_report.get("robustness_summaries", []),
            "cautions": claim_report.get("cautions", []),
        },
        "bundle_summaries": bundle_summaries,
        "matrix_evidence": matrix_evidence,
        "local_telemetry": local_telemetry,
        "recommendation_highlights": _dossier_recommendation_highlights(bundles),
        "artifact_manifest": artifact_manifest,
        "reproduction_commands": reproduction_commands,
    }


def _claim_status_counts(claims: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for claim in claims:
        status = str(claim.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _dossier_verdict(claims: list[dict[str, Any]]) -> str:
    by_claim = {str(claim.get("claim")): str(claim.get("status")) for claim in claims}
    if (
        by_claim.get("The evidence proves a broad breakthrough-level throughput result.")
        == "supported"
    ):
        return "breakthrough-claim-supported"
    replicated_status = by_claim.get(
        "Replicated matrix evidence supports a phase-aware thermal scheduling advantage."
    )
    current_status = by_claim.get(
        "A recommended configuration improves over the declared current policy."
    )
    if replicated_status == "supported" and current_status == "supported":
        return "bounded-evidence-ready"
    if "supported" in by_claim.values():
        return "partial-evidence"
    return "needs-evidence"


def _dossier_matrix_evidence(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _load_matrix_summaries_from_bundles(bundles):
        context = item["context"]
        overall = item["overall"]
        rows.append(
            {
                "path": item["path"],
                "matrix_report_dir": context.get("matrix_report_dir"),
                "scenario_mode": context.get("scenario_mode"),
                "policies": context.get("policies", []),
                "run_count": context.get("run_count"),
                "verdict": overall.get("verdict") or context.get("verdict"),
                "scenario_count": overall.get("scenario_count") or context.get("scenario_count"),
                "support_count": overall.get("support_count"),
                "support_rate": overall.get("support_rate"),
                "support_rate_ci95_low": overall.get("support_rate_ci95_low"),
                "support_rate_ci95_high": overall.get("support_rate_ci95_high"),
                "hard_baseline_win_rate": overall.get("hard_baseline_win_rate"),
                "predictive_headroom_win_rate": overall.get("predictive_headroom_win_rate"),
                "reason": overall.get("reason") or overall.get("evidence_strength_reason"),
            }
        )
    return rows


def _dossier_local_telemetry(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        advisor = _advisor(bundle)
        telemetry = advisor.get("telemetry_context")
        raw_local_context = bundle.get("local_context")
        local_context: dict[str, Any] = (
            raw_local_context if isinstance(raw_local_context, dict) else {}
        )
        if not isinstance(telemetry, dict) and not local_context:
            continue
        rows.append(
            {
                "bundle": bundle.get("title"),
                "gpu_names": (
                    telemetry.get("gpu_names", []) if isinstance(telemetry, dict) else []
                ),
                "telemetry_sample_count": (
                    telemetry.get("sample_count") if isinstance(telemetry, dict) else None
                ),
                "provider_used": local_context.get("provider_used"),
                "gpu_sample_count": local_context.get("gpu_sample_count"),
                "telemetry_db": local_context.get("telemetry_db"),
                "telemetry_run_id": local_context.get("telemetry_run_id"),
            }
        )
    return rows


def _dossier_recommendation_highlights(
    bundles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        title = bundle.get("title")
        advisor = _advisor(bundle)
        for comparison in _dict_list(advisor.get("current_vs_recommended")):
            score_delta = _float_value(comparison.get("score_delta"))
            if not bool(comparison.get("recommended_eligible")) or score_delta is None:
                continue
            rows.append(
                {
                    "kind": "current_vs_recommended",
                    "bundle": title,
                    "target": comparison.get("recommended_candidate"),
                    "action": (
                        f"{comparison.get('current_policy')} -> "
                        f"{comparison.get('recommended_policy')}"
                    ),
                    "workload": comparison.get("workload_label"),
                    "score_delta": score_delta,
                    "confidence": comparison.get("confidence"),
                    "rationale": comparison.get("rationale"),
                }
            )
        for recommendation in _dict_list(advisor.get("recommendations")):
            if recommendation.get("recommendation_type") not in {
                "best_overall",
                "best_energy_per_token",
                "best_low_risk_thermal",
            }:
                continue
            rows.append(
                {
                    "kind": recommendation.get("recommendation_type"),
                    "bundle": title,
                    "target": recommendation.get("target"),
                    "action": recommendation.get("suggested_action"),
                    "expected_delta": recommendation.get("expected_delta"),
                    "confidence": recommendation.get("confidence"),
                    "rationale": recommendation.get("rationale"),
                }
            )
    return sorted(
        rows,
        key=lambda row: (
            0 if row.get("kind") == "current_vs_recommended" else 1,
            -(_float_value(row.get("score_delta")) or 0.0),
            -(_float_value(row.get("confidence")) or 0.0),
        ),
    )[:12]


def _dossier_artifact_manifest(
    *,
    claim_report: dict[str, Any],
    bundles: list[dict[str, Any]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add_artifact(kind: str, path: str, source: str) -> None:
        key = (kind, path, source)
        if key in seen:
            return
        seen.add(key)
        artifacts.append({"kind": kind, "path": path, "source": source})

    add_artifact("dossier_json", str(out_dir / "dossier_summary.json"), "generated")
    add_artifact("dossier_md", str(out_dir / "dossier.md"), "generated")
    claim_report_path = claim_report.get("claim_report_path")
    if claim_report_path:
        report_path = Path(str(claim_report_path))
        add_artifact("claim_report_json", str(report_path), "claim_report")
        md_path = report_path.with_suffix(".md")
        if md_path.exists():
            add_artifact("claim_report_md", str(md_path), "claim_report")
    for robustness in _dict_list(claim_report.get("robustness_summaries")):
        path = robustness.get("path")
        if not path:
            continue
        report_path = Path(str(path))
        add_artifact("robustness_report_json", str(report_path), "claim_report")
        md_path = report_path.with_suffix(".md")
        if md_path.exists():
            add_artifact("robustness_report_md", str(md_path), "claim_report")
    for bundle in bundles:
        source = str(bundle.get("title"))
        for name, path in (bundle.get("artifact_paths") or {}).items():
            add_artifact(str(name), str(path), source)
        bundle_path = bundle.get("bundle_path")
        if bundle_path:
            add_artifact("evidence_bundle_json", str(bundle_path), source)
    return artifacts


def _dossier_reproduction_commands(
    *,
    config: AdvisorDossierConfig,
    claim_report: dict[str, Any],
    bundle_paths: list[Path],
) -> list[str]:
    raw_report_config = claim_report.get("config")
    report_config = raw_report_config if isinstance(raw_report_config, dict) else {}
    claim_out = report_config.get("out_dir")
    claim_title = report_config.get("title") or claim_report.get("title")
    bundle_args = " ".join(f"--bundle {_quote_cmd_arg(str(path))}" for path in bundle_paths)
    raw_robustness_reports = report_config.get("robustness_reports")
    robustness_paths = (
        [Path(str(path)) for path in raw_robustness_reports if path]
        if isinstance(raw_robustness_reports, list)
        else []
    )
    robustness_args = " ".join(
        f"--robustness-report {_quote_cmd_arg(str(path))}" for path in robustness_paths
    )
    commands = []
    if bundle_args and claim_out:
        commands.append(
            "locality advisor claim-report "
            f"{bundle_args} {robustness_args} --title {_quote_cmd_arg(str(claim_title))} "
            f"--out {_quote_cmd_arg(str(claim_out))}"
        )
    commands.append(
        "locality advisor dossier "
        f"--claim-report {_quote_cmd_arg(str(config.claim_report))} "
        f"{bundle_args} --title {_quote_cmd_arg(config.title)} "
        f"--out {_quote_cmd_arg(str(config.out_dir))}"
    )
    return commands


def _quote_cmd_arg(value: str) -> str:
    if not value:
        return '""'
    if any(char.isspace() for char in value):
        return f'"{value}"'
    return value


def _write_dossier_json(out_dir: Path, dossier: dict[str, Any]) -> None:
    (out_dir / "dossier_summary.json").write_text(
        json.dumps(dossier, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_dossier_markdown(out_dir: Path, dossier: dict[str, Any]) -> None:
    claim_report = dossier["claim_report"]
    counts = claim_report["claim_status_counts"]
    lines = [
        f"# {dossier['title']}",
        "",
        "## Bottom Line",
        "",
        f"- Dossier verdict: `{dossier['dossier_verdict']}`",
        f"- Claim report: `{claim_report.get('path')}`",
        f"- Evidence bundles: {claim_report.get('bundle_count')}",
        f"- Claim status counts: {', '.join(f'{k}={v}' for k, v in sorted(counts.items()))}",
        "",
        "## Claim Ledger",
        "",
        "| Claim | Status | Evidence |",
        "|---|---:|---|",
    ]
    for claim in claim_report["claims"]:
        lines.append("| {claim} | {status} | {evidence} |".format(**claim))

    lines.extend(
        [
            "",
            "## Matrix Evidence",
            "",
            "| Matrix | Verdict | Scenarios | Support rate | CI low | Policies |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    if dossier["matrix_evidence"]:
        for row in dossier["matrix_evidence"]:
            lines.append(
                "| {path} | {verdict} | {scenario_count} | {support_rate} | "
                "{support_rate_ci95_low} | {policies} |".format(
                    path=f"`{row.get('path')}`",
                    verdict=row.get("verdict"),
                    scenario_count=row.get("scenario_count"),
                    support_rate=_format_optional(row.get("support_rate")),
                    support_rate_ci95_low=_format_optional(row.get("support_rate_ci95_low")),
                    policies=", ".join(str(policy) for policy in row.get("policies", [])),
                )
            )
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a |")

    lines.extend(
        [
            "",
            "## Recommendation Highlights",
            "",
            "| Kind | Bundle | Action | Target | Delta | Confidence |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in dossier["recommendation_highlights"]:
        delta = row.get("score_delta")
        if delta is None:
            delta = row.get("expected_delta")
        lines.append(
            "| {kind} | {bundle} | {action} | `{target}` | {delta} | {confidence} |".format(
                kind=row.get("kind"),
                bundle=row.get("bundle"),
                action=row.get("action"),
                target=row.get("target"),
                delta=_format_optional(delta) if _float_value(delta) is not None else delta,
                confidence=_format_optional(row.get("confidence")),
            )
        )

    lines.extend(
        [
            "",
            "## Evidence Bundles",
            "",
            "| Bundle | Candidates | Eligible | Risk mode | Matrix | Telemetry |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    for bundle in dossier["bundle_summaries"]:
        lines.append(
            "| {title} | {candidate_count} | {eligible_count} | {risk_mode} | "
            "{matrix} | {telemetry} |".format(
                title=bundle.get("title"),
                candidate_count=bundle.get("candidate_count"),
                eligible_count=bundle.get("eligible_count"),
                risk_mode=bundle.get("risk_mode"),
                matrix=bundle.get("has_matrix_context"),
                telemetry=bundle.get("has_telemetry_context"),
            )
        )

    lines.extend(["", "## Local Telemetry", ""])
    if dossier["local_telemetry"]:
        lines.extend(
            [
                "| Bundle | GPU | Provider | Samples | Telemetry DB |",
                "|---|---|---|---:|---|",
            ]
        )
        for row in dossier["local_telemetry"]:
            gpu = ", ".join(row.get("gpu_names") or []) or "unknown"
            samples = row.get("gpu_sample_count") or row.get("telemetry_sample_count")
            lines.append(
                "| {bundle} | {gpu} | {provider} | {samples} | `{db}` |".format(
                    bundle=row.get("bundle"),
                    gpu=gpu,
                    provider=row.get("provider_used") or "n/a",
                    samples=samples or "n/a",
                    db=row.get("telemetry_db") or "n/a",
                )
            )
    else:
        lines.append("No local telemetry evidence was included.")

    lines.extend(["", "## Reproduction", ""])
    for command in dossier["reproduction_commands"]:
        lines.extend(["```powershell", command, "```", ""])

    lines.extend(
        [
            "## Artifact Manifest",
            "",
            "| Kind | Source | Path |",
            "|---|---|---|",
        ]
    )
    for artifact in dossier["artifact_manifest"]:
        lines.append("| {kind} | {source} | `{path}` |".format(**artifact))

    lines.extend(["", "## Cautions", ""])
    for caution in claim_report.get("cautions", []):
        lines.append(f"- {caution}")

    (out_dir / "dossier.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_dossier_summary(path: Path) -> dict[str, Any]:
    dossier_path = path / "dossier_summary.json" if path.is_dir() else path
    if not dossier_path.exists():
        raise FileNotFoundError(f"Dossier summary does not exist: {dossier_path}")
    try:
        payload = json.loads(dossier_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dossier summary is not valid JSON: {dossier_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Dossier summary must be a JSON object: {dossier_path}")
    payload.setdefault("dossier_path", str(dossier_path))
    return payload


def _build_dossier_verification_summary(
    *,
    config: AdvisorDossierVerificationConfig,
    dossier: dict[str, Any],
) -> dict[str, Any]:
    artifact_checks = _verify_dossier_artifacts(dossier)
    matrix_checks = _verify_dossier_matrix_evidence(dossier)
    telemetry_checks = _verify_dossier_local_telemetry(dossier)
    consistency_checks = _verify_dossier_consistency(dossier)
    checks = [
        *artifact_checks,
        *matrix_checks,
        *telemetry_checks,
        *consistency_checks,
    ]
    status_counts: dict[str, int] = {}
    for check in checks:
        status = str(check.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    overall_status = (
        "fail" if status_counts.get("fail") else "warn" if status_counts.get("warn") else "pass"
    )
    return {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "dossier": {
            "title": dossier.get("title"),
            "path": dossier.get("dossier_path"),
            "verdict": dossier.get("dossier_verdict"),
            "generated_at_utc": dossier.get("generated_at_utc"),
        },
        "overall_status": overall_status,
        "status_counts": status_counts,
        "checks": checks,
    }


def _verify_dossier_artifacts(dossier: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    artifacts = _dict_list(dossier.get("artifact_manifest"))
    if not artifacts:
        return [
            {
                "name": "artifact_manifest_present",
                "status": "fail",
                "target": None,
                "evidence": "No artifact_manifest entries found.",
                "rationale": "A dossier must enumerate the files that support its claims.",
            }
        ]
    for artifact in artifacts:
        raw_path = str(artifact.get("path") or "")
        resolved = _resolve_dossier_path(dossier, raw_path)
        exists = resolved.exists()
        check = {
            "name": "artifact_exists_and_hashed",
            "status": "pass" if exists else "fail",
            "kind": artifact.get("kind"),
            "source": artifact.get("source"),
            "target": raw_path,
            "resolved_path": str(resolved),
            "exists": exists,
            "size_bytes": resolved.stat().st_size if exists and resolved.is_file() else None,
            "sha256": _sha256_file(resolved) if exists and resolved.is_file() else None,
            "evidence": (
                "Artifact exists and hash was computed."
                if exists and resolved.is_file()
                else "Artifact is missing or is not a file."
            ),
            "rationale": "All manifest files must be present for a reproducible evidence packet.",
        }
        checks.append(check)
    return checks


def _verify_dossier_matrix_evidence(dossier: dict[str, Any]) -> list[dict[str, Any]]:
    matrix_rows = _dict_list(dossier.get("matrix_evidence"))
    if not matrix_rows:
        return [
            {
                "name": "matrix_evidence_present",
                "status": "warn",
                "target": None,
                "evidence": "No matrix_evidence entries found.",
                "rationale": "Matrix replication evidence is needed for phase-aware support claims.",
            }
        ]
    checks: list[dict[str, Any]] = []
    for row in matrix_rows:
        raw_path = str(row.get("path") or "")
        resolved = _resolve_dossier_path(dossier, raw_path)
        support_rate = _float_value(row.get("support_rate"))
        support_low = _float_value(row.get("support_rate_ci95_low"))
        scenario_count = _float_value(row.get("scenario_count"))
        verdict = str(row.get("verdict") or "")
        supported = (
            verdict == "supports"
            and (scenario_count or 0.0) >= 10
            and (support_rate or 0.0) >= 0.60
            and (support_low or 0.0) >= 0.50
        )
        checks.append(
            {
                "name": "matrix_replication_threshold",
                "status": "pass" if supported else "warn",
                "target": raw_path,
                "resolved_path": str(resolved),
                "exists": resolved.exists(),
                "sha256": _sha256_file(resolved)
                if resolved.exists() and resolved.is_file()
                else None,
                "evidence": (
                    f"verdict={verdict}, scenarios={scenario_count}, "
                    f"support_rate={_format_optional(support_rate)}, "
                    f"ci_low={_format_optional(support_low)}"
                ),
                "rationale": "Replicated matrix claims require enough scenarios and a nontrivial lower CI bound.",
            }
        )
    return checks


def _verify_dossier_local_telemetry(dossier: dict[str, Any]) -> list[dict[str, Any]]:
    telemetry_rows = _dict_list(dossier.get("local_telemetry"))
    if not telemetry_rows:
        return [
            {
                "name": "local_telemetry_present",
                "status": "warn",
                "target": None,
                "evidence": "No local telemetry rows found.",
                "rationale": "Local hardware evidence improves deployment confidence.",
            }
        ]
    checks: list[dict[str, Any]] = []
    for row in telemetry_rows:
        raw_path = str(row.get("telemetry_db") or "")
        resolved = _resolve_dossier_path(dossier, raw_path)
        sample_count = _float_value(row.get("gpu_sample_count")) or _float_value(
            row.get("telemetry_sample_count")
        )
        passed = resolved.exists() and (sample_count or 0.0) > 0
        checks.append(
            {
                "name": "local_telemetry_db_present",
                "status": "pass" if passed else "warn",
                "target": raw_path,
                "resolved_path": str(resolved),
                "exists": resolved.exists(),
                "sha256": _sha256_file(resolved)
                if resolved.exists() and resolved.is_file()
                else None,
                "evidence": (
                    f"gpu={', '.join(row.get('gpu_names') or []) or 'unknown'}, "
                    f"samples={sample_count}, provider={row.get('provider_used')}"
                ),
                "rationale": "Telemetry DB should be present and contain at least one GPU sample.",
            }
        )
    return checks


def _verify_dossier_consistency(dossier: dict[str, Any]) -> list[dict[str, Any]]:
    claim_report = dossier.get("claim_report")
    claim_report = claim_report if isinstance(claim_report, dict) else {}
    claims = _dict_list(claim_report.get("claims"))
    status_counts = _claim_status_counts(claims)
    declared_counts = claim_report.get("claim_status_counts")
    declared_counts = declared_counts if isinstance(declared_counts, dict) else {}
    by_claim = {str(claim.get("claim")): str(claim.get("status")) for claim in claims}
    replicated = by_claim.get(
        "Replicated matrix evidence supports a phase-aware thermal scheduling advantage."
    )
    current = by_claim.get("A recommended configuration improves over the declared current policy.")
    broad = by_claim.get("The evidence proves a broad breakthrough-level throughput result.")
    verdict = str(dossier.get("dossier_verdict") or "")
    verdict_consistent = (
        (
            verdict == "bounded-evidence-ready"
            and replicated == "supported"
            and current == "supported"
        )
        or (verdict == "breakthrough-claim-supported" and broad == "supported")
        or verdict in {"partial-evidence", "needs-evidence"}
    )
    broad_guardrail_ok = broad != "supported" or verdict == "breakthrough-claim-supported"
    return [
        {
            "name": "claim_status_counts_match",
            "status": "pass" if status_counts == declared_counts else "fail",
            "target": claim_report.get("path"),
            "evidence": f"computed={status_counts}, declared={declared_counts}",
            "rationale": "The dossier claim ledger must match its status summary.",
        },
        {
            "name": "dossier_verdict_matches_claims",
            "status": "pass" if verdict_consistent else "fail",
            "target": verdict,
            "evidence": (
                f"verdict={verdict}, replicated={replicated}, "
                f"current_vs_recommended={current}, breakthrough={broad}"
            ),
            "rationale": "The bottom-line verdict must be derivable from the claim ledger.",
        },
        {
            "name": "breakthrough_guardrail_consistent",
            "status": "pass" if broad_guardrail_ok else "fail",
            "target": broad,
            "evidence": f"breakthrough_claim={broad}, dossier_verdict={verdict}",
            "rationale": "Broad breakthrough language must not be marked supported accidentally.",
        },
    ]


def _resolve_dossier_path(dossier: dict[str, Any], raw_path: str) -> Path:
    path = Path(raw_path)
    if path.exists() or path.is_absolute():
        return path
    dossier_path = dossier.get("dossier_path")
    if isinstance(dossier_path, str):
        base = Path(dossier_path).parent
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_dossier_verification_json(
    out_dir: Path,
    verification: dict[str, Any],
) -> None:
    (out_dir / "verification_summary.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_dossier_verification_markdown(
    out_dir: Path,
    verification: dict[str, Any],
) -> None:
    lines = [
        f"# {verification['title']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Generated UTC | {verification['generated_at_utc']} |",
        f"| Dossier | `{verification['dossier'].get('path')}` |",
        f"| Dossier verdict | `{verification['dossier'].get('verdict')}` |",
        f"| Overall status | {verification['overall_status']} |",
        "",
        "## Status Counts",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status, count in sorted(verification["status_counts"].items()):
        lines.append(f"| {status} | {count} |")

    lines.extend(
        [
            "",
            "## Checks",
            "",
            "| Check | Status | Target | Evidence | SHA-256 |",
            "|---|---:|---|---|---|",
        ]
    )
    for check in verification["checks"]:
        sha = check.get("sha256") or ""
        if isinstance(sha, str) and len(sha) > 16:
            sha = f"{sha[:12]}...{sha[-8:]}"
        lines.append(
            "| {name} | {status} | `{target}` | {evidence} | {sha} |".format(
                name=check.get("name"),
                status=check.get("status"),
                target=check.get("target"),
                evidence=check.get("evidence"),
                sha=sha,
            )
        )

    (out_dir / "verification_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _build_evidence_suite_summary(
    *,
    config: AdvisorEvidenceSuiteConfig,
    matrix_bundle: dict[str, Any],
    local_bundle: dict[str, Any] | None,
    claim_report: dict[str, Any],
    claim_bundles: list[Path],
) -> dict[str, Any]:
    claim_status_counts: dict[str, int] = {}
    for claim in claim_report["claims"]:
        status = str(claim["status"])
        claim_status_counts[status] = claim_status_counts.get(status, 0) + 1
    artifact_paths = {
        "suite_summary_json": str(config.out_dir / "suite_summary.json"),
        "suite_summary_md": str(config.out_dir / "suite_summary.md"),
        "matrix_bundle": str(config.out_dir / config.matrix_bundle_dir_name),
        "matrix_evidence_bundle": str(
            config.out_dir / config.matrix_bundle_dir_name / "evidence_bundle.json"
        ),
        "matrix_report": str(config.out_dir / config.matrix_bundle_dir_name / "matrix_report"),
        "claim_report": str(config.out_dir / config.claim_report_dir_name),
        "claim_report_json": str(
            config.out_dir / config.claim_report_dir_name / "claim_report.json"
        ),
        "claim_report_md": str(config.out_dir / config.claim_report_dir_name / "claim_report.md"),
    }
    if local_bundle is not None:
        artifact_paths.update(
            {
                "local_bundle": str(config.out_dir / config.local_bundle_dir_name),
                "local_evidence_bundle": str(
                    config.out_dir / config.local_bundle_dir_name / "evidence_bundle.json"
                ),
                "local_telemetry_db": str(
                    config.out_dir / config.local_bundle_dir_name / "local_telemetry.sqlite"
                ),
            }
        )
    return {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "artifact_paths": artifact_paths,
        "matrix_context": matrix_bundle.get("matrix_context"),
        "matrix_advisor": matrix_bundle.get("advisor"),
        "local_context": local_bundle.get("local_context") if local_bundle else None,
        "local_advisor": local_bundle.get("advisor") if local_bundle else None,
        "claim_bundles": [str(path) for path in claim_bundles],
        "claim_status_counts": claim_status_counts,
        "claim_report": {
            "bundle_count": claim_report["bundle_count"],
            "claims": claim_report["claims"],
            "cautions": claim_report["cautions"],
        },
    }


def _write_suite_json(out_dir: Path, suite: dict[str, Any]) -> None:
    (out_dir / "suite_summary.json").write_text(
        json.dumps(suite, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_suite_markdown(out_dir: Path, suite: dict[str, Any]) -> None:
    matrix_context = suite.get("matrix_context") or {}
    local_context = suite.get("local_context")
    lines = [
        f"# {suite['title']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Generated UTC | {suite['generated_at_utc']} |",
        f"| Matrix scenarios | {matrix_context.get('scenario_count', 'n/a')} |",
        f"| Matrix policy runs | {matrix_context.get('run_count', 'n/a')} |",
        f"| Matrix verdict | {matrix_context.get('verdict', 'n/a')} |",
        f"| Claim bundles | {len(suite['claim_bundles'])} |",
        "",
        "## Artifacts",
        "",
        "| Artifact | Path |",
        "|---|---|",
    ]
    for name, path in suite["artifact_paths"].items():
        lines.append(f"| {name} | `{path}` |")

    if isinstance(local_context, dict):
        lines.extend(
            [
                "",
                "## Local Telemetry",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Provider | `{local_context.get('provider_used')}` |",
                f"| GPU samples | {local_context.get('gpu_sample_count')} |",
                f"| Telemetry DB | `{local_context.get('telemetry_db')}` |",
            ]
        )

    lines.extend(
        [
            "",
            "## Claim Status",
            "",
            "| Status | Count |",
            "|---|---:|",
        ]
    )
    for status, count in sorted(suite["claim_status_counts"].items()):
        lines.append(f"| {status} | {count} |")

    lines.extend(
        [
            "",
            "## Claims",
            "",
            "| Claim | Status | Evidence |",
            "|---|---:|---|",
        ]
    )
    for claim in suite["claim_report"]["claims"]:
        lines.append("| {claim} | {status} | {evidence} |".format(**claim))

    lines.extend(["", "## Cautions", ""])
    for caution in suite["claim_report"]["cautions"]:
        lines.append(f"- {caution}")

    (out_dir / "suite_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_serving_study_summary(
    *,
    config: AdvisorServingStudyConfig,
    robustness: dict[str, Any],
    serving_bundle: dict[str, Any],
    claim_report: dict[str, Any],
    dossier: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    robustness_rows = _dict_list(robustness.get("summary"))
    most_repeated_robustness = robustness_rows[0] if robustness_rows else {}
    supported_robustness = _select_supported_serving_robustness(robustness_rows)
    available_robustness = _select_available_serving_robustness(robustness_rows)
    selected_robustness = supported_robustness or available_robustness or most_repeated_robustness
    if supported_robustness:
        robustness_selection = "supported_repeated_signal"
    elif available_robustness:
        robustness_selection = "best_available_repeated_tradeoff"
    else:
        robustness_selection = "most_repeated_available"
    claim_status_counts = _claim_status_counts(_dict_list(claim_report.get("claims")))
    artifact_paths = {
        "serving_study_summary_json": str(config.out_dir / "serving_study_summary.json"),
        "serving_study_summary_md": str(config.out_dir / "serving_study_summary.md"),
        "comparison_robustness": str(config.out_dir / config.robustness_dir_name),
        "comparison_robustness_json": str(
            config.out_dir / config.robustness_dir_name / "comparison_robustness.json"
        ),
        "serving_bundle": str(config.out_dir / config.serving_bundle_dir_name),
        "serving_evidence_bundle": str(
            config.out_dir / config.serving_bundle_dir_name / "evidence_bundle.json"
        ),
        "claim_report": str(config.out_dir / config.claim_report_dir_name),
        "claim_report_json": str(
            config.out_dir / config.claim_report_dir_name / "claim_report.json"
        ),
        "dossier": str(config.out_dir / config.dossier_dir_name),
        "dossier_json": str(config.out_dir / config.dossier_dir_name / "dossier_summary.json"),
        "dossier_verification": str(config.out_dir / config.verification_dir_name),
        "dossier_verification_json": str(
            config.out_dir / config.verification_dir_name / "verification_summary.json"
        ),
    }
    return {
        "title": config.title,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "config": config.model_dump(mode="json"),
        "artifact_paths": artifact_paths,
        "comparison_count": robustness.get("comparison_count"),
        "serving_candidate_count": _advisor(serving_bundle).get("candidate_count"),
        "serving_eligible_count": _advisor(serving_bundle).get("eligible_count"),
        "top_robustness_policy": selected_robustness.get("label"),
        "top_robustness": _serving_study_robustness_view(selected_robustness),
        "top_robustness_selection": robustness_selection,
        "most_repeated_robustness_policy": most_repeated_robustness.get("label"),
        "most_repeated_robustness": _serving_study_robustness_view(most_repeated_robustness),
        "available_robustness_policy": available_robustness.get("label")
        if available_robustness
        else None,
        "available_robustness": _serving_study_robustness_view(available_robustness)
        if available_robustness
        else None,
        "supported_robustness_policy": supported_robustness.get("label")
        if supported_robustness
        else None,
        "supported_robustness": _serving_study_robustness_view(supported_robustness)
        if supported_robustness
        else None,
        "claim_status_counts": claim_status_counts,
        "dossier_verdict": dossier.get("dossier_verdict"),
        "verification_overall_status": verification.get("overall_status"),
        "verification_status_counts": verification.get("status_counts"),
    }


def _serving_study_robustness_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_count": row.get("report_count"),
        "paired_n": row.get("paired_n"),
        "llm_requests_per_sec_delta_pct": row.get("llm_requests_per_sec_delta_pct_weighted_mean"),
        "llm_requests_per_sec_delta_pct_ci95_low": row.get(
            "llm_requests_per_sec_delta_pct_ci95_low"
        ),
        "llm_requests_per_sec_delta_pct_ci95_high": row.get(
            "llm_requests_per_sec_delta_pct_ci95_high"
        ),
        "llm_requests_per_sec_report_count": row.get("llm_requests_per_sec_report_count"),
        "llm_throughput_positive_report_count": row.get("llm_throughput_positive_report_count"),
        "llm_throughput_positive_report_rate": row.get("llm_throughput_positive_report_rate"),
        "p95_latency_delta_pct": row.get("llm_request_p95_latency_delta_pct_weighted_mean"),
        "thermal_debt_delta_c_s": row.get("thermal_debt_delta_c_s_weighted_mean"),
        "joules_per_request_delta_pct": row.get("joules_per_llm_request_delta_pct_weighted_mean"),
        "max_temp_delta_c": row.get("max_temp_delta_c_mean"),
        "debt_clean_report_count": row.get("debt_clean_report_count"),
        "debt_clean_report_rate": row.get("debt_clean_report_rate"),
        "max_temp_clean_report_count": row.get("max_temp_clean_report_count"),
        "max_temp_clean_report_rate": row.get("max_temp_clean_report_rate"),
    }


def _select_supported_serving_robustness(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    supported = [row for row in rows if _serving_robustness_supports_signal(row)]
    if not supported:
        return None
    return max(supported, key=_serving_robustness_rank_key)


def _select_available_serving_robustness(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    available: list[dict[str, Any]] = []
    for row in rows:
        report_count = _float_value(row.get("report_count")) or 0.0
        request_delta = _float_value(row.get("llm_requests_per_sec_delta_pct_weighted_mean"))
        debt_delta = _float_value(row.get("thermal_debt_delta_c_s_weighted_mean"))
        temp_delta = _float_value(row.get("max_temp_delta_c_mean"))
        if (
            report_count >= 2
            and request_delta is not None
            and request_delta > 0
            and debt_delta is not None
            and debt_delta < 0
            and temp_delta is not None
            and temp_delta <= 0
        ):
            available.append(row)
    if not available:
        return None
    return max(available, key=_serving_robustness_rank_key)


def _serving_robustness_supports_signal(row: dict[str, Any]) -> bool:
    report_count = _float_value(row.get("report_count")) or 0.0
    request_delta = _float_value(row.get("llm_requests_per_sec_delta_pct_weighted_mean"))
    debt_delta = _float_value(row.get("thermal_debt_delta_c_s_weighted_mean"))
    temp_delta = _float_value(row.get("max_temp_delta_c_mean"))
    return (
        report_count >= 2
        and request_delta is not None
        and request_delta > 0
        and debt_delta is not None
        and debt_delta < 0
        and temp_delta is not None
        and temp_delta <= 0
        and _has_strict_report_majority(
            row,
            "llm_throughput_positive_report_count",
            "llm_requests_per_sec_report_count",
        )
        and _has_strict_report_majority(row, "debt_clean_report_count", "report_count")
        and _has_strict_report_majority(
            row,
            "max_temp_clean_report_count",
            "report_count",
        )
    )


def _has_strict_report_majority(
    row: dict[str, Any],
    count_key: str,
    total_key: str,
) -> bool:
    count = _float_value(row.get(count_key))
    total = _float_value(row.get(total_key))
    if count is None or total is None or total <= 0:
        return True
    return count * 2 > total


def _serving_robustness_rank_key(row: dict[str, Any]) -> tuple[float, ...]:
    request_delta = _float_value(row.get("llm_requests_per_sec_delta_pct_weighted_mean"))
    p95_delta = _float_value(row.get("llm_request_p95_latency_delta_pct_weighted_mean"))
    energy_delta = _float_value(row.get("joules_per_llm_request_delta_pct_weighted_mean"))
    max_temp_delta = _float_value(row.get("max_temp_delta_c_mean"))
    return (
        _float_value(row.get("report_count")) or 0.0,
        _float_value(row.get("llm_throughput_positive_report_rate")) or 0.0,
        request_delta if request_delta is not None else -math.inf,
        -(p95_delta if p95_delta is not None else math.inf),
        -(energy_delta if energy_delta is not None else math.inf),
        -(max_temp_delta if max_temp_delta is not None else math.inf),
    )


def _serving_robustness_count_text(
    row: dict[str, Any],
    count_key: str,
    total_key: str,
) -> str:
    count = _float_value(row.get(count_key))
    total = _float_value(row.get(total_key))
    if count is None or total is None:
        return "n/a"
    return f"{int(count)}/{int(total)}"


def _write_serving_study_json(out_dir: Path, study: dict[str, Any]) -> None:
    (out_dir / "serving_study_summary.json").write_text(
        json.dumps(study, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_serving_study_markdown(out_dir: Path, study: dict[str, Any]) -> None:
    raw_top = study.get("top_robustness")
    top: dict[str, Any] = raw_top if isinstance(raw_top, dict) else {}
    lines = [
        f"# {study['title']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Generated UTC | {study['generated_at_utc']} |",
        f"| Comparison reports | {study.get('comparison_count')} |",
        f"| Serving candidates | {study.get('serving_candidate_count')} |",
        f"| Eligible serving candidates | {study.get('serving_eligible_count')} |",
        f"| Selected robustness policy | `{study.get('top_robustness_policy')}` |",
        f"| Robustness selection | `{study.get('top_robustness_selection')}` |",
        f"| Most repeated robustness policy | `{study.get('most_repeated_robustness_policy')}` |",
        f"| Best available robustness policy | `{study.get('available_robustness_policy')}` |",
        f"| Supported robustness policy | `{study.get('supported_robustness_policy')}` |",
        f"| Dossier verdict | `{study.get('dossier_verdict')}` |",
        f"| Verification | `{study.get('verification_overall_status')}` |",
        "",
        "## Selected Robustness Row",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Reports | {top.get('report_count', 'n/a')} |",
        f"| Paired N | {top.get('paired_n', 'n/a')} |",
        f"| Req/s delta % | {_format_rate(top.get('llm_requests_per_sec_delta_pct'))} |",
        f"| Req/s delta 95% CI | {_format_interval(top.get('llm_requests_per_sec_delta_pct_ci95_low'), top.get('llm_requests_per_sec_delta_pct_ci95_high'))} |",
        f"| Req/s positive reports | {_serving_robustness_count_text(top, 'llm_throughput_positive_report_count', 'llm_requests_per_sec_report_count')} |",
        f"| Req/s positive report rate | {_format_rate(top.get('llm_throughput_positive_report_rate'))} |",
        f"| p95 latency delta % | {_format_rate(top.get('p95_latency_delta_pct'))} |",
        f"| Thermal debt delta C*s | {_format_rate(top.get('thermal_debt_delta_c_s'))} |",
        f"| Thermal debt clean reports | {_serving_robustness_count_text(top, 'debt_clean_report_count', 'report_count')} |",
        f"| J/request delta % | {_format_rate(top.get('joules_per_request_delta_pct'))} |",
        f"| Max temp delta C | {_format_rate(top.get('max_temp_delta_c'))} |",
        f"| Max-temp clean reports | {_serving_robustness_count_text(top, 'max_temp_clean_report_count', 'report_count')} |",
        "",
        "## Claim Status",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status, count in sorted(study["claim_status_counts"].items()):
        lines.append(f"| {status} | {count} |")

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| Artifact | Path |",
            "|---|---|",
        ]
    )
    for name, path in study["artifact_paths"].items():
        lines.append(f"| {name} | `{path}` |")

    (out_dir / "serving_study_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _load_serving_study_summary(path: Path) -> dict[str, Any]:
    study_path = path / "serving_study_summary.json" if path.is_dir() else path
    if not study_path.exists():
        raise FileNotFoundError(f"Serving study summary does not exist: {study_path}")
    try:
        payload = json.loads(study_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Serving study summary is not valid JSON: {study_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Serving study summary must be a JSON object: {study_path}")
    payload.setdefault("serving_study_summary_path", str(study_path))
    return payload


def _load_optional_study_json(study: dict[str, Any], artifact_key: str) -> dict[str, Any]:
    raw_paths = study.get("artifact_paths")
    paths = raw_paths if isinstance(raw_paths, dict) else {}
    raw_path = paths.get(artifact_key)
    if not raw_path:
        return {}
    path = Path(str(raw_path))
    if not path.exists():
        study_path = study.get("serving_study_summary_path")
        if isinstance(study_path, str):
            candidate = Path(study_path).parent / path
            if candidate.exists():
                path = candidate
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _build_study_brief(
    *,
    config: AdvisorStudyBriefConfig,
    study: dict[str, Any],
    claim_report: dict[str, Any],
    robustness: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    top = study.get("top_robustness")
    top = top if isinstance(top, dict) else {}
    claims = _dict_list(claim_report.get("claims"))
    supported_claims = [claim for claim in claims if str(claim.get("status")) == "supported"]
    partial_claims = [claim for claim in claims if str(claim.get("status")) == "partial"]
    headline = _study_brief_headline(study, top)
    limitations = _study_brief_limitations(
        claim_report=claim_report,
        partial_claims=partial_claims,
        top=top,
    )
    next_actions = _study_brief_next_actions(
        study=study,
        top=top,
        robustness=robustness,
    )
    return {
        "title": config.title,
        "study_title": study.get("title"),
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "source_study": study.get("serving_study_summary_path") or str(config.study),
        "headline": headline,
        "operator_decision": _study_brief_operator_decision(study, top),
        "evidence_status": {
            "dossier_verdict": study.get("dossier_verdict"),
            "verification_overall_status": (
                verification.get("overall_status") or study.get("verification_overall_status")
            ),
            "claim_status_counts": study.get("claim_status_counts", {}),
            "comparison_count": study.get("comparison_count"),
            "serving_candidate_count": study.get("serving_candidate_count"),
            "serving_eligible_count": study.get("serving_eligible_count"),
        },
        "key_result": {
            "policy": study.get("top_robustness_policy"),
            "selection": study.get("top_robustness_selection"),
            "report_count": top.get("report_count"),
            "paired_n": top.get("paired_n"),
            "llm_requests_per_sec_delta_pct": top.get("llm_requests_per_sec_delta_pct"),
            "llm_requests_per_sec_delta_pct_ci95_low": top.get(
                "llm_requests_per_sec_delta_pct_ci95_low"
            ),
            "llm_requests_per_sec_delta_pct_ci95_high": top.get(
                "llm_requests_per_sec_delta_pct_ci95_high"
            ),
            "llm_requests_per_sec_report_count": top.get("llm_requests_per_sec_report_count"),
            "llm_throughput_positive_report_count": top.get("llm_throughput_positive_report_count"),
            "llm_throughput_positive_report_rate": top.get("llm_throughput_positive_report_rate"),
            "p95_latency_delta_pct": top.get("p95_latency_delta_pct"),
            "thermal_debt_delta_c_s": top.get("thermal_debt_delta_c_s"),
            "joules_per_request_delta_pct": top.get("joules_per_request_delta_pct"),
            "max_temp_delta_c": top.get("max_temp_delta_c"),
        },
        "supported_claims": supported_claims,
        "partial_claims": partial_claims,
        "limitations": limitations,
        "recommended_next_actions": next_actions,
        "artifact_paths": study.get("artifact_paths", {}),
        "robustness_summary_count": len(_dict_list(robustness.get("summary"))),
    }


def _study_brief_headline(study: dict[str, Any], top: dict[str, Any]) -> str:
    policy = study.get("top_robustness_policy") or "the top thermal-aware policy"
    selection = str(study.get("top_robustness_selection") or "")
    req_delta_value = _float_value(top.get("llm_requests_per_sec_delta_pct"))
    debt_delta_value = _float_value(top.get("thermal_debt_delta_c_s"))
    temp_delta_value = _float_value(top.get("max_temp_delta_c"))
    req_delta = _format_pct(top.get("llm_requests_per_sec_delta_pct"))
    debt_delta = _format_rate(top.get("thermal_debt_delta_c_s"))
    temp_delta = _format_rate(top.get("max_temp_delta_c"))
    verdict = study.get("dossier_verdict") or "unknown"
    consistency = _serving_robustness_count_text(
        top,
        "llm_throughput_positive_report_count",
        "llm_requests_per_sec_report_count",
    )
    req_phrase = _delta_phrase(
        req_delta_value,
        positive="improved request throughput",
        negative="reduced request throughput",
        zero="held request throughput flat",
        missing="has unknown request-throughput impact",
    )
    debt_phrase = _delta_phrase(
        debt_delta_value,
        positive="increased thermal debt",
        negative="reduced thermal debt",
        zero="held thermal debt flat",
        missing="has unknown thermal-debt impact",
    )
    temp_phrase = _delta_phrase(
        temp_delta_value,
        positive="increased max temperature",
        negative="reduced max temperature",
        zero="held max temperature flat",
        missing="has unknown max-temperature impact",
    )
    if selection != "supported_repeated_signal":
        return (
            f"{verdict}: {policy} is a {selection.replace('_', ' ')} result, "
            f"not a supported repeated-throughput claim; it averaged {req_phrase} "
            f"({req_delta}), {debt_phrase} ({debt_delta} C*s), and "
            f"{temp_phrase} ({temp_delta} C), with request-throughput positive "
            f"in {consistency} report(s)."
        )
    return (
        f"{verdict}: {policy} {req_phrase} ({req_delta}), "
        f"{debt_phrase} ({debt_delta} C*s), and {temp_phrase} "
        f"({temp_delta} C) in the repeated serving comparison."
    )


def _delta_phrase(
    value: float | None,
    *,
    positive: str,
    negative: str,
    zero: str,
    missing: str,
) -> str:
    if value is None:
        return missing
    if value > 0:
        return positive
    if value < 0:
        return negative
    return zero


def _study_brief_operator_decision(
    study: dict[str, Any],
    top: dict[str, Any],
) -> str:
    verification = str(study.get("verification_overall_status") or "")
    selection = str(study.get("top_robustness_selection") or "")
    req_delta = _float_value(top.get("llm_requests_per_sec_delta_pct"))
    debt_delta = _float_value(top.get("thermal_debt_delta_c_s"))
    if (
        verification == "pass"
        and selection == "supported_repeated_signal"
        and req_delta is not None
        and req_delta > 0
        and debt_delta is not None
        and debt_delta < 0
    ):
        return (
            "Use this as bounded evidence for continued replication and product "
            "positioning around SLO-good tokens per joule/liter; do not call it a "
            "broad breakthrough yet."
        )
    return (
        "Treat this as exploratory evidence only until verification passes and "
        "request-throughput plus thermal-debt gates clear together."
    )


def _study_brief_limitations(
    *,
    claim_report: dict[str, Any],
    partial_claims: list[dict[str, Any]],
    top: dict[str, Any],
) -> list[str]:
    limitations = [
        str(caution) for caution in claim_report.get("cautions", []) if isinstance(caution, str)
    ]
    p95_delta = _float_value(top.get("p95_latency_delta_pct"))
    if p95_delta is not None and p95_delta > 0:
        limitations.append(f"Top repeated policy worsened p95 request latency by {p95_delta:.3f}%.")
    positive_count = _float_value(top.get("llm_throughput_positive_report_count"))
    positive_total = _float_value(top.get("llm_requests_per_sec_report_count"))
    if (
        positive_count is not None
        and positive_total is not None
        and positive_total > 0
        and positive_count * 2 <= positive_total
    ):
        limitations.append(
            "Request-throughput improvement was not sign-consistent across repeated "
            f"serving reports ({int(positive_count)}/{int(positive_total)} positive)."
        )
    report_count = _float_value(top.get("report_count"))
    if report_count is None or report_count < 3:
        limitations.append("Top repeated policy appears in fewer than three comparison reports.")
    for claim in partial_claims:
        claim_text = str(claim.get("claim") or "")
        evidence = str(claim.get("evidence") or "")
        if claim_text:
            limitations.append(f"Partial claim: {claim_text} ({evidence})")
    return _dedupe_strings(limitations)


def _study_brief_next_actions(
    *,
    study: dict[str, Any],
    top: dict[str, Any],
    robustness: dict[str, Any],
) -> list[str]:
    config = study.get("config")
    config = config if isinstance(config, dict) else {}
    start_seed = 19
    comparisons = config.get("comparisons")
    if isinstance(comparisons, list):
        start_seed += len(comparisons)
    next_tag = f"replicate_serving_{start_seed}"
    guard_flags = _study_brief_guard_flags(robustness)
    next_actions = [
        (
            "Run another shuffled local serving replicate: "
            f"locality experiment stable44-chunked-matrix --tag {next_tag} "
            "--start-temp-target-c 49 --start-temp-tolerance-c 2 "
            "--start-temp-stable-samples 1 --start-temp-max-cycles 80 "
            "--outer-timeout-sec 180 --per-phase-timeout-sec 15 "
            "--max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 "
            f"--decode-window-prefill-wait-sec 1.0 --shuffle --seed {start_seed}"
            f"{guard_flags}"
        ),
        (
            "Rebuild the serving study with the new comparison directory and keep "
            "the robustness report attached to the claim report."
        ),
    ]
    p95_delta = _float_value(top.get("p95_latency_delta_pct"))
    if p95_delta is not None and p95_delta > 0:
        next_actions.append(
            "Add or tune a latency-aware MPC guardrail, then compare whether the "
            "thermal-debt reduction survives with lower p95 latency."
        )
    if study.get("top_robustness_selection") == "supported_repeated_signal":
        next_actions.append(
            "Keep public language bounded: thermal-aware scheduling showed a "
            "repeated local-serving signal, while broad breakthrough throughput "
            "remains partial."
        )
    else:
        next_actions.append(
            "Keep public language conservative: current local-serving evidence is "
            "a best-available tradeoff or partial signal until request-throughput "
            "sign consistency improves."
        )
    return next_actions


def _study_brief_guard_flags(robustness: dict[str, Any]) -> str:
    labels = {str(row.get("label") or "") for row in _dict_list(robustness.get("summary"))}
    flags: list[str] = []
    if "chunked_decodewindow_mpc_latency_guard" in labels:
        flags.append("--include-latency-guard")
    if "chunked_decodewindow_mpc_balanced_guard" in labels:
        flags.append("--include-balanced-guard")
    if "chunked_decodewindow_mpc_soft_guard" in labels:
        flags.append("--include-soft-guard")
    return f" {' '.join(flags)}" if flags else ""


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _write_study_brief_json(out_dir: Path, brief: dict[str, Any]) -> None:
    (out_dir / "study_brief.json").write_text(
        json.dumps(brief, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_study_brief_markdown(out_dir: Path, brief: dict[str, Any]) -> None:
    status = brief.get("evidence_status")
    status = status if isinstance(status, dict) else {}
    key = brief.get("key_result")
    key = key if isinstance(key, dict) else {}
    lines = [
        f"# {brief['title']}",
        "",
        str(brief["headline"]),
        "",
        "## Decision",
        "",
        str(brief["operator_decision"]),
        "",
        "## Evidence Status",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Study | `{brief.get('study_title')}` |",
        f"| Dossier verdict | `{status.get('dossier_verdict')}` |",
        f"| Verification | `{status.get('verification_overall_status')}` |",
        f"| Comparison reports | {status.get('comparison_count')} |",
        f"| Serving candidates | {status.get('serving_candidate_count')} |",
        f"| Eligible candidates | {status.get('serving_eligible_count')} |",
        "",
        "## Key Result",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Policy | `{key.get('policy')}` |",
        f"| Selection | `{key.get('selection')}` |",
        f"| Reports | {key.get('report_count')} |",
        f"| Paired N | {key.get('paired_n')} |",
        f"| Req/s delta | {_format_pct(key.get('llm_requests_per_sec_delta_pct'))} |",
        f"| Req/s delta 95% CI | {_format_interval(key.get('llm_requests_per_sec_delta_pct_ci95_low'), key.get('llm_requests_per_sec_delta_pct_ci95_high'))} |",
        f"| Req/s positive reports | {_serving_robustness_count_text(key, 'llm_throughput_positive_report_count', 'llm_requests_per_sec_report_count')} |",
        f"| Req/s positive report rate | {_format_rate(key.get('llm_throughput_positive_report_rate'))} |",
        f"| p95 latency delta | {_format_pct(key.get('p95_latency_delta_pct'))} |",
        f"| Thermal debt delta C*s | {_format_rate(key.get('thermal_debt_delta_c_s'))} |",
        f"| J/request delta | {_format_pct(key.get('joules_per_request_delta_pct'))} |",
        f"| Max temp delta C | {_format_rate(key.get('max_temp_delta_c'))} |",
        "",
        "## Supported Claims",
        "",
    ]
    for claim in _dict_list(brief.get("supported_claims")):
        claim_text = str(claim.get("claim") or "").rstrip(".")
        lines.append(f"- {claim_text}: {claim.get('evidence')}")

    lines.extend(["", "## Limitations", ""])
    for limitation in brief.get("limitations", []):
        lines.append(f"- {limitation}")

    lines.extend(["", "## Next Actions", ""])
    for action in brief.get("recommended_next_actions", []):
        lines.append(f"- {action}")

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| Artifact | Path |",
            "|---|---|",
        ]
    )
    artifact_paths = brief.get("artifact_paths")
    artifact_paths = artifact_paths if isinstance(artifact_paths, dict) else {}
    for name, path in artifact_paths.items():
        lines.append(f"| {name} | `{path}` |")

    (out_dir / "study_brief.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _validation_statuses(bundle: dict[str, Any]) -> dict[str, str | None]:
    return {
        str(check.get("name")): (
            str(check.get("status")) if check.get("status") is not None else None
        )
        for check in _dict_list(bundle.get("validation_checks"))
    }


def _advisor(bundle: dict[str, Any]) -> dict[str, Any]:
    advisor = bundle.get("advisor")
    return advisor if isinstance(advisor, dict) else {}


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _source_kind(source: Path) -> str:
    name = source.name.lower()
    if _looks_like_gpu_telemetry_source(source):
        return "telemetry_artifact"
    if _looks_like_cache_event_source(source):
        return "cache_events"
    if _looks_like_serving_request_source(source):
        return "serving_request_trace"
    if source.suffix.lower() == ".jsonl" or "agent_trace" in name:
        return "agent_trace"
    if name == "matrix_summary.json":
        return "matrix_summary"
    if name == "comparison.json":
        return "external_serving_comparison"
    if name == "serving_summary.json":
        return "serving_summary"
    if name == "summary.json":
        return "analysis_summary"
    if source.suffix.lower() in {".prom", ".openmetrics"} or "metrics" in name:
        return "prometheus_snapshot"
    if "vllm" in name or "sglang" in name or "benchmark" in name or "bench" in name:
        return "live_engine_benchmark"
    if source.suffix.lower() == ".json":
        return "json"
    return "unknown"


def _bundle_validation_checks(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    advisor = bundle["advisor"]
    candidates = advisor["top_candidates"]
    all_recommendations = advisor["recommendations"]
    warnings = _bundle_candidate_warnings(candidates)
    checks = [
        {
            "name": "candidate_configurations_parsed",
            "status": "pass" if advisor["candidate_count"] > 0 else "fail",
            "value": advisor["candidate_count"],
            "rationale": "Advisor parsed at least one candidate configuration.",
        },
        {
            "name": "recommendations_generated",
            "status": "pass" if all_recommendations else "fail",
            "value": len(all_recommendations),
            "rationale": "Bundle includes ranked recommendations.",
        },
        {
            "name": "source_inventory_present",
            "status": "pass"
            if all(source["exists"] for source in bundle["source_inventory"])
            else "fail",
            "value": len(bundle["source_inventory"]),
            "rationale": "Every declared source exists at bundle generation time.",
        },
        {
            "name": "advisor_artifacts_written",
            "status": "pass"
            if all(
                name.replace(".", "_") in bundle["artifact_paths"]
                for name in _ADVISOR_ARTIFACT_FILENAMES
            )
            else "fail",
            "value": sum(
                1
                for name in _ADVISOR_ARTIFACT_FILENAMES
                if name.replace(".", "_") in bundle["artifact_paths"]
            ),
            "rationale": "Advisor JSON, Markdown, CSV, and plots were written.",
        },
        {
            "name": "telemetry_context_attached",
            "status": "pass" if advisor.get("telemetry_context") else "warn",
            "value": bool(advisor.get("telemetry_context")),
            "rationale": "Local GPU telemetry increases hardware confidence but is optional.",
        },
        {
            "name": "candidate_metric_confidence",
            "status": "pass" if not warnings else "warn",
            "value": len(warnings),
            "rationale": "Missing fields are allowed, but each missing metric lowers confidence.",
        },
    ]
    if advisor["risk_mode"] != "balanced":
        checks.append(
            {
                "name": "risk_mode_has_eligible_candidates",
                "status": "pass" if advisor["eligible_count"] > 0 else "warn",
                "value": advisor["eligible_count"],
                "rationale": "Strict risk modes need eligible candidates before recommendations are deployment-like.",
            }
        )
    if _bundle_has_agent_import_shape(bundle):
        checks.extend(_agent_import_validation_checks(bundle))
    return checks


def _bundle_has_agent_import_shape(bundle: dict[str, Any]) -> bool:
    advisor = bundle["advisor"]
    source_counts = advisor.get("source_type_counts")
    if isinstance(source_counts, dict) and any(
        _float_value(source_counts.get(source_type)) not in (None, 0.0)
        for source_type in ("agent_trace", "serving_request_trace", "cache_events")
    ):
        return True
    title = str(bundle.get("title") or "").lower()
    return "design-partner" in title or "agent" in title


def _agent_import_validation_checks(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    advisor = bundle["advisor"]
    source_counts = advisor.get("source_type_counts")
    counts = source_counts if isinstance(source_counts, dict) else {}
    candidates = _dict_list(advisor.get("top_candidates"))
    agent_candidates = [
        candidate for candidate in candidates if candidate.get("source_type") == "agent_trace"
    ]
    serving_context_rows = sum(
        int(_float_value(counts.get(source_type)) or 0)
        for source_type in (
            "serving_request_trace",
            "live_engine_benchmark",
            "prometheus_snapshot",
            "serving_summary",
            "analysis_summary",
        )
    )
    joined_agent_count = sum(
        1
        for candidate in agent_candidates
        if _metric_from_candidate(candidate, "serving_context_count") not in (None, 0.0)
    )
    overlap_count = sum(
        1
        for candidate in agent_candidates
        if (_metric_from_candidate(candidate, "serving_context_time_overlap_sec") or 0.0) > 0.0
    )
    cache_evidence_count = sum(
        1
        for candidate in candidates
        if _metric_from_candidate(candidate, "serving_cache_hit_ratio") is not None
        or _metric_from_candidate(candidate, "cache_hit_ratio") is not None
    )
    diagnostic_count = len(_dict_list(advisor.get("agent_trace_import_diagnostics")))
    cache_event_rows = int(_float_value(counts.get("cache_events")) or 0)
    cache_diagnostic_count = len(_dict_list(advisor.get("cache_event_import_diagnostics")))
    telemetry_artifact_rows = int(_float_value(counts.get("telemetry_artifact")) or 0)
    telemetry_context_attached = isinstance(advisor.get("telemetry_context"), dict)
    telemetry_window_count = sum(
        1
        for candidate in agent_candidates
        if (_metric_from_candidate(candidate, "telemetry_window_sample_count") or 0.0) > 0.0
    )
    return [
        {
            "name": "agent_trace_rows_present",
            "status": "pass" if int(_float_value(counts.get("agent_trace")) or 0) > 0 else "warn",
            "value": int(_float_value(counts.get("agent_trace")) or 0),
            "rationale": "Design-partner imports need workflow/session/span evidence.",
        },
        {
            "name": "agent_trace_import_diagnostics_present",
            "status": "pass" if diagnostic_count > 0 else "warn",
            "value": diagnostic_count,
            "rationale": "Imports should explain recognized, inferred, and missing trace fields.",
        },
        {
            "name": "serving_context_rows_present",
            "status": "pass" if serving_context_rows > 0 else "warn",
            "value": serving_context_rows,
            "rationale": "Serving request, benchmark, or metrics rows explain TTFT/TPOT and throughput context.",
        },
        {
            "name": "agent_serving_join_present",
            "status": "pass" if joined_agent_count > 0 else "warn",
            "value": joined_agent_count,
            "rationale": "At least one agent workflow row should attach matching serving evidence.",
        },
        {
            "name": "serving_time_overlap_present",
            "status": "pass" if overlap_count > 0 else "warn",
            "value": overlap_count,
            "rationale": "Timestamp overlap makes serving context stronger than label-only matching.",
        },
        {
            "name": "serving_cache_evidence_present",
            "status": "pass" if cache_evidence_count > 0 else "warn",
            "value": cache_evidence_count,
            "rationale": "Cache hit/miss evidence is needed before making cache-locality recommendations.",
        },
        {
            "name": "cache_events_present",
            "status": "pass" if cache_event_rows > 0 else "warn",
            "value": cache_event_rows,
            "rationale": "Cache/session events are optional, but they expose lost locality, evictions, restores, and residency changes.",
        },
        {
            "name": "cache_event_import_diagnostics_present",
            "status": "pass" if cache_diagnostic_count > 0 else "warn",
            "value": cache_diagnostic_count,
            "rationale": "Cache-event diagnostics explain which session, artifact, residency, and hit/miss fields were recognized.",
        },
        {
            "name": "gpu_telemetry_evidence_present",
            "status": "pass"
            if telemetry_context_attached or telemetry_artifact_rows > 0
            else "warn",
            "value": telemetry_artifact_rows + (1 if telemetry_context_attached else 0),
            "rationale": "GPU telemetry can come from --telemetry-db or DCGM/NVML/Prometheus-style file artifacts.",
        },
        {
            "name": "agent_gpu_telemetry_window_present",
            "status": "pass" if telemetry_window_count > 0 else "warn",
            "value": telemetry_window_count,
            "rationale": "Timed GPU telemetry overlapping agent spans is needed for hardware-specific thermal and power confidence.",
        },
    ]


def _metric_from_candidate(candidate: dict[str, Any], key: str) -> float | None:
    metrics = candidate.get("metrics")
    if not isinstance(metrics, dict):
        return None
    return _float_value(metrics.get(key))


def _bundle_candidate_warnings(candidates: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for candidate in candidates:
        candidate_warnings = candidate.get("warnings", [])
        if isinstance(candidate_warnings, list):
            warnings.extend(str(warning) for warning in candidate_warnings)
    return warnings


def _bundle_limitations(bundle: dict[str, Any]) -> list[str]:
    advisor = bundle["advisor"]
    limitations = [
        "This bundle is read-only: it does not route requests, modify power limits, or actuate cooling.",
        "Scores are normalized within comparable workload labels; cross-workload ranks are directional.",
        "Missing metrics are scored neutrally and reduce confidence instead of failing the report.",
    ]
    if not advisor.get("telemetry_context"):
        limitations.append(
            "No local telemetry context was attached, so hardware-specific confidence is limited."
        )
    if advisor["risk_mode"] != "balanced" and advisor["eligible_count"] == 0:
        limitations.append(
            "The selected strict risk mode found no eligible candidates; recommendations remain exploratory."
        )
    if _bundle_candidate_warnings(advisor["top_candidates"]):
        limitations.append(
            "Some top candidates are missing energy, water, thermal, or latency fields."
        )
    return limitations


def _write_bundle_json(out_dir: Path, bundle: dict[str, Any]) -> None:
    (out_dir / "evidence_bundle.json").write_text(
        json.dumps(bundle, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_bundle_markdown(out_dir: Path, bundle: dict[str, Any]) -> None:
    advisor = bundle["advisor"]
    lines = [
        f"# {bundle['title']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Generated UTC | {bundle['generated_at_utc']} |",
        f"| Candidate configs | {advisor['candidate_count']} |",
        f"| Eligible configs | {advisor['eligible_count']} |",
        f"| Risk mode | {advisor['risk_mode']} |",
        f"| Advisor report | `{bundle['advisor_report_dir']}` |",
        "",
        "## Artifacts",
        "",
        "| Artifact | Path |",
        "|---|---|",
    ]
    for name, path in bundle["artifact_paths"].items():
        lines.append(f"| {name} | `{path}` |")

    lines.extend(
        [
            "",
            "## Top Recommendations",
            "",
            "| Type | Target | Action | Expected delta | Confidence |",
            "|---|---|---|---:|---:|",
        ]
    )
    for recommendation in advisor["recommendations"][:8]:
        lines.append(
            "| {recommendation_type} | `{target}` | {suggested_action} | "
            "{expected_delta} | {confidence:.3f} |".format(**recommendation)
        )

    matrix_context = bundle.get("matrix_context")
    if isinstance(matrix_context, dict):
        lines.extend(
            [
                "",
                "## Matrix Run Context",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Matrix report | `{matrix_context.get('matrix_report_dir')}` |",
                f"| Matrix summary | `{matrix_context.get('matrix_summary')}` |",
                f"| Scenarios | {matrix_context.get('scenario_count')} |",
                f"| Policy runs | {matrix_context.get('run_count')} |",
                f"| Verdict | {matrix_context.get('verdict')} |",
                f"| Scenario mode | {matrix_context.get('scenario_mode')} |",
                f"| Policies | {', '.join(matrix_context.get('policies', []))} |",
            ]
        )

    local_context = bundle.get("local_context")
    if isinstance(local_context, dict):
        lines.extend(
            [
                "",
                "## Local Telemetry Context",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Provider requested | `{local_context.get('provider_requested')}` |",
                f"| Provider used | `{local_context.get('provider_used')}` |",
                f"| Telemetry DB | `{local_context.get('telemetry_db')}` |",
                f"| Telemetry run | `{local_context.get('telemetry_run_id')}` |",
                f"| GPU samples | {local_context.get('gpu_sample_count')} |",
                f"| Analysis report | `{local_context.get('analysis_dir')}` |",
            ]
        )
        if local_context.get("provider_notice"):
            lines.append(f"| Provider notice | {local_context['provider_notice']} |")

    current_comparisons = advisor["current_vs_recommended"]
    if current_comparisons:
        lines.extend(
            [
                "",
                "## Current vs Recommended",
                "",
                "| Workload | Current | Recommended | Score delta | Confidence | Rationale |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for comparison in _ordered_comparison_dicts(current_comparisons)[:8]:
            lines.append(
                "| {workload_label} | `{current_policy}` | `{recommended_policy}` | "
                "{score_delta:+.1f} | {confidence:.3f} | {rationale} |".format(**comparison)
            )

    import_diagnostics = advisor.get("agent_trace_import_diagnostics", [])
    if import_diagnostics:
        lines.extend(
            [
                "",
                "## Agent Trace Import Diagnostics",
                "",
                "| Source | Format | Events | Parsed spans | Recognized fields | Inferred fields | Missing recommended fields |",
                "|---|---|---:|---:|---|---|---|",
            ]
        )
        for diagnostic in import_diagnostics:
            lines.append(
                "| `{source}` | {input_format} | {event_count} | {parsed_span_count} | "
                "{recognized} | {inferred} | {missing} |".format(
                    source=diagnostic.get("source", ""),
                    input_format=diagnostic.get("input_format", ""),
                    event_count=diagnostic.get("event_count", 0),
                    parsed_span_count=diagnostic.get("parsed_span_count", 0),
                    recognized=_format_field_list(
                        diagnostic.get("recognized_fields"),
                    ),
                    inferred=_format_field_list(
                        diagnostic.get("inferred_fields"),
                    ),
                    missing=_format_field_list(
                        diagnostic.get("missing_recommended_fields"),
                    ),
                )
            )

    cache_import_diagnostics = advisor.get("cache_event_import_diagnostics", [])
    if cache_import_diagnostics:
        lines.extend(
            [
                "",
                "## Cache Event Import Diagnostics",
                "",
                "| Source | Format | Events | Parsed events | Recognized fields | Inferred fields | Missing recommended fields |",
                "|---|---|---:|---:|---|---|---|",
            ]
        )
        for diagnostic in cache_import_diagnostics:
            lines.append(
                "| `{source}` | {input_format} | {event_count} | {parsed_event_count} | "
                "{recognized} | {inferred} | {missing} |".format(
                    source=diagnostic.get("source", ""),
                    input_format=diagnostic.get("input_format", ""),
                    event_count=diagnostic.get("event_count", 0),
                    parsed_event_count=diagnostic.get("parsed_event_count", 0),
                    recognized=_format_field_list(
                        diagnostic.get("recognized_fields"),
                    ),
                    inferred=_format_field_list(
                        diagnostic.get("inferred_fields"),
                    ),
                    missing=_format_field_list(
                        diagnostic.get("missing_recommended_fields"),
                    ),
                )
            )

    lines.extend(
        [
            "",
            "## Source Inventory",
            "",
            "| Source | Kind | Evidence |",
            "|---|---|---|",
        ]
    )
    for source in bundle["source_inventory"]:
        evidence = (
            ", ".join(source.get("discovered_supported_files", []))
            if source.get("is_directory")
            else f"{source.get('size_bytes', 'n/a')} bytes"
        )
        lines.append(f"| `{source['path']}` | {source['kind']} | {evidence} |")

    lines.extend(
        [
            "",
            "## Validation Checks",
            "",
            "| Check | Status | Value | Rationale |",
            "|---|---:|---:|---|",
        ]
    )
    for check in bundle["validation_checks"]:
        lines.append("| {name} | {status} | {value} | {rationale} |".format(**check))

    lines.extend(["", "## Limitations", ""])
    for limitation in bundle["limitations"]:
        lines.append(f"- {limitation}")

    (out_dir / "evidence_bundle.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ordered_comparison_dicts(
    current_comparisons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(
        current_comparisons,
        key=lambda comparison: (
            comparison["current_candidate"] != comparison["recommended_candidate"],
            not comparison["recommended_eligible"],
            abs(float(comparison["score_delta"])),
        ),
        reverse=True,
    )


def _flatten_payload(payload: dict[str, Any]) -> dict[str, Any]:
    flattened: dict[str, Any] = {}

    def walk(value: Any, prefix: str) -> None:
        if isinstance(value, dict):
            for raw_key, child in value.items():
                key = _metric_key(str(raw_key))
                child_prefix = key if not prefix else f"{prefix}.{key}"
                walk(child, child_prefix)
            return
        if isinstance(value, list):
            for index, child in enumerate(value):
                child_prefix = f"{prefix}.{index}" if prefix else str(index)
                walk(child, child_prefix)
            return
        if not prefix:
            return
        flattened[prefix] = value
        leaf = prefix.rsplit(".", 1)[-1]
        flattened.setdefault(leaf, value)

    walk(payload, "")
    return flattened


def _looks_like_live_engine_payload(
    source: Path,
    payload: dict[str, Any],
    flat: dict[str, Any],
) -> bool:
    source_key = _metric_key(source.stem)
    if "vllm" in source_key or "sglang" in source_key:
        return True
    engine_text = " ".join(
        str(value).lower()
        for value in (
            payload.get("engine"),
            payload.get("backend"),
            payload.get("framework"),
            payload.get("server"),
        )
        if value is not None
    )
    if "vllm" in engine_text or "sglang" in engine_text:
        return True
    signal_keys = {
        "request_throughput",
        "output_throughput",
        "total_token_throughput",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "p99_tpot_ms",
        "requests_per_second",
        "output_tokens_per_sec",
    }
    return any(key in flat for key in signal_keys)


def _engine_label_from_payload(
    source: Path,
    payload: dict[str, Any],
    flat: dict[str, Any],
) -> str:
    explicit = _first_flat_string(flat, ["engine", "backend", "framework", "server"])
    if explicit:
        return explicit
    source_key = _metric_key(source.stem)
    payload_text = json.dumps(payload, default=str).lower()
    if "vllm" in source_key or "vllm" in payload_text:
        return "vllm"
    if "sglang" in source_key or "sglang" in payload_text:
        return "sglang"
    return "live-engine"


def _first_flat_exact_metric(flat: dict[str, Any], keys: list[str]) -> float | None:
    for key in keys:
        value = flat.get(_metric_key(key))
        number = _metric_float_value(value)
        if number is not None:
            return number
    return None


def _first_flat_metric(flat: dict[str, Any], keys: list[str]) -> float | None:
    for key in keys:
        value = flat.get(_metric_key(key))
        number = _metric_float_value(value)
        if number is not None:
            return number
    normalized = {_metric_key(key) for key in keys}
    for key, value in flat.items():
        if not _flat_key_matches(key, normalized):
            continue
        number = _metric_float_value(value)
        if number is not None:
            return number
    return None


def _first_flat_string(flat: dict[str, Any], keys: list[str]) -> str | None:
    for key in keys:
        value = flat.get(_metric_key(key))
        if isinstance(value, str) and value:
            text = value.strip()
            if text:
                return text
    normalized = {_metric_key(key) for key in keys}
    for key, value in flat.items():
        if not _flat_key_matches(key, normalized):
            continue
        if isinstance(value, str) and value:
            text = value.strip()
            if text:
                return text
    return None


def _first_flat_value(flat: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        normalized_key = _metric_key(key)
        if normalized_key in flat:
            return flat[normalized_key]
    normalized = {_metric_key(key) for key in keys}
    for key, value in flat.items():
        if _flat_key_matches(key, normalized):
            return value
    return None


def _matched_flat_aliases(flat: dict[str, Any], aliases: tuple[str, ...]) -> list[str]:
    normalized = {_metric_key(alias) for alias in aliases}
    return sorted(key for key in flat if _flat_key_matches(key, normalized))


def _flat_key_matches(flat_key: str, normalized_aliases: set[str]) -> bool:
    leaf = flat_key.rsplit(".", 1)[-1]
    if leaf in normalized_aliases:
        return True
    normalized_key = _metric_key(flat_key)
    return any(
        "_" in alias and (normalized_key == alias or normalized_key.endswith(f"_{alias}"))
        for alias in normalized_aliases
    )


def _serving_time_window_metadata(flat: dict[str, Any]) -> dict[str, Any]:
    start_s = _timestamp_seconds(
        _first_flat_value(
            flat,
            [
                "observed_start_time",
                "benchmark_start_time",
                "window_start_time",
                "start_time",
                "started_at",
                "start_time_unix_nano",
                "start",
            ],
        )
    )
    end_s = _timestamp_seconds(
        _first_flat_value(
            flat,
            [
                "observed_end_time",
                "benchmark_end_time",
                "window_end_time",
                "end_time",
                "ended_at",
                "end_time_unix_nano",
                "end",
            ],
        )
    )
    duration_sec = _first_flat_metric(
        flat,
        ["observed_duration_sec", "benchmark_duration_sec", "window_duration_sec", "duration_sec"],
    )
    duration_ms = _first_flat_metric(flat, ["observed_duration_ms", "duration_ms"])
    if duration_sec is None and duration_ms is not None:
        duration_sec = duration_ms / 1000.0
    if start_s is not None and end_s is None and duration_sec is not None:
        end_s = start_s + duration_sec
    if end_s is not None and start_s is None and duration_sec is not None:
        start_s = end_s - duration_sec
    if start_s is None or end_s is None or end_s < start_s:
        return {}
    return {
        "observed_start_s": start_s,
        "observed_end_s": end_s,
        "observed_duration_sec": end_s - start_s,
    }


def _seconds_to_ms(value: float | None) -> float | None:
    if value is None:
        return None
    return value * 1000.0


def _parse_prometheus_text(text: str) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_RE.match(line)
        if match is None:
            continue
        number = _prometheus_float(match.group(3))
        if number is None:
            continue
        samples.append(
            {
                "name": match.group(1),
                "labels": _parse_prometheus_labels(match.group(2) or ""),
                "value": number,
                "timestamp_ms": _prometheus_float(match.group(4))
                if match.group(4) is not None
                else None,
            }
        )
    return samples


def _parse_prometheus_labels(label_block: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for match in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"])*)"', label_block):
        labels[match.group(1)] = match.group(2).replace(r"\"", '"')
    return labels


def _prometheus_float(value: str) -> float | None:
    if value == "+Inf" or value == "Inf":
        return math.inf
    if value == "-Inf":
        return -math.inf
    if value == "NaN":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _engine_label_from_metric_names(source: Path, names: list[Any]) -> str:
    haystack = " ".join([source.stem, *[str(name) for name in names]]).lower()
    if "vllm" in haystack:
        return "vllm"
    if "sglang" in haystack:
        return "sglang"
    return "prometheus"


def _prometheus_metrics(samples: list[dict[str, Any]]) -> dict[str, float | None]:
    p95_latency_ms, p99_latency_ms = _prometheus_latency_quantiles(samples)
    request_count = _prometheus_request_count(samples)
    metrics: dict[str, float | None] = {
        "goodput_requests_per_sec": _prometheus_first_value(
            samples,
            required=("request",),
            any_of=("throughput", "rps", "per_second", "per_sec"),
            forbidden=("running", "waiting", "queued"),
        ),
        "useful_tokens_per_sec": _prometheus_first_value(
            samples,
            required=("tok",),
            any_of=("throughput", "per_second", "per_sec"),
            preferred=("generation", "output"),
        ),
        "p95_latency_ms": p95_latency_ms,
        "p99_latency_ms": p99_latency_ms,
        "request_count": request_count,
        "completed_request_count": _prometheus_first_value(
            samples,
            required=("request", "success"),
            any_of=("total", "count"),
        )
        or request_count,
        "good_request_count": _prometheus_first_value(
            samples,
            required=("request", "success"),
            any_of=("total", "count"),
        )
        or request_count,
        "success_rate": None,
        "duration_sec": None,
    }
    return metrics


def _prometheus_first_value(
    samples: list[dict[str, Any]],
    *,
    required: tuple[str, ...],
    any_of: tuple[str, ...],
    preferred: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
) -> float | None:
    matches: list[tuple[int, float]] = []
    for sample in samples:
        name = _metric_key(str(sample["name"]))
        if any(term not in name for term in required):
            continue
        if not any(term in name for term in any_of):
            continue
        if any(term in name for term in forbidden):
            continue
        value = _float_value(sample["value"])
        if value is None or math.isinf(value):
            continue
        preferred_score = sum(1 for term in preferred if term in name)
        matches.append((preferred_score, value))
    if not matches:
        return None
    return sorted(matches, key=lambda item: item[0], reverse=True)[0][1]


def _prometheus_request_count(samples: list[dict[str, Any]]) -> float | None:
    latency_counts = [
        _float_value(sample["value"])
        for sample in samples
        if "latency" in _metric_key(str(sample["name"]))
        and _metric_key(str(sample["name"])).endswith("count")
    ]
    numeric_latency_counts = [
        value for value in latency_counts if value is not None and not math.isinf(value)
    ]
    if numeric_latency_counts:
        return max(numeric_latency_counts)
    return _prometheus_first_value(
        samples,
        required=("request",),
        any_of=("total", "count"),
        forbidden=("bucket", "running", "waiting", "queued"),
    )


def _prometheus_latency_quantiles(
    samples: list[dict[str, Any]],
) -> tuple[float | None, float | None]:
    histograms: dict[str, list[tuple[float, float]]] = {}
    seconds_histogram: dict[str, bool] = {}
    for sample in samples:
        name = str(sample["name"])
        key = _metric_key(name)
        if not key.endswith("bucket") or "latency" not in key:
            continue
        labels = sample["labels"]
        if not isinstance(labels, dict):
            continue
        le_raw = labels.get("le")
        if le_raw is None:
            continue
        upper_bound = _prometheus_float(le_raw)
        count = _float_value(sample["value"])
        if upper_bound is None or count is None or math.isinf(count):
            continue
        base = name.rsplit("_bucket", 1)[0]
        histograms.setdefault(base, []).append((upper_bound, count))
        seconds_histogram[base] = "seconds" in key or key.endswith("s_bucket")

    if not histograms:
        return None, None

    preferred_base = sorted(
        histograms,
        key=lambda item: (
            "e2e" in _metric_key(item) or "request" in _metric_key(item),
            len(histograms[item]),
        ),
        reverse=True,
    )[0]
    p95 = _histogram_quantile(0.95, histograms[preferred_base])
    p99 = _histogram_quantile(0.99, histograms[preferred_base])
    if seconds_histogram.get(preferred_base, False):
        p95 = _seconds_to_ms(p95)
        p99 = _seconds_to_ms(p99)
    return p95, p99


def _histogram_quantile(q: float, buckets: list[tuple[float, float]]) -> float | None:
    finite_buckets = sorted(buckets, key=lambda item: item[0])
    if not finite_buckets:
        return None
    total = max(count for _, count in finite_buckets)
    if total <= 0:
        return None
    target = q * total
    previous_bound = 0.0
    previous_count = 0.0
    for upper_bound, count in finite_buckets:
        if count < target:
            if not math.isinf(upper_bound):
                previous_bound = upper_bound
            previous_count = count
            continue
        if math.isinf(upper_bound):
            return previous_bound
        bucket_count = count - previous_count
        if bucket_count <= 0:
            return upper_bound
        position = (target - previous_count) / bucket_count
        return previous_bound + (upper_bound - previous_bound) * position
    last_bound = finite_buckets[-1][0]
    return None if math.isinf(last_bound) else last_bound


def _metric_key(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())).strip("_")


def _attach_agent_serving_context(candidates: list[AdvisorCandidate]) -> None:
    agent_candidates = [item for item in candidates if item.source_type == "agent_trace"]
    serving_candidates = [
        item
        for item in candidates
        if item.source_type
        in {
            "live_engine_benchmark",
            "serving_request_trace",
            "prometheus_snapshot",
            "serving_summary",
            "analysis_summary",
        }
    ]
    if not agent_candidates or not serving_candidates:
        return

    for agent in agent_candidates:
        scored_matches = [
            (score, serving)
            for serving in serving_candidates
            for score in [_agent_serving_match_score(agent, serving)]
            if score > 0
        ]
        if not scored_matches:
            continue
        matches = [
            serving
            for _, serving in sorted(
                scored_matches,
                key=lambda item: (
                    item[0],
                    _serving_context_priority(item[1].source_type),
                    item[1].source,
                ),
                reverse=True,
            )
        ][:3]
        best = matches[0]
        agent.metrics["serving_context_count"] = float(len(matches))
        agent.config_metadata["serving_context"] = [
            {
                "source": match.source,
                "source_type": match.source_type,
                "engine_label": match.engine_label,
                "model_id": match.model_id,
                "match_score": _agent_serving_match_score(agent, match),
                "time_overlap_sec": _agent_serving_time_overlap_sec(agent, match),
                "time_overlap_ratio": _agent_serving_time_overlap_ratio(agent, match),
            }
            for match in matches
        ]
        agent.hardware_metadata["serving_context_sources"] = [match.source for match in matches]
        overlap_sec = _agent_serving_time_overlap_sec(agent, best)
        overlap_ratio = _agent_serving_time_overlap_ratio(agent, best)
        if overlap_sec is not None:
            agent.metrics["serving_context_time_overlap_sec"] = overlap_sec
        if overlap_ratio is not None:
            agent.metrics["serving_context_time_overlap_ratio"] = overlap_ratio
        _copy_serving_context_metrics(agent, best)


def _agent_serving_match_score(
    agent: AdvisorCandidate,
    serving: AdvisorCandidate,
) -> int:
    agent_engine = _metric_key(str(agent.config_metadata.get("engine") or agent.engine_label))
    serving_engine = _metric_key(str(serving.config_metadata.get("engine") or serving.engine_label))
    if not agent_engine or not serving_engine:
        return 0
    score = 0
    if (
        agent_engine == serving_engine
        or agent_engine in serving_engine
        or serving_engine in agent_engine
    ):
        score += 3
    else:
        return 0

    agent_model = _metric_key(str(agent.model_id or agent.config_metadata.get("model_id") or ""))
    serving_model = _metric_key(
        str(serving.model_id or serving.config_metadata.get("model_id") or "")
    )
    if agent_model and serving_model:
        if agent_model == serving_model:
            score += 3
        else:
            return 0

    agent_pool = _metric_key(str(agent.config_metadata.get("gpu_pool") or ""))
    serving_pool = _metric_key(str(serving.config_metadata.get("gpu_pool") or ""))
    if agent_pool and serving_pool:
        if agent_pool == serving_pool:
            score += 1
        elif agent_pool != "unknown_pool" and serving_pool != "unknown_pool":
            return 0

    overlap_sec = _agent_serving_time_overlap_sec(agent, serving)
    if overlap_sec is not None:
        if overlap_sec <= 0:
            return 0
        overlap_ratio = _agent_serving_time_overlap_ratio(agent, serving) or 0.0
        score += 2 if overlap_ratio >= 0.5 else 1

    return score


def _serving_context_priority(source_type: str) -> int:
    priorities = {
        "serving_request_trace": 4,
        "live_engine_benchmark": 3,
        "prometheus_snapshot": 2,
        "serving_summary": 1,
        "analysis_summary": 1,
    }
    return priorities.get(source_type, 0)


def _agent_serving_time_overlap_sec(
    agent: AdvisorCandidate,
    serving: AdvisorCandidate,
) -> float | None:
    agent_start = _float_value(agent.config_metadata.get("trace_start_s"))
    agent_end = _float_value(agent.config_metadata.get("trace_end_s"))
    serving_start = _float_value(serving.config_metadata.get("observed_start_s"))
    serving_end = _float_value(serving.config_metadata.get("observed_end_s"))
    if (
        agent_start is None
        or agent_end is None
        or serving_start is None
        or serving_end is None
        or agent_end < agent_start
        or serving_end < serving_start
    ):
        return None
    return max(0.0, min(agent_end, serving_end) - max(agent_start, serving_start))


def _agent_serving_time_overlap_ratio(
    agent: AdvisorCandidate,
    serving: AdvisorCandidate,
) -> float | None:
    overlap_sec = _agent_serving_time_overlap_sec(agent, serving)
    agent_start = _float_value(agent.config_metadata.get("trace_start_s"))
    agent_end = _float_value(agent.config_metadata.get("trace_end_s"))
    if overlap_sec is None or agent_start is None or agent_end is None or agent_end <= agent_start:
        return None
    return _ratio(overlap_sec, agent_end - agent_start)


def _copy_serving_context_metrics(
    agent: AdvisorCandidate,
    serving: AdvisorCandidate,
) -> None:
    context_mapping = {
        "goodput_requests_per_sec": "serving_goodput_requests_per_sec",
        "useful_tokens_per_sec": "serving_useful_tokens_per_sec",
        "p95_latency_ms": "serving_p95_latency_ms",
        "p99_latency_ms": "serving_p99_latency_ms",
        "p95_ttft_ms": "serving_p95_ttft_ms",
        "p95_tpot_ms": "serving_p95_tpot_ms",
        "cache_hit_ratio": "serving_cache_hit_ratio",
    }
    for source_key, target_key in context_mapping.items():
        value = serving.metrics.get(source_key)
        if value is not None:
            agent.metrics[target_key] = value

    fill_if_missing = [
        "useful_tokens_per_sec",
        "static_context_tokens_estimated",
        "cacheable_prefix_tokens_estimated",
        "cache_layout_opportunity_tokens",
        "cache_layout_opportunity_ratio",
        "joules_per_output_token",
        "facility_joules_per_output_token",
        "water_ml_per_output_token",
        "good_output_tokens_per_liter",
        "max_temp_c",
        "throttle_residency_sec",
        "throttle_risk_residency_sec",
        "throttle_sample_count",
        "throttle_thermal_sample_count",
        "throttle_power_sample_count",
        "throttle_hw_slowdown_sample_count",
    ]
    for key in fill_if_missing:
        if agent.metrics.get(key) is None and serving.metrics.get(key) is not None:
            agent.metrics[key] = serving.metrics[key]

    for key in ["safe_temp_limit_c", "gpu_name"]:
        if agent.config_metadata.get(key) is None and serving.config_metadata.get(key) is not None:
            agent.config_metadata[key] = serving.config_metadata[key]
    if (
        agent.config_metadata.get("static_context_position") in (None, "unknown")
        and serving.config_metadata.get("static_context_position") is not None
    ):
        agent.config_metadata["static_context_position"] = serving.config_metadata[
            "static_context_position"
        ]


def _derive_cost_and_facility_metrics(
    candidates: list[AdvisorCandidate],
    config: AdvisorConfig,
) -> None:
    for candidate in candidates:
        tokens_per_sec = _first_metric(
            candidate,
            ["useful_tokens_per_sec", "goodput_output_tokens_per_sec"],
        )
        if config.cost_per_gpu_hour_usd > 0 and tokens_per_sec is not None and tokens_per_sec > 0:
            candidate.metrics["cost_per_1m_output_tokens_usd"] = (
                config.cost_per_gpu_hour_usd / (tokens_per_sec * 3600.0) * 1_000_000.0
            )
        if candidate.metrics.get("facility_joules_per_output_token") is None:
            joules = candidate.metrics.get("joules_per_output_token")
            if joules is not None:
                candidate.metrics["facility_joules_per_output_token"] = joules * config.facility_pue
        if candidate.metrics.get("water_ml_per_output_token") is None:
            facility_joules = candidate.metrics.get("facility_joules_per_output_token")
            if facility_joules is not None:
                kwh_per_token = facility_joules / 3_600_000.0
                candidate.metrics["water_ml_per_output_token"] = (
                    kwh_per_token * config.facility_wue_l_per_kwh * 1000.0
                )


def _score_candidates(candidates: list[AdvisorCandidate], config: AdvisorConfig) -> None:
    groups: dict[str, list[AdvisorCandidate]] = {}
    for candidate in candidates:
        groups.setdefault(candidate.workload_label, []).append(candidate)

    for group in groups.values():
        group_metrics = {
            "goodput": [_goodput_metric(item) for item in group],
            "latency": [_latency_metric(item) for item in group],
            "energy": [_energy_metric(item) for item in group],
            "thermal_debt": [item.metrics.get("thermal_debt_c_s") for item in group],
            "max_temp": [item.metrics.get("max_temp_c") for item in group],
            "throttle": [_thermal_throttle_metric(item) for item in group],
            "water_low": [item.metrics.get("water_ml_per_output_token") for item in group],
            "water_high": [item.metrics.get("good_output_tokens_per_liter") for item in group],
            "reliability": [_reliability_metric(item) for item in group],
        }
        for candidate in group:
            components = {
                "goodput": _normalize_high(_goodput_metric(candidate), group_metrics["goodput"]),
                "latency": _normalize_low(_latency_metric(candidate), group_metrics["latency"]),
                "energy": _normalize_low(_energy_metric(candidate), group_metrics["energy"]),
                "thermal": _average_scores(
                    [
                        _normalize_low(
                            candidate.metrics.get("thermal_debt_c_s"),
                            group_metrics["thermal_debt"],
                        ),
                        _normalize_low(
                            candidate.metrics.get("max_temp_c"), group_metrics["max_temp"]
                        ),
                        _normalize_low(
                            _thermal_throttle_metric(candidate),
                            group_metrics["throttle"],
                        ),
                    ]
                ),
                "water": _water_component(candidate, group_metrics),
                "reliability": _normalize_high(
                    _reliability_metric(candidate),
                    group_metrics["reliability"],
                ),
            }
            candidate.score_components = components
            candidate.score = round(_weighted_score(components, config) * 100.0, 3)
            candidate.risk_flags = _risk_flags(candidate, config)
            candidate.warnings = _candidate_warnings(candidate)
            candidate.eligible, candidate.eligibility_reasons = _eligibility(
                candidate,
                config,
            )
            candidate.confidence = _confidence(candidate)


def _ordered_candidates(candidates: list[AdvisorCandidate]) -> list[AdvisorCandidate]:
    return sorted(
        candidates,
        key=lambda item: (
            int(_is_recommendable_candidate(item)),
            int(item.eligible),
            item.score,
            item.score_components.get("thermal", 0.0),
        ),
        reverse=True,
    )


def _is_recommendable_candidate(candidate: AdvisorCandidate) -> bool:
    return candidate.source_type != "telemetry_artifact"


def _weighted_score(components: dict[str, float], config: AdvisorConfig) -> float:
    weights = config.weights
    weighted = (
        weights.goodput * components["goodput"]
        + weights.latency * components["latency"]
        + weights.energy * components["energy"]
        + weights.thermal * components["thermal"]
        + weights.water * components["water"]
        + weights.reliability * components["reliability"]
    )
    total = (
        weights.goodput
        + weights.latency
        + weights.energy
        + weights.thermal
        + weights.water
        + weights.reliability
    )
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, weighted / total))


def _recommend(candidates: list[AdvisorCandidate]) -> list[AdvisorRecommendation]:
    ordered = _ordered_candidates(candidates)
    recommendable_candidates = [
        candidate for candidate in candidates if _is_recommendable_candidate(candidate)
    ]
    recommendation_candidates = recommendable_candidates or candidates
    eligible_candidates = [
        candidate for candidate in recommendation_candidates if candidate.eligible
    ]
    recommendation_pool = eligible_candidates or recommendation_candidates
    recommendations: list[AdvisorRecommendation] = []
    protected_candidate_ids: set[str] = set()
    score_median = median([candidate.score for candidate in recommendation_candidates])
    best = next(
        (candidate for candidate in ordered if candidate in recommendation_candidates),
        ordered[0],
    )
    protected_candidate_ids.add(best.candidate_id)
    best_label = "best_overall" if best.eligible else "best_available_with_risk"
    recommendations.append(
        AdvisorRecommendation(
            recommendation_type=best_label,
            target=best.candidate_id,
            suggested_action=f"Prefer {best.engine_label} for {best.workload_label}",
            expected_delta=f"{best.score - score_median:+.1f} advisor-score points vs median",
            confidence=best.confidence,
            rationale=(
                "Highest weighted mix of SLO-goodput, latency, energy, thermal risk, "
                "water proxy, and reliability."
            ),
        )
    )

    low_risk = sorted(
        recommendation_pool,
        key=lambda item: (
            int(item.eligible),
            item.score_components.get("thermal", 0.0),
            item.score,
        ),
        reverse=True,
    )[0]
    protected_candidate_ids.add(low_risk.candidate_id)
    recommendations.append(
        AdvisorRecommendation(
            recommendation_type="best_low_risk_thermal",
            target=low_risk.candidate_id,
            suggested_action=f"Use {low_risk.engine_label} when thermal risk matters most",
            expected_delta=f"thermal component {low_risk.score_components.get('thermal', 0.0):.3f}",
            confidence=low_risk.confidence,
            rationale="Best thermal-risk score from debt, max temperature, and throttle signals.",
        )
    )

    energy_candidates = [
        candidate
        for candidate in recommendation_pool
        if _energy_per_token_metric(candidate) is not None
    ]
    if energy_candidates:
        best_energy = min(
            energy_candidates,
            key=lambda item: _energy_per_token_metric(item) or math.inf,
        )
        protected_candidate_ids.add(best_energy.candidate_id)
        recommendations.append(
            AdvisorRecommendation(
                recommendation_type="best_energy_per_token",
                target=best_energy.candidate_id,
                suggested_action=f"Use {best_energy.engine_label} for energy-sensitive serving",
                expected_delta=_energy_per_token_delta(best_energy, energy_candidates),
                confidence=best_energy.confidence,
                rationale=(
                    "Lowest observed joules/output-token or facility "
                    "joules/output-token among comparable data."
                ),
            )
        )

    agent_recommendations = _agent_trace_recommendations(recommendation_pool)
    recommendations.extend(agent_recommendations)
    protected_candidate_ids.update(
        recommendation.target for recommendation in agent_recommendations
    )

    cache_recommendations = _cache_event_recommendations(recommendation_pool)
    recommendations.extend(cache_recommendations)
    protected_candidate_ids.update(
        recommendation.target for recommendation in cache_recommendations
    )

    for candidate in _avoid_candidates(candidates, protected_candidate_ids)[:5]:
        recommendations.append(
            AdvisorRecommendation(
                recommendation_type="avoid_config",
                target=candidate.candidate_id,
                suggested_action=f"Avoid {candidate.engine_label} for {candidate.workload_label}",
                expected_delta=f"score {candidate.score:.1f}",
                confidence=candidate.confidence,
                rationale=", ".join(candidate.risk_flags) or "Low advisor score.",
            )
        )

    return recommendations


def _agent_trace_recommendations(
    candidates: list[AdvisorCandidate],
) -> list[AdvisorRecommendation]:
    recommendations: list[AdvisorRecommendation] = []
    for candidate in _ordered_candidates(
        [item for item in candidates if item.source_type == "agent_trace"]
    ):
        metrics = candidate.metrics
        repeated_prefix_ratio = metrics.get("repeated_prefix_ratio")
        cache_reuse_score = metrics.get("cache_reuse_score")
        cache_layout_opportunity_tokens = metrics.get("cache_layout_opportunity_tokens")
        cache_layout_opportunity_ratio = metrics.get("cache_layout_opportunity_ratio")
        static_context_tokens_estimated = metrics.get("static_context_tokens_estimated")
        session_affinity_value = metrics.get("session_affinity_value")
        agent_locality_candidate_signal = metrics.get("agent_locality_candidate_signal")
        agent_locality_session_worker_switch_count = metrics.get(
            "agent_locality_session_worker_switch_count"
        )
        agent_locality_lease_reused_count = metrics.get(
            "agent_locality_lease_reused_count"
        )
        agent_locality_lease_expired_count = metrics.get(
            "agent_locality_lease_expired_count"
        )
        agent_locality_lease_active_ratio = metrics.get(
            "agent_locality_lease_active_ratio"
        )
        agent_locality_lease_reuse_ratio = metrics.get(
            "agent_locality_lease_reuse_ratio"
        )
        agent_locality_lease_ms_median = metrics.get(
            "agent_locality_lease_ms_median"
        )
        tool_wait_ratio = metrics.get("tool_wait_ratio")
        prefill_decode_ratio = metrics.get("prefill_decode_ratio")
        fanout_sequential_signal = metrics.get("fanout_sequential_signal")
        short_priority_dispatch_signal = metrics.get("short_priority_dispatch_signal")
        long_prefill_request_count = metrics.get("long_prefill_request_count")
        short_followup_request_count = metrics.get("short_followup_request_count")
        short_followup_competing_prefill_count = metrics.get(
            "short_followup_competing_prefill_count"
        )
        response_cache_dedup_signal = metrics.get("response_cache_dedup_signal")
        response_cache_hit_ratio = metrics.get("response_cache_hit_ratio")
        response_cache_duplicate_observation_count = metrics.get(
            "response_cache_duplicate_observation_count"
        )
        response_cache_duplicate_key_ratio = metrics.get(
            "response_cache_duplicate_key_ratio"
        )
        context_compaction_signal = metrics.get("context_compaction_signal")
        context_compaction_opportunity_tokens = metrics.get(
            "context_compaction_opportunity_tokens"
        )
        context_compaction_ratio = metrics.get("context_compaction_ratio")
        llm_calls_per_workflow = metrics.get("llm_calls_per_workflow")

        telemetry_window_sample_count = metrics.get("telemetry_window_sample_count")
        if telemetry_window_sample_count is not None and telemetry_window_sample_count > 0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_gpu_telemetry_window",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Review overlapping GPU telemetry for {candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{telemetry_window_sample_count:.0f} telemetry sample(s), "
                        "max temp "
                        f"{_format_optional(metrics.get('telemetry_window_max_temp_c'))} C"
                    ),
                    confidence=min(candidate.confidence, 0.84),
                    rationale=(
                        "This row has GPU samples in the same time window as the agent "
                        "workflow. Use the overlap to explain energy, thermal debt, and "
                        "throttle risk before changing placement or power settings."
                    ),
                )
            )

        serving_context_count = metrics.get("serving_context_count")
        if serving_context_count is not None and serving_context_count > 0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_serving_context",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Review joined trace and serving evidence for {candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"joined {serving_context_count:.0f} serving context artifact(s)"
                    ),
                    confidence=min(candidate.confidence, 0.84),
                    rationale=(
                        "This row combines workflow shape with live-engine or "
                        "serving metrics. Use it as an evidence packet before "
                        "turning recommendations into config changes."
                    ),
                )
            )

        if (
            cache_layout_opportunity_tokens is not None
            and cache_layout_opportunity_tokens >= 256.0
        ):
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_prompt_layout_canonicalization",
                    target=candidate.candidate_id,
                    suggested_action=(
                        "Move stable system/developer/retrieval context before "
                        f"per-step dynamic text for {candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"~{cache_layout_opportunity_tokens:.0f} repeated tokens can move "
                        f"into the cacheable prefix; opportunity ratio "
                        f"{_format_ratio(cache_layout_opportunity_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.82),
                    rationale=(
                        "The trace shows large repeated static context behind "
                        "request-specific text. Canonicalize prompt layout so invariant "
                        "context comes first, then rerun the packet with prefix caching "
                        "enabled to verify TTFT and prefill latency."
                    ),
                )
            )

        if (session_affinity_value is not None and session_affinity_value >= 0.55) or (
            repeated_prefix_ratio is not None and repeated_prefix_ratio >= 0.40
        ):
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_session_affinity",
                    target=candidate.candidate_id,
                    suggested_action=(f"Preserve session affinity for {candidate.workload_label}"),
                    expected_delta=(
                        "observed session-affinity value "
                        f"{_format_optional(session_affinity_value)}, repeated-prefix "
                        f"{_format_ratio(repeated_prefix_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.82),
                    rationale=(
                        "Trace shows repeated prefix/cache keys across the workflow family. "
                        "Keep related agent steps near their KV cache before testing "
                        "cross-pool load balancing."
                    ),
                )
            )

        if (
            agent_locality_candidate_signal is not None
            and agent_locality_candidate_signal >= 1.0
        ):
            routing_policy = str(
                candidate.config_metadata.get("routing_policy") or "unknown"
            )
            if routing_policy == "agent-locality-lease":
                suggested_action = (
                    f"Keep Agent Locality Leases in the routing comparison for "
                    f"{candidate.workload_label}"
                )
            else:
                suggested_action = (
                    f"Benchmark bounded Agent Locality Leases for "
                    f"{candidate.workload_label}"
                )
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_locality_lease_routing",
                    target=candidate.candidate_id,
                    suggested_action=suggested_action,
                    expected_delta=(
                        f"{_format_optional(agent_locality_session_worker_switch_count)} "
                        "session worker switch(es), "
                        f"{_format_optional(agent_locality_lease_reused_count)} lease "
                        "reuse(s), "
                        f"{_format_optional(agent_locality_lease_expired_count)} "
                        "expiry event(s), active ratio "
                        f"{_format_ratio(agent_locality_lease_active_ratio)}, reuse ratio "
                        f"{_format_ratio(agent_locality_lease_reuse_ratio)}, median lease "
                        f"{_format_optional(agent_locality_lease_ms_median)} ms"
                    ),
                    confidence=min(candidate.confidence, 0.81),
                    rationale=(
                        "The trace has safe worker-locality evidence for an agent "
                        "workflow. A bounded lease can preserve hot prefix locality "
                        "during high-value turns while releasing the session after "
                        "expiry, so compare it against round-robin and static session "
                        "affinity before making routing changes."
                    ),
                )
            )

        if cache_reuse_score is not None and cache_reuse_score >= 0.50:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_cache_reuse",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Audit prefix/KV cache retention for {candidate.workload_label}"
                    ),
                    expected_delta=f"observed cache-reuse score {_format_optional(cache_reuse_score)}",
                    confidence=min(candidate.confidence, 0.80),
                    rationale=(
                        "The trace has enough repeated context to make cache behavior a "
                        "first-class placement signal. Validate with engine cache hit/miss "
                        "metrics before changing routing."
                    ),
                )
            )

        if tool_wait_ratio is not None and tool_wait_ratio >= 0.25:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_tool_wait_window",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Use tool-wait gaps as rebatching and cooling windows for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=f"observed tool-wait ratio {_format_ratio(tool_wait_ratio)}",
                    confidence=min(candidate.confidence, 0.78),
                    rationale=(
                        "Agent workflows naturally pause for tools and retrieval. Those gaps "
                        "are candidates for read-only analysis of prefill scheduling, hot-pool "
                        "avoidance, and cache-preserving placement."
                    ),
                )
            )

        if fanout_sequential_signal is not None and fanout_sequential_signal >= 1.0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_parallel_fanout_batching",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Release independent post-tool LLM branches together for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{_format_optional(llm_calls_per_workflow)} LLM calls/workflow, "
                        f"tool-wait ratio {_format_ratio(tool_wait_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.78),
                    rationale=(
                        "The trace explicitly marks independent agent branches as "
                        "sequential. Batch their release after the shared tool wait so "
                        "the serving engine can decode-batch parallel branches; verify "
                        "workflow wall time and per-request tail latency together."
                    ),
                )
            )

        if (
            short_priority_dispatch_signal is not None
            and short_priority_dispatch_signal >= 1.0
        ):
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_short_priority_dispatch",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Prioritize short post-tool calls before long prefills for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{_format_optional(short_followup_competing_prefill_count)} "
                        "of "
                        f"{_format_optional(short_followup_request_count)} short "
                        "followup(s) behind "
                        f"{_format_optional(long_prefill_request_count)} long-prefill "
                        "request(s)"
                    ),
                    confidence=min(candidate.confidence, 0.78),
                    rationale=(
                        "The trace marks short post-tool followups competing with "
                        "long context-building prefills. Give latency-sensitive "
                        "short calls a brief admission head start or a reserved lane, "
                        "then verify short TTFT, short p95 latency, and total workflow "
                        "duration against the long-first baseline."
                    ),
                )
            )

        if response_cache_dedup_signal is not None and response_cache_dedup_signal >= 1.0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_response_cache_dedup",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Deduplicate identical deterministic LLM subcalls for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{_format_optional(response_cache_duplicate_observation_count)} "
                        "duplicate observation(s), hit ratio "
                        f"{_format_ratio(response_cache_hit_ratio)}, duplicate-key ratio "
                        f"{_format_ratio(response_cache_duplicate_key_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.80),
                    rationale=(
                        "The trace exposes repeated sanitized response-cache keys with "
                        "little or no cache reuse. For deterministic classification, "
                        "routing, validation, or planning subcalls, serve exact duplicate "
                        "payloads from an application response cache and verify avoided "
                        "GPU calls, wall time, and correctness guardrails against a "
                        "no-cache baseline."
                    ),
                )
            )

        if context_compaction_signal is not None and context_compaction_signal >= 1.0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_context_compaction",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Compact carried tool/history context for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"~{_format_optional(context_compaction_opportunity_tokens)} "
                        "tokens of carried history can be removed from repeated "
                        "LLM turns; compact/full ratio "
                        f"{_format_ratio(context_compaction_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.80),
                    rationale=(
                        "The trace shows agent turns carrying large sanitized "
                        "history blocks even though a compact state would preserve "
                        "the required working memory. Replace raw prior tool/history "
                        "text with a bounded state summary, then verify prompt tokens, "
                        "TTFT, latency, and task quality against the full-history "
                        "baseline."
                    ),
                )
            )

        if (
            tool_wait_ratio is not None
            and tool_wait_ratio >= 0.20
            and static_context_tokens_estimated is not None
            and static_context_tokens_estimated >= 256.0
            and (cache_reuse_score is None or cache_reuse_score <= 0.25)
        ):
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_prefix_prewarm_candidate",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Prewarm stable prefixes during tool waits for {candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{static_context_tokens_estimated:.0f} static tokens, "
                        f"tool-wait ratio {_format_ratio(tool_wait_ratio)}, "
                        f"cache score {_format_optional(cache_reuse_score)}"
                    ),
                    confidence=min(candidate.confidence, 0.78),
                    rationale=(
                        "The trace has long stable context and enough idle/tool-wait "
                        "time, but little observed cache reuse. Send a tiny sanitized "
                        "prefix-only request to the intended worker during the wait, "
                        "then verify post-tool TTFT against a no-prewarm baseline."
                    ),
                )
            )

        if prefill_decode_ratio is not None and prefill_decode_ratio >= 2.0:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_prefill_heavy",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Treat {candidate.workload_label} as prefill-heavy when comparing pools"
                    ),
                    expected_delta=f"observed prefill/decode ratio {prefill_decode_ratio:.2f}",
                    confidence=min(candidate.confidence, 0.76),
                    rationale=(
                        "Large repeated context means TTFT, cache locality, and prefill "
                        "concurrency should matter more than raw decode throughput."
                    ),
                )
            )
        elif prefill_decode_ratio is not None and prefill_decode_ratio <= 0.75:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="agent_decode_heavy",
                    target=candidate.candidate_id,
                    suggested_action=(f"Preserve decode capacity for {candidate.workload_label}"),
                    expected_delta=f"observed prefill/decode ratio {prefill_decode_ratio:.2f}",
                    confidence=min(candidate.confidence, 0.76),
                    rationale=(
                        "Decode-heavy workflow families are sensitive to TPOT, batching, and "
                        "hot-GPU throttle risk. Compare them separately from prefill-heavy "
                        "families."
                    ),
                )
            )

        if len(recommendations) >= 8:
            break
    return recommendations[:8]


def _cache_event_recommendations(
    candidates: list[AdvisorCandidate],
) -> list[AdvisorRecommendation]:
    recommendations: list[AdvisorRecommendation] = []
    cache_candidates = _ordered_candidates(
        [item for item in candidates if item.source_type == "cache_events"]
    )
    for candidate in cache_candidates:
        metrics = candidate.metrics
        cache_hit_ratio = metrics.get("cache_hit_ratio")
        cache_hit_count = metrics.get("cache_hit_count") or 0.0
        artifact_match_count = metrics.get("artifact_match_count") or 0.0
        session_worker_spread = metrics.get("session_worker_spread")
        session_gpu_pool_spread = metrics.get("session_gpu_pool_spread")
        worker_count = metrics.get("worker_count") or 0.0
        gpu_pool_count = metrics.get("gpu_pool_count") or 0.0
        session_count = metrics.get("session_count") or 0.0
        reuse_signal = (
            cache_hit_count > 0
            or artifact_match_count > 0
            or (metrics.get("repeated_prefix_ratio") or 0.0) > 0.0
        )
        spread_signal = (
            (session_worker_spread is not None and session_worker_spread > 1.0)
            or (session_gpu_pool_spread is not None and session_gpu_pool_spread > 1.0)
            or worker_count > max(1.0, session_count)
            or gpu_pool_count > 1.0
        )
        if reuse_signal and spread_signal:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="cache_session_affinity_loss",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Keep {candidate.workload_label} sessions sticky near their "
                        "cache artifacts"
                    ),
                    expected_delta=(
                        f"{worker_count:.0f} worker(s), {gpu_pool_count:.0f} GPU "
                        f"pool(s), cache hit ratio {_format_ratio(cache_hit_ratio)}"
                    ),
                    confidence=min(candidate.confidence, 0.82),
                    rationale=(
                        "Cache/session events show reusable artifacts while sessions are "
                        "spread across workers or GPU pools. Round-robin placement may be "
                        "destroying KV locality."
                    ),
                )
            )

        eviction_count = metrics.get("artifact_eviction_count") or 0.0
        restore_count = metrics.get("artifact_restore_count") or 0.0
        evictions_per_session = metrics.get("evictions_per_session")
        if (
            eviction_count >= 3.0
            or (evictions_per_session is not None and evictions_per_session >= 1.0)
            or (eviction_count > 0.0 and restore_count > 0.0)
        ):
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="cache_eviction_pressure",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Investigate KV/cache residency pressure for {candidate.workload_label}"
                    ),
                    expected_delta=(
                        f"{eviction_count:.0f} eviction(s), {restore_count:.0f} "
                        f"restore(s), evictions/session "
                        f"{_format_optional(evictions_per_session)}"
                    ),
                    confidence=min(candidate.confidence, 0.80),
                    rationale=(
                        "Artifacts are evicted or restored often enough to make cache "
                        "residency unstable. Validate whether tool waits, HBM pressure, "
                        "or placement churn are forcing reusable KV out of fast memory."
                    ),
                )
            )

        restore_latency_p95_ms = metrics.get("restore_latency_p95_ms")
        transfer_latency_p95_ms = metrics.get("transfer_latency_p95_ms")
        high_restore = restore_latency_p95_ms is not None and restore_latency_p95_ms >= 250.0
        high_transfer = transfer_latency_p95_ms is not None and transfer_latency_p95_ms >= 250.0
        if high_restore or high_transfer:
            recommendations.append(
                AdvisorRecommendation(
                    recommendation_type="cache_transfer_cost_warning",
                    target=candidate.candidate_id,
                    suggested_action=(
                        f"Measure resumed-step TTFT before expanding offload for "
                        f"{candidate.workload_label}"
                    ),
                    expected_delta=(
                        "restore p95 "
                        f"{_format_optional(restore_latency_p95_ms)} ms, transfer p95 "
                        f"{_format_optional(transfer_latency_p95_ms)} ms"
                    ),
                    confidence=min(candidate.confidence, 0.78),
                    rationale=(
                        "Cache restore or transfer latency is high enough that offload may "
                        "save HBM while hurting resumed agent steps."
                    ),
                )
            )

        if len(recommendations) >= 8:
            break

    agent_candidates = _ordered_candidates(
        [item for item in candidates if item.source_type == "agent_trace"]
    )
    for agent in agent_candidates:
        tool_wait_ratio = agent.metrics.get("tool_wait_ratio")
        if tool_wait_ratio is None or tool_wait_ratio < 0.25:
            continue
        matching_cache = [
            cache for cache in cache_candidates if _cache_agent_match_score(agent, cache) > 0
        ]
        if not matching_cache:
            continue
        cache = sorted(
            matching_cache,
            key=lambda item: (
                _cache_agent_match_score(agent, item),
                item.metrics.get("artifact_restore_count") or 0.0,
                item.metrics.get("residency_gpu_count") or 0.0,
            ),
            reverse=True,
        )[0]
        cache_metrics = cache.metrics
        restore_count = cache_metrics.get("artifact_restore_count") or 0.0
        transfer_count = cache_metrics.get("artifact_transfer_count") or 0.0
        eviction_count = cache_metrics.get("artifact_eviction_count") or 0.0
        gpu_residency = cache_metrics.get("residency_gpu_count") or 0.0
        if restore_count + transfer_count + eviction_count + gpu_residency <= 0.0:
            continue
        recommendations.append(
            AdvisorRecommendation(
                recommendation_type="cache_tool_wait_parking_candidate",
                target=agent.candidate_id,
                suggested_action=(
                    f"Evaluate cache offload/restore policy for tool-wait sessions in "
                    f"{agent.workload_label}"
                ),
                expected_delta=(
                    f"tool-wait ratio {_format_ratio(tool_wait_ratio)}, "
                    f"{restore_count:.0f} restore(s), {transfer_count:.0f} transfer(s)"
                ),
                confidence=min(agent.confidence, cache.confidence, 0.76),
                rationale=(
                    "Agent traces show tool waits and cache events show artifacts moving "
                    "or remaining resident during those gaps. This is a candidate for "
                    "parking KV outside GPU HBM, with restore latency checked before any "
                    "production change."
                ),
            )
        )
        if len(recommendations) >= 10:
            break

    return recommendations[:10]


def _cache_agent_match_score(
    agent: AdvisorCandidate,
    cache: AdvisorCandidate,
) -> int:
    score = 0
    if _metric_key(agent.workload_label) == _metric_key(cache.workload_label):
        score += 4
    agent_family = _metric_key(str(agent.config_metadata.get("workflow_family") or ""))
    cache_family = _metric_key(str(cache.config_metadata.get("workflow_family") or ""))
    if agent_family and cache_family and agent_family == cache_family:
        score += 3
    agent_engine = _metric_key(str(agent.config_metadata.get("engine") or agent.engine_label))
    cache_engine = _metric_key(str(cache.config_metadata.get("engine") or cache.engine_label))
    if agent_engine and cache_engine:
        if (
            agent_engine == cache_engine
            or agent_engine in cache_engine
            or cache_engine in agent_engine
        ):
            score += 2
        else:
            return score
    agent_model = _metric_key(str(agent.model_id or agent.config_metadata.get("model_id") or ""))
    cache_model = _metric_key(str(cache.model_id or cache.config_metadata.get("model_id") or ""))
    if agent_model and cache_model and agent_model != "unknown_model":
        if agent_model == cache_model:
            score += 2
        else:
            return score
    return score


def _current_vs_recommended(
    candidates: list[AdvisorCandidate],
    config: AdvisorConfig,
) -> tuple[str | None, str | None, list[AdvisorCurrentComparison]]:
    current_policy, policy_source = _resolve_current_policy(candidates, config)
    if current_policy is None:
        return None, None, []

    normalized_current_policy = _policy_key(current_policy)
    current_by_workload: dict[str, AdvisorCandidate] = {}
    for candidate in _ordered_candidates(candidates):
        if (
            _policy_key(candidate.policy_name or candidate.engine_label)
            != normalized_current_policy
        ):
            continue
        current_by_workload.setdefault(candidate.workload_label, candidate)

    if not current_by_workload:
        return current_policy, policy_source, []

    comparisons: list[AdvisorCurrentComparison] = []
    for workload_label in sorted(current_by_workload):
        workload_candidates = [
            candidate for candidate in candidates if candidate.workload_label == workload_label
        ]
        if not workload_candidates:
            continue
        current = current_by_workload[workload_label]
        recommended = _ordered_candidates(workload_candidates)[0]
        comparisons.append(
            AdvisorCurrentComparison(
                workload_label=workload_label,
                current_candidate=current.candidate_id,
                recommended_candidate=recommended.candidate_id,
                current_policy=current.engine_label,
                recommended_policy=recommended.engine_label,
                score_delta=round(recommended.score - current.score, 3),
                goodput_delta_pct=_metric_delta_pct(
                    current,
                    recommended,
                    metric_fn=_goodput_metric,
                    lower_is_better=False,
                ),
                latency_delta_pct=_metric_delta_pct(
                    current,
                    recommended,
                    metric_fn=_latency_metric,
                    lower_is_better=True,
                ),
                energy_delta_pct=_metric_delta_pct(
                    current,
                    recommended,
                    metric_fn=_energy_metric,
                    lower_is_better=True,
                ),
                thermal_debt_delta_pct=_metric_delta_pct(
                    current,
                    recommended,
                    metric_fn=lambda item: item.metrics.get("thermal_debt_c_s"),
                    lower_is_better=True,
                ),
                recommended_eligible=recommended.eligible,
                confidence=min(current.confidence, recommended.confidence),
                rationale=_comparison_rationale(current, recommended),
            )
        )
    return current_policy, policy_source, comparisons


def _advisor_diagnostics(candidates: list[AdvisorCandidate]) -> list[dict[str, Any]]:
    grouped: dict[str, list[AdvisorCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.workload_label, []).append(candidate)

    diagnostics: list[dict[str, Any]] = []
    for workload_label, group in grouped.items():
        reference = _diagnostic_reference_candidate(group)
        if reference is None:
            continue
        for candidate in group:
            if candidate.candidate_id == reference.candidate_id:
                continue
            diagnostics.extend(
                _candidate_diagnostics(
                    candidate=candidate,
                    reference=reference,
                    workload_label=workload_label,
                )
            )
    diagnostics.sort(
        key=lambda item: (
            _diagnostic_severity_rank(str(item.get("severity") or "")),
            abs(_float_value(item.get("goodput_delta_pct")) or 0.0),
            abs(_float_value(item.get("thermal_debt_delta_c_s")) or 0.0),
        ),
        reverse=True,
    )
    return diagnostics[:25]


def _diagnostic_reference_candidate(
    candidates: list[AdvisorCandidate],
) -> AdvisorCandidate | None:
    for candidate in candidates:
        reference_label = candidate.config_metadata.get("reference_label")
        if not reference_label:
            continue
        reference_key = _policy_key(str(reference_label))
        for item in candidates:
            if _policy_key(item.engine_label) == reference_key:
                return item
    for label in ("fifo", "noop", "no-control", "baseline"):
        for candidate in candidates:
            if label in _policy_key(candidate.engine_label):
                return candidate
    return None


def _candidate_diagnostics(
    *,
    candidate: AdvisorCandidate,
    reference: AdvisorCandidate,
    workload_label: str,
) -> list[dict[str, Any]]:
    if candidate.source_type != "external_serving_comparison":
        return []

    goodput_delta = _direct_metric_delta_pct(
        candidate,
        reference,
        metric_fn=_goodput_metric,
    )
    p95_delta = _direct_metric_delta_pct(
        candidate,
        reference,
        metric_fn=lambda item: item.metrics.get("p95_latency_ms"),
    )
    energy_delta = _direct_metric_delta_pct(
        candidate,
        reference,
        metric_fn=_energy_metric,
    )
    debt_delta = _direct_metric_delta(
        candidate,
        reference,
        metric_fn=lambda item: item.metrics.get("thermal_debt_c_s"),
    )
    max_temp_delta = _direct_metric_delta(
        candidate,
        reference,
        metric_fn=lambda item: item.metrics.get("max_temp_c"),
    )
    delay_ms = _float_value(candidate.config_metadata.get("scheduler_delay_ms_slept"))
    work_conserving_admits = _float_value(
        candidate.config_metadata.get("scheduler_work_conserving_admit_count")
    )
    reorder_count = _float_value(candidate.config_metadata.get("scheduler_reorder_count"))
    bypass_count = _float_value(candidate.config_metadata.get("scheduler_delay_bypass_count"))
    delay_ms = delay_ms or 0.0
    work_conserving_admits = work_conserving_admits or 0.0
    reorder_count = reorder_count or 0.0
    bypass_count = bypass_count or 0.0

    shared = {
        "candidate_id": candidate.candidate_id,
        "workload_label": workload_label,
        "policy": candidate.engine_label,
        "reference_policy": reference.engine_label,
        "goodput_delta_pct": goodput_delta,
        "p95_latency_delta_pct": p95_delta,
        "energy_delta_pct": energy_delta,
        "thermal_debt_delta_c_s": debt_delta,
        "max_temp_delta_c": max_temp_delta,
        "scheduler_delay_ms_slept": delay_ms,
        "scheduler_work_conserving_admit_count": work_conserving_admits,
        "scheduler_reorder_count": reorder_count,
        "scheduler_delay_bypass_count": bypass_count,
    }
    rows: list[dict[str, Any]] = []

    if goodput_delta is not None and goodput_delta <= -10.0 and delay_ms >= 1000.0:
        rows.append(
            shared
            | {
                "severity": "regression",
                "category": "admission_delay_overhead",
                "observation": (
                    f"Throughput fell {_format_pct(goodput_delta)} while the "
                    f"scheduler slept {delay_ms:.0f} ms."
                ),
                "suggested_action": (
                    "Reduce max/min admission delay or raise decode urgency before "
                    "retesting this policy."
                ),
            }
        )

    if (
        goodput_delta is not None
        and goodput_delta <= -1.0
        and p95_delta is not None
        and p95_delta > 0.0
        and delay_ms <= 500.0
        and reorder_count + bypass_count > 0.0
    ):
        rows.append(
            shared
            | {
                "severity": "watch",
                "category": "scheduler_ordering_latency_tradeoff",
                "observation": (
                    f"No major sleep delay, but reorders/bypasses were "
                    f"{reorder_count:.0f}/{bypass_count:.0f} and p95 worsened "
                    f"{_format_pct(p95_delta)}."
                ),
                "suggested_action": (
                    "Tune decode-window priority or SLO urgency rather than "
                    "thermal delay magnitude."
                ),
            }
        )

    if (
        goodput_delta is not None
        and abs(goodput_delta) <= 1.0
        and debt_delta is not None
        and debt_delta < 0.0
        and max_temp_delta is not None
        and max_temp_delta <= 0.0
        and delay_ms <= 500.0
    ):
        rows.append(
            shared
            | {
                "severity": "promising",
                "category": "thermal_gain_near_flat_throughput",
                "observation": (
                    f"Throughput stayed near-flat ({_format_pct(goodput_delta)}) "
                    f"while thermal debt changed {debt_delta:+.3f} C*s and max "
                    f"temp changed {max_temp_delta:+.3f} C."
                ),
                "suggested_action": (
                    "Replicate this policy with shuffled order; require majority "
                    "positive throughput before claiming a serving win."
                ),
            }
        )

    if (
        debt_delta is not None
        and debt_delta < 0.0
        and energy_delta is not None
        and energy_delta > 1.0
    ):
        rows.append(
            shared
            | {
                "severity": "watch",
                "category": "thermal_energy_tradeoff",
                "observation": (
                    f"Thermal debt improved {debt_delta:+.3f} C*s but energy "
                    f"worsened {_format_pct(energy_delta)}."
                ),
                "suggested_action": (
                    "Track joules/request as a first-class gate before promoting "
                    "this configuration."
                ),
            }
        )

    if (
        goodput_delta is not None
        and goodput_delta > 0.0
        and debt_delta is not None
        and debt_delta < 0.0
        and max_temp_delta is not None
        and max_temp_delta <= 0.0
    ):
        rows.append(
            shared
            | {
                "severity": "promising",
                "category": "single_run_serving_signal",
                "observation": (
                    f"Single comparison improved throughput "
                    f"{_format_pct(goodput_delta)} and reduced thermal debt "
                    f"{debt_delta:+.3f} C*s."
                ),
                "suggested_action": (
                    "Add this to a repeated robustness report; do not treat one "
                    "comparison as proof."
                ),
            }
        )

    return rows


def _diagnostic_severity_rank(severity: str) -> int:
    return {"regression": 3, "promising": 2, "watch": 1}.get(severity, 0)


def _resolve_current_policy(
    candidates: list[AdvisorCandidate],
    config: AdvisorConfig,
) -> tuple[str | None, str | None]:
    if config.current_policy:
        return config.current_policy, "config"

    available = {
        _policy_key(candidate.policy_name or candidate.engine_label): (
            candidate.policy_name or candidate.engine_label
        )
        for candidate in candidates
    }
    for candidate_policy in ("current", "no-control", "no_control", "baseline", "fifo"):
        normalized = _policy_key(candidate_policy)
        if normalized in available:
            return available[normalized], "inferred"
    return None, None


def _policy_key(policy: str | None) -> str:
    if policy is None:
        return ""
    return "".join(character for character in policy.lower() if character.isalnum())


def _direct_metric_delta_pct(
    candidate: AdvisorCandidate,
    reference: AdvisorCandidate,
    *,
    metric_fn: Callable[[AdvisorCandidate], float | None],
) -> float | None:
    reference_value = metric_fn(reference)
    candidate_value = metric_fn(candidate)
    if reference_value is None or reference_value == 0.0 or candidate_value is None:
        return None
    return round(((candidate_value - reference_value) / reference_value) * 100.0, 3)


def _direct_metric_delta(
    candidate: AdvisorCandidate,
    reference: AdvisorCandidate,
    *,
    metric_fn: Callable[[AdvisorCandidate], float | None],
) -> float | None:
    reference_value = metric_fn(reference)
    candidate_value = metric_fn(candidate)
    if reference_value is None or candidate_value is None:
        return None
    return round(candidate_value - reference_value, 6)


def _metric_delta_pct(
    current: AdvisorCandidate,
    recommended: AdvisorCandidate,
    *,
    metric_fn: Callable[[AdvisorCandidate], float | None],
    lower_is_better: bool,
) -> float | None:
    current_value = metric_fn(current)
    recommended_value = metric_fn(recommended)
    if current_value is None or current_value == 0.0 or recommended_value is None:
        return None
    if lower_is_better:
        delta = (current_value - recommended_value) / current_value
    else:
        delta = (recommended_value - current_value) / current_value
    return round(delta * 100.0, 3)


def _comparison_rationale(
    current: AdvisorCandidate,
    recommended: AdvisorCandidate,
) -> str:
    if current.candidate_id == recommended.candidate_id:
        if not recommended.eligible:
            risks = ", ".join(recommended.risk_flags) or "advisor risk flags"
            return (
                "Current config remains highest ranked for this workload, but it is "
                f"not eligible under the active risk mode: {risks}."
            )
        return "Current config is already the best ranked candidate for this workload."
    if recommended.eligible:
        return "Best ranked eligible candidate for this workload under the active risk mode."
    risks = ", ".join(recommended.risk_flags) or "advisor risk flags"
    return (
        f"No eligible alternative led this workload; recommended candidate carries risk: {risks}."
    )


def _avoid_candidates(
    candidates: list[AdvisorCandidate],
    protected_candidate_ids: set[str] | None = None,
) -> list[AdvisorCandidate]:
    protected = protected_candidate_ids or set()
    risky = [
        candidate
        for candidate in candidates
        if candidate.candidate_id not in protected
        and (candidate.risk_flags or candidate.score < 35.0)
    ]
    return sorted(risky, key=lambda item: item.score)


def _energy_per_token_delta(
    candidate: AdvisorCandidate,
    candidates: list[AdvisorCandidate],
) -> str:
    values = [_energy_per_token_metric(item) for item in candidates]
    numeric = [value for value in values if value is not None]
    if not numeric:
        return "no comparable token-energy baseline"
    value = _energy_per_token_metric(candidate)
    if value is None:
        return "no comparable token-energy baseline"
    return f"{value - median(numeric):+.4f} J/output-token vs median"


def _risk_flags(candidate: AdvisorCandidate, config: AdvisorConfig) -> list[str]:
    flags: list[str] = []
    slo_ms = config.slo_ms or candidate.metrics.get("slo_ms")
    p95_latency_ms = candidate.metrics.get("p95_latency_ms")
    p99_latency_ms = candidate.metrics.get("p99_latency_ms")
    if slo_ms is not None:
        if p99_latency_ms is not None and p99_latency_ms > slo_ms:
            flags.append("p99 latency exceeds SLO")
        elif p95_latency_ms is not None and p95_latency_ms > slo_ms:
            flags.append("p95 latency exceeds SLO")
    if _thermal_throttle_metric(candidate) not in (None, 0.0):
        flags.append("thermal throttle or throttle-risk observed")
    elif _non_thermal_throttle_metric(candidate) not in (None, 0.0):
        flags.append("non-thermal throttle signal observed")
    max_temp_c = candidate.metrics.get("max_temp_c")
    safe_temp_c = _float_value(candidate.config_metadata.get("safe_temp_limit_c"))
    if max_temp_c is not None and safe_temp_c is not None and max_temp_c > safe_temp_c:
        flags.append("max temperature exceeds configured safe limit")
    if _goodput_metric(candidate) == 0:
        flags.append("zero useful throughput")
    return flags


def _eligibility(
    candidate: AdvisorCandidate,
    config: AdvisorConfig,
) -> tuple[bool, list[str]]:
    if config.risk_mode == "balanced":
        return True, []

    reasons: list[str] = []
    if config.risk_mode in {"thermal-safe", "production-safe"}:
        thermal_flags = [
            flag
            for flag in candidate.risk_flags
            if flag
            in {
                "throttle or throttle-risk observed",
                "thermal throttle or throttle-risk observed",
                "max temperature exceeds configured safe limit",
            }
        ]
        reasons.extend(thermal_flags)
    if config.risk_mode in {"slo-safe", "production-safe"}:
        slo_flags = [
            flag
            for flag in candidate.risk_flags
            if flag in {"p95 latency exceeds SLO", "p99 latency exceeds SLO"}
        ]
        reasons.extend(slo_flags)
        if config.slo_ms is None and candidate.metrics.get("slo_ms") is None:
            reasons.append("missing SLO for latency eligibility")
    if "zero useful throughput" in candidate.risk_flags:
        reasons.append("zero useful throughput")
    return not reasons, reasons


def _candidate_warnings(candidate: AdvisorCandidate) -> list[str]:
    warnings: list[str] = []
    if _goodput_metric(candidate) is None:
        warnings.append("missing goodput/useful-token metric")
    if _latency_metric(candidate) is None:
        warnings.append("missing p95/p99 latency metric")
    if _energy_metric(candidate) is None:
        warnings.append("missing joules/token metric")
    if (
        candidate.metrics.get("thermal_debt_c_s") is None
        and candidate.metrics.get("max_temp_c") is None
    ):
        warnings.append("missing thermal debt/max temperature metric")
    if (
        candidate.metrics.get("water_ml_per_output_token") is None
        and candidate.metrics.get("good_output_tokens_per_liter") is None
    ):
        warnings.append("missing water/facility proxy metric")
    if not candidate.hardware_metadata:
        warnings.append("no hardware telemetry attached")
    return warnings


def _confidence(candidate: AdvisorCandidate) -> float:
    penalty = 0.08 * len(candidate.warnings)
    if candidate.risk_flags:
        penalty += 0.03
    return round(max(0.30, min(1.0, 1.0 - penalty)), 3)


def _load_telemetry_context(db_path: Path, run_id: str) -> dict[str, Any]:
    with connect(db_path) as conn:
        run = get_run(conn, run_id)
        samples = fetch_gpu_samples(conn, run_id)

    gpu_names = sorted(
        {str(sample["gpu_name"]) for sample in samples if sample.get("gpu_name") is not None}
    )
    max_temp_c = _max_sample(samples, "temperature_gpu_c")
    avg_power_w = _avg_sample(samples, "power_draw_w")
    max_power_w = _max_sample(samples, "power_draw_w")
    throttle_samples = sum(1 for sample in samples if bool(sample.get("throttle_active")))
    energy_values = [
        float(sample["energy_j"]) for sample in samples if sample.get("energy_j") is not None
    ]
    energy_delta_j = max(energy_values) - min(energy_values) if len(energy_values) >= 2 else None
    return {
        "run_id": run["run_id"],
        "run_name": run["run_name"],
        "sample_count": len(samples),
        "gpu_names": gpu_names,
        "max_temp_c": max_temp_c,
        "avg_power_w": avg_power_w,
        "max_power_w": max_power_w,
        "throttle_sample_count": throttle_samples,
        "energy_delta_j": energy_delta_j,
    }


def _load_telemetry_samples(db_path: Path, run_id: str) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return fetch_gpu_samples(conn, run_id)


def _attach_agent_telemetry_artifacts(candidates: list[AdvisorCandidate]) -> None:
    telemetry_sources: list[tuple[AdvisorCandidate, list[dict[str, Any]]]] = []
    for candidate in candidates:
        if candidate.source_type != "telemetry_artifact":
            continue
        raw_samples = candidate.hardware_metadata.get("_telemetry_samples")
        if not isinstance(raw_samples, list):
            continue
        samples = [sample for sample in raw_samples if isinstance(sample, dict)]
        if samples:
            telemetry_sources.append((candidate, samples))
    if not telemetry_sources:
        return

    for agent in candidates:
        if agent.source_type != "agent_trace":
            continue
        if (agent.metrics.get("telemetry_window_sample_count") or 0.0) > 0.0:
            continue
        start_s = _float_value(agent.config_metadata.get("trace_start_s"))
        end_s = _float_value(agent.config_metadata.get("trace_end_s"))
        if start_s is None or end_s is None or end_s < start_s:
            continue
        start_ns = int(start_s * 1_000_000_000)
        end_ns = int(end_s * 1_000_000_000)
        matched_samples: list[dict[str, Any]] = []
        matched_sources: list[dict[str, Any]] = []
        for telemetry_candidate, samples in telemetry_sources:
            window_samples = [
                sample
                for sample in samples
                if _sample_in_window(sample, start_ns=start_ns, end_ns=end_ns)
                and _telemetry_sample_matches_agent(agent, sample)
            ]
            if not window_samples:
                continue
            matched_samples.extend(window_samples)
            matched_sources.append(
                {
                    "source": telemetry_candidate.source,
                    "sample_count": len(window_samples),
                    "adapter": telemetry_candidate.config_metadata.get("adapter"),
                }
            )
        if not matched_samples:
            continue
        summary = _telemetry_window_summary(
            matched_samples,
            workflow_count=agent.metrics.get("workflow_count"),
        )
        agent.config_metadata["telemetry_artifact_context"] = {
            "sources": matched_sources,
            "sample_count": int(summary["telemetry_window_sample_count"] or 0),
            "start_s": start_s,
            "end_s": end_s,
        }
        agent.hardware_metadata["telemetry_artifact_window"] = summary
        agent.metrics.update(summary)
        if agent.metrics.get("max_temp_c") is None:
            agent.metrics["max_temp_c"] = summary.get("telemetry_window_max_temp_c")
        if agent.metrics.get("joules_per_task") is None:
            agent.metrics["joules_per_task"] = summary.get("telemetry_window_joules_per_task")
            agent.metrics["joules_per_request"] = agent.metrics.get("joules_per_task")
        if agent.metrics.get("throttle_sample_count") is None:
            agent.metrics["throttle_sample_count"] = summary.get(
                "telemetry_window_throttle_sample_count"
            )
        if agent.metrics.get("throttle_thermal_sample_count") is None:
            agent.metrics["throttle_thermal_sample_count"] = summary.get(
                "telemetry_window_thermal_throttle_sample_count"
            )
        if agent.metrics.get("throttle_power_sample_count") is None:
            agent.metrics["throttle_power_sample_count"] = summary.get(
                "telemetry_window_power_throttle_sample_count"
            )


def _strip_runtime_telemetry_samples(candidates: list[AdvisorCandidate]) -> None:
    for candidate in candidates:
        candidate.hardware_metadata.pop("_telemetry_samples", None)


def _telemetry_sample_matches_agent(
    agent: AdvisorCandidate,
    sample: dict[str, Any],
) -> bool:
    agent_pool = _metric_key(str(agent.config_metadata.get("gpu_pool") or ""))
    sample_pool = _metric_key(str(sample.get("gpu_pool") or ""))
    if not agent_pool or agent_pool == "unknown_pool" or not sample_pool:
        return True
    return agent_pool == sample_pool


def _attach_agent_telemetry_windows(
    candidates: list[AdvisorCandidate],
    samples: list[dict[str, Any]],
) -> None:
    if not samples:
        return
    for candidate in candidates:
        if candidate.source_type != "agent_trace":
            continue
        start_s = _float_value(candidate.config_metadata.get("trace_start_s"))
        end_s = _float_value(candidate.config_metadata.get("trace_end_s"))
        if start_s is None or end_s is None or end_s < start_s:
            continue
        start_ns = int(start_s * 1_000_000_000)
        end_ns = int(end_s * 1_000_000_000)
        window_samples = [
            sample
            for sample in samples
            if _sample_in_window(sample, start_ns=start_ns, end_ns=end_ns)
        ]
        if not window_samples:
            continue
        summary = _telemetry_window_summary(
            window_samples,
            workflow_count=candidate.metrics.get("workflow_count"),
        )
        candidate.config_metadata["telemetry_window"] = {
            "sample_count": int(summary["telemetry_window_sample_count"] or 0),
            "start_s": start_s,
            "end_s": end_s,
        }
        candidate.hardware_metadata["telemetry_window"] = summary
        candidate.metrics.update(summary)

        if candidate.metrics.get("max_temp_c") is None:
            candidate.metrics["max_temp_c"] = summary.get("telemetry_window_max_temp_c")
        if candidate.metrics.get("joules_per_task") is None:
            candidate.metrics["joules_per_task"] = summary.get("telemetry_window_joules_per_task")
            candidate.metrics["joules_per_request"] = candidate.metrics.get("joules_per_task")
        if candidate.metrics.get("throttle_sample_count") is None:
            candidate.metrics["throttle_sample_count"] = summary.get(
                "telemetry_window_throttle_sample_count"
            )
        if candidate.metrics.get("throttle_thermal_sample_count") is None:
            candidate.metrics["throttle_thermal_sample_count"] = summary.get(
                "telemetry_window_thermal_throttle_sample_count"
            )
        if candidate.metrics.get("throttle_power_sample_count") is None:
            candidate.metrics["throttle_power_sample_count"] = summary.get(
                "telemetry_window_power_throttle_sample_count"
            )


def _sample_in_window(
    sample: dict[str, Any],
    *,
    start_ns: int,
    end_ns: int,
) -> bool:
    ts_ns = _float_value(sample.get("ts_ns"))
    timestamps = [int(ts_ns)] if ts_ns is not None else []
    alternates = sample.get("ts_ns_alternates")
    if isinstance(alternates, list):
        timestamps.extend(int(value) for value in alternates if _float_value(value) is not None)
    return any(start_ns <= timestamp <= end_ns for timestamp in timestamps)


def _telemetry_window_summary(
    samples: list[dict[str, Any]],
    *,
    workflow_count: float | None,
) -> dict[str, float | None]:
    energy_values = [
        float(sample["energy_j"]) for sample in samples if sample.get("energy_j") is not None
    ]
    energy_delta_j = max(energy_values) - min(energy_values) if len(energy_values) >= 2 else None
    thermal_throttle_count = sum(
        1
        for sample in samples
        if bool(sample.get("throttle_reason_hw_thermal"))
        or bool(sample.get("throttle_reason_sw_thermal"))
    )
    power_throttle_count = sum(
        1
        for sample in samples
        if bool(sample.get("throttle_reason_sw_power_cap"))
        or bool(sample.get("throttle_reason_hw_power_brake"))
    )
    throttle_count = sum(1 for sample in samples if bool(sample.get("throttle_active")))
    return {
        "telemetry_window_sample_count": float(len(samples)),
        "telemetry_window_max_temp_c": _max_sample(samples, "temperature_gpu_c"),
        "telemetry_window_avg_power_w": _avg_sample(samples, "power_draw_w"),
        "telemetry_window_energy_delta_j": energy_delta_j,
        "telemetry_window_joules_per_task": _divide(energy_delta_j, workflow_count),
        "telemetry_window_throttle_sample_count": float(throttle_count),
        "telemetry_window_thermal_throttle_sample_count": float(thermal_throttle_count),
        "telemetry_window_power_throttle_sample_count": float(power_throttle_count),
    }


def _write_json(out_dir: Path, summary: dict[str, Any]) -> None:
    (out_dir / "advisor_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_csv(out_dir: Path, candidates: list[AdvisorCandidate]) -> None:
    fieldnames = [
        "candidate_id",
        "source_type",
        "workload_label",
        "workflow_family",
        "engine_label",
        "policy_name",
        "model_id",
        "gpu_pool",
        "score",
        "confidence",
        "eligible",
        "workflow_count",
        "llm_calls_per_workflow",
        "tool_wait_ratio",
        "repeated_prefix_ratio",
        "prefill_decode_ratio",
        "cache_reuse_opportunity",
        "cache_reuse_score",
        "static_context_tokens_estimated",
        "cacheable_prefix_tokens_estimated",
        "cache_layout_opportunity_tokens",
        "cache_layout_opportunity_ratio",
        "mixed_prefill_signal",
        "short_priority_dispatch_signal",
        "long_prefill_request_count",
        "short_followup_request_count",
        "short_followup_competing_prefill_count",
        "response_cache_hit_ratio",
        "response_cache_duplicate_key_ratio",
        "response_cache_duplicate_observation_count",
        "response_cache_avoided_gpu_call_count",
        "response_cache_dedup_signal",
        "context_raw_history_tokens_estimated",
        "context_compacted_tokens_estimated",
        "context_compaction_saved_tokens_estimated",
        "context_compaction_opportunity_tokens",
        "context_compaction_ratio",
        "context_compaction_signal",
        "session_affinity_value",
        "agent_locality_lease_observation_count",
        "agent_locality_lease_active_count",
        "agent_locality_lease_new_count",
        "agent_locality_lease_reused_count",
        "agent_locality_lease_expired_count",
        "agent_locality_lease_active_ratio",
        "agent_locality_lease_reuse_ratio",
        "agent_locality_lease_score_mean",
        "agent_locality_lease_ms_median",
        "agent_locality_session_worker_switch_count",
        "agent_locality_avg_workers_per_session",
        "agent_locality_worker_count",
        "agent_locality_candidate_signal",
        "task_p95_ms",
        "task_p99_ms",
        "serving_context_count",
        "goodput_requests_per_sec",
        "useful_tokens_per_sec",
        "serving_goodput_requests_per_sec",
        "serving_useful_tokens_per_sec",
        "p95_latency_ms",
        "p99_latency_ms",
        "serving_p95_latency_ms",
        "serving_p99_latency_ms",
        "serving_p95_ttft_ms",
        "serving_p95_tpot_ms",
        "serving_cache_hit_ratio",
        "serving_context_time_overlap_sec",
        "serving_context_time_overlap_ratio",
        "cache_hit_ratio",
        "cache_hit_count",
        "cache_miss_count",
        "session_count",
        "artifact_count",
        "cache_event_count",
        "artifact_store_count",
        "artifact_match_count",
        "artifact_eviction_count",
        "artifact_restore_count",
        "artifact_transfer_count",
        "artifact_promote_count",
        "artifact_pin_count",
        "artifact_unpin_count",
        "evictions_per_session",
        "restores_per_session",
        "transfers_per_session",
        "bytes_transferred",
        "restore_latency_p95_ms",
        "transfer_latency_p95_ms",
        "session_bind_count",
        "worker_count",
        "gpu_pool_count",
        "session_worker_spread",
        "session_gpu_pool_spread",
        "residency_gpu_count",
        "residency_cpu_count",
        "residency_ssd_count",
        "residency_remote_count",
        "thermal_debt_c_s",
        "thermal_debt_per_task",
        "max_temp_c",
        "telemetry_window_sample_count",
        "telemetry_window_max_temp_c",
        "telemetry_window_avg_power_w",
        "telemetry_window_energy_delta_j",
        "telemetry_window_joules_per_task",
        "telemetry_window_throttle_sample_count",
        "telemetry_window_thermal_throttle_sample_count",
        "telemetry_window_power_throttle_sample_count",
        "joules_per_task",
        "joules_per_output_token",
        "facility_joules_per_output_token",
        "water_ml_per_output_token",
        "good_output_tokens_per_liter",
        "risk_flags",
        "eligibility_reasons",
        "warnings",
    ]
    with (out_dir / "suitability_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            row: dict[str, Any] = {
                "candidate_id": candidate.candidate_id,
                "source_type": candidate.source_type,
                "workload_label": candidate.workload_label,
                "workflow_family": candidate.config_metadata.get("workflow_family"),
                "engine_label": candidate.engine_label,
                "policy_name": candidate.policy_name,
                "model_id": candidate.model_id,
                "gpu_pool": candidate.config_metadata.get("gpu_pool"),
                "score": candidate.score,
                "confidence": candidate.confidence,
                "eligible": int(candidate.eligible),
                "risk_flags": "; ".join(candidate.risk_flags),
                "eligibility_reasons": "; ".join(candidate.eligibility_reasons),
                "warnings": "; ".join(candidate.warnings),
            }
            for key in fieldnames:
                if key in row:
                    continue
                row[key] = candidate.metrics.get(key)
            writer.writerow(row)


def _write_markdown(out_dir: Path, summary: dict[str, Any]) -> None:
    candidates = summary["candidates"]
    recommendations = summary["recommendations"]
    current_comparisons = summary.get("current_vs_recommended", [])
    diagnostics = summary.get("diagnostics", [])
    import_diagnostics = summary.get("agent_trace_import_diagnostics", [])
    cache_import_diagnostics = summary.get("cache_event_import_diagnostics", [])
    lines = [
        "# Agent-Aware GPU Fleet Advisor",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Candidate configs | {summary['candidate_count']} |",
        f"| Eligible configs | {summary['eligible_count']} |",
        f"| Risk mode | {summary['risk_mode']} |",
        f"| Sources | {summary['source_count']} |",
        "",
        "## Top Suitability Matrix",
        "",
        "| Rank | Candidate | Workload | Engine/policy | Score | Eligible | Confidence | Risks |",
        "|---:|---|---|---|---:|---:|---:|---|",
    ]
    for rank, candidate in enumerate(candidates[:15], start=1):
        risks = ", ".join(candidate["risk_flags"]) or "none"
        lines.append(
            "| {rank} | `{candidate_id}` | {workload} | {engine} | {score:.1f} | "
            "{eligible} | {confidence:.3f} | {risks} |".format(
                rank=rank,
                candidate_id=candidate["candidate_id"],
                workload=candidate["workload_label"],
                engine=candidate["engine_label"],
                score=float(candidate["score"]),
                eligible="yes" if candidate["eligible"] else "no",
                confidence=float(candidate["confidence"]),
                risks=risks,
            )
        )

    agent_candidates = [
        candidate for candidate in candidates if candidate["source_type"] == "agent_trace"
    ]
    if agent_candidates:
        lines.extend(
            [
                "",
                "## Agent Workflow Signals",
                "",
                "| Workload | Engine/pool | Workflows | LLM/workflow | Tool wait | Prefix reuse | Cache score | Static ctx | Cacheable prefix | Layout gap | Task p95 | J/task | Thermal debt/task | Serving context | Serving overlap s | Serving cache | Telemetry samples | Max temp C | Avg power W | Telemetry energy J |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for candidate in agent_candidates[:12]:
            metrics = candidate["metrics"]
            lines.append(
                "| {workload} | {engine} | {workflows} | {llm_calls} | {tool_wait} | "
                "{prefix_reuse} | {cache_score} | {static_context} | "
                "{cacheable_prefix} | {layout_gap} | {task_p95} | {joules_task} | "
                "{debt_task} | {serving_context} | {serving_overlap} | "
                "{serving_cache} | {telemetry_samples} | {telemetry_max_temp} | "
                "{telemetry_avg_power} | {telemetry_energy} |".format(
                    workload=candidate["workload_label"],
                    engine=candidate["engine_label"],
                    workflows=_format_optional(metrics.get("workflow_count")),
                    llm_calls=_format_optional(metrics.get("llm_calls_per_workflow")),
                    tool_wait=_format_ratio(metrics.get("tool_wait_ratio")),
                    prefix_reuse=_format_ratio(metrics.get("repeated_prefix_ratio")),
                    cache_score=_format_optional(metrics.get("cache_reuse_score")),
                    static_context=_format_optional(
                        metrics.get("static_context_tokens_estimated")
                    ),
                    cacheable_prefix=_format_optional(
                        metrics.get("cacheable_prefix_tokens_estimated")
                    ),
                    layout_gap=_format_optional(
                        metrics.get("cache_layout_opportunity_tokens")
                    ),
                    task_p95=_format_optional(metrics.get("task_p95_ms")),
                    joules_task=_format_optional(metrics.get("joules_per_task")),
                    debt_task=_format_optional(metrics.get("thermal_debt_per_task")),
                    serving_context=_format_optional(metrics.get("serving_context_count")),
                    serving_overlap=_format_optional(
                        metrics.get("serving_context_time_overlap_sec")
                    ),
                    serving_cache=_format_ratio(metrics.get("serving_cache_hit_ratio")),
                    telemetry_samples=_format_optional(
                        metrics.get("telemetry_window_sample_count")
                    ),
                    telemetry_max_temp=_format_optional(metrics.get("telemetry_window_max_temp_c")),
                    telemetry_avg_power=_format_optional(
                        metrics.get("telemetry_window_avg_power_w")
                    ),
                    telemetry_energy=_format_optional(
                        metrics.get("telemetry_window_energy_delta_j")
                    ),
                )
            )

    cache_candidates = [
        candidate for candidate in candidates if candidate["source_type"] == "cache_events"
    ]
    if cache_candidates:
        lines.extend(
            [
                "",
                "## Cache / Session Diagnostics",
                "",
                "| Workload | Engine/pool | Sessions | Artifacts | Hit ratio | Matches | Evictions | Restores | Transfers | Bytes transferred | Restore p95 ms | Transfer p95 ms | Worker spread | GPU-pool spread | Residency GPU/CPU/SSD/Remote |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for candidate in cache_candidates[:12]:
            metrics = candidate["metrics"]
            residency = "/".join(
                [
                    _format_optional(metrics.get("residency_gpu_count")),
                    _format_optional(metrics.get("residency_cpu_count")),
                    _format_optional(metrics.get("residency_ssd_count")),
                    _format_optional(metrics.get("residency_remote_count")),
                ]
            )
            lines.append(
                "| {workload} | {engine} | {sessions} | {artifacts} | {hit_ratio} | "
                "{matches} | {evictions} | {restores} | {transfers} | {bytes} | "
                "{restore_p95} | {transfer_p95} | {worker_spread} | "
                "{pool_spread} | {residency} |".format(
                    workload=candidate["workload_label"],
                    engine=candidate["engine_label"],
                    sessions=_format_optional(metrics.get("session_count")),
                    artifacts=_format_optional(metrics.get("artifact_count")),
                    hit_ratio=_format_ratio(metrics.get("cache_hit_ratio")),
                    matches=_format_optional(metrics.get("artifact_match_count")),
                    evictions=_format_optional(metrics.get("artifact_eviction_count")),
                    restores=_format_optional(metrics.get("artifact_restore_count")),
                    transfers=_format_optional(metrics.get("artifact_transfer_count")),
                    bytes=_format_optional(metrics.get("bytes_transferred")),
                    restore_p95=_format_optional(metrics.get("restore_latency_p95_ms")),
                    transfer_p95=_format_optional(metrics.get("transfer_latency_p95_ms")),
                    worker_spread=_format_optional(metrics.get("session_worker_spread")),
                    pool_spread=_format_optional(metrics.get("session_gpu_pool_spread")),
                    residency=residency,
                )
            )

    if cache_import_diagnostics:
        lines.extend(
            [
                "",
                "## Cache Event Import Diagnostics",
                "",
                "| Source | Format | Events | Parsed events | Recognized fields | Inferred fields | Missing recommended fields |",
                "|---|---|---:|---:|---|---|---|",
            ]
        )
        for diagnostic in cache_import_diagnostics:
            lines.append(
                "| `{source}` | {input_format} | {event_count} | {parsed_event_count} | "
                "{recognized} | {inferred} | {missing} |".format(
                    source=diagnostic.get("source", ""),
                    input_format=diagnostic.get("input_format", ""),
                    event_count=diagnostic.get("event_count", 0),
                    parsed_event_count=diagnostic.get("parsed_event_count", 0),
                    recognized=_format_field_list(
                        diagnostic.get("recognized_fields"),
                    ),
                    inferred=_format_field_list(
                        diagnostic.get("inferred_fields"),
                    ),
                    missing=_format_field_list(
                        diagnostic.get("missing_recommended_fields"),
                    ),
                )
            )

    if import_diagnostics:
        lines.extend(
            [
                "",
                "## Agent Trace Import Diagnostics",
                "",
                "| Source | Format | Events | Parsed spans | Recognized fields | Inferred fields | Missing recommended fields |",
                "|---|---|---:|---:|---|---|---|",
            ]
        )
        for diagnostic in import_diagnostics:
            lines.append(
                "| `{source}` | {input_format} | {event_count} | {parsed_span_count} | "
                "{recognized} | {inferred} | {missing} |".format(
                    source=diagnostic.get("source", ""),
                    input_format=diagnostic.get("input_format", ""),
                    event_count=diagnostic.get("event_count", 0),
                    parsed_span_count=diagnostic.get("parsed_span_count", 0),
                    recognized=_format_field_list(
                        diagnostic.get("recognized_fields"),
                    ),
                    inferred=_format_field_list(
                        diagnostic.get("inferred_fields"),
                    ),
                    missing=_format_field_list(
                        diagnostic.get("missing_recommended_fields"),
                    ),
                )
            )

    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "| Type | Target | Action | Expected delta | Confidence | Rationale |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for recommendation in recommendations:
        lines.append(
            "| {recommendation_type} | `{target}` | {suggested_action} | "
            "{expected_delta} | {confidence:.3f} | {rationale} |".format(**recommendation)
        )

    if current_comparisons:
        current_policy = summary.get("current_policy") or "unknown"
        current_policy_source = summary.get("current_policy_source") or "unknown"
        lines.extend(
            [
                "",
                "## Current vs Recommended",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Current policy | `{current_policy}` |",
                f"| Current policy source | {current_policy_source} |",
                "",
                "| Workload | Current | Recommended | Score delta | Goodput delta | Latency delta | Energy delta | Thermal-debt delta | Rationale |",
                "|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for comparison in _ordered_comparison_dicts(current_comparisons)[:12]:
            lines.append(
                "| {workload_label} | `{current_policy}` | `{recommended_policy}` | "
                "{score_delta:+.1f} | {goodput_delta} | {latency_delta} | "
                "{energy_delta} | {thermal_debt_delta} | {rationale} |".format(
                    workload_label=comparison["workload_label"],
                    current_policy=comparison["current_policy"],
                    recommended_policy=comparison["recommended_policy"],
                    score_delta=float(comparison["score_delta"]),
                    goodput_delta=_format_pct(comparison["goodput_delta_pct"]),
                    latency_delta=_format_pct(comparison["latency_delta_pct"]),
                    energy_delta=_format_pct(comparison["energy_delta_pct"]),
                    thermal_debt_delta=_format_pct(comparison["thermal_debt_delta_pct"]),
                    rationale=comparison["rationale"],
                )
            )

    if diagnostics:
        lines.extend(
            [
                "",
                "## Serving Diagnostics",
                "",
                "| Severity | Category | Policy | Reference | Goodput delta | Thermal debt delta | Delay ms | Observation | Next action |",
                "|---|---|---|---|---:|---:|---:|---|---|",
            ]
        )
        for diagnostic in diagnostics[:12]:
            lines.append(
                "| {severity} | {category} | `{policy}` | `{reference}` | "
                "{goodput_delta} | {debt_delta} | {delay_ms:.0f} | "
                "{observation} | {action} |".format(
                    severity=diagnostic.get("severity", "unknown"),
                    category=diagnostic.get("category", "unknown"),
                    policy=diagnostic.get("policy", "unknown"),
                    reference=diagnostic.get("reference_policy", "unknown"),
                    goodput_delta=_format_pct(diagnostic.get("goodput_delta_pct")),
                    debt_delta=_format_rate(diagnostic.get("thermal_debt_delta_c_s")),
                    delay_ms=float(_float_value(diagnostic.get("scheduler_delay_ms_slept")) or 0.0),
                    observation=diagnostic.get("observation", ""),
                    action=diagnostic.get("suggested_action", ""),
                )
            )

    telemetry_context = summary.get("telemetry_context")
    if telemetry_context:
        lines.extend(
            [
                "",
                "## Optional Local Telemetry",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Run | `{telemetry_context['run_id']}` |",
                f"| Samples | {telemetry_context['sample_count']} |",
                f"| GPUs | {', '.join(telemetry_context['gpu_names']) or 'unknown'} |",
                f"| Max temp C | {_format_optional(telemetry_context['max_temp_c'])} |",
                f"| Avg power W | {_format_optional(telemetry_context['avg_power_w'])} |",
                f"| Throttle samples | {telemetry_context['throttle_sample_count']} |",
            ]
        )

    lines.extend(
        [
            "",
            "## Adapter Roadmap",
            "",
            "| Engine | Status | Surfaces | Notes |",
            "|---|---|---|---|",
        ]
    )
    for adapter in summary["adapter_scaffold"]:
        lines.append(
            "| {engine} | {status} | {surfaces} | {notes} |".format(
                engine=adapter["engine"],
                status=adapter["status"],
                surfaces=", ".join(adapter["surfaces"]),
                notes=adapter["notes"],
            )
        )

    warnings = summary.get("warnings") or []
    if warnings:
        lines.extend(["", "## Source Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")

    (out_dir / "advisor_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _write_plots(out_dir: Path, candidates: list[AdvisorCandidate]) -> None:
    top_candidates = sorted(candidates, key=lambda item: item.score, reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    if top_candidates:
        labels = [candidate.engine_label for candidate in top_candidates]
        scores = [candidate.score for candidate in top_candidates]
        ax.barh(range(len(top_candidates)), scores)
        ax.set_yticks(range(len(top_candidates)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Advisor score")
    else:
        ax.text(0.5, 0.5, "No candidates", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Top Advisor Scores")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "advisor_scores.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=120)
    points = [
        (
            _goodput_metric(candidate),
            candidate.metrics.get("thermal_debt_c_s"),
            candidate.engine_label,
        )
        for candidate in candidates
        if _goodput_metric(candidate) is not None
        and candidate.metrics.get("thermal_debt_c_s") is not None
    ]
    if points:
        xs = [float(point[0]) for point in points if point[0] is not None]
        ys = [float(point[1]) for point in points if point[1] is not None]
        ax.scatter(xs, ys)
        for x_value, y_value, label in points[:20]:
            if x_value is None or y_value is None:
                continue
            ax.annotate(label, (x_value, y_value), fontsize=7, alpha=0.75)
        ax.set_xlabel("Useful goodput")
        ax.set_ylabel("Thermal debt (C*s)")
    else:
        ax.text(
            0.5,
            0.5,
            "Need goodput and thermal debt",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title("Goodput vs Thermal Debt")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "advisor_thermal_tradeoff.png")
    plt.close(fig)


def _flat_metrics(row: dict[str, Any]) -> dict[str, float | None]:
    metrics = {key: _float_value(row.get(key)) for key in _METRIC_KEYS}
    if metrics.get("useful_tokens_per_sec") is None:
        metrics["useful_tokens_per_sec"] = _float_value(
            row.get("goodput_output_tokens_per_sec") or row.get("completed_output_tokens_per_sec")
        )
    if metrics.get("joules_per_request") is None:
        metrics["joules_per_request"] = _float_value(
            row.get("joules_per_good_request") or row.get("joules_per_completed_request")
        )
    if metrics.get("success_rate") is None:
        request_count = metrics.get("request_count")
        good_count = metrics.get("good_request_count")
        completed_count = metrics.get("completed_request_count")
        metrics["success_rate"] = _ratio(good_count or completed_count, request_count)
    metrics["slo_ms"] = _float_value(row.get("slo_ms"))
    return metrics


def _selected_metadata(row: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: row[key] for key in keys if key in row}


def _goodput_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(
        candidate,
        ["useful_tokens_per_sec", "goodput_requests_per_sec"],
    )


def _latency_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(candidate, ["p99_latency_ms", "p95_latency_ms"])


def _energy_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(
        candidate,
        [
            "facility_joules_per_output_token",
            "joules_per_output_token",
            "joules_per_task",
            "joules_per_request",
        ],
    )


def _energy_per_token_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(
        candidate,
        ["facility_joules_per_output_token", "joules_per_output_token"],
    )


def _throttle_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(
        candidate,
        [
            "throttle_risk_residency_sec",
            "throttle_residency_sec",
            "throttle_sample_count",
        ],
    )


def _has_throttle_reason_breakdown(candidate: AdvisorCandidate) -> bool:
    return any(
        candidate.metrics.get(key) is not None
        for key in [
            "throttle_thermal_sample_count",
            "throttle_power_sample_count",
            "throttle_hw_slowdown_sample_count",
        ]
    )


def _thermal_throttle_metric(candidate: AdvisorCandidate) -> float | None:
    residency = _first_metric(
        candidate,
        [
            "throttle_risk_residency_sec",
            "throttle_residency_sec",
            "throttle_thermal_sample_count",
        ],
    )
    if residency is not None:
        return residency
    if _has_throttle_reason_breakdown(candidate):
        return 0.0
    return candidate.metrics.get("throttle_sample_count")


def _non_thermal_throttle_metric(candidate: AdvisorCandidate) -> float | None:
    active = candidate.metrics.get("throttle_sample_count")
    if active is None:
        return None
    if not _has_throttle_reason_breakdown(candidate):
        return None
    thermal = candidate.metrics.get("throttle_thermal_sample_count") or 0.0
    return max(0.0, active - thermal)


def _reliability_metric(candidate: AdvisorCandidate) -> float | None:
    return _first_metric(candidate, ["success_rate"])


def _first_metric(candidate: AdvisorCandidate, keys: list[str]) -> float | None:
    for key in keys:
        value = candidate.metrics.get(key)
        if value is not None:
            return value
    return None


def _water_component(
    candidate: AdvisorCandidate,
    group_metrics: dict[str, list[float | None]],
) -> float:
    high = candidate.metrics.get("good_output_tokens_per_liter")
    if high is not None:
        return _normalize_high(high, group_metrics["water_high"])
    return _normalize_low(
        candidate.metrics.get("water_ml_per_output_token"), group_metrics["water_low"]
    )


def _normalize_high(value: float | None, values: list[float | None]) -> float:
    return _normalize(value, values, high_is_good=True)


def _normalize_low(value: float | None, values: list[float | None]) -> float:
    return _normalize(value, values, high_is_good=False)


def _normalize(
    value: float | None,
    values: list[float | None],
    *,
    high_is_good: bool,
) -> float:
    numeric = [float(item) for item in values if item is not None and math.isfinite(item)]
    if value is None or not math.isfinite(value):
        return 0.5
    if not numeric:
        return 0.5
    low = min(numeric)
    high = max(numeric)
    if math.isclose(low, high):
        return 0.5
    normalized = (float(value) - low) / (high - low)
    if not high_is_good:
        normalized = 1.0 - normalized
    return max(0.0, min(1.0, normalized))


def _average_scores(values: list[float]) -> float:
    if not values:
        return 0.5
    return sum(values) / len(values)


def _bounded_average(values: list[float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not numeric:
        return None
    return max(0.0, min(1.0, sum(numeric) / len(numeric)))


def _percentile(values: list[float], q: float) -> float | None:
    numeric = sorted(value for value in values if math.isfinite(value))
    if not numeric:
        return None
    if len(numeric) == 1:
        return numeric[0]
    position = max(0.0, min(1.0, q)) * (len(numeric) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return numeric[lower_index]
    fraction = position - lower_index
    return numeric[lower_index] + (numeric[upper_index] - numeric[lower_index]) * fraction


def _min_optional_float(values: list[Any]) -> float | None:
    numeric = []
    for value in values:
        number = _float_value(value)
        if number is not None and math.isfinite(number):
            numeric.append(number)
    return min(numeric) if numeric else None


def _max_optional_float(values: list[Any]) -> float | None:
    numeric = []
    for value in values:
        number = _float_value(value)
        if number is not None and math.isfinite(number):
            numeric.append(number)
    return max(numeric) if numeric else None


def _most_common_string(values: list[Any], fallback: str) -> str:
    counts: dict[str, int] = {}
    for value in values:
        if value is None:
            continue
        text = str(value)
        if not text:
            continue
        counts[text] = counts.get(text, 0) + 1
    if not counts:
        return fallback
    return sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)[0][0]


def _timestamp_seconds(value: Any) -> float | None:
    number = _float_value(value)
    if number is not None:
        if abs(number) > 1_000_000_000_000_000:
            return number / 1_000_000_000.0
        if abs(number) > 1_000_000_000_000:
            return number / 1000.0
        return number
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    for timestamp_format in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), timestamp_format).timestamp()
        except ValueError:
            continue
    return None


def _float_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _metric_float_value(value: Any) -> float | None:
    number = _float_value(value)
    if number is not None:
        return number
    if not isinstance(value, str):
        return None
    match = re.fullmatch(
        r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*[^0-9]*\s*",
        value,
    )
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _string_value(value: Any, *, fallback: str | None) -> str | None:
    if isinstance(value, str) and value:
        return value
    if value is not None:
        return str(value)
    return fallback


def _required_string(value: Any, *, fallback: str) -> str:
    return _string_value(value, fallback=fallback) or fallback


def _nested_float(payload: dict[str, Any], *keys: str) -> float | None:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return _float_value(current)


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return max(0.0, min(1.0, numerator / denominator))


def _divide(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _safe_rate(count: float | None, duration_sec: float | None) -> float | None:
    if count is None or duration_sec is None or duration_sec <= 0:
        return None
    return count / duration_sec


def _max_sample(samples: list[dict[str, Any]], key: str) -> float | None:
    values = [float(sample[key]) for sample in samples if sample.get(key) is not None]
    return max(values) if values else None


def _avg_sample(samples: list[dict[str, Any]], key: str) -> float | None:
    values = [float(sample[key]) for sample in samples if sample.get(key) is not None]
    return sum(values) / len(values) if values else None


def _format_optional(value: Any) -> str:
    number = _float_value(value)
    if number is None:
        return "n/a"
    return f"{number:.3f}"


def _format_field_list(value: Any, *, limit: int = 8) -> str:
    if not isinstance(value, list):
        return "none"
    fields = [str(item) for item in value if str(item)]
    if not fields:
        return "none"
    shown = fields[:limit]
    suffix = f", +{len(fields) - limit} more" if len(fields) > limit else ""
    return ", ".join(f"`{field}`" for field in shown) + suffix


def _format_ratio(value: Any) -> str:
    number = _float_value(value)
    if number is None:
        return "n/a"
    return f"{number * 100.0:.1f}%"


def _format_pct(value: Any) -> str:
    number = _float_value(value)
    if number is None:
        return "n/a"
    return f"{number:+.1f}%"


__all__ = [
    "run_advisor_claim_report",
    "run_advisor_dossier",
    "run_advisor_dossier_verification",
    "run_advisor_evidence_bundle",
    "run_advisor_evidence_suite",
    "run_advisor_local_bundle",
    "run_advisor_matrix_bundle",
    "run_advisor_report",
    "run_advisor_serving_study",
    "run_advisor_study_brief",
]
