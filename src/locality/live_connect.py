from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from locality.agent_gateway import GatewayConfig, GatewayState, build_gateway_handler
from locality.policy_autotune import (
    DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    PolicyAutotuneReport,
    autolocality_best_policy_to_dict,
    run_policy_autotune,
)
from locality.policy_replay import (
    DEFAULT_POLICY_SWEEP_LEASE_MS,
    ReplayRequest,
    _shareable_path_label,
    infer_replay_workers,
    load_replay_requests,
)
from locality.trace_check import trace_validation_report_to_dict, validate_agent_trace

LIVE_WINDOW_REPORT_SCHEMA = "locality-live-window-report-v1"
CURRENT_RECOMMENDATION_SCHEMA = "locality-current-recommendation-v1"
LIVE_CONNECTOR_STATUS_SCHEMA = "locality-live-connector-status-v1"
LIVE_WINDOW_HISTORY_ROW_SCHEMA = "locality-live-window-history-row-v1"
LIVE_WINDOW_HISTORY_SUMMARY_SCHEMA = "locality-live-window-history-summary-v1"
LIVE_VALIDATION_HISTORY_ROW_SCHEMA = "locality-live-validation-history-row-v1"
LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA = "locality-live-validation-history-summary-v1"
LIVE_RUNTIME_CONTROL_STATE_SCHEMA = "locality-live-runtime-control-state-v1"
LIVE_CONNECTOR_CONTRACT_SCHEMA = "locality-live-connector-contract-v1"
LIVE_CONNECTOR_ACTION_PLAN_SCHEMA = "locality-connector-action-plan-v1"
LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA = "locality-live-connector-poll-snapshot-v1"
LIVE_CONNECTOR_POLL_HISTORY_ROW_SCHEMA = "locality-live-connector-poll-history-row-v1"
LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA = (
    "locality-live-connector-poll-history-summary-v1"
)
LIVE_VALIDATION_HANDOFF_SCHEMA = "locality-live-validation-handoff-v1"
LIVE_EXPERIMENT_PLAN_SCHEMA = "locality-live-experiment-plan-v1"
DEFAULT_CONNECT_ANALYSIS_INTERVAL_SEC = 60.0
DEFAULT_CONNECT_ANALYSIS_WINDOW_SEC = 300.0
DEFAULT_CONNECT_MIN_REQUESTS = 4
DEFAULT_CONNECT_METRICS_TIMEOUT_SEC = 1.0
_LIVE_VALIDATION_PROBE_POLICIES = (
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
)
_LIVE_VALIDATION_SUPPORTED_PROBE_POLICIES = (
    *_LIVE_VALIDATION_PROBE_POLICIES,
    "resume-aware-locality-lease",
)
_LIVE_VALIDATION_PROBE_SUMMARY = "agent_locality_lease_summary.json"
_LIVE_VALIDATION_DEFAULT_WORKLOAD_SHAPE = "skewed-agent"
_LIVE_VALIDATION_DEFAULT_SESSIONS = 5
_LIVE_VALIDATION_DEFAULT_TURNS = 9
_VALIDATION_STABLE_WINDOW_TARGET = 2
_CONTEXT_PHASE_LONG_PREFIX_TOKENS = 1024

_RELEVANT_PROMETHEUS_NAME_PARTS = (
    "cache",
    "decode",
    "generation",
    "gpu",
    "hit",
    "latency",
    "miss",
    "prefix",
    "prefill",
    "request",
    "tpot",
    "ttft",
    "token",
    "vllm",
    "sglang",
)


@dataclass(frozen=True)
class LiveWindowArtifacts:
    out_dir: Path
    report_json: Path
    report_markdown: Path
    recommendation_json: Path
    experiment_plan_json: Path
    experiment_plan_markdown: Path
    runtime_control_state_json: Path
    runtime_control_state_markdown: Path
    connector_contract_json: Path
    connector_contract_markdown: Path
    validation_handoff_json: Path
    validation_handoff_markdown: Path
    snapshot_dir: Path
    report: dict[str, Any]
    recommendation: dict[str, Any]
    experiment_plan: dict[str, Any]
    runtime_control_state: dict[str, Any]
    connector_contract: dict[str, Any]
    validation_handoff: dict[str, Any]


def run_live_connector_server(
    *,
    gateway_config: GatewayConfig,
    host: str,
    port: int,
    out_dir: Path,
    metrics_url: str | None = None,
    analysis_interval_sec: float = DEFAULT_CONNECT_ANALYSIS_INTERVAL_SEC,
    analysis_window_sec: float | None = DEFAULT_CONNECT_ANALYSIS_WINDOW_SEC,
    min_requests: int = DEFAULT_CONNECT_MIN_REQUESTS,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    min_prefix_tokens_candidates: Iterable[int] = DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    default_lease_ms: int = 30_000,
    provider_context: dict[str, str] | None = None,
) -> None:
    """Run the live connector proxy and refresh advisory artifacts in the background."""

    out_dir.mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    write_live_window_artifacts(
        trace_dir=gateway_config.trace_dir,
        out_dir=out_dir,
        metrics_url=metrics_url,
        analysis_window_sec=analysis_window_sec,
        min_requests=min_requests,
        workers=workers,
        lease_ms_candidates=lease_ms_candidates,
        min_prefix_tokens_candidates=min_prefix_tokens_candidates,
        default_lease_ms=default_lease_ms,
        provider_context=provider_context,
    )
    analyzer_thread = threading.Thread(
        target=_analysis_loop,
        kwargs={
            "stop_event": stop_event,
            "trace_dir": gateway_config.trace_dir,
            "out_dir": out_dir,
            "metrics_url": metrics_url,
            "analysis_interval_sec": analysis_interval_sec,
            "analysis_window_sec": analysis_window_sec,
            "min_requests": min_requests,
            "workers": tuple(workers),
            "lease_ms_candidates": tuple(lease_ms_candidates),
            "min_prefix_tokens_candidates": tuple(min_prefix_tokens_candidates),
            "default_lease_ms": default_lease_ms,
            "provider_context": provider_context,
        },
        daemon=True,
    )
    analyzer_thread.start()

    state = GatewayState(config=gateway_config)
    server = ThreadingHTTPServer(
        (host, port),
        build_live_connector_handler(state=state, out_dir=out_dir),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return
    finally:
        stop_event.set()
        server.server_close()
        analyzer_thread.join(timeout=5)
        write_live_window_artifacts(
            trace_dir=gateway_config.trace_dir,
            out_dir=out_dir,
            metrics_url=metrics_url,
            analysis_window_sec=analysis_window_sec,
            min_requests=min_requests,
            workers=workers,
            lease_ms_candidates=lease_ms_candidates,
            min_prefix_tokens_candidates=min_prefix_tokens_candidates,
            default_lease_ms=default_lease_ms,
            provider_context=provider_context,
        )


def build_live_connector_handler(
    *,
    state: GatewayState,
    out_dir: Path,
) -> type[BaseHTTPRequestHandler]:
    """Build the connector HTTP handler with read-only Locality status endpoints."""

    gateway_handler = build_gateway_handler(state)

    class LiveConnectorHandler(gateway_handler):  # type: ignore[valid-type,misc]
        server_version = "LocalityLiveConnector/0.1"

        def do_GET(self) -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path in {"/locality", "/locality/status"}:
                self._send_json(200, read_live_connector_status(out_dir))
                return
            if path == "/locality/recommendation":
                self._send_json_file(out_dir / "current_recommendation.json")
                return
            if path == "/locality/experiment-plan":
                self._send_json_file(out_dir / "experiment_plan.json")
                return
            if path == "/locality/control-state":
                self._send_json_file(out_dir / "runtime_control_state.json")
                return
            if path == "/locality/connector-contract":
                self._send_json_file(out_dir / "connector_contract.json")
                return
            if path == "/locality/live-window":
                self._send_json_file(out_dir / "live_window_report.json")
                return
            if path == "/locality/history-summary":
                self._send_json_file(out_dir / "window_history_summary.json")
                return
            if path == "/locality/validation-history":
                self._send_json_file(out_dir / "validation_history_summary.json")
                return
            if path == "/locality/validation-handoff":
                self._send_json_file(out_dir / "validation_handoff.json")
                return
            super().do_GET()

        def _send_json_file(self, path: Path) -> None:
            payload = _read_json_file(path)
            if payload is None:
                self._send_json(
                    404,
                    {
                        "error": "artifact_not_ready",
                        "path": path.name,
                    },
                )
                return
            self._send_json(200, payload)

    return LiveConnectorHandler


def read_live_connector_status(out_dir: Path) -> dict[str, Any]:
    recommendation = _read_json_file(out_dir / "current_recommendation.json")
    experiment_plan = _read_json_file(out_dir / "experiment_plan.json")
    runtime_control_state = _read_json_file(out_dir / "runtime_control_state.json")
    connector_contract = _read_json_file(out_dir / "connector_contract.json")
    report = _read_json_file(out_dir / "live_window_report.json")
    validation_handoff = _read_json_file(out_dir / "validation_handoff.json")
    validation_history = _read_json_file(out_dir / "validation_history_summary.json")
    recommendation_status = (
        str(recommendation.get("status"))
        if isinstance(recommendation, dict) and recommendation.get("status") is not None
        else "missing"
    )
    report_status = (
        str(report.get("status"))
        if isinstance(report, dict) and report.get("status") is not None
        else "missing"
    )
    summary = report.get("summary") if isinstance(report, dict) else None
    summary = summary if isinstance(summary, dict) else {}
    readiness = report.get("validation_readiness") if isinstance(report, dict) else None
    readiness = readiness if isinstance(readiness, dict) else {}
    provider_context = report.get("provider_context") if isinstance(report, dict) else None
    provider_context = provider_context if isinstance(provider_context, dict) else {}
    handoff_status = (
        str(validation_handoff.get("status"))
        if isinstance(validation_handoff, dict)
        and validation_handoff.get("status") is not None
        else "missing"
    )
    handoff_stability = (
        validation_handoff.get("history_stability")
        if isinstance(validation_handoff, dict)
        else None
    )
    handoff_stability = handoff_stability if isinstance(handoff_stability, dict) else {}
    policy = recommendation.get("policy") if isinstance(recommendation, dict) else None
    optimization_hypothesis = (
        recommendation.get("optimization_hypothesis")
        if isinstance(recommendation, dict)
        else None
    )
    connector_control = (
        recommendation.get("connector_control") if isinstance(recommendation, dict) else None
    )
    return {
        "schema": LIVE_CONNECTOR_STATUS_SCHEMA,
        "status": _connector_status(recommendation_status, report_status),
        "mode": "live-advisory",
        "dry_run_only": True,
        "recommendation_status": recommendation_status,
        "live_window_status": report_status,
        "request_count": summary.get("request_count", 0),
        "routed_gpu_call_count": summary.get("routed_gpu_call_count", 0),
        "worker_count": summary.get("worker_count", 0),
        "provider_context": provider_context,
        "validation_readiness_status": readiness.get("required_status", "missing"),
        "claim_readiness": readiness.get("claim_readiness", "missing"),
        "validation_handoff_status": handoff_status,
        "validation_handoff_stability_status": handoff_stability.get(
            "status",
            "missing",
        ),
        "stable_enough_for_claim": handoff_stability.get(
            "stable_enough_for_claim",
            False,
        ),
        "policy": policy,
        "optimization_hypothesis": _status_optimization_hypothesis(
            optimization_hypothesis
        ),
        "experiment_plan_status": (
            str(experiment_plan.get("status"))
            if isinstance(experiment_plan, dict)
            and experiment_plan.get("status") is not None
            else "missing"
        ),
        "experiment_plan": _status_experiment_plan(experiment_plan),
        "runtime_control_state_status": (
            str(runtime_control_state.get("state"))
            if isinstance(runtime_control_state, dict)
            and runtime_control_state.get("state") is not None
            else "missing"
        ),
        "runtime_control_state": _status_runtime_control_state(
            runtime_control_state
        ),
        "connector_contract_status": (
            str(connector_contract.get("status"))
            if isinstance(connector_contract, dict)
            and connector_contract.get("status") is not None
            else "missing"
        ),
        "connector_contract": _status_connector_contract(connector_contract),
        "validation_history_status": (
            str(validation_history.get("status"))
            if isinstance(validation_history, dict)
            and validation_history.get("status") is not None
            else "missing"
        ),
        "latest_validation": _status_latest_validation(validation_history),
        "connector_control": (
            connector_control if isinstance(connector_control, dict) else {}
        ),
        "endpoints": {
            "health": "/health",
            "status": "/locality/status",
            "recommendation": "/locality/recommendation",
            "experiment_plan": "/locality/experiment-plan",
            "control_state": "/locality/control-state",
            "connector_contract": "/locality/connector-contract",
            "live_window": "/locality/live-window",
            "history_summary": "/locality/history-summary",
            "validation_history": "/locality/validation-history",
            "validation_handoff": "/locality/validation-handoff",
        },
        "artifacts": {
            "live_window_report_json": "live_window_report.json",
            "live_window_report_markdown": "live_window_report.md",
            "current_recommendation_json": "current_recommendation.json",
            "experiment_plan_json": "experiment_plan.json",
            "experiment_plan_markdown": "experiment_plan.md",
            "runtime_control_state_json": "runtime_control_state.json",
            "runtime_control_state_markdown": "runtime_control_state.md",
            "connector_contract_json": "connector_contract.json",
            "connector_contract_markdown": "connector_contract.md",
            "validation_handoff_json": "validation_handoff.json",
            "validation_handoff_markdown": "validation_handoff.md",
            "window_history_jsonl": "window_history.jsonl",
            "window_history_tsv": "window_history.tsv",
            "window_history_summary_json": "window_history_summary.json",
            "window_history_summary_markdown": "window_history_summary.md",
            "validation_history_jsonl": "validation_history.jsonl",
            "validation_history_tsv": "validation_history.tsv",
            "validation_history_summary_json": "validation_history_summary.json",
            "validation_history_summary_markdown": "validation_history_summary.md",
            "current_window_trace": "current_window/agent_trace.jsonl",
            "autolocality_best_policy": "autolocality/best_policy.json",
        },
        "evidence_boundary": (
            "Read-only connector status is derived from Locality artifacts. It is "
            "not a per-request KV-cache truth source without engine instrumentation."
        ),
    }


def write_live_window_artifacts(
    *,
    trace_dir: Path,
    out_dir: Path,
    metrics_url: str | None = None,
    analysis_window_sec: float | None = DEFAULT_CONNECT_ANALYSIS_WINDOW_SEC,
    min_requests: int = DEFAULT_CONNECT_MIN_REQUESTS,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    min_prefix_tokens_candidates: Iterable[int] = DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    default_lease_ms: int = 30_000,
    metrics_timeout_sec: float = DEFAULT_CONNECT_METRICS_TIMEOUT_SEC,
    provider_context: dict[str, str] | None = None,
) -> LiveWindowArtifacts:
    """Write the current live-window report and dry-run recommendation artifacts."""

    generated_at = datetime.now(tz=UTC)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / "agent_trace.jsonl"
    raw_rows = _read_jsonl(trace_path)
    window_rows = _filter_window_rows(
        raw_rows,
        generated_at=generated_at,
        analysis_window_sec=analysis_window_sec,
    )
    current_window_dir = out_dir / "current_window"
    current_window_dir.mkdir(parents=True, exist_ok=True)
    current_trace_path = current_window_dir / "agent_trace.jsonl"
    _write_text_atomic(
        current_trace_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in window_rows),
    )

    trace_check: dict[str, Any] | None = None
    requests: list[ReplayRequest] = []
    skipped_non_llm_count = 0
    worker_ids: tuple[str, ...] = ()
    worker_warnings: list[str] = []
    inferred_worker_count: int | None = None
    load_error: str | None = None
    if window_rows:
        try:
            validation = validate_agent_trace(
                trace_path=current_window_dir,
                out_dir=out_dir / "trace_check",
            )
            trace_check = trace_validation_report_to_dict(validation)
            requests, skipped_non_llm_count = load_replay_requests(
                current_trace_path,
                default_lease_ms=default_lease_ms,
            )
            worker_ids, worker_warnings, inferred_worker_count = infer_replay_workers(
                requests,
                workers,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            load_error = str(exc)

    metrics_snapshot = scrape_metrics_snapshot(
        metrics_url,
        timeout_sec=metrics_timeout_sec,
    )
    autotune_report: PolicyAutotuneReport | None = None
    autotune_error: str | None = None
    if load_error is None and len(requests) >= min_requests:
        try:
            autotune_report = run_policy_autotune(
                trace_path=current_window_dir,
                out_dir=out_dir / "autolocality",
                workers=workers,
                lease_ms_candidates=lease_ms_candidates,
                min_prefix_tokens_candidates=min_prefix_tokens_candidates,
                default_lease_ms=default_lease_ms,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            autotune_error = str(exc)

    recommendation = _build_current_recommendation(
        request_count=len(requests),
        min_requests=min_requests,
        load_error=load_error,
        autotune_error=autotune_error,
        autotune_report=autotune_report,
        trace_check=trace_check,
    )
    validation_readiness = _build_live_validation_readiness(
        window_rows=window_rows,
        request_count=len(requests),
        min_requests=min_requests,
        worker_ids=worker_ids,
        metrics_snapshot=metrics_snapshot,
        recommendation=recommendation,
        load_error=load_error,
        autotune_error=autotune_error,
    )
    recommendation["validation_readiness"] = _recommendation_readiness_summary(
        validation_readiness
    )
    recommendation["connector_control"] = _recommendation_connector_control(recommendation)
    experiment_plan = _build_live_experiment_plan(
        generated_at=generated_at,
        recommendation=recommendation,
        provider_context=provider_context,
    )
    recommendation["experiment_plan"] = experiment_plan
    report = _build_live_window_report(
        generated_at=generated_at,
        trace_dir=trace_dir,
        current_window_dir=current_window_dir,
        raw_rows=raw_rows,
        window_rows=window_rows,
        analysis_window_sec=analysis_window_sec,
        request_count=len(requests),
        skipped_non_llm_count=skipped_non_llm_count,
        worker_ids=worker_ids,
        worker_warnings=worker_warnings,
        inferred_worker_count=inferred_worker_count,
        load_error=load_error,
        trace_check=trace_check,
        metrics_snapshot=metrics_snapshot,
        recommendation=recommendation,
        validation_readiness=validation_readiness,
        autotune_report=autotune_report,
        autotune_error=autotune_error,
        provider_context=provider_context,
    )

    report_json = out_dir / "live_window_report.json"
    report_markdown = out_dir / "live_window_report.md"
    recommendation_json = out_dir / "current_recommendation.json"
    experiment_plan_json = out_dir / "experiment_plan.json"
    experiment_plan_markdown = out_dir / "experiment_plan.md"
    runtime_control_state_json = out_dir / "runtime_control_state.json"
    runtime_control_state_markdown = out_dir / "runtime_control_state.md"
    connector_contract_json = out_dir / "connector_contract.json"
    connector_contract_markdown = out_dir / "connector_contract.md"
    validation_handoff_json = out_dir / "validation_handoff.json"
    validation_handoff_markdown = out_dir / "validation_handoff.md"
    _write_json_atomic(report_json, report)
    _write_text_atomic(report_markdown, render_live_window_markdown(report))
    _write_json_atomic(recommendation_json, recommendation)
    _write_json_atomic(experiment_plan_json, experiment_plan)
    _write_text_atomic(
        experiment_plan_markdown,
        render_live_experiment_plan_markdown(experiment_plan),
    )

    snapshot_dir = _unique_snapshot_dir(out_dir / "windows", generated_at)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(snapshot_dir / "live_window_report.json", report)
    _write_json_atomic(snapshot_dir / "current_recommendation.json", recommendation)
    _write_json_atomic(snapshot_dir / "experiment_plan.json", experiment_plan)
    history_summary = _record_window_history(
        out_dir=out_dir,
        report=report,
        recommendation=recommendation,
        snapshot_dir=snapshot_dir,
    )
    validation_handoff = _build_live_validation_handoff(
        generated_at=generated_at,
        report=report,
        recommendation=recommendation,
        history_summary=history_summary,
    )
    _write_json_atomic(validation_handoff_json, validation_handoff)
    _write_text_atomic(
        validation_handoff_markdown,
        render_live_validation_handoff_markdown(validation_handoff),
    )
    _write_json_atomic(snapshot_dir / "validation_handoff.json", validation_handoff)
    runtime_control_state = _write_live_runtime_control_state(
        out_dir=out_dir,
        generated_at=generated_at,
        report=report,
        recommendation=recommendation,
        experiment_plan=experiment_plan,
        validation_handoff=validation_handoff,
        validation_history=_read_json_file(out_dir / "validation_history_summary.json"),
    )
    _write_json_atomic(
        snapshot_dir / "runtime_control_state.json",
        runtime_control_state,
    )
    connector_contract = _write_live_connector_contract(
        out_dir=out_dir,
        generated_at=generated_at,
        report=report,
        recommendation=recommendation,
        experiment_plan=experiment_plan,
        runtime_control_state=runtime_control_state,
        validation_handoff=validation_handoff,
        validation_history=_read_json_file(out_dir / "validation_history_summary.json"),
    )
    _write_json_atomic(snapshot_dir / "connector_contract.json", connector_contract)
    return LiveWindowArtifacts(
        out_dir=out_dir,
        report_json=report_json,
        report_markdown=report_markdown,
        recommendation_json=recommendation_json,
        experiment_plan_json=experiment_plan_json,
        experiment_plan_markdown=experiment_plan_markdown,
        runtime_control_state_json=runtime_control_state_json,
        runtime_control_state_markdown=runtime_control_state_markdown,
        connector_contract_json=connector_contract_json,
        connector_contract_markdown=connector_contract_markdown,
        validation_handoff_json=validation_handoff_json,
        validation_handoff_markdown=validation_handoff_markdown,
        snapshot_dir=snapshot_dir,
        report=report,
        recommendation=recommendation,
        experiment_plan=experiment_plan,
        runtime_control_state=runtime_control_state,
        connector_contract=connector_contract,
        validation_handoff=validation_handoff,
    )


def scrape_metrics_snapshot(
    metrics_url: str | None,
    *,
    timeout_sec: float = DEFAULT_CONNECT_METRICS_TIMEOUT_SEC,
) -> dict[str, Any]:
    if not metrics_url:
        return {
            "configured": False,
            "reachable": False,
            "source_boundary": "No metrics URL was configured.",
        }
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout_sec) as response:
            status_code = int(response.status)
            payload = response.read(1024 * 1024)
    except (OSError, urllib.error.URLError) as exc:
        return {
            "configured": True,
            "reachable": False,
            "url": _redact_url(metrics_url),
            "error": str(exc),
            "source_boundary": (
                "Metrics are optional aggregate evidence. Locality still writes "
                "proxy-observed live-window artifacts without them."
            ),
        }
    text = payload.decode("utf-8", errors="replace")
    sample_count = 0
    metric_names: set[str] = set()
    relevant_names: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        sample_count += 1
        name = stripped.split(None, 1)[0].split("{", 1)[0]
        if not name:
            continue
        metric_names.add(name)
        lowered = name.lower()
        if any(part in lowered for part in _RELEVANT_PROMETHEUS_NAME_PARTS):
            relevant_names.add(name)
    return {
        "configured": True,
        "reachable": 200 <= status_code < 400,
        "url": _redact_url(metrics_url),
        "status_code": status_code,
        "sample_count": sample_count,
        "metric_name_count": len(metric_names),
        "relevant_metric_name_count": len(relevant_names),
        "relevant_metric_names": sorted(relevant_names)[:40],
        "source_boundary": (
            "Prometheus scraping gives aggregate engine/provider signals only. "
            "It is not request-level KV-cache attribution unless the engine exposes that."
        ),
    }


def write_live_connector_poll_snapshot(
    *,
    connector_url: str,
    out_dir: Path,
    timeout_sec: float = DEFAULT_CONNECT_METRICS_TIMEOUT_SEC,
    record_history: bool = True,
) -> dict[str, Any]:
    """Poll a running connector and write a compact provider-sandbox snapshot."""

    snapshot = poll_live_connector_snapshot(
        connector_url=connector_url,
        timeout_sec=timeout_sec,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out_dir / "connector_poll_snapshot.json", snapshot)
    _write_text_atomic(
        out_dir / "connector_poll_snapshot.md",
        render_live_connector_poll_snapshot_markdown(snapshot),
    )
    if record_history:
        _record_connector_poll_history(out_dir=out_dir, snapshot=snapshot)
    return snapshot


def poll_live_connector_snapshot(
    *,
    connector_url: str,
    timeout_sec: float = DEFAULT_CONNECT_METRICS_TIMEOUT_SEC,
) -> dict[str, Any]:
    base_url = _connector_base_url(connector_url)
    status = _fetch_connector_json(base_url, "/locality/status", timeout_sec=timeout_sec)
    control_state = _fetch_connector_json(
        base_url,
        "/locality/control-state",
        timeout_sec=timeout_sec,
    )
    connector_contract = _fetch_connector_json(
        base_url,
        "/locality/connector-contract",
        timeout_sec=timeout_sec,
    )
    contract_state = _dict_value(connector_contract.get("current_state"))
    wrapper_behavior = _dict_value(connector_contract.get("wrapper_behavior"))
    state_name = _string_value(control_state.get("state")) or _string_value(
        contract_state.get("state")
    ) or "missing"
    allowed_next_action = _string_value(control_state.get("allowed_next_action")) or (
        _string_value(contract_state.get("allowed_next_action")) or "missing"
    )
    provider_context = _dict_value(status.get("provider_context")) or _dict_value(
        connector_contract.get("provider_context")
    )
    current_state = {
        "state": state_name,
        "allowed_next_action": allowed_next_action,
        "reason": control_state.get("reason") or contract_state.get("reason"),
        "risk_flags": [
            item
            for item in _list_value(control_state.get("risk_flags"))
            if isinstance(item, str)
        ],
        "candidate": _dict_value(control_state.get("candidate"))
        or _dict_value(contract_state.get("candidate")),
        "validation_history": _dict_value(control_state.get("validation_history"))
        or _dict_value(contract_state.get("validation_history")),
    }
    decision_fingerprint = _connector_poll_decision_fingerprint(
        provider_context=provider_context,
        current_state=current_state,
        wrapper_behavior=wrapper_behavior,
    )
    automation_hint = _connector_poll_automation_hint(
        state_name=state_name,
        allowed_next_action=allowed_next_action,
        primary_action=_string_value(wrapper_behavior.get("primary_action")) or "missing",
    )
    return {
        "schema": LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "connector_url": _redact_url(base_url),
        "status": state_name,
        "decision_fingerprint": decision_fingerprint,
        "mode": "provider-sandbox-poll-snapshot",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_context": provider_context,
        "current_state": current_state,
        "wrapper_behavior": wrapper_behavior,
        "automation_hint": automation_hint,
        "evidence_sources": _dict_value(connector_contract.get("evidence_sources")),
        "endpoints": _dict_value(status.get("endpoints")),
        "artifacts": _dict_value(status.get("artifacts")),
        "polled_artifacts": {
            "status": "/locality/status",
            "control_state": "/locality/control-state",
            "connector_contract": "/locality/connector-contract",
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "source": "sanitized Locality connector endpoints",
        },
        "control_boundary": (
            "This poll snapshot is for wrapper/orchestrator decisions. It does not "
            "authorize automatic provider mutation or production policy promotion."
        ),
        "evidence_boundary": (
            "Snapshot evidence is only as strong as the Locality connector artifacts "
            "served at poll time. Validate and archive before making external claims."
        ),
    }


def render_live_connector_poll_snapshot_markdown(snapshot: dict[str, Any]) -> str:
    state = _dict_value(snapshot.get("current_state"))
    behavior = _dict_value(snapshot.get("wrapper_behavior"))
    automation = _dict_value(snapshot.get("automation_hint"))
    action_plan = _dict_value(automation.get("action_plan"))
    provider_context = _dict_value(snapshot.get("provider_context"))
    evidence = _dict_value(snapshot.get("evidence_sources"))
    lines = [
        "# Locality Connector Poll Snapshot",
        "",
        f"Status: `{snapshot['status']}`",
        f"Decision fingerprint: `{_format_optional_text(snapshot.get('decision_fingerprint'))}`",
        f"Allowed next action: `{_format_optional_text(state.get('allowed_next_action'))}`",
        f"Runtime mutation allowed: `{snapshot['runtime_mutation_allowed']}`",
        "",
        "## Wrapper Behavior",
        "",
        f"Mode: `{_format_optional_text(behavior.get('mode'))}`",
        f"Primary action: `{_format_optional_text(behavior.get('primary_action'))}`",
        f"Traffic posture: `{_format_optional_text(behavior.get('traffic_posture'))}`",
        f"Promotion allowed: `{_format_optional_text(behavior.get('promotion_allowed'))}`",
        f"Rollback recommended: `{_format_optional_text(behavior.get('rollback_recommended'))}`",
        "",
        "## Automation Hint",
        "",
        f"Trigger: `{_format_optional_text(automation.get('trigger'))}`",
        f"Notify operator: `{_format_optional_text(automation.get('should_notify_operator'))}`",
        f"Launch validation: `{_format_optional_text(automation.get('should_launch_validation'))}`",
        f"Prepare review: `{_format_optional_text(automation.get('should_prepare_review'))}`",
        f"Revert external candidate: `{_format_optional_text(automation.get('should_revert_external_candidate'))}`",
        f"Action plan: `{_format_optional_text(action_plan.get('action'))}`",
        "",
    ]
    if action_plan:
        required_artifacts = [
            item
            for item in _list_value(action_plan.get("required_artifacts"))
            if isinstance(item, str)
        ]
        command_templates = [
            item
            for item in _list_value(action_plan.get("command_templates"))
            if isinstance(item, str)
        ]
        lines.extend(
            [
                "## Action Plan",
                "",
                f"Schema: `{_format_optional_text(action_plan.get('schema'))}`",
                f"Runtime mutation allowed: `{_format_optional_text(action_plan.get('runtime_mutation_allowed'))}`",
                f"Operator review required: `{_format_optional_text(action_plan.get('operator_review_required'))}`",
                "Required artifacts: `"
                + "`, `".join(required_artifacts or ["none"])
                + "`",
                "",
            ]
        )
        if command_templates:
            lines.extend(["Command templates:", ""])
            lines.extend(f"- `{command}`" for command in command_templates)
            lines.append("")
    lines.extend(
        [
        "## Evidence",
        "",
        "| Source | Status |",
        "|---|---:|",
        f"| Recommendation | {_format_optional_text(evidence.get('recommendation_status'))} |",
        f"| Experiment plan | {_format_optional_text(evidence.get('experiment_plan_status'))} |",
        f"| Validation handoff | {_format_optional_text(evidence.get('validation_handoff_status'))} |",
        f"| Validation history | {_format_optional_text(evidence.get('validation_history_status'))} |",
        f"| Runtime state | {_format_optional_text(evidence.get('runtime_control_state_status'))} |",
        "",
        "## Provider Context",
        "",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_format_optional_text(provider_context.get('deployment_label'))}`",
        "",
        ]
    )
    risk_flags = [
        item for item in _list_value(state.get("risk_flags")) if isinstance(item, str)
    ]
    if risk_flags:
        lines.extend(["## Risk Flags", ""])
        lines.extend(f"- `{flag}`" for flag in risk_flags)
        lines.append("")
    lines.extend(["## Boundary", "", str(snapshot["control_boundary"]), ""])
    return "\n".join(lines)


def _connector_poll_decision_fingerprint(
    *,
    provider_context: dict[str, Any],
    current_state: dict[str, Any],
    wrapper_behavior: dict[str, Any],
) -> str:
    candidate = _dict_value(current_state.get("candidate"))
    validation = _dict_value(current_state.get("validation_history"))
    payload = {
        "provider_label": provider_context.get("provider_label"),
        "accelerator_label": provider_context.get("accelerator_label"),
        "deployment_label": provider_context.get("deployment_label"),
        "state": current_state.get("state"),
        "allowed_next_action": current_state.get("allowed_next_action"),
        "risk_flags": sorted(
            flag
            for flag in _list_value(current_state.get("risk_flags"))
            if isinstance(flag, str)
        ),
        "candidate_replay_policy": candidate.get("replay_policy"),
        "candidate_lease_ms": candidate.get("lease_ms"),
        "candidate_min_prefix_tokens": candidate.get("min_prefix_tokens"),
        "validation_status": validation.get("status"),
        "latest_plan_evaluation": validation.get("latest_plan_evaluation"),
        "selected_replay_policy": validation.get("selected_replay_policy"),
        "selected_lease_ms": validation.get("selected_lease_ms"),
        "selected_min_prefix_tokens": validation.get("selected_min_prefix_tokens"),
        "primary_action": wrapper_behavior.get("primary_action"),
        "traffic_posture": wrapper_behavior.get("traffic_posture"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _connector_poll_automation_hint(
    *,
    state_name: str,
    allowed_next_action: str,
    primary_action: str,
) -> dict[str, Any]:
    if state_name == "validation-ready":
        trigger = "collect_controlled_validation"
        notify = True
        launch_validation = True
        prepare_review = False
        revert = False
    elif state_name == "hold":
        trigger = "collect_followup_validation"
        notify = True
        launch_validation = True
        prepare_review = False
        revert = False
    elif state_name == "validated":
        trigger = "prepare_operator_review"
        notify = True
        launch_validation = False
        prepare_review = True
        revert = False
    elif state_name == "rollback-required":
        trigger = "revert_external_candidate"
        notify = True
        launch_validation = False
        prepare_review = False
        revert = True
    elif state_name == "blocked":
        trigger = "fix_connector_window"
        notify = True
        launch_validation = False
        prepare_review = False
        revert = False
    else:
        trigger = "none"
        notify = False
        launch_validation = False
        prepare_review = False
        revert = False
    return {
        "trigger": trigger,
        "allowed_next_action": allowed_next_action,
        "primary_action": primary_action,
        "should_notify_operator": notify,
        "should_launch_validation": launch_validation,
        "should_prepare_review": prepare_review,
        "should_revert_external_candidate": revert,
        "dedupe_key": "decision_fingerprint",
        "action_plan": _connector_poll_action_plan(
            state_name=state_name,
            allowed_next_action=allowed_next_action,
            primary_action=primary_action,
            trigger=trigger,
        ),
        "boundary": (
            "Automation hints are advisory. Use decision_fingerprint to suppress "
            "duplicate events, and do not promote production policy without the "
            "validated evidence packet and operator review."
        ),
    }


def _connector_poll_action_plan(
    *,
    state_name: str,
    allowed_next_action: str,
    primary_action: str,
    trigger: str,
) -> dict[str, Any]:
    check_run = "locality connect-check --run <connect-run> --strict"
    validate_prediction = (
        "locality connect-validate --run <connect-run> --validation "
        "<comparison-summary> --out reports\\locality_live_validation_ledger"
    )
    archive_packet = (
        "locality connect-archive --run <connect-run> --validation-dir "
        "reports\\locality_live_validation_ledger --out "
        "reports\\locality_live_validation_packet.zip"
    )
    archive_check = (
        "locality connect-archive-check --archive "
        "reports\\locality_live_validation_packet.zip --out "
        "reports\\locality_live_validation_packet_check --strict"
    )
    poll_watch = (
        "locality connect-poll --connector <connector-url> --out "
        "reports\\locality_connector_poll --watch"
    )
    required_artifacts = ["connector_contract.json", "runtime_control_state.json"]
    command_templates: list[str] = []
    evidence_goal = "continue polling sanitized connector state"
    if state_name == "validation-ready":
        required_artifacts = [
            "runtime_control_state.json",
            "connector_contract.json",
            "validation_handoff.json",
            "experiment_plan.json",
        ]
        command_templates = [check_run, validate_prediction]
        evidence_goal = "collect controlled validation for the current plan candidate"
    elif state_name == "hold":
        required_artifacts = [
            "runtime_control_state.json",
            "connector_contract.json",
            "validation_handoff.json",
            "validation_history_summary.json",
        ]
        command_templates = [check_run, validate_prediction]
        evidence_goal = "collect follow-up validation before any stronger claim"
    elif state_name == "validated":
        required_artifacts = [
            "runtime_control_state.json",
            "connector_contract.json",
            "validation_history_summary.json",
            "live_window_report.json",
        ]
        command_templates = [archive_packet, archive_check]
        evidence_goal = "prepare an evidence packet for human review"
    elif state_name == "rollback-required":
        required_artifacts = [
            "runtime_control_state.json",
            "connector_contract.json",
            "validation_history_summary.json",
        ]
        command_templates = [check_run, poll_watch]
        evidence_goal = "ask the external wrapper to revert its sandbox candidate"
    elif state_name == "blocked":
        required_artifacts = [
            "runtime_control_state.json",
            "connector_contract.json",
            "live_window_report.json",
        ]
        command_templates = [check_run]
        evidence_goal = "fix connector artifacts before collecting policy evidence"
    return {
        "schema": LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
        "action": trigger,
        "state": state_name,
        "allowed_next_action": allowed_next_action,
        "primary_action": primary_action,
        "runtime_mutation_allowed": False,
        "operator_review_required": state_name in {"validated", "rollback-required"},
        "required_artifacts": required_artifacts,
        "command_templates": command_templates,
        "evidence_goal": evidence_goal,
        "evidence_boundary": (
            "Action plans are symbolic evidence steps for an external wrapper. "
            "Locality does not issue provider mutation commands or promote "
            "production policy from a poll snapshot."
        ),
    }


def _record_connector_poll_history(
    *,
    out_dir: Path,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    history_jsonl = out_dir / "connector_poll_history.jsonl"
    rows = _read_jsonl(history_jsonl)
    previous = rows[-1] if rows else None
    rows.append(_connector_poll_history_row(snapshot, previous=previous))
    _write_text_atomic(
        history_jsonl,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    _write_text_atomic(
        out_dir / "connector_poll_history.tsv",
        _render_connector_poll_history_tsv(rows),
    )
    summary = _summarize_connector_poll_history_rows(rows)
    _write_json_atomic(out_dir / "connector_poll_summary.json", summary)
    _write_text_atomic(
        out_dir / "connector_poll_summary.md",
        render_connector_poll_history_summary_markdown(summary),
    )
    return summary


def render_connector_poll_history_summary_markdown(summary: dict[str, Any]) -> str:
    latest = _dict_value(summary.get("latest_poll"))
    automation = _dict_value(summary.get("latest_automation"))
    lines = [
        "# Locality Connector Poll History",
        "",
        f"Status: `{summary['status']}`",
        f"Polls: {summary['poll_count']}",
        "",
        "## Latest Poll",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Decision fingerprint | {_format_optional_text(latest.get('decision_fingerprint'))} |",
        f"| Event | {_format_optional_text(latest.get('event'))} |",
        f"| Automation trigger | {_format_optional_text(automation.get('trigger'))} |",
        f"| Action plan | {_format_optional_text(automation.get('action_plan_action'))} |",
        f"| Action commands | {_format_optional_text(automation.get('action_plan_command_count'))} |",
        f"| State | {_format_optional_text(latest.get('state'))} |",
        f"| Allowed next action | {_format_optional_text(latest.get('allowed_next_action'))} |",
        f"| Wrapper action | {_format_optional_text(latest.get('primary_action'))} |",
        f"| Provider | {_format_optional_text(latest.get('provider_label'))} |",
        f"| Validation history | {_format_optional_text(latest.get('validation_history_status'))} |",
        "",
        "## Counts",
        "",
        "| Signal | Counts |",
        "|---|---|",
        f"| States | `{json.dumps(summary.get('state_counts', {}), sort_keys=True)}` |",
        f"| Actions | `{json.dumps(summary.get('allowed_next_action_counts', {}), sort_keys=True)}` |",
        f"| Decision changes | `{summary.get('decision_change_count', 0)}` |",
        f"| Automation events | `{summary.get('automation_event_count', 0)}` |",
        "",
        "## Boundary",
        "",
        str(summary["evidence_boundary"]),
        "",
    ]
    return "\n".join(lines)


def _connector_poll_history_row(
    snapshot: dict[str, Any],
    *,
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    state = _dict_value(snapshot.get("current_state"))
    behavior = _dict_value(snapshot.get("wrapper_behavior"))
    automation = _dict_value(snapshot.get("automation_hint"))
    action_plan = _dict_value(automation.get("action_plan"))
    action_plan_commands = [
        item
        for item in _list_value(action_plan.get("command_templates"))
        if isinstance(item, str)
    ]
    provider_context = _dict_value(snapshot.get("provider_context"))
    candidate = _dict_value(state.get("candidate"))
    validation = _dict_value(state.get("validation_history"))
    fingerprint = _string_value(snapshot.get("decision_fingerprint"))
    previous_fingerprint = (
        _string_value(previous.get("decision_fingerprint")) if previous else None
    )
    decision_changed = previous_fingerprint is not None and fingerprint != previous_fingerprint
    automation_trigger = _string_value(automation.get("trigger")) or "none"
    automation_event = automation_trigger != "none" and (
        previous_fingerprint is None or decision_changed
    )
    return {
        "schema": LIVE_CONNECTOR_POLL_HISTORY_ROW_SCHEMA,
        "generated_at_utc": snapshot.get("generated_at_utc"),
        "connector_url": snapshot.get("connector_url"),
        "decision_fingerprint": fingerprint,
        "previous_decision_fingerprint": previous_fingerprint,
        "decision_changed": decision_changed,
        "event": "decision_changed" if decision_changed else "sample",
        "automation_trigger": automation_trigger,
        "automation_event": automation_event,
        "should_notify_operator": automation.get("should_notify_operator"),
        "should_launch_validation": automation.get("should_launch_validation"),
        "should_prepare_review": automation.get("should_prepare_review"),
        "should_revert_external_candidate": automation.get(
            "should_revert_external_candidate"
        ),
        "action_plan_schema": action_plan.get("schema"),
        "action_plan_action": action_plan.get("action"),
        "action_plan_command_count": len(action_plan_commands),
        "action_plan_runtime_mutation_allowed": action_plan.get(
            "runtime_mutation_allowed"
        ),
        "state": state.get("state") or snapshot.get("status"),
        "allowed_next_action": state.get("allowed_next_action"),
        "primary_action": behavior.get("primary_action"),
        "wrapper_mode": behavior.get("mode"),
        "traffic_posture": behavior.get("traffic_posture"),
        "promotion_allowed": behavior.get("promotion_allowed"),
        "rollback_recommended": behavior.get("rollback_recommended"),
        "provider_label": provider_context.get("provider_label"),
        "accelerator_label": provider_context.get("accelerator_label"),
        "deployment_label": provider_context.get("deployment_label"),
        "candidate_label": candidate.get("label"),
        "candidate_replay_policy": candidate.get("replay_policy"),
        "candidate_lease_ms": candidate.get("lease_ms"),
        "candidate_min_prefix_tokens": candidate.get("min_prefix_tokens"),
        "validation_history_status": validation.get("status"),
        "latest_plan_evaluation": validation.get("latest_plan_evaluation"),
        "selected_label": validation.get("selected_label"),
        "selected_replay_policy": validation.get("selected_replay_policy"),
        "risk_flags": ",".join(
            flag for flag in _list_value(state.get("risk_flags")) if isinstance(flag, str)
        ),
    }


def _summarize_connector_poll_history_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    latest = rows[-1] if rows else {}
    known_states = [
        value for value in (_string_value(row.get("state")) for row in rows) if value
    ]
    known_actions = [
        value
        for value in (_string_value(row.get("allowed_next_action")) for row in rows)
        if value
    ]
    decision_change_count = sum(1 for row in rows if row.get("decision_changed") is True)
    automation_event_count = sum(1 for row in rows if row.get("automation_event") is True)
    return {
        "schema": LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": _string_value(latest.get("state")) or "missing",
        "poll_count": len(rows),
        "latest_poll": {
            key: latest.get(key)
            for key in (
                "generated_at_utc",
                "connector_url",
                "decision_fingerprint",
                "event",
                "decision_changed",
                "automation_trigger",
                "automation_event",
                "should_notify_operator",
                "should_launch_validation",
                "should_prepare_review",
                "should_revert_external_candidate",
                "action_plan_action",
                "action_plan_command_count",
                "action_plan_runtime_mutation_allowed",
                "state",
                "allowed_next_action",
                "primary_action",
                "wrapper_mode",
                "traffic_posture",
                "provider_label",
                "accelerator_label",
                "deployment_label",
                "candidate_label",
                "candidate_replay_policy",
                "selected_label",
                "selected_replay_policy",
                "validation_history_status",
                "latest_plan_evaluation",
                "risk_flags",
            )
        },
        "state_counts": _count_strings(known_states),
        "allowed_next_action_counts": _count_strings(known_actions),
        "decision_change_count": decision_change_count,
        "automation_event_count": automation_event_count,
        "latest_automation": {
            "trigger": latest.get("automation_trigger"),
            "automation_event": latest.get("automation_event"),
            "should_notify_operator": latest.get("should_notify_operator"),
            "should_launch_validation": latest.get("should_launch_validation"),
            "should_prepare_review": latest.get("should_prepare_review"),
            "should_revert_external_candidate": latest.get(
                "should_revert_external_candidate"
            ),
            "action_plan_action": latest.get("action_plan_action"),
            "action_plan_command_count": latest.get("action_plan_command_count"),
            "action_plan_runtime_mutation_allowed": latest.get(
                "action_plan_runtime_mutation_allowed"
            ),
        },
        "latest_state_streak": _latest_value_streak(known_states),
        "latest_action_streak": _latest_value_streak(known_actions),
        "artifacts": {
            "connector_poll_snapshot_json": "connector_poll_snapshot.json",
            "connector_poll_snapshot_markdown": "connector_poll_snapshot.md",
            "connector_poll_history_jsonl": "connector_poll_history.jsonl",
            "connector_poll_history_tsv": "connector_poll_history.tsv",
            "connector_poll_summary_json": "connector_poll_summary.json",
            "connector_poll_summary_markdown": "connector_poll_summary.md",
        },
        "evidence_boundary": (
            "Poll history records sanitized connector state and wrapper-action "
            "metadata only. It does not store raw prompts, completions, metrics "
            "bodies, KV tensors, or provider secrets."
        ),
    }


def _render_connector_poll_history_tsv(rows: list[dict[str, Any]]) -> str:
    fields = (
        "generated_at_utc",
        "decision_fingerprint",
        "previous_decision_fingerprint",
        "decision_changed",
        "event",
        "automation_trigger",
        "automation_event",
        "should_notify_operator",
        "should_launch_validation",
        "should_prepare_review",
        "should_revert_external_candidate",
        "action_plan_action",
        "action_plan_command_count",
        "action_plan_runtime_mutation_allowed",
        "state",
        "allowed_next_action",
        "primary_action",
        "wrapper_mode",
        "traffic_posture",
        "promotion_allowed",
        "rollback_recommended",
        "provider_label",
        "accelerator_label",
        "deployment_label",
        "candidate_replay_policy",
        "candidate_lease_ms",
        "candidate_min_prefix_tokens",
        "selected_replay_policy",
        "validation_history_status",
        "latest_plan_evaluation",
        "risk_flags",
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def render_live_window_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    prefix = report["prefix_and_cache_signals"]
    phase = report["context_phase_signals"]
    latency = report["latency"]
    recommendation = report["current_recommendation"]
    readiness = _dict_value(report.get("validation_readiness"))
    provider_context = _dict_value(report.get("provider_context"))
    lines = [
        "# Locality Live Window",
        "",
        f"Status: `{report['status']}`",
        f"Generated: `{report['generated_at_utc']}`",
        f"Trace: `{report['trace']['trace_dir']}`",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_format_optional_text(provider_context.get('deployment_label'))}`",
        "",
        "## Recommendation",
        "",
        f"Mode: `{recommendation['mode']}`",
        f"Status: `{recommendation['status']}`",
        "",
        recommendation["reason"],
        "",
        "## Window Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Replayable LLM requests | {summary['request_count']} |",
        f"| Routed GPU calls | {summary['routed_gpu_call_count']} |",
        f"| Sessions | {summary['session_count']} |",
        f"| Workers | {summary['worker_count']} |",
        f"| Success rate | {_format_optional_ratio(summary['success_rate'])} |",
        "",
        "## Latency",
        "",
        "| Metric | p50 | p95 | p99 |",
        "|---|---:|---:|---:|",
        (
            "| Latency ms | "
            f"{_format_optional_float(latency['latency_ms']['p50'])} | "
            f"{_format_optional_float(latency['latency_ms']['p95'])} | "
            f"{_format_optional_float(latency['latency_ms']['p99'])} |"
        ),
        (
            "| Prefill/TTFT ms | "
            f"{_format_optional_float(latency['prefill_ms']['p50'])} | "
            f"{_format_optional_float(latency['prefill_ms']['p95'])} | "
            f"{_format_optional_float(latency['prefill_ms']['p99'])} |"
        ),
        (
            "| Decode ms | "
            f"{_format_optional_float(latency['decode_ms']['p50'])} | "
            f"{_format_optional_float(latency['decode_ms']['p95'])} | "
            f"{_format_optional_float(latency['decode_ms']['p99'])} |"
        ),
        "",
        "## Prefix And Cache Signals",
        "",
        "| Signal | Value |",
        "|---|---:|",
        f"| Unique prefix hashes | {prefix['unique_prefix_count']} |",
        f"| Repeated-prefix rows | {prefix['repeated_prefix_row_count']} |",
        f"| Repeated-prefix rate | {_format_optional_ratio(prefix['repeated_prefix_rate'])} |",
        f"| Response-cache hits | {prefix['response_cache_hit_count']} |",
        f"| Duplicate subcalls observed | {prefix['duplicate_request_count']} |",
        (
            "| Observed cold-prefix recompute proxy tokens | "
            f"{prefix['observed_cold_prefix_recompute_proxy_tokens']} |"
        ),
        "",
        "## Context Phase Signals",
        "",
        "| Signal | Value |",
        "|---|---:|",
        f"| Distinct context phases | {phase['phase_count']} |",
        f"| Same-session phase shifts | {phase['phase_shift_count']} |",
        f"| Phase-entry prefix tokens | {phase['phase_entry_prefix_tokens']} |",
        f"| Cache-hot follow-up rows | {phase['cache_hot_followup_row_count']} |",
        f"| Cache-hot follow-up prefix tokens | {phase['cache_hot_followup_prefix_tokens']} |",
        f"| Prefill-bound proxy rows | {phase['prefill_bound_proxy_row_count']} |",
        f"| Decode-bound proxy rows | {phase['decode_bound_proxy_row_count']} |",
        f"| Response-cache saved token proxy | {phase['response_cache_saved_tokens_proxy']} |",
        f"| Missed duplicate-response token proxy | {phase['response_cache_missed_duplicate_tokens_proxy']} |",
        f"| Compaction opportunity tokens | {phase['compaction_opportunity_tokens']} |",
        "",
        "## Validation Readiness",
        "",
        f"Claim readiness: `{readiness.get('claim_readiness', 'missing')}`",
        "",
        "| Check | Status | Severity | Evidence |",
        "|---|---:|---:|---|",
        *[
            "| {name} | {status} | {severity} | {evidence} |".format(
                name=check.get("name"),
                status=check.get("status"),
                severity=check.get("severity"),
                evidence=str(check.get("evidence", "")).replace("|", "\\|"),
            )
            for check in readiness.get("checks", [])
            if isinstance(check, dict)
        ],
        "",
        "## Boundary",
        "",
        report["evidence_boundary"],
        "",
    ]
    artifacts = report.get("artifacts", {})
    if artifacts:
        lines.extend(["## Artifacts", ""])
        for label, path in artifacts.items():
            lines.append(f"- `{label}`: `{path}`")
        lines.append("")
    return "\n".join(lines)


def _build_live_validation_handoff(
    *,
    generated_at: datetime,
    report: dict[str, Any],
    recommendation: dict[str, Any],
    history_summary: dict[str, Any],
) -> dict[str, Any]:
    readiness = _dict_value(report.get("validation_readiness"))
    policy = _dict_value(recommendation.get("policy"))
    best_baseline = _dict_value(recommendation.get("best_baseline"))
    baseline_deltas = _dict_value(recommendation.get("baseline_deltas"))
    candidate_replay_policy = _candidate_replay_policy(policy)
    candidate_supported = _is_supported_validation_probe_policy(candidate_replay_policy)
    probe_policies = _recommended_validation_probe_policies(recommendation)
    blockers = _validation_handoff_blockers(
        recommendation=recommendation,
        readiness=readiness,
        candidate_replay_policy=candidate_replay_policy,
        candidate_supported=candidate_supported,
    )
    status = _validation_handoff_status(
        recommendation=recommendation,
        readiness=readiness,
        blockers=blockers,
    )
    return {
        "schema": LIVE_VALIDATION_HANDOFF_SCHEMA,
        "generated_at_utc": generated_at.isoformat(),
        "status": status,
        "mode": "live-validation-handoff",
        "dry_run_only": True,
        "claim_readiness": readiness.get("claim_readiness", "missing"),
        "validation_readiness_status": readiness.get("required_status", "missing"),
        "provider_context": _dict_value(report.get("provider_context")),
        "prediction": {
            "prediction_path": (
                "autolocality/best_policy.json"
                if recommendation.get("status") == "ready"
                else None
            ),
            "policy": policy or None,
            "candidate_replay_policy": candidate_replay_policy,
            "best_baseline": best_baseline or None,
            "baseline_deltas": baseline_deltas or None,
        },
        "optimization_hypothesis": _dict_value(
            recommendation.get("optimization_hypothesis")
        ),
        "experiment_plan": _dict_value(recommendation.get("experiment_plan")),
        "connector_control": _dict_value(recommendation.get("connector_control")),
        "live_probe": {
            "supported_probe_policies": list(_LIVE_VALIDATION_SUPPORTED_PROBE_POLICIES),
            "recommended_policy_set": list(probe_policies),
            "single_policy_summaries": _validation_handoff_probe_inputs(probe_policies),
            "template_parameters": _validation_handoff_probe_template_parameters(policy),
            "comparison_summary_path": (
                "reports/agent_locality_compare/"
                "agent_locality_lease_comparison_summary.json"
            ),
        },
        "history_stability": _validation_handoff_history_stability(history_summary),
        "commands": _validation_handoff_commands(
            candidate_supported=candidate_supported,
            policy=policy,
            probe_policies=probe_policies,
        ),
        "blockers": blockers,
        "required_artifacts": {
            "prediction": "autolocality/best_policy.json",
            "comparison_summary": (
                "reports/agent_locality_compare/"
                "agent_locality_lease_comparison_summary.json"
            ),
            "ledger": (
                "reports/locality_live_validation_ledger/"
                "policy_validation_ledger.json"
            ),
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "artifact paths, policy labels, readiness checks, and command "
                "templates only"
            ),
        },
        "evidence_boundary": (
            "This handoff tells an engineer what controlled validation evidence to "
            "collect next. It does not prove the predicted policy wins, mutate "
            "provider state, or expose raw prompts."
        ),
    }


def render_live_validation_handoff_markdown(handoff: dict[str, Any]) -> str:
    prediction = _dict_value(handoff.get("prediction"))
    policy = _dict_value(prediction.get("policy"))
    best_baseline = _dict_value(prediction.get("best_baseline"))
    live_probe = _dict_value(handoff.get("live_probe"))
    history_stability = _dict_value(handoff.get("history_stability"))
    commands = _dict_value(handoff.get("commands"))
    hypothesis = _dict_value(handoff.get("optimization_hypothesis"))
    primary_signals = _dict_value(hypothesis.get("primary_signals"))
    experiment_plan = _dict_value(handoff.get("experiment_plan"))
    connector_control = _dict_value(handoff.get("connector_control"))
    provider_context = _dict_value(handoff.get("provider_context"))
    collect_commands = [
        item for item in _list_value(commands.get("collect")) if isinstance(item, dict)
    ]
    blockers = [
        blocker
        for blocker in _list_value(handoff.get("blockers"))
        if isinstance(blocker, dict)
    ]
    lines = [
        "# Locality Live Validation Handoff",
        "",
        f"Status: `{handoff['status']}`",
        f"Claim readiness: `{handoff['claim_readiness']}`",
        f"Candidate policy: `{_format_optional_text(policy.get('label'))}`",
        f"Candidate replay policy: `{_format_optional_text(prediction.get('candidate_replay_policy'))}`",
        f"Offline best baseline: `{_format_optional_text(best_baseline.get('label'))}`",
        f"History stability: `{_format_optional_text(history_stability.get('status'))}`",
        f"Stable enough for claims: `{_format_optional_text(history_stability.get('stable_enough_for_claim'))}`",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_format_optional_text(provider_context.get('deployment_label'))}`",
        f"Experiment plan: `{_format_optional_text(experiment_plan.get('status'))}`",
        f"Allowed next action: `{_format_optional_text(connector_control.get('allowed_next_action'))}`",
        f"Runtime mutation allowed: `{_format_optional_text(connector_control.get('runtime_mutation_allowed'))}`",
        "",
        "## Optimization Hypothesis",
        "",
        f"Status: `{_format_optional_text(hypothesis.get('status'))}`",
        f"Headline: {_format_optional_text(hypothesis.get('headline'))}",
        "",
        "| Signal | Value |",
        "|---|---:|",
        (
            "| Cache-hot follow-up prefix tokens | "
            f"{_format_optional_text(primary_signals.get('cache_hot_followup_prefix_tokens'))} |"
        ),
        (
            "| Prefill-bound proxy rows | "
            f"{_format_optional_text(primary_signals.get('prefill_bound_proxy_row_count'))} |"
        ),
        (
            "| Decode-bound proxy rows | "
            f"{_format_optional_text(primary_signals.get('decode_bound_proxy_row_count'))} |"
        ),
        (
            "| Compaction opportunity tokens | "
            f"{_format_optional_text(primary_signals.get('compaction_opportunity_tokens'))} |"
        ),
        "",
        "## Experiment Plan",
        "",
        f"Plan ID: `{_format_optional_text(experiment_plan.get('plan_id'))}`",
        f"Plan type: `{_format_optional_text(experiment_plan.get('plan_type'))}`",
        "",
        "| Arm | Role | Policy |",
        "|---|---|---|",
        *[
            "| {label} | {role} | {policy} |".format(
                label=_format_optional_text(item.get("label")),
                role=_format_optional_text(item.get("role")),
                policy=_format_optional_text(item.get("replay_policy")),
            )
            for item in _list_value(experiment_plan.get("trial_arms"))
            if isinstance(item, dict)
        ],
        "",
        "| Success Metric | Direction | Primary |",
        "|---|---|---:|",
        *[
            "| {name} | {direction} | {primary} |".format(
                name=_format_optional_text(item.get("name")),
                direction=_format_optional_text(item.get("direction")),
                primary=_format_optional_text(item.get("primary")),
            )
            for item in _list_value(experiment_plan.get("success_metrics"))
            if isinstance(item, dict)
        ],
        "",
        "## Evidence To Collect",
        "",
        "| Policy | Summary placeholder |",
        "|---|---|",
        *[
            f"| `{item['policy']}` | `{item['summary_path']}` |"
            for item in _list_value(live_probe.get("single_policy_summaries"))
            if isinstance(item, dict)
        ],
        "",
    ]
    if blockers:
        lines.extend(["## Blockers", "", "| Check | Reason |", "|---|---|"])
        for blocker in blockers:
            lines.append(
                "| {name} | {reason} |".format(
                    name=blocker.get("name", "unknown"),
                    reason=str(blocker.get("reason", "")).replace("|", "\\|"),
                )
            )
        lines.append("")
    if commands:
        lines.extend(["## Commands", ""])
        for command in collect_commands:
            lines.extend(
                [
                    f"### Collect {command.get('policy')}",
                    "",
                    "```powershell",
                    str(command.get("command")),
                    "```",
                    "",
                ]
            )
        lines.extend(
            [
                "### Compare",
                "",
                "```powershell",
                str(commands["compare"]),
                "```",
                "",
                "### Ledger",
                "",
                "```powershell",
                str(commands["ledger"]),
                "```",
                "",
            ]
        )
    lines.extend(["## Boundary", "", str(handoff["evidence_boundary"]), ""])
    return "\n".join(lines)


def _validation_handoff_probe_inputs(
    probe_policies: tuple[str, ...],
) -> list[dict[str, str]]:
    return [
        {
            "policy": probe_policy,
            "out_dir": _validation_probe_out_dir(probe_policy),
            "summary_path": _validation_probe_summary_path(probe_policy),
        }
        for probe_policy in probe_policies
    ]


def _validation_handoff_probe_template_parameters(
    policy: dict[str, Any],
) -> dict[str, Any]:
    return {
        "base_urls": "<base-urls>",
        "model": "<model>",
        "workload_shape": _LIVE_VALIDATION_DEFAULT_WORKLOAD_SHAPE,
        "sessions": _LIVE_VALIDATION_DEFAULT_SESSIONS,
        "turns": _LIVE_VALIDATION_DEFAULT_TURNS,
        "lease_ms": _policy_lease_ms(policy),
        "min_prefix_tokens": _policy_min_prefix_tokens(policy),
    }


def _validation_handoff_history_stability(
    history_summary: dict[str, Any],
) -> dict[str, Any]:
    policy_stability = _dict_value(history_summary.get("policy_stability"))
    readiness_stability = _dict_value(history_summary.get("readiness_stability"))
    return {
        "window_count": history_summary.get("window_count", 0),
        "policy_stability_status": policy_stability.get("status"),
        "latest_policy_streak": policy_stability.get("latest_policy_streak"),
        "readiness_stability_status": readiness_stability.get("status"),
        "latest_claim_readiness_streak": readiness_stability.get(
            "latest_claim_readiness_streak"
        ),
        "required_window_streak": readiness_stability.get(
            "required_window_streak",
            _VALIDATION_STABLE_WINDOW_TARGET,
        ),
        "stable_enough_for_claim": readiness_stability.get(
            "stable_enough_for_claim",
            False,
        ),
        "status": _validation_handoff_history_stability_status(
            policy_stability=policy_stability,
            readiness_stability=readiness_stability,
        ),
    }


def _validation_handoff_history_stability_status(
    *,
    policy_stability: dict[str, Any],
    readiness_stability: dict[str, Any],
) -> str:
    if readiness_stability.get("stable_enough_for_claim") is not True:
        return str(readiness_stability.get("status", "collecting"))
    if policy_stability.get("status") in {"stable", "collecting"}:
        return "stable"
    return "watch"


def _validation_handoff_commands(
    *,
    candidate_supported: bool,
    policy: dict[str, Any],
    probe_policies: tuple[str, ...],
) -> dict[str, Any]:
    if not candidate_supported:
        return {}
    collect = [
        {
            "policy": probe_policy,
            "summary_path": _validation_probe_summary_path(probe_policy),
            "command": _validation_probe_command(probe_policy, policy),
        }
        for probe_policy in probe_policies
    ]
    compare_args = " ".join(
        f"--summary {item['policy']}={item['summary_path']}" for item in collect
    )
    return {
        "collect": collect,
        "compare": (
            "locality agent-locality-compare "
            f"{compare_args} --out reports\\agent_locality_compare"
        ),
        "ledger": (
            "locality policy-validation-ledger "
            "--prediction <connect-run>\\autolocality\\best_policy.json "
            "--validation reports\\agent_locality_compare\\"
            "agent_locality_lease_comparison_summary.json "
            "--out reports\\locality_live_validation_ledger"
        ),
    }


def _validation_probe_command(probe_policy: str, policy: dict[str, Any]) -> str:
    return (
        ".venv\\Scripts\\python.exe "
        "scripts\\run_agent_locality_lease_vllm_probe.py "
        f"--policy {probe_policy} "
        "--base-urls <base-urls> "
        "--model <model> "
        f"--workload-shape {_LIVE_VALIDATION_DEFAULT_WORKLOAD_SHAPE} "
        f"--sessions {_LIVE_VALIDATION_DEFAULT_SESSIONS} "
        f"--turns {_LIVE_VALIDATION_DEFAULT_TURNS} "
        f"--lease-ms {_policy_lease_ms(policy)} "
        f"--min-prefix-tokens {_policy_min_prefix_tokens(policy)} "
        f"--out-dir {_validation_probe_out_dir(probe_policy)}"
    )


def _validation_probe_out_dir(policy: str) -> str:
    return f"runs\\locality_validation_{policy.replace('-', '_')}"


def _validation_probe_summary_path(policy: str) -> str:
    return f"{_validation_probe_out_dir(policy)}\\{_LIVE_VALIDATION_PROBE_SUMMARY}"


def _policy_lease_ms(policy: dict[str, Any]) -> int:
    return _optional_int(policy.get("lease_ms")) or 300


def _policy_min_prefix_tokens(policy: dict[str, Any]) -> int:
    return _optional_int(policy.get("min_prefix_tokens")) or 0


def _validation_handoff_blockers(
    *,
    recommendation: dict[str, Any],
    readiness: dict[str, Any],
    candidate_replay_policy: str | None,
    candidate_supported: bool,
) -> list[dict[str, str]]:
    blockers: list[dict[str, str]] = []
    recommendation_status = str(recommendation.get("status", "missing"))
    if recommendation_status != "ready":
        blockers.append(
            {
                "name": "recommendation_ready",
                "reason": f"current recommendation status={recommendation_status}",
            }
        )
    if readiness.get("claim_readiness") != "validation-ready":
        for check in _list_value(readiness.get("checks")):
            check_dict = _dict_value(check)
            if check_dict.get("severity") == "required" and check_dict.get("status") != "pass":
                blockers.append(
                    {
                        "name": str(check_dict.get("name", "readiness_check")),
                        "reason": str(check_dict.get("evidence", "required check did not pass")),
                    }
                )
        if not any(blocker["name"] != "recommendation_ready" for blocker in blockers):
            blockers.append(
                {
                    "name": "claim_readiness",
                    "reason": f"claim_readiness={readiness.get('claim_readiness', 'missing')}",
                }
            )
    if candidate_replay_policy is None and recommendation_status == "ready":
        blockers.append(
            {
                "name": "candidate_policy",
                "reason": "ready recommendation did not include a replay policy",
            }
        )
    if candidate_replay_policy is not None and not candidate_supported:
        blockers.append(
            {
                "name": "live_probe_support",
                "reason": (
                    f"{candidate_replay_policy} is not supported by the bundled "
                    "single-policy live probe"
                ),
            }
        )
    return blockers


def _validation_handoff_status(
    *,
    recommendation: dict[str, Any],
    readiness: dict[str, Any],
    blockers: list[dict[str, str]],
) -> str:
    if not blockers:
        return "ready"
    if recommendation.get("status") == "error" or readiness.get("claim_readiness") == "not-ready":
        return "blocked"
    if any(blocker["name"] == "live_probe_support" for blocker in blockers):
        return "blocked"
    return "collecting"


def _candidate_replay_policy(policy: dict[str, Any]) -> str | None:
    return _string_value(policy.get("replay_policy")) or _string_value(
        policy.get("policy_name")
    )


def _is_supported_validation_probe_policy(policy: str | None) -> bool:
    return policy in _LIVE_VALIDATION_SUPPORTED_PROBE_POLICIES


def _recommended_validation_probe_policies(
    recommendation: dict[str, Any],
) -> tuple[str, ...]:
    policies = list(_LIVE_VALIDATION_PROBE_POLICIES)
    pause_resume = _dict_value(recommendation.get("pause_resume_validation"))
    candidate = _dict_value(pause_resume.get("candidate"))
    replay_policy = _candidate_replay_policy(candidate)
    if (
        pause_resume.get("include_in_live_plan") is True
        and replay_policy in _LIVE_VALIDATION_SUPPORTED_PROBE_POLICIES
        and replay_policy not in policies
    ):
        policies.append(replay_policy)
    return tuple(policies)


def _build_live_validation_readiness(
    *,
    window_rows: list[dict[str, Any]],
    request_count: int,
    min_requests: int,
    worker_ids: tuple[str, ...],
    metrics_snapshot: dict[str, Any],
    recommendation: dict[str, Any],
    load_error: str | None,
    autotune_error: str | None,
) -> dict[str, Any]:
    prefix = _prefix_and_cache_summary(window_rows)
    recommendation_status = str(recommendation.get("status", "unknown"))
    checks = [
        _readiness_check(
            name="trace_parseable",
            status="fail" if load_error is not None else "pass",
            severity="required",
            evidence=load_error or "current window parsed",
            remediation="Fix sanitized trace parsing before using this window.",
        ),
        _readiness_check(
            name="minimum_request_count",
            status="pass" if request_count >= min_requests else "warn",
            severity="required",
            evidence=f"{request_count}/{min_requests} replayable LLM rows",
            remediation="Collect a larger live window before treating this as policy evidence.",
        ),
        _readiness_check(
            name="multi_worker_context",
            status="pass" if len(worker_ids) >= 2 else "warn",
            severity="required",
            evidence=f"{len(worker_ids)} worker ids inferred",
            remediation="Use at least two comparable upstream workers for routing evidence.",
        ),
        _readiness_check(
            name="locality_signal",
            status="pass"
            if (
                int(prefix["repeated_prefix_row_count"]) > 0
                or int(prefix["cacheable_prefix_tokens_total"]) > 0
                or int(prefix["observed_cold_prefix_recompute_proxy_tokens"]) > 0
            )
            else "warn",
            severity="required",
            evidence=(
                f"repeated_prefix_rows={prefix['repeated_prefix_row_count']}, "
                f"cacheable_prefix_tokens={prefix['cacheable_prefix_tokens_total']}, "
                "cold_prefix_proxy_tokens="
                f"{prefix['observed_cold_prefix_recompute_proxy_tokens']}"
            ),
            remediation="Run an agent workload with repeated stable context or prefix hashes.",
        ),
        _readiness_check(
            name="recommendation_ready",
            status=(
                "pass"
                if recommendation_status == "ready"
                else "fail"
                if recommendation_status == "error" or autotune_error is not None
                else "warn"
            ),
            severity="required",
            evidence=(
                autotune_error
                or f"current recommendation status={recommendation_status}"
            ),
            remediation="Wait for AutoLocality to run or fix the reported autotune error.",
        ),
        _readiness_check(
            name="aggregate_metrics_context",
            status="pass" if metrics_snapshot.get("reachable") is True else "warn",
            severity="optional",
            evidence=(
                "metrics reachable"
                if metrics_snapshot.get("reachable") is True
                else "metrics unavailable or not configured"
            ),
            remediation="Pass --metrics for stronger aggregate engine/cache context.",
        ),
        _readiness_check(
            name="privacy_boundary",
            status="pass",
            severity="required",
            evidence="live connector stores sanitized counters, hashes, timings, and labels",
            remediation="Do not add raw prompts, completions, tool outputs, logs, or KV tensors.",
        ),
    ]
    required_status = _readiness_rollup(
        check for check in checks if check["severity"] == "required"
    )
    overall_status = _readiness_rollup(checks)
    return {
        "status": overall_status,
        "required_status": required_status,
        "claim_readiness": _claim_readiness(required_status),
        "checks": checks,
        "evidence_boundary": (
            "Readiness means this window has enough proxy-visible evidence to justify "
            "a controlled validation comparison. It does not prove production wins."
        ),
    }


def _recommendation_readiness_summary(readiness: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": readiness["status"],
        "required_status": readiness["required_status"],
        "claim_readiness": readiness["claim_readiness"],
        "failed_required_checks": [
            check["name"]
            for check in readiness["checks"]
            if check["severity"] == "required" and check["status"] == "fail"
        ],
        "warned_required_checks": [
            check["name"]
            for check in readiness["checks"]
            if check["severity"] == "required" and check["status"] == "warn"
        ],
    }


def _readiness_check(
    *,
    name: str,
    status: str,
    severity: str,
    evidence: str,
    remediation: str,
) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "severity": severity,
        "evidence": evidence,
        "remediation": remediation,
    }


def _readiness_rollup(checks: Iterable[dict[str, str]]) -> str:
    statuses = [check["status"] for check in checks]
    if any(status == "fail" for status in statuses):
        return "fail"
    if any(status == "warn" for status in statuses):
        return "warn"
    return "pass"


def _claim_readiness(required_status: str) -> str:
    if required_status == "pass":
        return "validation-ready"
    if required_status == "fail":
        return "not-ready"
    return "smoke-only"


def _record_window_history(
    *,
    out_dir: Path,
    report: dict[str, Any],
    recommendation: dict[str, Any],
    snapshot_dir: Path,
) -> dict[str, Any]:
    history_jsonl = out_dir / "window_history.jsonl"
    rows = _read_jsonl(history_jsonl)
    rows.append(
        _window_history_row(
            report=report,
            recommendation=recommendation,
            snapshot_dir=snapshot_dir,
        )
    )
    _write_text_atomic(
        history_jsonl,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    _write_text_atomic(out_dir / "window_history.tsv", _render_window_history_tsv(rows))
    history_summary = _summarize_window_history_rows(rows)
    _write_json_atomic(out_dir / "window_history_summary.json", history_summary)
    _write_text_atomic(
        out_dir / "window_history_summary.md",
        render_window_history_summary_markdown(history_summary),
    )
    return history_summary


def record_live_validation_history(
    *,
    run_dir: Path,
    validation_summary: dict[str, Any],
    validation_dir: Path,
) -> dict[str, Any]:
    history_jsonl = run_dir / "validation_history.jsonl"
    rows = _read_jsonl(history_jsonl)
    rows.append(
        _validation_history_row(
            validation_summary=validation_summary,
            validation_dir=validation_dir,
        )
    )
    _write_text_atomic(
        history_jsonl,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    _write_text_atomic(
        run_dir / "validation_history.tsv",
        _render_validation_history_tsv(rows),
    )
    history_summary = _summarize_validation_history_rows(rows)
    _write_json_atomic(run_dir / "validation_history_summary.json", history_summary)
    _write_text_atomic(
        run_dir / "validation_history_summary.md",
        render_validation_history_summary_markdown(history_summary),
    )
    _write_live_runtime_control_state(
        out_dir=run_dir,
        generated_at=datetime.now(tz=UTC),
        validation_history=history_summary,
    )
    _write_live_connector_contract(
        out_dir=run_dir,
        generated_at=datetime.now(tz=UTC),
        validation_history=history_summary,
    )
    return history_summary


def _write_live_runtime_control_state(
    *,
    out_dir: Path,
    generated_at: datetime,
    report: dict[str, Any] | None = None,
    recommendation: dict[str, Any] | None = None,
    experiment_plan: dict[str, Any] | None = None,
    validation_handoff: dict[str, Any] | None = None,
    validation_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = _build_live_runtime_control_state(
        generated_at=generated_at,
        report=report or _read_json_file(out_dir / "live_window_report.json"),
        recommendation=recommendation
        or _read_json_file(out_dir / "current_recommendation.json"),
        experiment_plan=experiment_plan
        or _read_json_file(out_dir / "experiment_plan.json"),
        validation_handoff=validation_handoff
        or _read_json_file(out_dir / "validation_handoff.json"),
        validation_history=validation_history
        or _read_json_file(out_dir / "validation_history_summary.json"),
    )
    _write_json_atomic(out_dir / "runtime_control_state.json", state)
    _write_text_atomic(
        out_dir / "runtime_control_state.md",
        render_live_runtime_control_state_markdown(state),
    )
    return state


def _write_live_connector_contract(
    *,
    out_dir: Path,
    generated_at: datetime,
    report: dict[str, Any] | None = None,
    recommendation: dict[str, Any] | None = None,
    experiment_plan: dict[str, Any] | None = None,
    runtime_control_state: dict[str, Any] | None = None,
    validation_handoff: dict[str, Any] | None = None,
    validation_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract = _build_live_connector_contract(
        generated_at=generated_at,
        report=report or _read_json_file(out_dir / "live_window_report.json"),
        recommendation=recommendation
        or _read_json_file(out_dir / "current_recommendation.json"),
        experiment_plan=experiment_plan
        or _read_json_file(out_dir / "experiment_plan.json"),
        runtime_control_state=runtime_control_state
        or _read_json_file(out_dir / "runtime_control_state.json"),
        validation_handoff=validation_handoff
        or _read_json_file(out_dir / "validation_handoff.json"),
        validation_history=validation_history
        or _read_json_file(out_dir / "validation_history_summary.json"),
    )
    _write_json_atomic(out_dir / "connector_contract.json", contract)
    _write_text_atomic(
        out_dir / "connector_contract.md",
        render_live_connector_contract_markdown(contract),
    )
    return contract


def _build_live_connector_contract(
    *,
    generated_at: datetime,
    report: Any,
    recommendation: Any,
    experiment_plan: Any,
    runtime_control_state: Any,
    validation_handoff: Any,
    validation_history: Any,
) -> dict[str, Any]:
    report_payload = _dict_value(report)
    recommendation_payload = _dict_value(recommendation)
    plan = _dict_value(experiment_plan)
    state = _dict_value(runtime_control_state)
    handoff = _dict_value(validation_handoff)
    history = _dict_value(validation_history)
    provider_context = _dict_value(report_payload.get("provider_context")) or _dict_value(
        plan.get("provider_context")
    )
    state_name = _string_value(state.get("state")) or "missing"
    allowed_next_action = _string_value(state.get("allowed_next_action")) or "missing"
    return {
        "schema": LIVE_CONNECTOR_CONTRACT_SCHEMA,
        "generated_at_utc": generated_at.isoformat(),
        "status": state_name,
        "mode": "provider-sandbox-contract",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_context": provider_context,
        "polling_contract": {
            "base_path": "/locality",
            "health_endpoint": "/health",
            "status_endpoint": "/locality/status",
            "control_state_endpoint": "/locality/control-state",
            "connector_contract_endpoint": "/locality/connector-contract",
            "recommended_primary_endpoint": "/locality/control-state",
            "polling_body_contains_raw_text": False,
            "polling_body_contains_kv_tensors": False,
        },
        "current_state": {
            "state": state_name,
            "allowed_next_action": allowed_next_action,
            "reason": state.get("reason"),
            "risk_flags": [
                item for item in _list_value(state.get("risk_flags")) if isinstance(item, str)
            ],
            "candidate": _dict_value(state.get("candidate")),
            "plan_candidate": _dict_value(state.get("plan_candidate")),
            "selected_candidate": _dict_value(state.get("selected_candidate")),
            "validation_history": _dict_value(state.get("validation_history")),
        },
        "wrapper_behavior": _connector_contract_wrapper_behavior(
            state_name=state_name,
            allowed_next_action=allowed_next_action,
        ),
        "state_machine": _connector_contract_state_machine(),
        "evidence_sources": {
            "recommendation_status": recommendation_payload.get("status", "missing"),
            "experiment_plan_status": plan.get("status", "missing"),
            "validation_handoff_status": handoff.get("status", "missing"),
            "validation_history_status": history.get("status", "missing"),
            "runtime_control_state_status": state_name,
        },
        "required_artifacts": {
            "status": "runtime_control_state.json",
            "contract": "connector_contract.json",
            "recommendation": "current_recommendation.json",
            "experiment_plan": "experiment_plan.json",
            "validation_handoff": "validation_handoff.json",
            "validation_history": "validation_history_summary.json",
        },
        "command_templates": {
            "check_run": "locality connect-check --run <connect-run> --strict",
            "validate_prediction": (
                "locality connect-validate --run <connect-run> --validation "
                "<comparison-summary> --out reports\\locality_live_validation_ledger"
            ),
            "archive_packet": (
                "locality connect-archive --run <connect-run> --validation-dir "
                "reports\\locality_live_validation_ledger --out "
                "reports\\locality_live_validation_packet.zip"
            ),
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "report_fields": (
                "endpoint names, allowed actions, policy labels, readiness states, "
                "provider labels, risk flags, and artifact names only"
            ),
        },
        "control_boundary": (
            "This contract is for an external sandbox wrapper that polls Locality "
            "and coordinates evidence collection. It does not authorize automatic "
            "provider scheduler changes, billing claims, or production promotion."
        ),
        "evidence_boundary": (
            "The contract is derived from Locality connector artifacts. Exact KV-cache "
            "hits, eviction reasons, and GPU scheduler events still require engine "
            "instrumentation or controlled validation evidence."
        ),
    }


def render_live_connector_contract_markdown(contract: dict[str, Any]) -> str:
    state = _dict_value(contract.get("current_state"))
    behavior = _dict_value(contract.get("wrapper_behavior"))
    polling = _dict_value(contract.get("polling_contract"))
    provider_context = _dict_value(contract.get("provider_context"))
    evidence = _dict_value(contract.get("evidence_sources"))
    lines = [
        "# Locality Connector Contract",
        "",
        f"Status: `{contract['status']}`",
        f"Allowed next action: `{_format_optional_text(state.get('allowed_next_action'))}`",
        f"Runtime mutation allowed: `{contract['runtime_mutation_allowed']}`",
        "",
        "## Wrapper Behavior",
        "",
        f"Mode: `{_format_optional_text(behavior.get('mode'))}`",
        f"Primary action: `{_format_optional_text(behavior.get('primary_action'))}`",
        f"Traffic posture: `{_format_optional_text(behavior.get('traffic_posture'))}`",
        f"Promotion allowed: `{_format_optional_text(behavior.get('promotion_allowed'))}`",
        f"Rollback recommended: `{_format_optional_text(behavior.get('rollback_recommended'))}`",
        "",
        "## Polling",
        "",
        "| Endpoint | Path |",
        "|---|---|",
        f"| Health | `{_format_optional_text(polling.get('health_endpoint'))}` |",
        f"| Status | `{_format_optional_text(polling.get('status_endpoint'))}` |",
        f"| Control state | `{_format_optional_text(polling.get('control_state_endpoint'))}` |",
        f"| Contract | `{_format_optional_text(polling.get('connector_contract_endpoint'))}` |",
        "",
        "## Evidence",
        "",
        "| Source | Status |",
        "|---|---:|",
        f"| Recommendation | {_format_optional_text(evidence.get('recommendation_status'))} |",
        f"| Experiment plan | {_format_optional_text(evidence.get('experiment_plan_status'))} |",
        f"| Validation handoff | {_format_optional_text(evidence.get('validation_handoff_status'))} |",
        f"| Validation history | {_format_optional_text(evidence.get('validation_history_status'))} |",
        f"| Runtime state | {_format_optional_text(evidence.get('runtime_control_state_status'))} |",
        "",
        "## Provider Context",
        "",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_format_optional_text(provider_context.get('deployment_label'))}`",
        "",
    ]
    risks = [item for item in _list_value(state.get("risk_flags")) if isinstance(item, str)]
    if risks:
        lines.extend(["## Risk Flags", ""])
        lines.extend(f"- `{risk}`" for risk in risks)
        lines.append("")
    lines.extend(["## Boundary", "", str(contract["control_boundary"]), ""])
    return "\n".join(lines)


def _connector_contract_wrapper_behavior(
    *,
    state_name: str,
    allowed_next_action: str,
) -> dict[str, Any]:
    if state_name == "validation-ready":
        return {
            "mode": "controlled-validation",
            "primary_action": "run_policy_comparison",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "keep_current_runtime_policy",
            "promotion_allowed": False,
            "operator_review_candidate": False,
            "rollback_recommended": False,
        }
    if state_name == "hold":
        return {
            "mode": "evidence-hold",
            "primary_action": "collect_followup_validation",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "do_not_promote_candidate",
            "promotion_allowed": False,
            "operator_review_candidate": False,
            "rollback_recommended": False,
        }
    if state_name == "validated":
        return {
            "mode": "operator-review",
            "primary_action": "prepare_review_packet",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "keep_current_runtime_policy_until_review",
            "promotion_allowed": False,
            "operator_review_candidate": True,
            "rollback_recommended": False,
        }
    if state_name == "rollback-required":
        return {
            "mode": "candidate-revert",
            "primary_action": "revert_external_candidate",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "return_to_validated_baseline",
            "promotion_allowed": False,
            "operator_review_candidate": False,
            "rollback_recommended": True,
        }
    if state_name == "blocked":
        return {
            "mode": "blocked",
            "primary_action": "fix_window",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "do_not_collect_policy_claim",
            "promotion_allowed": False,
            "operator_review_candidate": False,
            "rollback_recommended": False,
        }
    if state_name == "stabilizing":
        return {
            "mode": "stabilize-evidence",
            "primary_action": "continue_observing_until_stable",
            "allowed_next_action": allowed_next_action,
            "traffic_posture": "observe_only",
            "promotion_allowed": False,
            "operator_review_candidate": False,
            "rollback_recommended": False,
        }
    return {
        "mode": "observe",
        "primary_action": "continue_observing",
        "allowed_next_action": allowed_next_action,
        "traffic_posture": "observe_only",
        "promotion_allowed": False,
        "operator_review_candidate": False,
        "rollback_recommended": False,
    }


def _connector_contract_state_machine() -> list[dict[str, Any]]:
    return [
        {
            "state": "observing",
            "allowed_next_action": "continue_observing",
            "wrapper_action": "poll control state and keep collecting proxy evidence",
            "production_promotion_allowed": False,
        },
        {
            "state": "stabilizing",
            "allowed_next_action": "continue_observing_until_stable",
            "wrapper_action": "wait for stable validation-ready windows",
            "production_promotion_allowed": False,
        },
        {
            "state": "validation-ready",
            "allowed_next_action": "collect_controlled_validation",
            "wrapper_action": "run the controlled comparison from validation_handoff.json",
            "production_promotion_allowed": False,
        },
        {
            "state": "hold",
            "allowed_next_action": "collect_followup_validation",
            "wrapper_action": "block promotion and repeat validation",
            "production_promotion_allowed": False,
        },
        {
            "state": "validated",
            "allowed_next_action": "prepare_operator_review",
            "wrapper_action": "prepare a review packet; do not auto-mutate production",
            "production_promotion_allowed": False,
        },
        {
            "state": "rollback-required",
            "allowed_next_action": "revert_external_candidate",
            "wrapper_action": "revert an externally applied sandbox candidate",
            "production_promotion_allowed": False,
        },
        {
            "state": "blocked",
            "allowed_next_action": "fix_window",
            "wrapper_action": "fix trace, provider labels, or probe support",
            "production_promotion_allowed": False,
        },
    ]


def _build_live_runtime_control_state(
    *,
    generated_at: datetime,
    report: Any,
    recommendation: Any,
    experiment_plan: Any,
    validation_handoff: Any,
    validation_history: Any,
) -> dict[str, Any]:
    report_payload = _dict_value(report)
    recommendation_payload = _dict_value(recommendation)
    plan = _dict_value(experiment_plan)
    handoff = _dict_value(validation_handoff)
    history = _dict_value(validation_history)
    latest_validation = _dict_value(history.get("latest_validation"))
    validation_applies = _runtime_validation_applies_to_plan(
        experiment_plan=plan,
        latest_validation=latest_validation,
    )
    decision = _runtime_control_decision(
        recommendation=recommendation_payload,
        experiment_plan=plan,
        validation_handoff=handoff,
        validation_history=history,
        latest_validation=latest_validation,
    )
    policy = _dict_value(recommendation_payload.get("policy"))
    plan_candidate = _dict_value(plan.get("candidate")) or _runtime_control_candidate(
        policy
    )
    selected_candidate = _runtime_control_selected_candidate(latest_validation)
    candidate = (
        selected_candidate
        if decision["state"] == "validated" and selected_candidate
        else plan_candidate
    )
    readiness = _dict_value(report_payload.get("validation_readiness")) or _dict_value(
        recommendation_payload.get("validation_readiness")
    )
    provider_context = _dict_value(report_payload.get("provider_context")) or _dict_value(
        plan.get("provider_context")
    )
    return {
        "schema": LIVE_RUNTIME_CONTROL_STATE_SCHEMA,
        "generated_at_utc": generated_at.isoformat(),
        "mode": "external-connector-control-state",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "state": decision["state"],
        "allowed_next_action": decision["allowed_next_action"],
        "reason": decision["reason"],
        "candidate": {
            "label": candidate.get("label"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
        },
        "plan_candidate": {
            "label": plan_candidate.get("label"),
            "replay_policy": plan_candidate.get("replay_policy"),
            "lease_ms": plan_candidate.get("lease_ms"),
            "min_prefix_tokens": plan_candidate.get("min_prefix_tokens"),
        },
        "selected_candidate": (
            {
                "label": selected_candidate.get("label"),
                "replay_policy": selected_candidate.get("replay_policy"),
                "lease_ms": selected_candidate.get("lease_ms"),
                "min_prefix_tokens": selected_candidate.get("min_prefix_tokens"),
            }
            if selected_candidate
            else {}
        ),
        "recommendation": {
            "status": recommendation_payload.get("status", "missing"),
            "claim_readiness": readiness.get("claim_readiness", "missing"),
            "policy_label": policy.get("label"),
        },
        "experiment_plan": {
            "status": plan.get("status", "missing"),
            "plan_id": plan.get("plan_id"),
            "plan_type": plan.get("plan_type"),
            "trial_arm_count": len(_list_value(plan.get("trial_arms"))),
        },
        "validation_handoff": {
            "status": handoff.get("status", "missing"),
            "stable_enough_for_claim": _dict_value(
                handoff.get("history_stability")
            ).get("stable_enough_for_claim", False),
            "history_stability_status": _dict_value(
                handoff.get("history_stability")
            ).get("status", "missing"),
        },
        "validation_history": {
            "status": history.get("status", "missing"),
            "validation_count": history.get("validation_count", 0),
            "applies_to_current_plan": validation_applies,
            "latest_plan_evaluation": latest_validation.get(
                "plan_evaluation_status"
            ),
            "latest_verdict": latest_validation.get("verdict"),
            "observed_winner_label": latest_validation.get("observed_winner_label"),
            "selected_label": latest_validation.get("selected_label"),
            "selected_replay_policy": latest_validation.get("selected_replay_policy"),
            "selected_lease_ms": latest_validation.get("selected_lease_ms"),
            "selected_min_prefix_tokens": latest_validation.get(
                "selected_min_prefix_tokens"
            ),
            "planned_refinement_label": latest_validation.get(
                "planned_refinement_label"
            ),
            "passed_comparison_count": latest_validation.get(
                "passed_comparison_count"
            ),
            "tied_comparison_count": latest_validation.get("tied_comparison_count"),
            "failed_comparison_count": latest_validation.get("failed_comparison_count"),
        },
        "provider_context": provider_context,
        "required_artifacts": _runtime_control_required_artifacts(decision["state"]),
        "risk_flags": decision["risk_flags"],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "policy labels, readiness states, validation counts, provider labels, "
                "risk flags, and artifact names only"
            ),
        },
        "control_boundary": (
            "This object is a polling contract for external Locality wrappers. It "
            "never authorizes automatic provider mutation; production changes still "
            "require the named validation artifacts and human/operator review."
        ),
        "evidence_boundary": (
            "Control state is derived from proxy-visible connector artifacts and "
            "compact validation history. It is not engine-internal KV-cache truth or "
            "a provider billing-efficiency guarantee."
        ),
    }


def render_live_runtime_control_state_markdown(state: dict[str, Any]) -> str:
    candidate = _dict_value(state.get("candidate"))
    plan_candidate = _dict_value(state.get("plan_candidate"))
    selected_candidate = _dict_value(state.get("selected_candidate"))
    recommendation = _dict_value(state.get("recommendation"))
    plan = _dict_value(state.get("experiment_plan"))
    handoff = _dict_value(state.get("validation_handoff"))
    validation = _dict_value(state.get("validation_history"))
    provider_context = _dict_value(state.get("provider_context"))
    lines = [
        "# Locality Runtime Control State",
        "",
        f"State: `{state['state']}`",
        f"Allowed next action: `{state['allowed_next_action']}`",
        f"Runtime mutation allowed: `{state['runtime_mutation_allowed']}`",
        "",
        str(state["reason"]),
        "",
        "## Candidate",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Label | {_format_optional_text(candidate.get('label'))} |",
        f"| Replay policy | {_format_optional_text(candidate.get('replay_policy'))} |",
        f"| Lease ms | {_format_optional_text(candidate.get('lease_ms'))} |",
        f"| Min prefix tokens | {_format_optional_text(candidate.get('min_prefix_tokens'))} |",
        f"| Plan candidate | {_format_optional_text(plan_candidate.get('label'))} |",
        f"| Selected candidate | {_format_optional_text(selected_candidate.get('label'))} |",
        "",
        "## Evidence State",
        "",
        "| Signal | Value |",
        "|---|---:|",
        f"| Recommendation | {_format_optional_text(recommendation.get('status'))} |",
        f"| Claim readiness | {_format_optional_text(recommendation.get('claim_readiness'))} |",
        f"| Experiment plan | {_format_optional_text(plan.get('status'))} |",
        f"| Handoff | {_format_optional_text(handoff.get('status'))} |",
        f"| History stability | {_format_optional_text(handoff.get('history_stability_status'))} |",
        f"| Stable enough for claim | {_format_optional_text(handoff.get('stable_enough_for_claim'))} |",
        f"| Validation history | {_format_optional_text(validation.get('status'))} |",
        f"| Validation applies to current plan | {_format_optional_text(validation.get('applies_to_current_plan'))} |",
        f"| Latest validation | {_format_optional_text(validation.get('latest_plan_evaluation'))} |",
        f"| Observed winner | {_format_optional_text(validation.get('observed_winner_label'))} |",
        f"| Selected policy | {_format_optional_text(validation.get('selected_label'))} |",
        f"| Planned refinement | {_format_optional_text(validation.get('planned_refinement_label'))} |",
        "",
        "## Provider Context",
        "",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_format_optional_text(provider_context.get('deployment_label'))}`",
        "",
    ]
    risk_flags = [
        flag for flag in _list_value(state.get("risk_flags")) if isinstance(flag, str)
    ]
    if risk_flags:
        lines.extend(["## Risk Flags", ""])
        lines.extend(f"- `{flag}`" for flag in risk_flags)
        lines.append("")
    lines.extend(["## Boundary", "", str(state["control_boundary"]), ""])
    return "\n".join(lines)


def _runtime_control_decision(
    *,
    recommendation: dict[str, Any],
    experiment_plan: dict[str, Any],
    validation_handoff: dict[str, Any],
    validation_history: dict[str, Any],
    latest_validation: dict[str, Any],
) -> dict[str, Any]:
    recommendation_status = str(recommendation.get("status", "missing"))
    plan_status = str(experiment_plan.get("status", "missing"))
    handoff_status = str(validation_handoff.get("status", "missing"))
    history_status = str(validation_history.get("status", "missing"))
    validation_applies = _runtime_validation_applies_to_plan(
        experiment_plan=experiment_plan,
        latest_validation=latest_validation,
    )
    stale_validation = bool(latest_validation) and not validation_applies
    latest_plan_evaluation = _string_value(
        latest_validation.get("plan_evaluation_status")
    )
    if stale_validation:
        history_status = "stale"
        latest_plan_evaluation = None
    stable_enough = (
        _dict_value(validation_handoff.get("history_stability")).get(
            "stable_enough_for_claim"
        )
        is True
    )
    if latest_plan_evaluation == "pass" and history_status == "validated":
        return _runtime_decision_with_stale_flag(
            {
                "state": "validated",
                "allowed_next_action": "prepare_operator_review",
                "reason": (
                    "Latest controlled validation passed the experiment plan. "
                    "Prepare a review packet before any external wrapper applies "
                    "the candidate."
                ),
                "risk_flags": ["human_review_required"],
            },
            stale_validation=stale_validation,
        )
    if latest_plan_evaluation == "fail" or history_status == "failed":
        return _runtime_decision_with_stale_flag(
            {
                "state": "rollback-required",
                "allowed_next_action": "revert_external_candidate",
                "reason": (
                    "Latest controlled validation failed the experiment plan. If an "
                    "external sandbox applied the candidate, revert to a validated "
                    "baseline and collect fresh evidence."
                ),
                "risk_flags": [
                    "candidate_failed_validation",
                    "external_revert_required",
                ],
            },
            stale_validation=stale_validation,
        )
    if latest_plan_evaluation == "mixed" or history_status == "mixed":
        return _runtime_decision_with_stale_flag(
            {
                "state": "hold",
                "allowed_next_action": "collect_followup_validation",
                "reason": (
                    "Latest validation was mixed. Keep the candidate out of "
                    "production promotion and run a follow-up comparison with the "
                    "same plan."
                ),
                "risk_flags": ["mixed_validation", "promotion_blocked"],
            },
            stale_validation=stale_validation,
        )
    if recommendation_status == "error" or plan_status == "blocked" or handoff_status == "blocked":
        return _runtime_decision_with_stale_flag(
            {
                "state": "blocked",
                "allowed_next_action": "fix_window",
                "reason": (
                    "The current connector window is blocked or errored. Fix the "
                    "trace, provider labels, or probe support before validation."
                ),
                "risk_flags": ["connector_window_blocked"],
            },
            stale_validation=stale_validation,
        )
    if (
        recommendation_status == "ready"
        and plan_status == "ready"
        and handoff_status == "ready"
        and stable_enough
    ):
        return _runtime_decision_with_stale_flag(
            {
                "state": "validation-ready",
                "allowed_next_action": "collect_controlled_validation",
                "reason": (
                    "Recommendation, experiment plan, and handoff are ready across a "
                    "stable-enough window history. Collect the controlled live "
                    "comparison."
                ),
                "risk_flags": ["validation_required"],
            },
            stale_validation=stale_validation,
        )
    if recommendation_status == "ready" and plan_status == "ready":
        return _runtime_decision_with_stale_flag(
            {
                "state": "stabilizing",
                "allowed_next_action": "continue_observing_until_stable",
                "reason": (
                    "A candidate exists, but the connector has not yet seen enough "
                    "stable live windows for a stronger validation handoff."
                ),
                "risk_flags": ["history_not_stable"],
            },
            stale_validation=stale_validation,
        )
    return _runtime_decision_with_stale_flag(
        {
            "state": "observing",
            "allowed_next_action": "continue_observing",
            "reason": "Collect more live-window evidence before choosing a candidate.",
            "risk_flags": ["insufficient_live_evidence"],
        },
        stale_validation=stale_validation,
    )


def _runtime_decision_with_stale_flag(
    decision: dict[str, Any],
    *,
    stale_validation: bool,
) -> dict[str, Any]:
    if not stale_validation:
        return decision
    risk_flags = [
        flag for flag in _list_value(decision.get("risk_flags")) if isinstance(flag, str)
    ]
    if "stale_validation_history" not in risk_flags:
        risk_flags.append("stale_validation_history")
    return {**decision, "risk_flags": risk_flags}


def _runtime_validation_applies_to_plan(
    *,
    experiment_plan: dict[str, Any],
    latest_validation: dict[str, Any],
) -> bool:
    if not latest_validation:
        return False
    if latest_validation.get("plan_id") != experiment_plan.get("plan_id"):
        return False
    candidate = _dict_value(experiment_plan.get("candidate"))
    latest_policy = _string_value(latest_validation.get("candidate_replay_policy"))
    if latest_policy is None:
        return True
    return latest_policy == candidate.get("replay_policy")


def _runtime_control_candidate(policy: dict[str, Any]) -> dict[str, Any]:
    if not policy:
        return {}
    return {
        "label": policy.get("label"),
        "replay_policy": _candidate_replay_policy(policy),
        "lease_ms": policy.get("lease_ms"),
        "min_prefix_tokens": policy.get("min_prefix_tokens"),
    }


def _runtime_control_selected_candidate(latest_validation: dict[str, Any]) -> dict[str, Any]:
    replay_policy = latest_validation.get("selected_replay_policy")
    if replay_policy is None:
        return {}
    return {
        "label": latest_validation.get("selected_label"),
        "replay_policy": replay_policy,
        "lease_ms": latest_validation.get("selected_lease_ms"),
        "min_prefix_tokens": latest_validation.get("selected_min_prefix_tokens"),
    }


def _runtime_control_required_artifacts(state: str) -> list[str]:
    base = [
        "live_window_report.json",
        "current_recommendation.json",
        "experiment_plan.json",
        "validation_handoff.json",
        "window_history_summary.json",
    ]
    if state in {"validated", "hold", "rollback-required"}:
        return [
            *base,
            "validation_history_summary.json",
            "live_connect_validation_summary.json",
            "policy_validation_ledger.json",
        ]
    if state in {"validation-ready", "stabilizing"}:
        return [
            *base,
            "autolocality/best_policy.json",
            "reports/agent_locality_compare/agent_locality_lease_comparison_summary.json",
        ]
    return base


def render_validation_history_summary_markdown(summary: dict[str, Any]) -> str:
    latest = _dict_value(summary.get("latest_validation"))
    lines = [
        "# Locality Live Validation History",
        "",
        f"Status: `{summary['status']}`",
        f"Validations: {summary['validation_count']}",
        "",
        "## Latest Validation",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Verdict | {_format_optional_text(latest.get('verdict'))} |",
        f"| Plan evaluation | {_format_optional_text(latest.get('plan_evaluation_status'))} |",
        f"| Plan ID | {_format_optional_text(latest.get('plan_id'))} |",
        f"| Candidate | {_format_optional_text(latest.get('candidate_label'))} |",
        f"| Planned refinement | {_format_optional_text(latest.get('planned_refinement_label'))} |",
        f"| Selected policy | {_format_optional_text(latest.get('selected_label'))} |",
        f"| Observed winner | {_format_optional_text(latest.get('observed_winner_label'))} |",
        f"| Passed comparisons | {_format_optional_text(latest.get('passed_comparison_count'))} |",
        f"| Tied comparisons | {_format_optional_text(latest.get('tied_comparison_count'))} |",
        f"| Failed comparisons | {_format_optional_text(latest.get('failed_comparison_count'))} |",
        "",
        "## Counts",
        "",
        "| Signal | Counts |",
        "|---|---|",
        f"| Verdicts | `{json.dumps(summary.get('verdict_counts', {}), sort_keys=True)}` |",
        f"| Plan evaluations | `{json.dumps(summary.get('plan_evaluation_counts', {}), sort_keys=True)}` |",
        "",
        "## Boundary",
        "",
        str(summary["evidence_boundary"]),
        "",
    ]
    return "\n".join(lines)


def render_window_history_summary_markdown(summary: dict[str, Any]) -> str:
    latest = _dict_value(summary.get("latest_window"))
    stability = _dict_value(summary.get("policy_stability"))
    readiness_stability = _dict_value(summary.get("readiness_stability"))
    latency = _dict_value(summary.get("latency_p95_trend"))
    repeated_prefix = _dict_value(summary.get("repeated_prefix_trend"))
    cold_prefix = _dict_value(summary.get("cold_prefix_proxy_trend"))
    phase_shifts = _dict_value(summary.get("context_phase_shift_trend"))
    phase_entry_prefix = _dict_value(summary.get("phase_entry_prefix_tokens_trend"))
    prefill_bound = _dict_value(summary.get("prefill_bound_proxy_row_trend"))
    decode_bound = _dict_value(summary.get("decode_bound_proxy_row_trend"))
    lines = [
        "# Locality Live Window History",
        "",
        f"Status: `{summary['status']}`",
        f"Windows: {summary['window_count']}",
        "",
        "## Latest Window",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Claim readiness | {_format_optional_text(latest.get('claim_readiness'))} |",
        f"| Readiness status | {_format_optional_text(latest.get('validation_readiness_status'))} |",
        f"| Policy | {_format_optional_text(latest.get('policy_label'))} |",
        f"| Recommendation status | {_format_optional_text(latest.get('recommendation_status'))} |",
        f"| Requests | {_format_optional_text(latest.get('request_count'))} |",
        f"| p95 latency ms | {_format_optional_float(latest.get('latency_p95_ms'))} |",
        f"| Repeated-prefix rate | {_format_optional_ratio(latest.get('repeated_prefix_rate'))} |",
        f"| Cold-prefix proxy tokens | {_format_optional_text(latest.get('cold_prefix_recompute_proxy_tokens'))} |",
        f"| Context phases | {_format_optional_text(latest.get('context_phase_count'))} |",
        f"| Context phase shifts | {_format_optional_text(latest.get('context_phase_shift_count'))} |",
        f"| Prefill-bound proxy rows | {_format_optional_text(latest.get('prefill_bound_proxy_row_count'))} |",
        f"| Decode-bound proxy rows | {_format_optional_text(latest.get('decode_bound_proxy_row_count'))} |",
        "",
        "## Stability",
        "",
        "| Signal | Value |",
        "|---|---:|",
        f"| Stability status | {_format_optional_text(stability.get('status'))} |",
        f"| Policy flips | {_format_optional_text(stability.get('policy_flip_count'))} |",
        f"| Latest policy streak | {_format_optional_text(stability.get('latest_policy_streak'))} |",
        f"| Latest readiness streak | {_format_optional_text(readiness_stability.get('latest_claim_readiness_streak'))} |",
        f"| Stable enough for claims | {_format_optional_text(readiness_stability.get('stable_enough_for_claim'))} |",
        f"| Distinct policies | {_format_optional_text(stability.get('distinct_policy_count'))} |",
        "",
        "## Trends",
        "",
        "| Metric | First | Latest | Delta | Delta % |",
        "|---|---:|---:|---:|---:|",
        _trend_markdown_row("p95 latency ms", latency),
        _trend_markdown_row("repeated-prefix rate", repeated_prefix),
        _trend_markdown_row("cold-prefix proxy tokens", cold_prefix),
        _trend_markdown_row("context phase shifts", phase_shifts),
        _trend_markdown_row("phase-entry prefix tokens", phase_entry_prefix),
        _trend_markdown_row("prefill-bound proxy rows", prefill_bound),
        _trend_markdown_row("decode-bound proxy rows", decode_bound),
        "",
        "## Boundary",
        "",
        str(summary["evidence_boundary"]),
        "",
    ]
    return "\n".join(lines)


def _summarize_window_history_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = rows[-1] if rows else {}
    policy_labels = [_string_value(row.get("policy_label")) for row in rows]
    known_policy_labels = [label for label in policy_labels if label is not None]
    claim_readiness_values = [
        _string_value(row.get("claim_readiness")) for row in rows
    ]
    known_claim_readiness_values = [
        value for value in claim_readiness_values if value is not None
    ]
    recommendation_status_counts = _count_strings(
        _string_value(row.get("recommendation_status")) for row in rows
    )
    policy_flip_count = _policy_flip_count(known_policy_labels)
    latest_policy_streak = _latest_value_streak(known_policy_labels)
    latest_claim_readiness_streak = _latest_value_streak(known_claim_readiness_values)
    summary = {
        "schema": LIVE_WINDOW_HISTORY_SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": _history_summary_status(
            rows=rows,
            known_policy_labels=known_policy_labels,
            policy_flip_count=policy_flip_count,
        ),
        "window_count": len(rows),
        "latest_window": {
            key: latest.get(key)
            for key in (
                "generated_at_utc",
                "status",
                "claim_readiness",
                "validation_readiness_status",
                "recommendation_status",
                "policy_label",
                "best_baseline_label",
                "request_count",
                "routed_gpu_call_count",
                "worker_count",
                "latency_p95_ms",
                "prefill_p95_ms",
                "decode_p95_ms",
                "repeated_prefix_rate",
                "cold_prefix_recompute_proxy_tokens",
                "context_phase_count",
                "context_phase_shift_count",
                "phase_entry_prefix_tokens",
                "prefill_bound_proxy_row_count",
                "decode_bound_proxy_row_count",
                "snapshot_dir",
            )
        },
        "policy_stability": {
            "status": _policy_stability_status(
                known_policy_labels=known_policy_labels,
                policy_flip_count=policy_flip_count,
            ),
            "distinct_policy_count": len(set(known_policy_labels)),
            "distinct_policy_labels": sorted(set(known_policy_labels)),
            "policy_flip_count": policy_flip_count,
            "latest_policy_streak": latest_policy_streak,
        },
        "readiness_stability": {
            "status": _readiness_stability_status(
                latest_claim_readiness=_string_value(latest.get("claim_readiness")),
                latest_claim_readiness_streak=latest_claim_readiness_streak,
            ),
            "required_window_streak": _VALIDATION_STABLE_WINDOW_TARGET,
            "latest_claim_readiness_streak": latest_claim_readiness_streak,
            "validation_ready_window_count": sum(
                1 for value in known_claim_readiness_values if value == "validation-ready"
            ),
            "stable_enough_for_claim": (
                _string_value(latest.get("claim_readiness")) == "validation-ready"
                and latest_claim_readiness_streak >= _VALIDATION_STABLE_WINDOW_TARGET
            ),
        },
        "recommendation_status_counts": recommendation_status_counts,
        "claim_readiness_counts": _count_strings(
            _string_value(row.get("claim_readiness")) for row in rows
        ),
        "latency_p95_trend": _numeric_trend(rows, "latency_p95_ms"),
        "prefill_p95_trend": _numeric_trend(rows, "prefill_p95_ms"),
        "decode_p95_trend": _numeric_trend(rows, "decode_p95_ms"),
        "repeated_prefix_trend": _numeric_trend(rows, "repeated_prefix_rate"),
        "cold_prefix_proxy_trend": _numeric_trend(
            rows,
            "cold_prefix_recompute_proxy_tokens",
        ),
        "context_phase_shift_trend": _numeric_trend(
            rows,
            "context_phase_shift_count",
        ),
        "phase_entry_prefix_tokens_trend": _numeric_trend(
            rows,
            "phase_entry_prefix_tokens",
        ),
        "prefill_bound_proxy_row_trend": _numeric_trend(
            rows,
            "prefill_bound_proxy_row_count",
        ),
        "decode_bound_proxy_row_trend": _numeric_trend(
            rows,
            "decode_bound_proxy_row_count",
        ),
        "artifacts": {
            "window_history_jsonl": "window_history.jsonl",
            "window_history_tsv": "window_history.tsv",
            "window_history_summary_json": "window_history_summary.json",
            "window_history_summary_markdown": "window_history_summary.md",
        },
        "evidence_boundary": (
            "This summary is derived from proxy-visible live-window artifacts. "
            "Trend and stability signals are advisory and do not prove engine-internal "
            "KV-cache behavior without engine instrumentation."
        ),
    }
    return summary


def _window_history_row(
    *,
    report: dict[str, Any],
    recommendation: dict[str, Any],
    snapshot_dir: Path,
) -> dict[str, Any]:
    summary = _dict_value(report.get("summary"))
    latency = _dict_value(report.get("latency"))
    latency_ms = _dict_value(latency.get("latency_ms"))
    prefill_ms = _dict_value(latency.get("prefill_ms"))
    decode_ms = _dict_value(latency.get("decode_ms"))
    prefix = _dict_value(report.get("prefix_and_cache_signals"))
    phase = _dict_value(report.get("context_phase_signals"))
    metrics = _dict_value(report.get("metrics"))
    readiness = _dict_value(report.get("validation_readiness"))
    policy = _dict_value(recommendation.get("policy"))
    baseline = _dict_value(recommendation.get("best_baseline"))
    baseline_delta = _dict_value(
        _dict_value(recommendation.get("baseline_deltas")).get("best_baseline")
    )
    return {
        "schema": LIVE_WINDOW_HISTORY_ROW_SCHEMA,
        "generated_at_utc": report.get("generated_at_utc"),
        "snapshot_dir": f"windows/{snapshot_dir.name}",
        "status": report.get("status"),
        "claim_readiness": readiness.get("claim_readiness"),
        "validation_readiness_status": readiness.get("required_status"),
        "recommendation_status": recommendation.get("status"),
        "policy_label": policy.get("label"),
        "policy_name": policy.get("policy_name"),
        "best_baseline_label": baseline.get("label"),
        "request_count": summary.get("request_count", 0),
        "routed_gpu_call_count": summary.get("routed_gpu_call_count", 0),
        "session_count": summary.get("session_count", 0),
        "worker_count": summary.get("worker_count", 0),
        "success_rate": summary.get("success_rate"),
        "latency_p95_ms": latency_ms.get("p95"),
        "prefill_p95_ms": prefill_ms.get("p95"),
        "decode_p95_ms": decode_ms.get("p95"),
        "repeated_prefix_rate": prefix.get("repeated_prefix_rate"),
        "duplicate_request_count": prefix.get("duplicate_request_count", 0),
        "response_cache_hit_count": prefix.get("response_cache_hit_count", 0),
        "cold_prefix_recompute_proxy_tokens": prefix.get(
            "observed_cold_prefix_recompute_proxy_tokens",
            0,
        ),
        "context_phase_count": phase.get("phase_count", 0),
        "context_phase_shift_count": phase.get("phase_shift_count", 0),
        "phase_entry_prefix_tokens": phase.get("phase_entry_prefix_tokens", 0),
        "cache_hot_followup_prefix_tokens": phase.get(
            "cache_hot_followup_prefix_tokens",
            0,
        ),
        "prefill_bound_proxy_row_count": phase.get("prefill_bound_proxy_row_count", 0),
        "decode_bound_proxy_row_count": phase.get("decode_bound_proxy_row_count", 0),
        "response_cache_saved_tokens_proxy": phase.get(
            "response_cache_saved_tokens_proxy",
            0,
        ),
        "response_cache_missed_duplicate_tokens_proxy": phase.get(
            "response_cache_missed_duplicate_tokens_proxy",
            0,
        ),
        "locality_tokens_vs_best_baseline": baseline_delta.get(
            "estimated_locality_cache_value_tokens_delta"
        ),
        "worker_imbalance_vs_best_baseline": baseline_delta.get(
            "worker_distribution_imbalance_delta"
        ),
        "metrics_reachable": metrics.get("reachable"),
        "relevant_metric_name_count": metrics.get("relevant_metric_name_count"),
    }


def _validation_history_row(
    *,
    validation_summary: dict[str, Any],
    validation_dir: Path,
) -> dict[str, Any]:
    provider_context = _dict_value(validation_summary.get("provider_context"))
    plan = _dict_value(validation_summary.get("experiment_plan"))
    candidate = _dict_value(plan.get("candidate"))
    evaluation = _dict_value(validation_summary.get("plan_evaluation"))
    observed = _dict_value(validation_summary.get("observed_winner"))
    prediction = _dict_value(validation_summary.get("prediction"))
    planned_refinement = _dict_value(validation_summary.get("planned_refinement"))
    metrics = _dict_value(validation_summary.get("validation_metrics"))
    selected = _dict_value(metrics.get("selected_observation")) or observed
    return {
        "schema": LIVE_VALIDATION_HISTORY_ROW_SCHEMA,
        "generated_at_utc": validation_summary.get("generated_at_utc"),
        "validation_dir": _shareable_path_label(
            validation_dir,
            placeholder="<redacted-live-validation-dir>",
        ),
        "verdict": validation_summary.get("verdict") or validation_summary.get("status"),
        "reason": validation_summary.get("reason"),
        "plan_id": plan.get("plan_id"),
        "plan_status": plan.get("status"),
        "plan_type": plan.get("plan_type"),
        "plan_evaluation_status": evaluation.get("status"),
        "ledger_verdict": evaluation.get("ledger_verdict"),
        "primary_metric_count": evaluation.get("primary_metric_count"),
        "comparison_count": evaluation.get("comparison_count"),
        "passed_comparison_count": evaluation.get("passed_comparison_count"),
        "tied_comparison_count": evaluation.get("tied_comparison_count"),
        "failed_comparison_count": evaluation.get("failed_comparison_count"),
        "unknown_comparison_count": evaluation.get("unknown_comparison_count"),
        "candidate_label": candidate.get("label"),
        "candidate_replay_policy": candidate.get("replay_policy"),
        "candidate_lease_ms": candidate.get("lease_ms"),
        "candidate_min_prefix_tokens": candidate.get("min_prefix_tokens"),
        "planned_refinement_label": planned_refinement.get("label"),
        "planned_refinement_replay_policy": planned_refinement.get("policy"),
        "planned_refinement_lease_ms": planned_refinement.get("lease_ms"),
        "planned_refinement_min_prefix_tokens": planned_refinement.get(
            "min_prefix_tokens"
        ),
        "predicted_label": prediction.get("label"),
        "observed_winner_label": observed.get("label"),
        "selected_label": selected.get("label"),
        "selected_replay_policy": selected.get("policy"),
        "selected_lease_ms": selected.get("lease_ms"),
        "selected_min_prefix_tokens": selected.get("min_prefix_tokens"),
        "provider_label": provider_context.get("provider_label"),
        "accelerator_label": provider_context.get("accelerator_label"),
        "deployment_label": provider_context.get("deployment_label"),
        "summary_artifact": "live_connect_validation_summary.json",
    }


def _summarize_validation_history_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = rows[-1] if rows else {}
    verdict_values = [_string_value(row.get("verdict")) for row in rows]
    evaluation_values = [
        _string_value(row.get("plan_evaluation_status")) for row in rows
    ]
    known_evaluations = [value for value in evaluation_values if value is not None]
    latest_evaluation_streak = _latest_value_streak(known_evaluations)
    return {
        "schema": LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "status": _validation_history_status(known_evaluations),
        "validation_count": len(rows),
        "latest_validation": {
            key: latest.get(key)
            for key in (
                "generated_at_utc",
                "validation_dir",
                "verdict",
                "plan_id",
                "plan_status",
                "plan_type",
                "plan_evaluation_status",
                "ledger_verdict",
                "primary_metric_count",
                "comparison_count",
                "passed_comparison_count",
                "tied_comparison_count",
                "failed_comparison_count",
                "unknown_comparison_count",
                "candidate_label",
                "candidate_replay_policy",
                "candidate_lease_ms",
                "candidate_min_prefix_tokens",
                "planned_refinement_label",
                "planned_refinement_replay_policy",
                "planned_refinement_lease_ms",
                "planned_refinement_min_prefix_tokens",
                "predicted_label",
                "observed_winner_label",
                "selected_label",
                "selected_replay_policy",
                "selected_lease_ms",
                "selected_min_prefix_tokens",
                "provider_label",
                "accelerator_label",
                "deployment_label",
                "summary_artifact",
            )
        },
        "verdict_counts": _count_strings(verdict_values),
        "plan_evaluation_counts": _count_strings(evaluation_values),
        "latest_plan_evaluation_streak": latest_evaluation_streak,
        "artifacts": {
            "validation_history_jsonl": "validation_history.jsonl",
            "validation_history_tsv": "validation_history.tsv",
            "validation_history_summary_json": "validation_history_summary.json",
            "validation_history_summary_markdown": "validation_history_summary.md",
        },
        "evidence_boundary": (
            "This history records compact validation verdicts and plan-evaluation "
            "outcomes. It stores policy labels, provider labels, aggregate counts, "
            "and redacted artifact labels only."
        ),
    }


def _validation_history_status(known_evaluations: list[str]) -> str:
    if not known_evaluations:
        return "collecting"
    latest = known_evaluations[-1]
    if latest == "pass":
        return "validated"
    if latest == "mixed":
        return "mixed"
    if latest == "fail":
        return "failed"
    return "unknown"


def _render_validation_history_tsv(rows: list[dict[str, Any]]) -> str:
    fields = (
        "generated_at_utc",
        "verdict",
        "plan_evaluation_status",
        "plan_id",
        "candidate_label",
        "candidate_replay_policy",
        "selected_label",
        "selected_replay_policy",
        "observed_winner_label",
        "passed_comparison_count",
        "tied_comparison_count",
        "failed_comparison_count",
        "unknown_comparison_count",
        "provider_label",
        "accelerator_label",
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _render_window_history_tsv(rows: list[dict[str, Any]]) -> str:
    fields = (
        "generated_at_utc",
        "status",
        "claim_readiness",
        "validation_readiness_status",
        "recommendation_status",
        "policy_label",
        "best_baseline_label",
        "request_count",
        "routed_gpu_call_count",
        "worker_count",
        "latency_p95_ms",
        "prefill_p95_ms",
        "decode_p95_ms",
        "repeated_prefix_rate",
        "cold_prefix_recompute_proxy_tokens",
        "context_phase_count",
        "context_phase_shift_count",
        "phase_entry_prefix_tokens",
        "cache_hot_followup_prefix_tokens",
        "prefill_bound_proxy_row_count",
        "decode_bound_proxy_row_count",
        "response_cache_saved_tokens_proxy",
        "response_cache_missed_duplicate_tokens_proxy",
        "locality_tokens_vs_best_baseline",
        "worker_imbalance_vs_best_baseline",
        "metrics_reachable",
        "snapshot_dir",
    )
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue()


def _numeric_trend(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    points: list[float] = []
    for row in rows:
        value = _optional_float(row.get(key))
        if value is not None:
            points.append(value)
    if not points:
        return {
            "count": 0,
            "first": None,
            "latest": None,
            "delta": None,
            "delta_pct": None,
        }
    first = points[0]
    latest = points[-1]
    delta = round(latest - first, 6)
    return {
        "count": len(points),
        "first": first,
        "latest": latest,
        "delta": delta,
        "delta_pct": _ratio_float(delta, first),
    }


def _policy_flip_count(labels: list[str]) -> int:
    if len(labels) < 2:
        return 0
    return sum(
        1
        for previous, current in zip(labels, labels[1:])
        if previous != current
    )


def _latest_value_streak(values: list[str]) -> int:
    if not values:
        return 0
    latest = values[-1]
    streak = 0
    for value in reversed(values):
        if value != latest:
            break
        streak += 1
    return streak


def _history_summary_status(
    *,
    rows: list[dict[str, Any]],
    known_policy_labels: list[str],
    policy_flip_count: int,
) -> str:
    if not rows:
        return "empty"
    latest_status = _string_value(rows[-1].get("recommendation_status"))
    if latest_status == "error":
        return "error"
    if not known_policy_labels:
        return "collecting"
    if policy_flip_count > 0:
        return "watch"
    return "stable"


def _policy_stability_status(
    *,
    known_policy_labels: list[str],
    policy_flip_count: int,
) -> str:
    if not known_policy_labels:
        return "collecting"
    if policy_flip_count == 0:
        return "stable"
    if policy_flip_count >= max(2, len(known_policy_labels) // 2):
        return "flapping"
    return "changed"


def _readiness_stability_status(
    *,
    latest_claim_readiness: str | None,
    latest_claim_readiness_streak: int,
) -> str:
    if latest_claim_readiness is None:
        return "collecting"
    if latest_claim_readiness != "validation-ready":
        return latest_claim_readiness
    if latest_claim_readiness_streak >= _VALIDATION_STABLE_WINDOW_TARGET:
        return "stable"
    return "warming"


def _count_strings(values: Iterable[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if value is None:
            continue
        counts[value] = counts.get(value, 0) + 1
    return counts


def _string_value(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _slug_text(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value)
    parts = [part for part in cleaned.split("-") if part]
    return "-".join(parts) or "pending"


def _trend_markdown_row(label: str, trend: dict[str, Any]) -> str:
    return (
        f"| {label} | "
        f"{_format_optional_float(trend.get('first'))} | "
        f"{_format_optional_float(trend.get('latest'))} | "
        f"{_format_optional_float(trend.get('delta'))} | "
        f"{_format_optional_ratio(trend.get('delta_pct'))} |"
    )


def _analysis_loop(
    *,
    stop_event: threading.Event,
    trace_dir: Path,
    out_dir: Path,
    metrics_url: str | None,
    analysis_interval_sec: float,
    analysis_window_sec: float | None,
    min_requests: int,
    workers: Iterable[str],
    lease_ms_candidates: Iterable[int],
    min_prefix_tokens_candidates: Iterable[int],
    default_lease_ms: int,
    provider_context: dict[str, str] | None,
) -> None:
    while not stop_event.wait(max(1.0, analysis_interval_sec)):
        try:
            write_live_window_artifacts(
                trace_dir=trace_dir,
                out_dir=out_dir,
                metrics_url=metrics_url,
                analysis_window_sec=analysis_window_sec,
                min_requests=min_requests,
                workers=workers,
                lease_ms_candidates=lease_ms_candidates,
                min_prefix_tokens_candidates=min_prefix_tokens_candidates,
                default_lease_ms=default_lease_ms,
                provider_context=provider_context,
            )
        except Exception:
            # The proxy path must keep serving even if advisory artifact refresh fails.
            continue


def _build_live_window_report(
    *,
    generated_at: datetime,
    trace_dir: Path,
    current_window_dir: Path,
    raw_rows: list[dict[str, Any]],
    window_rows: list[dict[str, Any]],
    analysis_window_sec: float | None,
    request_count: int,
    skipped_non_llm_count: int,
    worker_ids: tuple[str, ...],
    worker_warnings: list[str],
    inferred_worker_count: int | None,
    load_error: str | None,
    trace_check: dict[str, Any] | None,
    metrics_snapshot: dict[str, Any],
    recommendation: dict[str, Any],
    validation_readiness: dict[str, Any],
    autotune_report: PolicyAutotuneReport | None,
    autotune_error: str | None,
    provider_context: dict[str, str] | None,
) -> dict[str, Any]:
    summary = _summarize_window_rows(window_rows, request_count=request_count)
    status = _report_status(
        request_count=request_count,
        min_requests=int(recommendation["min_requests"]),
        load_error=load_error,
        autotune_error=autotune_error,
    )
    artifacts = {
        "live_window_report_json": "live_window_report.json",
        "live_window_report_markdown": "live_window_report.md",
        "current_recommendation_json": "current_recommendation.json",
        "experiment_plan_json": "experiment_plan.json",
        "experiment_plan_markdown": "experiment_plan.md",
        "runtime_control_state_json": "runtime_control_state.json",
        "runtime_control_state_markdown": "runtime_control_state.md",
        "connector_contract_json": "connector_contract.json",
        "connector_contract_markdown": "connector_contract.md",
        "validation_handoff_json": "validation_handoff.json",
        "validation_handoff_markdown": "validation_handoff.md",
        "window_history_jsonl": "window_history.jsonl",
        "window_history_tsv": "window_history.tsv",
        "window_history_summary_json": "window_history_summary.json",
        "window_history_summary_markdown": "window_history_summary.md",
        "current_window_trace": "current_window/agent_trace.jsonl",
    }
    if autotune_report is not None:
        artifacts.update(
            {
                "autolocality_report": "autolocality/policy_autotune_report.json",
                "autolocality_results": "autolocality/results.tsv",
                "autolocality_progress": "autolocality/progress.json",
                "autolocality_best_policy": "autolocality/best_policy.json",
            }
        )
    return {
        "schema": LIVE_WINDOW_REPORT_SCHEMA,
        "generated_at_utc": generated_at.isoformat(),
        "status": status,
        "mode": "live-advisory",
        "dry_run_only": True,
        "trace": {
            "trace_dir": _shareable_path_label(trace_dir),
            "current_window_dir": _shareable_path_label(current_window_dir),
            "raw_row_count_since_start": len(raw_rows),
            "window_row_count": len(window_rows),
            "analysis_window_sec": analysis_window_sec,
        },
        "provider_context": _normalized_provider_context(provider_context),
        "summary": summary,
        "latency": _latency_summary(window_rows),
        "tokens": _token_summary(window_rows),
        "prefix_and_cache_signals": _prefix_and_cache_summary(window_rows),
        "context_phase_signals": _context_phase_signals(window_rows),
        "worker_context": {
            "worker_ids": list(worker_ids),
            "worker_count": len(worker_ids),
            "inferred_worker_count": inferred_worker_count,
            "warnings": worker_warnings,
            "skipped_non_llm_count": skipped_non_llm_count,
        },
        "trace_check": trace_check,
        "metrics": metrics_snapshot,
        "current_recommendation": recommendation,
        "validation_readiness": validation_readiness,
        "autolocality": _autotune_summary(autotune_report, autotune_error),
        "artifacts": artifacts,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "sanitized hashes, counters, timings, worker labels, and policy "
                "parameters only"
            ),
        },
        "evidence_boundary": (
            "This live connector observes OpenAI-compatible proxy traffic and optional "
            "aggregate metrics. Exact per-request KV-cache hits, eviction causes, and "
            "GPU scheduler decisions require engine instrumentation."
        ),
    }


def _build_current_recommendation(
    *,
    request_count: int,
    min_requests: int,
    load_error: str | None,
    autotune_error: str | None,
    autotune_report: PolicyAutotuneReport | None,
    trace_check: dict[str, Any] | None,
) -> dict[str, Any]:
    base = {
        "schema": CURRENT_RECOMMENDATION_SCHEMA,
        "mode": "dry-run-live-advisory",
        "dry_run_only": True,
        "validation_required": True,
        "request_count": request_count,
        "min_requests": min_requests,
        "evidence_boundary": (
            "Recommendation is based on proxy-visible sanitized counters plus optional "
            "aggregate metrics. Treat it as a hypothesis until validated on a live "
            "policy comparison."
        ),
    }
    if load_error is not None:
        return {
            **base,
            "status": "error",
            "reason": f"Could not parse the current live window: {load_error}",
            "policy": None,
            "optimization_hypothesis": _unavailable_optimization_hypothesis(
                "trace_parse_error"
            ),
        }
    if request_count < min_requests:
        return {
            **base,
            "status": "collecting",
            "reason": (
                f"Only {request_count} replayable LLM rows are available. "
                f"Collect at least {min_requests} before running AutoLocality."
            ),
            "policy": None,
            "optimization_hypothesis": _unavailable_optimization_hypothesis(
                "minimum_request_count"
            ),
        }
    if autotune_error is not None:
        return {
            **base,
            "status": "error",
            "reason": f"AutoLocality could not evaluate the live window: {autotune_error}",
            "policy": None,
            "optimization_hypothesis": _unavailable_optimization_hypothesis(
                "autolocality_error"
            ),
        }
    if autotune_report is None:
        return {
            **base,
            "status": "collecting",
            "reason": "No AutoLocality result is available for this window yet.",
            "policy": None,
            "optimization_hypothesis": _unavailable_optimization_hypothesis(
                "autolocality_not_run"
            ),
        }
    best_policy = autolocality_best_policy_to_dict(autotune_report)
    trace_status = str(trace_check.get("status")) if trace_check is not None else "unknown"
    return {
        **base,
        "status": "ready",
        "trace_check_status": trace_status,
        "reason": str(autotune_report.recommendation["reason"]),
        "policy": best_policy["policy"],
        "best_baseline": best_policy["best_baseline"],
        "baseline_deltas": best_policy["baseline_deltas"],
        "pause_resume_validation": best_policy.get("pause_resume_validation"),
        "optimization_hypothesis": _current_optimization_hypothesis(
            autotune_report=autotune_report,
            best_policy=best_policy,
        ),
        "next_step": (
            "Use this as a live-window hypothesis. Validate with a controlled "
            "round-robin/session-affinity/prefix-aware/lease comparison before "
            "changing production routing."
        ),
    }


def _build_live_experiment_plan(
    *,
    generated_at: datetime,
    recommendation: dict[str, Any],
    provider_context: dict[str, str] | None,
) -> dict[str, Any]:
    readiness = _dict_value(recommendation.get("validation_readiness"))
    control = _dict_value(recommendation.get("connector_control"))
    policy = _dict_value(recommendation.get("policy"))
    hypothesis = _dict_value(recommendation.get("optimization_hypothesis"))
    pause_resume_validation = _dict_value(
        recommendation.get("pause_resume_validation")
    )
    candidate_replay_policy = _candidate_replay_policy(policy)
    candidate_supported = _is_supported_validation_probe_policy(candidate_replay_policy)
    blockers = _experiment_plan_blockers(
        recommendation=recommendation,
        readiness=readiness,
        control=control,
        candidate_replay_policy=candidate_replay_policy,
        candidate_supported=candidate_supported,
    )
    candidate = _experiment_candidate(policy)
    trial_arms = _experiment_trial_arms(
        candidate,
        extra_arms=_pause_resume_trial_arms(pause_resume_validation),
    )
    policy_label = str(
        _dict_value(candidate).get("label")
        or policy.get("label")
        or policy.get("policy_name")
        or "pending"
    )
    return {
        "schema": LIVE_EXPERIMENT_PLAN_SCHEMA,
        "generated_at_utc": generated_at.isoformat(),
        "status": _experiment_plan_status(
            recommendation=recommendation,
            readiness=readiness,
            blockers=blockers,
        ),
        "plan_id": f"locality-live-policy-comparison:{_slug_text(policy_label)}",
        "plan_type": "controlled_live_policy_comparison",
        "mode": "live-advisory",
        "dry_run_only": True,
        "provider_context": _normalized_provider_context(provider_context),
        "candidate": candidate,
        "trial_arms": trial_arms,
        "pause_resume_validation": pause_resume_validation or None,
        "success_metrics": _experiment_success_metrics(
            include_pause_resume=bool(
                pause_resume_validation.get("include_in_live_plan")
            )
        ),
        "promotion_gate": {
            "connect_check_status": "pass",
            "trace_check_status": "pass",
            "policy_validation_verdict": "confirmed",
            "requires_history_stability": True,
            "minimum_stable_windows": _VALIDATION_STABLE_WINDOW_TARGET,
            "must_compare_against": ["round-robin", "session-affinity"],
            "human_review_required": True,
        },
        "guardrails": _experiment_guardrails(control),
        "optimization_focus": _shareable_policy_opportunities(
            hypothesis.get("policy_opportunities")
        ),
        "predicted_deltas_vs_best_baseline": _dict_value(
            hypothesis.get("predicted_deltas_vs_best_baseline")
        ),
        "evidence_to_collect": [
            "live_connect_check.json",
            "trace_check/agent_trace_check.json",
            "autolocality/best_policy.json",
            "autolocality/pause_resume_lab/pause_resume_lab.json",
            "reports/agent_locality_compare/agent_locality_lease_comparison_summary.json",
            "reports/locality_live_validation_ledger/policy_validation_ledger.json",
            "reports/locality_live_validation_packet.zip",
        ],
        "blockers": blockers,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "policy labels, plan status, metric names, guardrails, and artifact "
                "paths only"
            ),
        },
        "evidence_boundary": (
            "This plan is a dry-run controlled-validation recipe generated from "
            "sanitized live-window evidence. It is not a runtime mutation, provider "
            "billing claim, or proof that the candidate wins."
        ),
    }


def _experiment_plan_blockers(
    *,
    recommendation: dict[str, Any],
    readiness: dict[str, Any],
    control: dict[str, Any],
    candidate_replay_policy: str | None,
    candidate_supported: bool,
) -> list[dict[str, str]]:
    blockers: list[dict[str, str]] = []
    recommendation_status = str(recommendation.get("status", "missing"))
    if recommendation_status != "ready":
        blockers.append(
            {
                "name": "recommendation_ready",
                "reason": f"current recommendation status={recommendation_status}",
            }
        )
    if readiness.get("claim_readiness") != "validation-ready":
        blockers.append(
            {
                "name": "claim_readiness",
                "reason": f"claim_readiness={readiness.get('claim_readiness', 'missing')}",
            }
        )
    if control.get("allowed_next_action") != "collect_controlled_validation":
        blockers.append(
            {
                "name": "connector_next_action",
                "reason": (
                    "allowed_next_action="
                    f"{control.get('allowed_next_action', 'missing')}"
                ),
            }
        )
    if candidate_replay_policy is None and recommendation_status == "ready":
        blockers.append(
            {
                "name": "candidate_policy",
                "reason": "ready recommendation did not include a replay policy",
            }
        )
    if candidate_replay_policy is not None and not candidate_supported:
        blockers.append(
            {
                "name": "live_probe_support",
                "reason": (
                    f"{candidate_replay_policy} is not supported by the bundled "
                    "single-policy live probe"
                ),
            }
        )
    return blockers


def _experiment_plan_status(
    *,
    recommendation: dict[str, Any],
    readiness: dict[str, Any],
    blockers: list[dict[str, str]],
) -> str:
    if not blockers:
        return "ready"
    if recommendation.get("status") == "error" or readiness.get("claim_readiness") == "not-ready":
        return "blocked"
    if any(blocker["name"] == "live_probe_support" for blocker in blockers):
        return "blocked"
    return "collecting"


def _experiment_candidate(policy: dict[str, Any]) -> dict[str, Any] | None:
    if not policy:
        return None
    return {
        "label": policy.get("label") or policy.get("policy_name"),
        "role": "candidate",
        "policy_name": policy.get("policy_name"),
        "replay_policy": _candidate_replay_policy(policy),
        "lease_ms": policy.get("lease_ms"),
        "min_prefix_tokens": policy.get("min_prefix_tokens"),
        "reason": "Current AutoLocality dry-run winner for this live window.",
    }


def _experiment_trial_arms(
    candidate: dict[str, Any] | None,
    *,
    extra_arms: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = [
        {
            "label": "round-robin",
            "role": "baseline",
            "replay_policy": "round-robin",
            "reason": "Load-balance baseline for worker spread and cold-prefix waste.",
        },
        {
            "label": "session-affinity",
            "role": "baseline",
            "replay_policy": "session-affinity",
            "reason": "Sticky-session baseline for simple cache locality.",
        },
    ]
    if candidate:
        _append_unique_trial_arm(arms, candidate)
    for extra_arm in extra_arms or []:
        _append_unique_trial_arm(arms, extra_arm)
    return arms


def _append_unique_trial_arm(
    arms: list[dict[str, Any]],
    arm: dict[str, Any],
) -> None:
    arm_key = (str(arm.get("label")), str(arm.get("replay_policy")))
    existing_keys = {
        (str(candidate.get("label")), str(candidate.get("replay_policy")))
        for candidate in arms
    }
    if arm_key not in existing_keys:
        arms.append(arm)


def _pause_resume_trial_arms(
    pause_resume_validation: dict[str, Any],
) -> list[dict[str, Any]]:
    if pause_resume_validation.get("include_in_live_plan") is not True:
        return []
    candidate = _dict_value(pause_resume_validation.get("candidate"))
    if not candidate:
        return []
    return [
        {
            "label": "agent-locality-lease",
            "role": "pause-resume-baseline",
            "policy_name": "agent-locality-lease",
            "replay_policy": "agent-locality-lease",
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
            "reason": "Ordinary lease baseline for post-pause recompute.",
        },
        {
            "label": candidate.get("label") or candidate.get("policy_name"),
            "role": "pause-resume-candidate",
            "policy_name": candidate.get("policy_name"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
            "reason": "Pause/resume sidecar found real-pause sensitivity.",
        }
    ]


def _experiment_success_metrics(
    *,
    include_pause_resume: bool = False,
) -> list[dict[str, Any]]:
    metrics = [
        {
            "name": "locality_hit_ratio_delta",
            "direction": "increase",
            "primary": True,
            "source": "agent-locality-compare",
            "acceptance": "candidate should beat each baseline on repeated-prefix reuse",
        },
        {
            "name": "warm_ttft_p50_ms_delta",
            "direction": "decrease",
            "primary": True,
            "source": "policy-validation-ledger",
            "acceptance": "candidate should reduce warm-prefix TTFT without hiding regressions",
        },
        {
            "name": "ttft_p95_ms_delta",
            "direction": "decrease",
            "primary": False,
            "source": "policy-validation-ledger",
            "acceptance": "review p95 TTFT before claiming latency improvement",
        },
        {
            "name": "token_rate_delta",
            "direction": "increase",
            "primary": False,
            "source": "policy-validation-ledger",
            "acceptance": "throughput should not regress enough to erase locality gains",
        },
        {
            "name": "worker_distribution_imbalance_delta",
            "direction": "decrease",
            "primary": False,
            "source": "policy-validation-ledger",
            "acceptance": "worker imbalance should stay explainable and bounded",
        },
        {
            "name": "session_worker_switch_count_delta",
            "direction": "decrease",
            "primary": False,
            "source": "policy-validation-ledger",
            "acceptance": "candidate should avoid unnecessary cache-destroying switches",
        },
    ]
    if include_pause_resume:
        metrics.extend(
            [
                {
                    "name": "resume_warm_prefix_tokens_delta",
                    "direction": "increase",
                    "primary": True,
                    "source": "pause-resume-lab and agent-locality-compare",
                    "acceptance": (
                        "resume-aware arm should recover post-pause warm-prefix "
                        "tokens without hiding latency regressions"
                    ),
                },
                {
                    "name": "resume_cold_prefix_recompute_tokens_delta",
                    "direction": "decrease",
                    "primary": True,
                    "source": "pause-resume-lab and policy-validation-ledger",
                    "acceptance": (
                        "resume-aware arm should reduce post-pause cold-prefix "
                        "recompute versus the ordinary lease"
                    ),
                },
            ]
        )
    return metrics


def _experiment_guardrails(control: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": "no_runtime_mutation",
            "status": "enforced",
            "requirement": "runtime_mutation_allowed=false",
            "observed": control.get("runtime_mutation_allowed"),
        },
        {
            "name": "provider_context_consistency",
            "status": "required",
            "requirement": "live report, handoff, archive manifest, and plan labels match",
        },
        {
            "name": "privacy_boundary",
            "status": "required",
            "requirement": "no raw prompts, completions, tool output, local paths, or secrets",
        },
        {
            "name": "history_stability",
            "status": "required_before_claim",
            "requirement": (
                f"{_VALIDATION_STABLE_WINDOW_TARGET} matching validation-ready windows"
            ),
        },
    ]


def render_live_experiment_plan_markdown(plan: dict[str, Any]) -> str:
    candidate = _dict_value(plan.get("candidate"))
    provider_context = _dict_value(plan.get("provider_context"))
    lines = [
        "# Locality Live Experiment Plan",
        "",
        f"Status: `{plan['status']}`",
        f"Plan ID: `{_format_optional_text(plan.get('plan_id'))}`",
        f"Plan type: `{_format_optional_text(plan.get('plan_type'))}`",
        f"Provider: `{_format_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_format_optional_text(provider_context.get('accelerator_label'))}`",
        f"Candidate: `{_format_optional_text(candidate.get('label'))}`",
        "",
        "## Trial Arms",
        "",
        "| Arm | Role | Policy | Lease ms | Min prefix tokens |",
        "|---|---|---|---:|---:|",
        *[
            "| {label} | {role} | {policy} | {lease} | {min_prefix} |".format(
                label=_format_optional_text(item.get("label")),
                role=_format_optional_text(item.get("role")),
                policy=_format_optional_text(item.get("replay_policy")),
                lease=_format_optional_text(item.get("lease_ms")),
                min_prefix=_format_optional_text(item.get("min_prefix_tokens")),
            )
            for item in _list_value(plan.get("trial_arms"))
            if isinstance(item, dict)
        ],
        "",
        "## Success Metrics",
        "",
        "| Metric | Direction | Primary | Source |",
        "|---|---|---:|---|",
        *[
            "| {name} | {direction} | {primary} | {source} |".format(
                name=_format_optional_text(item.get("name")),
                direction=_format_optional_text(item.get("direction")),
                primary=_format_optional_text(item.get("primary")),
                source=_format_optional_text(item.get("source")),
            )
            for item in _list_value(plan.get("success_metrics"))
            if isinstance(item, dict)
        ],
        "",
        "## Guardrails",
        "",
        "| Guardrail | Status | Requirement |",
        "|---|---|---|",
        *[
            "| {name} | {status} | {requirement} |".format(
                name=_format_optional_text(item.get("name")),
                status=_format_optional_text(item.get("status")),
                requirement=_format_optional_text(item.get("requirement")).replace(
                    "|",
                    "\\|",
                ),
            )
            for item in _list_value(plan.get("guardrails"))
            if isinstance(item, dict)
        ],
        "",
    ]
    blockers = [item for item in _list_value(plan.get("blockers")) if isinstance(item, dict)]
    if blockers:
        lines.extend(["## Blockers", "", "| Check | Reason |", "|---|---|"])
        for blocker in blockers:
            lines.append(
                "| {name} | {reason} |".format(
                    name=_format_optional_text(blocker.get("name")),
                    reason=_format_optional_text(blocker.get("reason")).replace(
                        "|",
                        "\\|",
                    ),
                )
            )
        lines.append("")
    lines.extend(["## Boundary", "", str(plan["evidence_boundary"]), ""])
    return "\n".join(lines)


def _unavailable_optimization_hypothesis(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "primary_signals": {},
        "policy_opportunities": [],
        "evidence_boundary": (
            "No optimization hypothesis is emitted until the live window is parsed "
            "and AutoLocality has enough replayable requests."
        ),
    }


def _current_optimization_hypothesis(
    *,
    autotune_report: PolicyAutotuneReport,
    best_policy: dict[str, Any],
) -> dict[str, Any]:
    phase = autotune_report.context_phase_signals
    policy = _dict_value(best_policy.get("policy"))
    best_baseline = _dict_value(best_policy.get("best_baseline"))
    best_delta = _dict_value(_dict_value(best_policy.get("baseline_deltas")).get("best_baseline"))
    policy_label = str(policy.get("label") or policy.get("policy_name") or "unknown")
    baseline_label = str(best_baseline.get("label") or "best baseline")
    return {
        "status": "present",
        "headline": (
            f"{policy_label} is the current dry-run hypothesis against {baseline_label}."
        ),
        "policy_label": policy_label,
        "best_baseline_label": baseline_label,
        "primary_signals": {
            "phase_count": _int_dict_value(phase, "phase_count"),
            "phase_shift_count": _int_dict_value(phase, "phase_shift_count"),
            "cache_hot_followup_prefix_tokens": _int_dict_value(
                phase,
                "cache_hot_followup_prefix_tokens",
            ),
            "prefill_bound_proxy_row_count": _int_dict_value(
                phase,
                "prefill_bound_proxy_row_count",
            ),
            "decode_bound_proxy_row_count": _int_dict_value(
                phase,
                "decode_bound_proxy_row_count",
            ),
            "response_cache_missed_duplicate_tokens_proxy": _int_dict_value(
                phase,
                "response_cache_missed_duplicate_tokens_proxy",
            ),
            "compaction_opportunity_tokens": _int_dict_value(
                phase,
                "compaction_opportunity_tokens",
            ),
        },
        "policy_opportunities": _shareable_policy_opportunities(
            phase.get("policy_opportunities")
        ),
        "predicted_deltas_vs_best_baseline": {
            "estimated_locality_cache_value_tokens_delta": best_delta.get(
                "estimated_locality_cache_value_tokens_delta"
            ),
            "estimated_total_token_value_delta": best_delta.get(
                "estimated_total_token_value_delta"
            ),
            "estimated_missed_locality_cache_value_tokens_delta": best_delta.get(
                "estimated_missed_locality_cache_value_tokens_delta"
            ),
            "worker_distribution_imbalance_delta": best_delta.get(
                "worker_distribution_imbalance_delta"
            ),
            "session_worker_switch_count_delta": best_delta.get(
                "session_worker_switch_count_delta"
            ),
        },
        "evidence_boundary": (
            "Hypothesis is derived from sanitized live-window proxy counters and "
            "offline replay. It is not a provider billing claim, exact KV-cache "
            "trace, or permission to mutate runtime routing."
        ),
    }


def _recommendation_connector_control(recommendation: dict[str, Any]) -> dict[str, Any]:
    readiness = _dict_value(recommendation.get("validation_readiness"))
    status = str(recommendation.get("status"))
    claim_readiness = str(readiness.get("claim_readiness", "missing"))
    if status == "ready" and claim_readiness == "validation-ready":
        allowed_next_action = "collect_controlled_validation"
        reason = (
            "Window is ready for a controlled policy comparison; do not apply the "
            "hypothesis directly."
        )
    elif status == "error":
        allowed_next_action = "fix_window"
        reason = "Recommendation generation failed; fix the live window before validation."
    else:
        allowed_next_action = "continue_observing"
        reason = "Collect more live-window evidence before controlled validation."
    return {
        "runtime_mutation_allowed": False,
        "allowed_next_action": allowed_next_action,
        "claim_readiness": claim_readiness,
        "reason": reason,
        "control_boundary": (
            "Locality Connect v1 is observe/report/validate only. It does not "
            "modify provider state or live routing from this recommendation."
        ),
    }


def _status_optimization_hypothesis(value: Any) -> dict[str, Any]:
    hypothesis = _dict_value(value)
    if not hypothesis:
        return {}
    primary = _dict_value(hypothesis.get("primary_signals"))
    return {
        "status": hypothesis.get("status"),
        "headline": hypothesis.get("headline"),
        "policy_label": hypothesis.get("policy_label"),
        "primary_signals": {
            "cache_hot_followup_prefix_tokens": primary.get(
                "cache_hot_followup_prefix_tokens"
            ),
            "prefill_bound_proxy_row_count": primary.get(
                "prefill_bound_proxy_row_count"
            ),
            "decode_bound_proxy_row_count": primary.get(
                "decode_bound_proxy_row_count"
            ),
            "compaction_opportunity_tokens": primary.get(
                "compaction_opportunity_tokens"
            ),
        },
    }


def _status_experiment_plan(value: Any) -> dict[str, Any]:
    plan = _dict_value(value)
    if not plan:
        return {}
    candidate = _dict_value(plan.get("candidate"))
    return {
        "status": plan.get("status"),
        "plan_id": plan.get("plan_id"),
        "plan_type": plan.get("plan_type"),
        "candidate": {
            "label": candidate.get("label"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
        },
        "trial_arm_count": len(_list_value(plan.get("trial_arms"))),
        "success_metrics": [
            item.get("name")
            for item in _list_value(plan.get("success_metrics"))
            if isinstance(item, dict)
        ],
        "blocker_count": len(_list_value(plan.get("blockers"))),
    }


def _status_latest_validation(value: Any) -> dict[str, Any]:
    history = _dict_value(value)
    latest = _dict_value(history.get("latest_validation"))
    if not latest:
        return {}
    return {
        "verdict": latest.get("verdict"),
        "plan_id": latest.get("plan_id"),
        "plan_evaluation_status": latest.get("plan_evaluation_status"),
        "candidate_replay_policy": latest.get("candidate_replay_policy"),
        "planned_refinement_label": latest.get("planned_refinement_label"),
        "planned_refinement_replay_policy": latest.get(
            "planned_refinement_replay_policy"
        ),
        "observed_winner_label": latest.get("observed_winner_label"),
        "selected_label": latest.get("selected_label"),
        "selected_replay_policy": latest.get("selected_replay_policy"),
        "passed_comparison_count": latest.get("passed_comparison_count"),
        "tied_comparison_count": latest.get("tied_comparison_count"),
        "failed_comparison_count": latest.get("failed_comparison_count"),
        "validation_count": history.get("validation_count"),
    }


def _status_runtime_control_state(value: Any) -> dict[str, Any]:
    state = _dict_value(value)
    if not state:
        return {}
    candidate = _dict_value(state.get("candidate"))
    selected_candidate = _dict_value(state.get("selected_candidate"))
    validation = _dict_value(state.get("validation_history"))
    return {
        "state": state.get("state"),
        "allowed_next_action": state.get("allowed_next_action"),
        "runtime_mutation_allowed": state.get("runtime_mutation_allowed"),
        "candidate": {
            "label": candidate.get("label"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
        },
        "selected_candidate": {
            "label": selected_candidate.get("label"),
            "replay_policy": selected_candidate.get("replay_policy"),
            "lease_ms": selected_candidate.get("lease_ms"),
            "min_prefix_tokens": selected_candidate.get("min_prefix_tokens"),
        },
        "validation_history_status": validation.get("status"),
        "validation_applies_to_current_plan": validation.get(
            "applies_to_current_plan"
        ),
        "latest_plan_evaluation": validation.get("latest_plan_evaluation"),
        "selected_label": validation.get("selected_label"),
        "selected_replay_policy": validation.get("selected_replay_policy"),
        "risk_flags": state.get("risk_flags", []),
    }


def _status_connector_contract(value: Any) -> dict[str, Any]:
    contract = _dict_value(value)
    if not contract:
        return {}
    behavior = _dict_value(contract.get("wrapper_behavior"))
    current_state = _dict_value(contract.get("current_state"))
    return {
        "status": contract.get("status"),
        "mode": contract.get("mode"),
        "runtime_mutation_allowed": contract.get("runtime_mutation_allowed"),
        "state": current_state.get("state"),
        "allowed_next_action": current_state.get("allowed_next_action"),
        "wrapper_mode": behavior.get("mode"),
        "primary_action": behavior.get("primary_action"),
        "promotion_allowed": behavior.get("promotion_allowed"),
        "rollback_recommended": behavior.get("rollback_recommended"),
    }


def _shareable_policy_opportunities(value: Any) -> list[dict[str, Any]]:
    opportunities: list[dict[str, Any]] = []
    for item in _list_value(value):
        if not isinstance(item, dict):
            continue
        opportunities.append(
            {
                "name": item.get("name"),
                "status": item.get("status"),
                "evidence": item.get("evidence"),
            }
        )
    return opportunities


def _int_dict_value(value: dict[str, Any], key: str) -> int:
    item = value.get(key)
    return item if isinstance(item, int) else 0


def _autotune_summary(
    report: PolicyAutotuneReport | None,
    error: str | None,
) -> dict[str, Any]:
    if error is not None:
        return {"status": "error", "error": error}
    if report is None:
        return {"status": "not_run"}
    return {
        "status": "complete",
        "winner": autolocality_best_policy_to_dict(report)["policy"],
        "best_baseline": autolocality_best_policy_to_dict(report)["best_baseline"],
        "candidate_count": len(report.candidates),
        "worker_ids": list(report.worker_ids),
        "artifacts": {
            "results_tsv": "autolocality/results.tsv",
            "progress_json": "autolocality/progress.json",
            "best_policy_json": "autolocality/best_policy.json",
        },
    }


def _summarize_window_rows(
    rows: list[dict[str, Any]],
    *,
    request_count: int,
) -> dict[str, Any]:
    sessions = {
        value
        for row in rows
        for value in (_first_str(row, ("session_affinity_key", "session_id")),)
        if value is not None
    }
    workers = {
        value
        for row in rows
        for value in (_row_worker_id(row),)
        if value is not None
    }
    successes = [_optional_bool(row.get("success")) for row in rows]
    known_successes = [value for value in successes if value is not None]
    routed = sum(1 for row in rows if _optional_bool(row.get("gpu_call_required")) is not False)
    return {
        "request_count": request_count,
        "row_count": len(rows),
        "routed_gpu_call_count": routed,
        "session_count": len(sessions),
        "worker_count": len(workers),
        "success_count": sum(1 for value in known_successes if value),
        "success_rate": _ratio(
            sum(1 for value in known_successes if value),
            len(known_successes),
        ),
        "window_start_time": _min_time(rows),
        "window_end_time": _max_time(rows),
    }


def _normalized_provider_context(provider_context: dict[str, str] | None) -> dict[str, Any]:
    allowed_keys = (
        "provider_label",
        "accelerator_label",
        "deployment_label",
    )
    labels: dict[str, str] = {}
    if provider_context is not None:
        for key in allowed_keys:
            value = provider_context.get(key)
            if isinstance(value, str) and value.strip():
                labels[key] = value.strip()
    return {
        "configured": bool(labels),
        **labels,
        "source_boundary": (
            "Provider context is operator-supplied coarse labeling for grouping "
            "connector evidence. It is not provider API evidence, billing data, "
            "or tenant metadata."
        ),
    }


def _latency_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "latency_ms": _percentile_summary(_numeric_values(rows, "latency_ms")),
        "prefill_ms": _percentile_summary(
            _numeric_values(rows, "prefill_ms") + _numeric_values(rows, "ttft_ms")
        ),
        "decode_ms": _percentile_summary(_numeric_values(rows, "decode_ms")),
    }


def _token_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = _int_values(rows, "prompt_tokens")
    output_tokens = _int_values(rows, "output_tokens")
    return {
        "prompt_tokens_total": sum(prompt_tokens),
        "output_tokens_total": sum(output_tokens),
        "prompt_tokens_estimated_count": sum(
            1 for row in rows if _optional_bool(row.get("prompt_tokens_estimated"))
        ),
        "output_tokens_estimated_count": sum(
            1 for row in rows if _optional_bool(row.get("output_tokens_estimated"))
        ),
        "prompt_tokens_p95": _percentile(prompt_tokens, 95),
        "output_tokens_p95": _percentile(output_tokens, 95),
    }


def _prefix_and_cache_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prefix_hashes = [value for row in rows if (value := _first_str(row, ("prefix_hash",)))]
    repeated_count = sum(1 for row in rows if _row_repeated_prefix(row))
    cache_hits = sum(1 for row in rows if _optional_bool(row.get("response_cache_hit")))
    duplicates = sum(1 for row in rows if _optional_bool(row.get("duplicate_request_observed")))
    cacheable_prefix_tokens = _int_values(rows, "cacheable_prefix_tokens_estimated")
    compaction_saved_tokens = _int_values(rows, "context_compaction_saved_tokens_estimated")
    compaction_opportunity_tokens = _int_values(rows, "context_compaction_opportunity_tokens")
    return {
        "unique_prefix_count": len(set(prefix_hashes)),
        "repeated_prefix_row_count": repeated_count,
        "repeated_prefix_rate": _ratio(repeated_count, len(prefix_hashes)),
        "response_cache_hit_count": cache_hits,
        "response_cache_hit_rate": _ratio(cache_hits, len(rows)),
        "duplicate_request_count": duplicates,
        "cacheable_prefix_tokens_total": sum(cacheable_prefix_tokens),
        "compaction_saved_tokens_total": sum(compaction_saved_tokens),
        "compaction_opportunity_tokens_total": sum(compaction_opportunity_tokens),
        "observed_cold_prefix_recompute_proxy_tokens": (
            _observed_cold_prefix_recompute_proxy_tokens(rows)
        ),
        "signal_boundary": (
            "Prefix-cache hits and misses are proxy-visible repeated-prefix signals "
            "unless engine metrics or KV events are joined."
        ),
    }


def _context_phase_signals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    phases: dict[str, dict[str, Any]] = {}
    previous_phase_by_session: dict[str, str] = {}
    phase_shift_sessions: set[str] = set()
    phase_shift_count = 0
    phase_entry_prefix_tokens = 0
    cache_hot_followup_row_count = 0
    cache_hot_followup_prefix_tokens = 0
    response_cache_saved_tokens_proxy = 0
    response_cache_missed_duplicate_tokens_proxy = 0
    prefill_bound_proxy_row_count = 0
    decode_bound_proxy_row_count = 0
    compaction_opportunity_tokens = 0

    for row in rows:
        phase_key = _row_phase_key(row)
        session_key = _first_str(row, ("session_affinity_key", "session_id", "workflow_id"))
        worker_id = _row_worker_id(row)
        prompt_tokens = _first_int(row, ("prompt_tokens",)) or 0
        output_tokens = _first_int(row, ("output_tokens",)) or 0
        cacheable_prefix_tokens = _row_cacheable_prefix_tokens(row)
        response_cache_hit = _optional_bool(row.get("response_cache_hit")) is True
        gpu_call_required = _optional_bool(row.get("gpu_call_required"))
        if gpu_call_required is None:
            gpu_call_required = not response_cache_hit
        duplicate_observed = _optional_bool(row.get("duplicate_request_observed")) is True
        compaction_opportunity_tokens += (
            _first_int(row, ("context_compaction_opportunity_tokens",)) or 0
        )

        if response_cache_hit:
            response_cache_saved_tokens_proxy += prompt_tokens + output_tokens
        elif duplicate_observed and gpu_call_required:
            response_cache_missed_duplicate_tokens_proxy += prompt_tokens + output_tokens

        if gpu_call_required and _row_prefill_bound_proxy(row):
            prefill_bound_proxy_row_count += 1
        if gpu_call_required and _row_decode_bound_proxy(row):
            decode_bound_proxy_row_count += 1

        if phase_key is None:
            continue
        phase = phases.setdefault(
            phase_key,
            {
                "phase_key": phase_key,
                "row_count": 0,
                "worker_ids": set(),
                "cacheable_prefix_tokens_total": 0,
                "cache_hot_followup_row_count": 0,
                "response_cache_hit_count": 0,
            },
        )
        phase["row_count"] += 1
        phase["cacheable_prefix_tokens_total"] += cacheable_prefix_tokens
        if worker_id is not None:
            phase["worker_ids"].add(worker_id)
        if response_cache_hit:
            phase["response_cache_hit_count"] += 1

        previous_phase = (
            previous_phase_by_session.get(session_key)
            if session_key is not None
            else None
        )
        same_phase_followup = previous_phase == phase_key
        if same_phase_followup or _row_repeated_prefix(row) or response_cache_hit:
            cache_hot_followup_row_count += 1
            cache_hot_followup_prefix_tokens += cacheable_prefix_tokens
            phase["cache_hot_followup_row_count"] += 1
        else:
            phase_entry_prefix_tokens += cacheable_prefix_tokens
            if previous_phase is not None and session_key is not None:
                phase_shift_count += 1
                phase_shift_sessions.add(session_key)
        if session_key is not None:
            previous_phase_by_session[session_key] = phase_key

    top_phases = [
        {
            "phase_key": str(value["phase_key"]),
            "row_count": int(value["row_count"]),
            "worker_count": len(value["worker_ids"]),
            "cacheable_prefix_tokens_total": int(
                value["cacheable_prefix_tokens_total"]
            ),
            "cache_hot_followup_row_count": int(value["cache_hot_followup_row_count"]),
            "response_cache_hit_count": int(value["response_cache_hit_count"]),
        }
        for value in sorted(
            phases.values(),
            key=lambda item: (
                -int(item["cacheable_prefix_tokens_total"]),
                -int(item["row_count"]),
                str(item["phase_key"]),
            ),
        )[:5]
    ]
    return {
        "phase_key_source": "prefix_hash",
        "phase_count": len(phases),
        "phase_shift_count": phase_shift_count,
        "phase_shift_session_count": len(phase_shift_sessions),
        "phase_entry_prefix_tokens": phase_entry_prefix_tokens,
        "cache_hot_followup_row_count": cache_hot_followup_row_count,
        "cache_hot_followup_prefix_tokens": cache_hot_followup_prefix_tokens,
        "prefill_bound_proxy_row_count": prefill_bound_proxy_row_count,
        "decode_bound_proxy_row_count": decode_bound_proxy_row_count,
        "response_cache_saved_tokens_proxy": response_cache_saved_tokens_proxy,
        "response_cache_missed_duplicate_tokens_proxy": (
            response_cache_missed_duplicate_tokens_proxy
        ),
        "compaction_opportunity_tokens": compaction_opportunity_tokens,
        "top_phases": top_phases,
        "policy_opportunities": _context_phase_policy_opportunities(
            phase_count=len(phases),
            phase_shift_count=phase_shift_count,
            cache_hot_followup_prefix_tokens=cache_hot_followup_prefix_tokens,
            compaction_opportunity_tokens=compaction_opportunity_tokens,
            response_cache_missed_duplicate_tokens_proxy=(
                response_cache_missed_duplicate_tokens_proxy
            ),
            decode_bound_proxy_row_count=decode_bound_proxy_row_count,
        ),
        "signal_boundary": (
            "Context phases are inferred from sanitized prefix hashes and token/timing "
            "counters. They identify reviewable waste hypotheses, not exact KV-cache "
            "events or scheduler decisions."
        ),
    }


def _context_phase_policy_opportunities(
    *,
    phase_count: int,
    phase_shift_count: int,
    cache_hot_followup_prefix_tokens: int,
    compaction_opportunity_tokens: int,
    response_cache_missed_duplicate_tokens_proxy: int,
    decode_bound_proxy_row_count: int,
) -> list[dict[str, Any]]:
    opportunities: list[dict[str, Any]] = []
    if phase_count > 0 and cache_hot_followup_prefix_tokens > 0:
        opportunities.append(
            {
                "name": "phase_locality_lease",
                "status": "present",
                "evidence": (
                    f"{cache_hot_followup_prefix_tokens} cache-hot follow-up "
                    f"prefix tokens across {phase_count} inferred phases"
                ),
            }
        )
    if phase_shift_count > 0:
        opportunities.append(
            {
                "name": "phase_release_boundary",
                "status": "present",
                "evidence": f"{phase_shift_count} same-session prefix phase shifts",
            }
        )
    if compaction_opportunity_tokens > 0:
        opportunities.append(
            {
                "name": "context_compaction",
                "status": "present",
                "evidence": f"{compaction_opportunity_tokens} opportunity tokens",
            }
        )
    if response_cache_missed_duplicate_tokens_proxy > 0:
        opportunities.append(
            {
                "name": "response_cache_dedup",
                "status": "present",
                "evidence": (
                    f"{response_cache_missed_duplicate_tokens_proxy} duplicate "
                    "tokens still routed to GPU"
                ),
            }
        )
    if decode_bound_proxy_row_count > 0:
        opportunities.append(
            {
                "name": "decode_batching_review",
                "status": "review",
                "evidence": f"{decode_bound_proxy_row_count} decode-bound proxy rows",
            }
        )
    return opportunities


def _observed_cold_prefix_recompute_proxy_tokens(rows: list[dict[str, Any]]) -> int:
    seen_globally: set[str] = set()
    seen_by_worker: dict[str, set[str]] = {}
    missed_tokens = 0
    for row in rows:
        prefix_hash = _first_str(row, ("prefix_hash",))
        worker_id = _row_worker_id(row)
        if prefix_hash is None or worker_id is None:
            continue
        worker_seen = seen_by_worker.setdefault(worker_id, set())
        if prefix_hash in seen_globally and prefix_hash not in worker_seen:
            missed_tokens += _first_int(row, ("cacheable_prefix_tokens_estimated",)) or 0
        seen_globally.add(prefix_hash)
        worker_seen.add(prefix_hash)
    return missed_tokens


def _report_status(
    *,
    request_count: int,
    min_requests: int,
    load_error: str | None,
    autotune_error: str | None,
) -> str:
    if load_error is not None or autotune_error is not None:
        return "error"
    if request_count < min_requests:
        return "collecting"
    return "ready"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _fetch_connector_json(
    base_url: str,
    path: str,
    *,
    timeout_sec: float,
) -> dict[str, Any]:
    url = f"{base_url}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as response:
            body = response.read(1024 * 1024)
    except (OSError, urllib.error.URLError) as exc:
        raise ValueError(f"could not fetch {path} from connector: {exc}") from exc
    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"connector returned invalid JSON for {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"connector returned non-object JSON for {path}")
    return payload


def _connector_base_url(connector_url: str) -> str:
    base_url = connector_url.strip().rstrip("/")
    if not base_url:
        raise ValueError("connector URL is required")
    if base_url.endswith("/locality"):
        base_url = base_url[: -len("/locality")]
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"connector URL must include http(s) scheme and host: {connector_url}")
    return base_url


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{time.monotonic_ns()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _connector_status(recommendation_status: str, report_status: str) -> str:
    if recommendation_status == "missing" or report_status == "missing":
        return "starting"
    if "error" in {recommendation_status, report_status}:
        return "error"
    if "ready" in {recommendation_status, report_status}:
        return "ready"
    return "collecting"


def _filter_window_rows(
    rows: list[dict[str, Any]],
    *,
    generated_at: datetime,
    analysis_window_sec: float | None,
) -> list[dict[str, Any]]:
    if analysis_window_sec is None or analysis_window_sec <= 0:
        return list(rows)
    cutoff = generated_at - timedelta(seconds=analysis_window_sec)
    filtered: list[dict[str, Any]] = []
    for row in rows:
        row_time = _row_datetime(row)
        if row_time is None or row_time >= cutoff:
            filtered.append(row)
    return filtered


def _row_datetime(row: dict[str, Any]) -> datetime | None:
    for key in ("start_time", "end_time", "timestamp", "created_at"):
        value = row.get(key)
        if not isinstance(value, str) or not value:
            continue
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    return None


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _optional_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def _int_values(rows: list[dict[str, Any]], key: str) -> list[int]:
    values: list[int] = []
    for row in rows:
        value = _optional_int(row.get(key))
        if value is not None:
            values.append(value)
    return values


def _percentile_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "count": float(len(values)),
    }


def _percentile(values: list[float] | list[int], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(0, min(len(ordered) - 1, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return round(ordered[rank], 3)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _ratio_float(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _optional_int(value: Any) -> int | None:
    number = _optional_float(value)
    if number is None:
        return None
    return int(number)


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _first_str(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _first_int(row: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = _optional_int(row.get(key))
        if value is not None:
            return value
    return None


def _row_worker_id(row: dict[str, Any]) -> str | None:
    return _first_str(
        row,
        ("upstream_id", "observed_worker_id", "preferred_worker_id", "worker_id", "instance_id"),
    )


def _row_phase_key(row: dict[str, Any]) -> str | None:
    return _first_str(
        row,
        (
            "prefix_hash",
            "context_phase_hash",
            "agent_context_phase_hash",
            "response_cache_key",
        ),
    )


def _row_cacheable_prefix_tokens(row: dict[str, Any]) -> int:
    return (
        _first_int(
            row,
            (
                "cacheable_prefix_tokens_estimated",
                "static_context_tokens_estimated",
                "prompt_tokens",
            ),
        )
        or 0
    )


def _row_prefill_bound_proxy(row: dict[str, Any]) -> bool:
    prefill_ms = _optional_float(row.get("prefill_ms"))
    if prefill_ms is None:
        prefill_ms = _optional_float(row.get("ttft_ms"))
    decode_ms = _optional_float(row.get("decode_ms"))
    if prefill_ms is not None and decode_ms is not None:
        return prefill_ms > decode_ms * 1.25
    cacheable_prefix_tokens = _row_cacheable_prefix_tokens(row)
    output_tokens = _first_int(row, ("output_tokens",)) or 0
    return (
        cacheable_prefix_tokens >= _CONTEXT_PHASE_LONG_PREFIX_TOKENS
        and cacheable_prefix_tokens >= output_tokens * 4
    )


def _row_decode_bound_proxy(row: dict[str, Any]) -> bool:
    prefill_ms = _optional_float(row.get("prefill_ms"))
    if prefill_ms is None:
        prefill_ms = _optional_float(row.get("ttft_ms"))
    decode_ms = _optional_float(row.get("decode_ms"))
    if prefill_ms is not None and decode_ms is not None:
        return decode_ms > prefill_ms * 1.25
    output_tokens = _first_int(row, ("output_tokens",)) or 0
    cacheable_prefix_tokens = _row_cacheable_prefix_tokens(row)
    return output_tokens >= 128 and output_tokens >= cacheable_prefix_tokens


def _row_repeated_prefix(row: dict[str, Any]) -> bool:
    prefix_hits = _optional_int(row.get("prefix_cache_hits"))
    if prefix_hits is not None:
        return prefix_hits > 0
    for key in ("prefix_cache_hit", "repeated_prefix_observed"):
        value = _optional_bool(row.get(key))
        if value is not None:
            return value
    return False


def _min_time(rows: list[dict[str, Any]]) -> str | None:
    values = [value for row in rows if (value := _row_datetime(row)) is not None]
    if not values:
        return None
    return min(values).isoformat()


def _max_time(rows: list[dict[str, Any]]) -> str | None:
    values = [value for row in rows if (value := _row_datetime(row)) is not None]
    if not values:
        return None
    return max(values).isoformat()


def _unique_snapshot_dir(parent: Path, generated_at: datetime) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    base = generated_at.strftime("%Y%m%dT%H%M%SZ")
    candidate = parent / base
    if not candidate.exists():
        return candidate
    for index in range(1, 1000):
        candidate = parent / f"{base}_{index:03d}"
        if not candidate.exists():
            return candidate
    return parent / f"{base}_{time.monotonic_ns()}"


def _redact_url(url: str) -> str:
    if "@" not in url:
        return url
    scheme, remainder = url.split("://", 1) if "://" in url else ("", url)
    host_part = remainder.split("@", 1)[1]
    return f"{scheme}://<redacted>@{host_part}" if scheme else f"<redacted>@{host_part}"


def _format_optional_float(value: Any) -> str:
    number = _optional_float(value)
    if number is None:
        return "n/a"
    return f"{number:.3f}"


def _format_optional_ratio(value: Any) -> str:
    number = _optional_float(value)
    if number is None:
        return "n/a"
    return f"{number:.3f}"


def _format_optional_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)
