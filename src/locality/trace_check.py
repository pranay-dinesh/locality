from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.context_phase import context_phase_signals_for_replay_requests
from locality.policy_replay import (
    ReplayRequest,
    _shareable_path_label,
    infer_replay_workers,
    load_replay_requests,
    resolve_agent_trace_path,
)

TRACE_CHECK_SCHEMA = "locality-agent-trace-check-v1"

Status = Literal["pass", "warn", "fail"]

RAW_TEXT_KEYS = frozenset(
    {
        "completion",
        "completions",
        "content",
        "contents",
        "full_prompt",
        "input",
        "inputs",
        "message",
        "messages",
        "output",
        "outputs",
        "prompt",
        "prompts",
        "raw_completion",
        "raw_prompt",
        "request_body",
        "response",
        "response_body",
        "responses",
        "text",
        "tool_output",
        "tool_outputs",
        "tool_result",
        "tool_results",
    }
)
RAW_STORAGE_FLAG_KEYS = frozenset(
    {
        "stored_completion_text",
        "stored_prompt_text",
        "stored_tool_output",
    }
)
SECRET_PATTERNS = (
    r"sk-[A-Za-z0-9_-]{20,}",
    r"ghp_[A-Za-z0-9_]{20,}",
    r"gho_[A-Za-z0-9_]{20,}",
    r"ghu_[A-Za-z0-9_]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"AKIA[0-9A-Z]{16}",
    r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----",
    r"xox[baprs]-[A-Za-z0-9-]{20,}",
)


@dataclass(frozen=True)
class TraceCheck:
    name: str
    status: Status
    evidence: str
    remediation: str


@dataclass(frozen=True)
class TraceValidationReport:
    generated_at_utc: str
    status: Status
    trace_path: Path
    resolved_trace_path: Path
    checks: tuple[TraceCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class _Finding:
    row_index: int | None
    path: str
    detail: str


def validate_agent_trace(
    *,
    trace_path: Path,
    out_dir: Path | None = None,
) -> TraceValidationReport:
    """Validate that an agent trace is readable, sanitized, and useful for replay."""

    resolved_trace_path = resolve_agent_trace_path(trace_path)
    output_dir = _default_output_dir(trace_path=resolved_trace_path, out_dir=out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_events, raw_error = _read_raw_events(resolved_trace_path)
    requests: list[ReplayRequest]
    try:
        requests, skipped_non_llm_count = load_replay_requests(resolved_trace_path)
        load_error = None
    except (OSError, ValueError) as exc:
        requests = []
        skipped_non_llm_count = 0
        load_error = str(exc)

    checks = [
        _check_trace_readable(resolved_trace_path, raw_error, load_error),
        _check_llm_rows(requests, skipped_non_llm_count, load_error),
        _check_raw_text_absent(raw_events, raw_error),
        _check_storage_flags(raw_events, raw_error),
        _check_secret_patterns(raw_events, raw_error),
        _check_routing_context(requests, load_error),
        _check_locality_signal(requests, load_error),
        _check_context_phase_evidence(requests, load_error),
    ]
    status = _rollup_status(checks)
    report = TraceValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        trace_path=trace_path,
        resolved_trace_path=resolved_trace_path,
        checks=tuple(checks),
        outputs={
            "json": output_dir / "agent_trace_check.json",
            "markdown": output_dir / "agent_trace_check.md",
        },
    )
    _write_trace_validation_report(report)
    return report


def trace_validation_report_to_dict(report: TraceValidationReport) -> dict[str, Any]:
    return {
        "schema": TRACE_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "trace_path": _shareable_path_label(report.trace_path),
        "resolved_trace_path": _shareable_path_label(report.resolved_trace_path),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "evidence": check.evidence,
                "remediation": check.remediation,
            }
            for check in report.checks
        ],
        "outputs": {
            key: _shareable_output_path_label(path)
            for key, path in report.outputs.items()
        },
    }


def render_trace_validation_markdown(report: TraceValidationReport) -> str:
    lines = [
        "# Locality Agent Trace Check",
        "",
        f"Status: `{report.status}`",
        f"Trace: `{_shareable_path_label(report.resolved_trace_path)}`",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---:|---|---|",
    ]
    for check in report.checks:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=check.name,
                status=check.status,
                evidence=_escape_table(check.evidence),
                remediation=_escape_table(check.remediation),
            )
        )
    return "\n".join(lines) + "\n"


def _check_trace_readable(
    trace_path: Path,
    raw_error: str | None,
    load_error: str | None,
) -> TraceCheck:
    trace_label = _shareable_path_label(trace_path)
    if raw_error is not None:
        return _check("trace_readable", "fail", trace_label, raw_error)
    if load_error is not None:
        return _check("trace_readable", "fail", trace_label, load_error)
    return _check(
        "trace_readable",
        "pass",
        trace_label,
        "Trace is readable as JSONL or JSON.",
    )


def _check_llm_rows(
    requests: list[Any],
    skipped_non_llm_count: int,
    load_error: str | None,
) -> TraceCheck:
    if load_error is not None:
        return _check("llm_rows_present", "fail", load_error, "Fix trace parsing first.")
    if not requests:
        return _check(
            "llm_rows_present",
            "fail",
            f"skipped_non_llm={skipped_non_llm_count}",
            "Include at least one LLM span with token counts or prefix/cache fields.",
        )
    routed = sum(1 for request in requests if request.gpu_call_required)
    return _check(
        "llm_rows_present",
        "pass",
        f"{len(requests)} LLM rows / {routed} routed GPU calls",
        "Trace has replayable LLM rows.",
    )


def _check_raw_text_absent(raw_events: list[Any] | None, raw_error: str | None) -> TraceCheck:
    if raw_error is not None or raw_events is None:
        return _check("raw_text_absent", "fail", raw_error or "trace unreadable", "Fix trace parsing.")
    findings = _find_raw_text_fields(raw_events)
    if findings:
        return _check(
            "raw_text_absent",
            "fail",
            _summarize_findings(findings),
            "Remove prompts, completions, messages, tool outputs, and raw bodies before sharing.",
        )
    return _check(
        "raw_text_absent",
        "pass",
        f"{len(raw_events)} events scanned",
        "No raw text payload fields were detected.",
    )


def _check_storage_flags(raw_events: list[Any] | None, raw_error: str | None) -> TraceCheck:
    if raw_error is not None or raw_events is None:
        return _check(
            "raw_storage_flags_false",
            "fail",
            raw_error or "trace unreadable",
            "Fix trace parsing.",
        )
    bad_flags = _find_bad_storage_flags(raw_events)
    if bad_flags:
        return _check(
            "raw_storage_flags_false",
            "fail",
            _summarize_findings(bad_flags),
            "Set stored_prompt_text, stored_completion_text, and stored_tool_output to false.",
        )
    flag_count = _count_storage_flags(raw_events)
    evidence = f"{flag_count} explicit false flags" if flag_count else "no raw-storage flags present"
    return _check(
        "raw_storage_flags_false",
        "pass",
        evidence,
        "Raw-storage flags do not indicate retained text.",
    )


def _check_secret_patterns(raw_events: list[Any] | None, raw_error: str | None) -> TraceCheck:
    if raw_error is not None or raw_events is None:
        return _check("secret_patterns_absent", "fail", raw_error or "trace unreadable", "Fix trace.")
    findings = _find_secret_patterns(raw_events)
    if findings:
        return _check(
            "secret_patterns_absent",
            "fail",
            _summarize_findings(findings),
            "Remove secrets and credentials before sharing or replaying the trace.",
        )
    return _check(
        "secret_patterns_absent",
        "pass",
        f"{len(raw_events)} events scanned",
        "No common API-key or private-key patterns were detected.",
    )


def _check_routing_context(requests: list[Any], load_error: str | None) -> TraceCheck:
    if load_error is not None:
        return _check("routing_context_present", "fail", load_error, "Fix trace parsing first.")
    if not requests:
        return _check("routing_context_present", "fail", "0 requests", "Add LLM rows.")
    worker_ids, warnings, inferred_worker_count = infer_replay_workers(requests)
    if len(worker_ids) < 2:
        return _check(
            "routing_context_present",
            "warn",
            "1 worker observed",
            "Add upstream_id/upstream_count from a multi-worker run for routing comparisons.",
        )
    inferred = f", upstream_count={inferred_worker_count}" if inferred_worker_count else ""
    warning_text = f", warnings={len(warnings)}" if warnings else ""
    return _check(
        "routing_context_present",
        "pass",
        f"{len(worker_ids)} workers{inferred}{warning_text}",
        "Trace has enough worker context for routing replay.",
    )


def _check_locality_signal(requests: list[Any], load_error: str | None) -> TraceCheck:
    if load_error is not None:
        return _check("locality_signal_present", "fail", load_error, "Fix trace parsing first.")
    if not requests:
        return _check("locality_signal_present", "fail", "0 requests", "Add LLM rows.")
    signal_count = sum(1 for request in requests if request.locality_score > 0)
    prefix_token_total = sum(int(request.cacheable_prefix_tokens) for request in requests)
    if signal_count <= 0:
        return _check(
            "locality_signal_present",
            "warn",
            "0 locality-scored rows",
            "Add prefix_hash/cacheable_prefix_tokens_estimated/cache events for stronger policy discovery.",
        )
    return _check(
        "locality_signal_present",
        "pass",
        f"{signal_count}/{len(requests)} rows, {prefix_token_total} cacheable prefix tokens",
        "Trace has reusable-prefix or related locality signals.",
    )


def _check_context_phase_evidence(
    requests: list[ReplayRequest],
    load_error: str | None,
) -> TraceCheck:
    if load_error is not None:
        return _check("context_phase_evidence", "fail", load_error, "Fix trace parsing first.")
    if not requests:
        return _check("context_phase_evidence", "fail", "0 requests", "Add LLM rows.")
    signals = context_phase_signals_for_replay_requests(requests)
    evidence = _summarize_context_phase_signals(signals)
    opportunity_count = _context_phase_opportunity_count(signals)
    if opportunity_count <= 0:
        return _check(
            "context_phase_evidence",
            "warn",
            evidence,
            (
                "Add sanitized prefix hashes, cache hit/miss flags, duplicate flags, "
                "compaction counters, or multi-step phase rows for AutoLocality discovery."
            ),
        )
    return _check(
        "context_phase_evidence",
        "pass",
        evidence,
        "Trace has reviewable context-phase, prefix-cache, or decode/prefill waste signals.",
    )


def _summarize_context_phase_signals(signals: dict[str, Any]) -> str:
    return (
        f"phases={_int_signal(signals, 'phase_count')}, "
        f"phase_shifts={_int_signal(signals, 'phase_shift_count')}, "
        f"cache_hot_prefix_tokens={_int_signal(signals, 'cache_hot_followup_prefix_tokens')}, "
        f"prefill_proxy_rows={_int_signal(signals, 'prefill_bound_proxy_row_count')}, "
        f"decode_proxy_rows={_int_signal(signals, 'decode_bound_proxy_row_count')}, "
        f"response_cache_saved_tokens={_int_signal(signals, 'response_cache_saved_tokens_proxy')}, "
        f"response_cache_missed_tokens={_int_signal(signals, 'response_cache_missed_duplicate_tokens_proxy')}, "
        f"compaction_opportunity_tokens={_int_signal(signals, 'compaction_opportunity_tokens')}"
    )


def _context_phase_opportunity_count(signals: dict[str, Any]) -> int:
    numeric_keys = (
        "cache_hot_followup_prefix_tokens",
        "phase_shift_count",
        "prefill_bound_proxy_row_count",
        "decode_bound_proxy_row_count",
        "response_cache_saved_tokens_proxy",
        "response_cache_missed_duplicate_tokens_proxy",
        "compaction_opportunity_tokens",
    )
    return sum(1 for key in numeric_keys if _int_signal(signals, key) > 0)


def _int_signal(signals: dict[str, Any], key: str) -> int:
    value = signals.get(key)
    return value if isinstance(value, int) else 0


def _read_raw_events(trace_path: Path) -> tuple[list[Any] | None, str | None]:
    if not trace_path.exists():
        return None, f"Trace does not exist: {trace_path}"
    try:
        if trace_path.suffix.lower() == ".json":
            payload = json.loads(trace_path.read_text(encoding="utf-8-sig"))
            return _events_from_payload(payload), None
        events: list[Any] = []
        for line_number, line in enumerate(
            trace_path.read_text(encoding="utf-8-sig").splitlines(),
            1,
        ):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                return None, f"Line {line_number} must be a JSON object."
            events.append(event)
        return events, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read trace JSON: {exc}"


def _events_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return [payload]
    for key in ("agent_trace", "agent_spans", "spans", "events", "traces", "records"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return [payload]


def _find_raw_text_fields(events: list[Any]) -> list[_Finding]:
    findings: list[_Finding] = []
    for row_index, event in enumerate(events):
        findings.extend(_scan_raw_text_fields(event, row_index=row_index, path="$"))
    return findings


def _scan_raw_text_fields(value: Any, *, row_index: int, path: str) -> list[_Finding]:
    findings: list[_Finding] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text.lower() in RAW_TEXT_KEYS and _has_raw_text_value(child):
                findings.append(
                    _Finding(
                        row_index=row_index,
                        path=child_path,
                        detail=f"raw-like field `{key_text}`",
                    )
                )
            findings.extend(_scan_raw_text_fields(child, row_index=row_index, path=child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(
                _scan_raw_text_fields(child, row_index=row_index, path=f"{path}[{index}]")
            )
    return findings


def _find_bad_storage_flags(events: list[Any]) -> list[_Finding]:
    findings: list[_Finding] = []
    for row_index, event in enumerate(events):
        findings.extend(_scan_bad_storage_flags(event, row_index=row_index, path="$"))
    return findings


def _scan_bad_storage_flags(value: Any, *, row_index: int, path: str) -> list[_Finding]:
    findings: list[_Finding] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text.lower() in RAW_STORAGE_FLAG_KEYS and child is not False:
                findings.append(
                    _Finding(
                        row_index=row_index,
                        path=child_path,
                        detail=f"{key_text}={child!r}",
                    )
                )
            findings.extend(_scan_bad_storage_flags(child, row_index=row_index, path=child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(
                _scan_bad_storage_flags(child, row_index=row_index, path=f"{path}[{index}]")
            )
    return findings


def _count_storage_flags(events: list[Any]) -> int:
    count = 0
    for event in events:
        count += _count_storage_flags_in_value(event)
    return count


def _count_storage_flags_in_value(value: Any) -> int:
    if isinstance(value, dict):
        total = 0
        for key, child in value.items():
            if str(key).lower() in RAW_STORAGE_FLAG_KEYS and child is False:
                total += 1
            total += _count_storage_flags_in_value(child)
        return total
    if isinstance(value, list):
        return sum(_count_storage_flags_in_value(child) for child in value)
    return 0


def _find_secret_patterns(events: list[Any]) -> list[_Finding]:
    findings: list[_Finding] = []
    for row_index, event in enumerate(events):
        findings.extend(_scan_secret_patterns(event, row_index=row_index, path="$"))
    return findings


def _scan_secret_patterns(value: Any, *, row_index: int, path: str) -> list[_Finding]:
    findings: list[_Finding] = []
    if isinstance(value, dict):
        for key, child in value.items():
            findings.extend(
                _scan_secret_patterns(child, row_index=row_index, path=f"{path}.{key}")
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(
                _scan_secret_patterns(child, row_index=row_index, path=f"{path}[{index}]")
            )
    elif isinstance(value, str):
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, value):
                findings.append(
                    _Finding(
                        row_index=row_index,
                        path=path,
                        detail=f"matched `{pattern}`",
                    )
                )
    return findings


def _has_raw_text_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value)
    if isinstance(value, dict):
        return bool(value)
    return False


def _summarize_findings(findings: list[_Finding], *, limit: int = 5) -> str:
    visible = findings[:limit]
    parts = [
        f"row {finding.row_index}: {finding.path} ({finding.detail})"
        for finding in visible
    ]
    if len(findings) > limit:
        parts.append(f"... {len(findings) - limit} more")
    return "; ".join(parts)


def _rollup_status(checks: list[TraceCheck]) -> Status:
    if any(check.status == "fail" for check in checks):
        return "fail"
    if any(check.status == "warn" for check in checks):
        return "warn"
    return "pass"


def _write_trace_validation_report(report: TraceValidationReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(trace_validation_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_trace_validation_markdown(report),
        encoding="utf-8",
    )


def _default_output_dir(*, trace_path: Path, out_dir: Path | None) -> Path:
    if out_dir is not None:
        return out_dir
    if trace_path.exists() and trace_path.is_dir():
        return trace_path
    return trace_path.parent if trace_path.parent != Path("") else Path(".")


def _shareable_output_path_label(path: Path) -> str:
    if path.is_absolute() or ".." in path.parts:
        return path.name
    return path.as_posix()


def _check(name: str, status: Status, evidence: str, remediation: str) -> TraceCheck:
    return TraceCheck(
        name=name,
        status=status,
        evidence=evidence,
        remediation=remediation,
    )


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
