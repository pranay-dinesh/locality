from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    SourceRef,
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _source_refs_from_value,
)
from locality.stale_kv_namespace import (
    _escape_table,
    _load_required_namespace_fields,
    _mismatch_fields,
    _namespace_components,
    _namespace_key,
    _safe_label,
    _unique_sorted,
)

STALE_KV_ORACLE_DECISION_SCHEMA = "locality-stale-kv-oracle-decision-v1"
STALE_KV_ORACLE_BATCH_SCHEMA = "locality-stale-kv-oracle-batch-v1"

OracleAction = Literal["allow_reuse", "deny_reuse", "deny_missing_namespace"]
OracleStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvOracleDecision:
    generated_at_utc: str
    action: OracleAction
    request_id: str
    kv_block_id: str
    stored_namespace_key: str
    expected_namespace_key: str
    mismatch_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    stale_source_count: int
    tokens: int
    enforce: bool
    reason: str


@dataclass(frozen=True)
class StaleKvOracleBatchReport:
    generated_at_utc: str
    status: OracleStatus
    request_path: Path
    contract_path: Path
    decisions: tuple[StaleKvOracleDecision, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class OracleRequestError(ValueError):
    pass


def decide_stale_kv_reuse(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> StaleKvOracleDecision:
    """Return the fail-closed cache reuse decision for one runtime cache hit."""

    request_id = _first_string(payload, ("request_id", "step_id", "span_id"))
    block_id = _first_string(payload, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        raise OracleRequestError("oracle request must include kv_block_id, block_id, cache_key, or prefix_hash")
    stored_namespace = _namespace_payload(payload, "stored")
    expected_namespace = _namespace_payload(payload, "expected")
    stored_refs = _refs_payload(payload, "stored")
    expected_refs = _refs_payload(payload, "expected")
    if not stored_refs:
        raise OracleRequestError("oracle request must include stored source_refs")
    if not expected_refs:
        raise OracleRequestError("oracle request must include expected source refs")

    stored_components, stored_missing = _namespace_components(
        event=stored_namespace,
        source_refs=stored_refs,
        required_fields=required_fields,
        base_components=None,
    )
    expected_components, expected_missing = _namespace_components(
        event=expected_namespace,
        source_refs=expected_refs,
        required_fields=required_fields,
        base_components=stored_components,
    )
    stored_key = _namespace_key(stored_components)
    expected_key = _namespace_key(expected_components)
    mismatch_fields = _mismatch_fields(stored_components, expected_components)
    missing_fields = _unique_sorted((*stored_missing, *expected_missing))
    stale_source_count = _stale_source_count(stored_refs, expected_refs)
    tokens = _safe_int(_first_value(payload, ("tokens", "kv_tokens", "cacheable_prefix_tokens")))
    if missing_fields:
        action: OracleAction = "deny_missing_namespace"
        reason = "Required namespace fields are missing; deny reuse fail-closed."
    elif mismatch_fields:
        action = "deny_reuse"
        reason = "Stored namespace key differs from expected current namespace key."
    else:
        action = "allow_reuse"
        reason = "Stored namespace key matches expected current namespace key."
    return StaleKvOracleDecision(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        action=action,
        request_id=_safe_label("request", request_id),
        kv_block_id=_safe_label("kv", block_id),
        stored_namespace_key=stored_key,
        expected_namespace_key=expected_key,
        mismatch_fields=mismatch_fields,
        missing_fields=missing_fields,
        stale_source_count=stale_source_count,
        tokens=tokens,
        enforce=action != "allow_reuse",
        reason=reason,
    )


def decide_stale_kv_reuse_fail_closed(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> StaleKvOracleDecision:
    """Return a stale-KV decision, denying reuse when request evidence is incomplete."""

    try:
        return decide_stale_kv_reuse(payload, required_fields=required_fields)
    except (OracleRequestError, ValueError) as exc:
        missing_fields = _missing_request_fields(payload)
        return StaleKvOracleDecision(
            generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
            action="deny_missing_namespace",
            request_id=_safe_label("request", _first_string(payload, ("request_id", "step_id", "span_id"))),
            kv_block_id=_safe_label("kv", _first_string(payload, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))),
            stored_namespace_key="nsd-failclosed-unknown",
            expected_namespace_key="nsd-failclosed-unknown",
            mismatch_fields=(),
            missing_fields=missing_fields,
            stale_source_count=0,
            tokens=_safe_int(_first_value(payload, ("tokens", "kv_tokens", "cacheable_prefix_tokens"))),
            enforce=True,
            reason=f"Oracle request evidence was incomplete; deny reuse fail-closed ({exc}).",
        )


def run_stale_kv_oracle_batch(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleBatchReport:
    report = profile_stale_kv_oracle_batch(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_oracle_batch_report(report)
    _assert_oracle_batch_artifacts_safe(report)
    return report


def profile_stale_kv_oracle_batch(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleBatchReport:
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV oracle request path does not contain JSON/JSONL requests")
    required_fields = _load_required_namespace_fields(contract_path)
    decisions = tuple(
        decide_stale_kv_reuse_fail_closed(row, required_fields=required_fields)
        for row in rows
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvOracleBatchReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_batch_status(decisions),
        request_path=request_path,
        contract_path=contract_path,
        decisions=decisions,
        recommendations=_oracle_recommendations(decisions),
        evidence={
            "runtime_boundary": (
                "This batch oracle returns the decision a runtime adapter should enforce "
                "before KV reuse. It is read-only unless an adapter actively uses the "
                "decision to reject or recompute a cache hit."
            ),
            "privacy_boundary": (
                "Oracle artifacts include hashed request/KV labels and namespace digests "
                "only. Raw namespace values, prompts, source text, tool outputs, local "
                "paths, and credential-shaped payloads are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_oracle_report.json",
            "markdown": out_dir / "stale_kv_oracle_report.md",
            "decisions_jsonl": out_dir / "stale_kv_oracle_decisions.jsonl",
        },
    )


def write_stale_kv_oracle_batch_report(report: StaleKvOracleBatchReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_oracle_batch_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(render_stale_kv_oracle_markdown(report), encoding="utf-8")
    report.outputs["decisions_jsonl"].write_text(
        "\n".join(json.dumps(oracle_decision_to_dict(decision), sort_keys=True) for decision in report.decisions)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_oracle_batch_report_to_dict(report: StaleKvOracleBatchReport) -> dict[str, Any]:
    counts = _decision_counts(report.decisions)
    return {
        "schema": STALE_KV_ORACLE_BATCH_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "decision_count": len(report.decisions),
            "allow_reuse_count": counts["allow_reuse"],
            "deny_reuse_count": counts["deny_reuse"],
            "deny_missing_namespace_count": counts["deny_missing_namespace"],
            "enforced_count": sum(1 for decision in report.decisions if decision.enforce),
            "stale_source_count": sum(decision.stale_source_count for decision in report.decisions),
            "tokens_denied": sum(
                decision.tokens for decision in report.decisions if decision.enforce
            ),
        },
        "decisions": [oracle_decision_to_dict(decision) for decision in report.decisions[:200]],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def oracle_decision_to_dict(decision: StaleKvOracleDecision) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ORACLE_DECISION_SCHEMA,
        "generated_at_utc": decision.generated_at_utc,
        "action": decision.action,
        "enforce": decision.enforce,
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "stored_namespace_key": decision.stored_namespace_key,
        "expected_namespace_key": decision.expected_namespace_key,
        "mismatch_fields": list(decision.mismatch_fields),
        "missing_fields": list(decision.missing_fields),
        "stale_source_count": decision.stale_source_count,
        "tokens": decision.tokens,
        "reason": decision.reason,
    }


def render_stale_kv_oracle_markdown(report: StaleKvOracleBatchReport) -> str:
    payload = stale_kv_oracle_batch_report_to_dict(report)
    summary = payload["summary"]
    lines = [
        "# Locality Stale KV Oracle Report",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "decision_count",
        "allow_reuse_count",
        "deny_reuse_count",
        "deny_missing_namespace_count",
        "enforced_count",
        "tokens_denied",
    ):
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Decisions",
            "",
            "| Request | KV Block | Action | Enforce | Mismatch Fields | Missing Fields |",
            "|---|---|---|---|---|---|",
        ]
    )
    for decision in report.decisions[:50]:
        lines.append(
            "| {request} | {block} | `{action}` | {enforce} | {mismatch} | {missing} |".format(
                request=_escape_table(decision.request_id),
                block=_escape_table(decision.kv_block_id),
                action=decision.action,
                enforce="yes" if decision.enforce else "no",
                mismatch=_escape_table(", ".join(decision.mismatch_fields) or "-"),
                missing=_escape_table(", ".join(decision.missing_fields) or "-"),
            )
        )
    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "| Priority | Title | Rationale |",
            "|---|---|---|",
        ]
    )
    for recommendation in report.recommendations:
        lines.append(
            "| {priority} | {title} | {rationale} |".format(
                priority=_escape_table(recommendation["priority"]),
                title=_escape_table(recommendation["title"]),
                rationale=_escape_table(recommendation["rationale"]),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(report.evidence["runtime_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def build_stale_kv_oracle_handler(
    *,
    contract_path: Path,
    decision_log_path: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    required_fields = _load_required_namespace_fields(contract_path)
    lock = threading.Lock()

    class StaleKvOracleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") != "/health":
                self._send_json({"error": "not_found"}, status=404)
                return
            self._send_json(
                {
                    "schema": "locality-stale-kv-oracle-health-v1",
                    "status": "ok",
                    "decision_endpoint": "/v1/stale-kv/decide",
                }
            )

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/stale-kv/decide":
                self._send_json({"error": "not_found"}, status=404)
                return
            try:
                payload = self._read_json_body()
            except (json.JSONDecodeError, OracleRequestError) as exc:
                self._send_json({"error": "bad_request", "message": str(exc)}, status=400)
                return
            decision = decide_stale_kv_reuse_fail_closed(
                payload,
                required_fields=required_fields,
            )
            response = oracle_decision_to_dict(decision)
            if decision_log_path is not None:
                _append_decision_log(decision_log_path, response, lock=lock)
            self._send_json(response)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise OracleRequestError("oracle request body must be a JSON object")
            return payload

        def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return StaleKvOracleHandler


def run_stale_kv_oracle_server(
    *,
    host: str,
    port: int,
    contract_path: Path,
    decision_log_path: Path | None,
) -> None:
    handler = build_stale_kv_oracle_handler(
        contract_path=contract_path,
        decision_log_path=decision_log_path,
    )
    if decision_log_path is not None:
        decision_log_path.parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def _missing_request_fields(payload: dict[str, Any]) -> tuple[str, ...]:
    missing: list[str] = []
    if _first_string(payload, ("kv_block_id", "block_id", "cache_key", "prefix_hash")) is None:
        missing.append("kv_block_id")
    if not _refs_payload(payload, "stored"):
        missing.append("stored_source_refs")
    if not _refs_payload(payload, "expected"):
        missing.append("expected_source_refs")
    if not missing:
        missing.append("oracle_request_evidence")
    return tuple(sorted(set(missing)))


def _namespace_payload(payload: dict[str, Any], prefix: str) -> dict[str, Any]:
    for key in (
        f"{prefix}_namespace",
        f"{prefix}_cache_namespace",
        f"{prefix}_kv_namespace",
    ):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    container = payload.get(prefix)
    if isinstance(container, dict):
        for key in ("namespace", "cache_namespace", "kv_namespace"):
            value = container.get(key)
            if isinstance(value, dict):
                return value
        return container
    value = payload.get("namespace")
    if prefix == "expected" and isinstance(value, dict):
        return value
    return {}


def _refs_payload(payload: dict[str, Any], prefix: str) -> tuple[SourceRef, ...]:
    keys = (
        (f"{prefix}_source_refs", f"{prefix}_refs")
        if prefix == "stored"
        else (f"{prefix}_source_refs", "expected_source_refs", "fresh_source_refs")
    )
    for key in keys:
        refs = tuple(_source_refs_from_value(payload.get(key)))
        if refs:
            return refs
    container = payload.get(prefix)
    if isinstance(container, dict):
        refs = tuple(_source_refs_from_value(container.get("source_refs")))
        if refs:
            return refs
    if prefix == "stored":
        refs = tuple(_source_refs_from_value(payload.get("source_refs")))
        if refs:
            return refs
    return ()


def _stale_source_count(
    stored_refs: tuple[SourceRef, ...],
    expected_refs: tuple[SourceRef, ...],
) -> int:
    expected = {ref.source_id: ref.version for ref in expected_refs}
    return sum(
        1
        for ref in stored_refs
        if expected.get(ref.source_id) is not None and expected[ref.source_id] != ref.version
    )


def _decision_counts(decisions: tuple[StaleKvOracleDecision, ...]) -> dict[str, int]:
    return {
        "allow_reuse": sum(1 for decision in decisions if decision.action == "allow_reuse"),
        "deny_reuse": sum(1 for decision in decisions if decision.action == "deny_reuse"),
        "deny_missing_namespace": sum(
            1 for decision in decisions if decision.action == "deny_missing_namespace"
        ),
    }


def _batch_status(decisions: tuple[StaleKvOracleDecision, ...]) -> OracleStatus:
    if any(decision.action == "deny_reuse" for decision in decisions):
        return "fail"
    if any(decision.action == "deny_missing_namespace" for decision in decisions):
        return "warn"
    return "pass"


def _oracle_recommendations(
    decisions: tuple[StaleKvOracleDecision, ...],
) -> tuple[dict[str, str], ...]:
    counts = _decision_counts(decisions)
    if counts["deny_reuse"] > 0:
        return (
            {
                "priority": "high",
                "title": "Wire oracle denial into the cache hit path",
                "rationale": (
                    f"{counts['deny_reuse']} cache hits had namespace mismatches and should "
                    "be rejected or recomputed before reuse."
                ),
            },
        )
    if counts["deny_missing_namespace"] > 0:
        return (
            {
                "priority": "high",
                "title": "Fill missing namespace fields",
                "rationale": (
                    f"{counts['deny_missing_namespace']} decisions failed closed because the "
                    "adapter request omitted required namespace fields."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep oracle in observe mode",
            "rationale": "All evaluated cache hits were safe to reuse.",
        },
    )


def _append_decision_log(
    path: Path,
    decision: dict[str, Any],
    *,
    lock: threading.Lock,
) -> None:
    serialized = json.dumps(decision, sort_keys=True)
    _assert_serialized_safe(serialized, artifact_name="stale KV oracle decision log")
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")


def _assert_oracle_batch_artifacts_safe(report: StaleKvOracleBatchReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    _assert_serialized_safe(serialized, artifact_name="stale KV oracle report")


def _assert_serialized_safe(serialized: str, *, artifact_name: str) -> None:
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError(f"{artifact_name} contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError(f"{artifact_name} contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"{artifact_name} leaked raw text field name: {forbidden}")
