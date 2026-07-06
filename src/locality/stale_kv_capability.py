from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    _first_string,
    _read_json_events,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle import (
    OracleAction,
    StaleKvOracleDecision,
    decide_stale_kv_reuse_fail_closed,
)

STALE_KV_CAPABILITY_SCHEMA = "locality-stale-kv-capability-check-v1"
STALE_KV_CAPABILITY_TOKEN_SCHEMA = "locality-stale-kv-capability-token-v1"

CapabilityStatus = Literal["pass", "warn", "fail"]

_CAPABILITY_PATTERN = re.compile(r"^kvc-v1-[0-9a-f]{24}$")


@dataclass(frozen=True)
class KvCapabilityDecision:
    request_id: str
    kv_block_id: str
    oracle_action: OracleAction
    capability_action: OracleAction
    stored_capability: str
    expected_capability: str
    capability_match: bool
    evidence_complete: bool
    stored_capability_valid: bool
    expected_capability_valid: bool
    missing_fields: tuple[str, ...]
    mismatch_fields: tuple[str, ...]
    tokens: int
    reason: str


@dataclass(frozen=True)
class KvCapabilityStats:
    request_count: int
    evidence_complete_count: int
    missing_evidence_count: int
    capability_match_count: int
    capability_mismatch_count: int
    reuse_allowed_count: int
    reuse_denied_count: int
    invalid_stored_capability_count: int
    invalid_expected_capability_count: int
    false_allow_count: int
    oracle_disagreement_count: int
    tokens_allowed: int
    tokens_denied: int


@dataclass(frozen=True)
class StaleKvCapabilityReport:
    generated_at_utc: str
    status: CapabilityStatus
    request_path: Path
    contract_path: Path
    decisions: tuple[KvCapabilityDecision, ...]
    stats: KvCapabilityStats
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityReport:
    """Build and verify proof-carrying KV freshness capability tokens."""

    report = profile_stale_kv_capability_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_report(report)
    _assert_capability_artifacts_safe(report)
    return report


def evaluate_stale_kv_capability(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> KvCapabilityDecision:
    """Return the proof-carrying KV capability decision for one cache-hit request."""

    return _capability_decision(payload, required_fields=required_fields)


def profile_stale_kv_capability_check(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityReport:
    rows = _read_json_events(request_path)
    if not rows:
        raise ValueError("stale KV capability request path does not contain JSON/JSONL requests")
    required_fields = _load_required_namespace_fields(contract_path)
    decisions = tuple(
        _capability_decision(row, required_fields=required_fields)
        for row in rows
    )
    stats = _capability_stats(decisions)
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvCapabilityReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_capability_status(stats),
        request_path=request_path,
        contract_path=contract_path,
        decisions=decisions[:500],
        stats=stats,
        recommendations=_capability_recommendations(stats),
        evidence={
            "capability_boundary": (
                "A KV capability is a proof-carrying cache tag derived from sanitized "
                "runtime namespace evidence, source-version evidence, and token count. "
                "A runtime can store the tag with a KV block and compare it with the "
                "current expected tag before reuse."
            ),
            "enforcement_rule": (
                "Reuse is allowed only when evidence is complete, any provided capability "
                "matches the computed token, and the stored capability equals the expected "
                "current capability. Missing evidence, capability tampering, or capability "
                "mismatch fails closed."
            ),
            "privacy_boundary": (
                "Reports contain hashed request/KV labels, namespace-key-derived "
                "capability tokens, safe field names, token counts, and redacted paths "
                "only. Raw prompts, tool output, source text, local paths, and secrets "
                "are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_report.json",
            "markdown": out_dir / "stale_kv_capability_report.md",
            "decisions_jsonl": out_dir / "stale_kv_capability_decisions.jsonl",
        },
    )


def write_stale_kv_capability_report(report: StaleKvCapabilityReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_markdown(report),
        encoding="utf-8",
    )
    report.outputs["decisions_jsonl"].write_text(
        "\n".join(json.dumps(_decision_to_dict(decision), sort_keys=True) for decision in report.decisions)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_capability_report_to_dict(
    report: StaleKvCapabilityReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "requests": _shareable_path_label(report.request_path),
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "request_count": stats.request_count,
            "evidence_complete_count": stats.evidence_complete_count,
            "missing_evidence_count": stats.missing_evidence_count,
            "capability_match_count": stats.capability_match_count,
            "capability_mismatch_count": stats.capability_mismatch_count,
            "reuse_allowed_count": stats.reuse_allowed_count,
            "reuse_denied_count": stats.reuse_denied_count,
            "invalid_stored_capability_count": stats.invalid_stored_capability_count,
            "invalid_expected_capability_count": stats.invalid_expected_capability_count,
            "false_allow_count": stats.false_allow_count,
            "oracle_disagreement_count": stats.oracle_disagreement_count,
            "tokens_allowed": stats.tokens_allowed,
            "tokens_denied": stats.tokens_denied,
        },
        "decisions": [_decision_to_dict(decision) for decision in report.decisions],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_markdown(report: StaleKvCapabilityReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests | {stats.request_count} |",
        f"| Evidence complete | {stats.evidence_complete_count} |",
        f"| Missing evidence | {stats.missing_evidence_count} |",
        f"| Capability matches | {stats.capability_match_count} |",
        f"| Capability mismatches | {stats.capability_mismatch_count} |",
        f"| Reuse allowed | {stats.reuse_allowed_count} |",
        f"| Reuse denied | {stats.reuse_denied_count} |",
        f"| Invalid stored capabilities | {stats.invalid_stored_capability_count} |",
        f"| Invalid expected capabilities | {stats.invalid_expected_capability_count} |",
        f"| False allows | {stats.false_allow_count} |",
        f"| Oracle disagreements | {stats.oracle_disagreement_count} |",
        f"| Tokens allowed | {stats.tokens_allowed} |",
        f"| Tokens denied | {stats.tokens_denied} |",
        "",
        "## Capability Decisions",
        "",
        "| Request | KV | Action | Match | Stored Valid | Expected Valid | Tokens | Reason |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for decision in report.decisions[:120]:
        lines.append(
            "| {request} | {kv} | `{action}` | {match} | {stored_valid} | {expected_valid} | {tokens} | {reason} |".format(
                request=_escape_table(decision.request_id),
                kv=_escape_table(decision.kv_block_id),
                action=_escape_table(decision.capability_action),
                match="yes" if decision.capability_match else "no",
                stored_valid="yes" if decision.stored_capability_valid else "no",
                expected_valid="yes" if decision.expected_capability_valid else "no",
                tokens=decision.tokens,
                reason=_escape_table(decision.reason),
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
            str(report.evidence["capability_boundary"]),
            "",
            str(report.evidence["enforcement_rule"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _capability_decision(
    payload: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> KvCapabilityDecision:
    oracle = decide_stale_kv_reuse_fail_closed(payload, required_fields=required_fields)
    evidence_complete = oracle.action != "deny_missing_namespace" and not oracle.missing_fields
    stored_capability = (
        _capability_token(oracle.stored_namespace_key, tokens=oracle.tokens)
        if evidence_complete
        else "kvc-v1-missing-evidence"
    )
    expected_capability = (
        _capability_token(oracle.expected_namespace_key, tokens=oracle.tokens)
        if evidence_complete
        else "kvc-v1-missing-evidence"
    )
    provided_stored = _provided_capability(payload, ("stored_capability", "kv_capability", "capability"))
    provided_expected = _provided_capability(payload, ("expected_capability", "current_capability"))
    stored_valid = provided_stored is None or provided_stored == stored_capability
    expected_valid = provided_expected is None or provided_expected == expected_capability
    capability_match = evidence_complete and stored_capability == expected_capability
    action = _capability_action(
        oracle=oracle,
        evidence_complete=evidence_complete,
        capability_match=capability_match,
        stored_valid=stored_valid,
        expected_valid=expected_valid,
    )
    return KvCapabilityDecision(
        request_id=oracle.request_id,
        kv_block_id=oracle.kv_block_id,
        oracle_action=oracle.action,
        capability_action=action,
        stored_capability=stored_capability,
        expected_capability=expected_capability,
        capability_match=capability_match,
        evidence_complete=evidence_complete,
        stored_capability_valid=stored_valid,
        expected_capability_valid=expected_valid,
        missing_fields=oracle.missing_fields,
        mismatch_fields=oracle.mismatch_fields,
        tokens=oracle.tokens,
        reason=_capability_reason(
            oracle=oracle,
            evidence_complete=evidence_complete,
            capability_match=capability_match,
            stored_valid=stored_valid,
            expected_valid=expected_valid,
        ),
    )


def _capability_action(
    *,
    oracle: StaleKvOracleDecision,
    evidence_complete: bool,
    capability_match: bool,
    stored_valid: bool,
    expected_valid: bool,
) -> OracleAction:
    if not evidence_complete:
        return "deny_missing_namespace"
    if not stored_valid or not expected_valid:
        return "deny_reuse"
    if capability_match:
        return "allow_reuse"
    if oracle.action == "deny_missing_namespace":
        return "deny_missing_namespace"
    return "deny_reuse"


def _capability_reason(
    *,
    oracle: StaleKvOracleDecision,
    evidence_complete: bool,
    capability_match: bool,
    stored_valid: bool,
    expected_valid: bool,
) -> str:
    if not evidence_complete:
        return "Capability evidence is incomplete; deny reuse fail-closed."
    if not stored_valid:
        return "Provided stored KV capability does not match computed cache evidence."
    if not expected_valid:
        return "Provided expected KV capability does not match current evidence."
    if capability_match:
        return "Stored KV capability matches the expected current capability."
    return "Stored KV capability differs from the expected current capability."


def _capability_token(namespace_key: str, *, tokens: int) -> str:
    payload = json.dumps(
        {
            "schema": STALE_KV_CAPABILITY_TOKEN_SCHEMA,
            "namespace_key": namespace_key,
            "tokens": max(0, tokens),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "kvc-v1-" + hashlib.sha256(payload).hexdigest()[:24]


def _provided_capability(payload: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    value = _first_string(payload, keys)
    if value is None:
        return None
    stripped = value.strip()
    if _CAPABILITY_PATTERN.fullmatch(stripped):
        return stripped
    return "kvc-v1-invalid-redacted"


def _capability_stats(decisions: tuple[KvCapabilityDecision, ...]) -> KvCapabilityStats:
    return KvCapabilityStats(
        request_count=len(decisions),
        evidence_complete_count=sum(1 for item in decisions if item.evidence_complete),
        missing_evidence_count=sum(1 for item in decisions if not item.evidence_complete),
        capability_match_count=sum(1 for item in decisions if item.capability_match),
        capability_mismatch_count=sum(
            1 for item in decisions if item.evidence_complete and not item.capability_match
        ),
        reuse_allowed_count=sum(1 for item in decisions if item.capability_action == "allow_reuse"),
        reuse_denied_count=sum(1 for item in decisions if item.capability_action != "allow_reuse"),
        invalid_stored_capability_count=sum(1 for item in decisions if not item.stored_capability_valid),
        invalid_expected_capability_count=sum(1 for item in decisions if not item.expected_capability_valid),
        false_allow_count=sum(
            1
            for item in decisions
            if item.capability_action == "allow_reuse"
            and (item.oracle_action != "allow_reuse" or not item.evidence_complete)
        ),
        oracle_disagreement_count=sum(
            1
            for item in decisions
            if item.oracle_action != item.capability_action
            and item.stored_capability_valid
            and item.expected_capability_valid
        ),
        tokens_allowed=sum(item.tokens for item in decisions if item.capability_action == "allow_reuse"),
        tokens_denied=sum(item.tokens for item in decisions if item.capability_action != "allow_reuse"),
    )


def _capability_status(stats: KvCapabilityStats) -> CapabilityStatus:
    if (
        stats.false_allow_count > 0
        or stats.invalid_stored_capability_count > 0
        or stats.invalid_expected_capability_count > 0
        or stats.oracle_disagreement_count > 0
    ):
        return "fail"
    if stats.missing_evidence_count > 0 or stats.reuse_allowed_count == 0 or stats.reuse_denied_count == 0:
        return "warn"
    return "pass"


def _capability_recommendations(stats: KvCapabilityStats) -> tuple[dict[str, str], ...]:
    if stats.false_allow_count > 0 or stats.oracle_disagreement_count > 0:
        return (
            {
                "priority": "high",
                "title": "Do not trust this capability verifier yet",
                "rationale": (
                    f"{stats.false_allow_count} false allows and "
                    f"{stats.oracle_disagreement_count} oracle disagreements were found."
                ),
            },
        )
    if stats.invalid_stored_capability_count > 0 or stats.invalid_expected_capability_count > 0:
        return (
            {
                "priority": "high",
                "title": "Treat invalid capability metadata as tampering",
                "rationale": (
                    f"{stats.invalid_stored_capability_count} stored capabilities and "
                    f"{stats.invalid_expected_capability_count} expected capabilities did not "
                    "match computed evidence."
                ),
            },
        )
    if stats.missing_evidence_count > 0:
        return (
            {
                "priority": "high",
                "title": "Emit complete namespace and source-version evidence",
                "rationale": (
                    f"{stats.missing_evidence_count} requests lacked the evidence needed "
                    "to compute reusable KV capability tokens."
                ),
            },
        )
    if stats.reuse_allowed_count == 0 or stats.reuse_denied_count == 0:
        return (
            {
                "priority": "medium",
                "title": "Exercise both fresh and stale capability cases",
                "rationale": "A strong capability check should include at least one allow and one deny.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Store capability tokens beside KV blocks",
            "rationale": (
                "The checked requests show capability equality for fresh reuse and "
                "capability mismatch for stale reuse without exposing raw context."
            ),
        },
    )


def _decision_to_dict(decision: KvCapabilityDecision) -> dict[str, Any]:
    return {
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "oracle_action": decision.oracle_action,
        "capability_action": decision.capability_action,
        "stored_capability": decision.stored_capability,
        "expected_capability": decision.expected_capability,
        "capability_match": decision.capability_match,
        "evidence_complete": decision.evidence_complete,
        "stored_capability_valid": decision.stored_capability_valid,
        "expected_capability_valid": decision.expected_capability_valid,
        "missing_fields": list(decision.missing_fields),
        "mismatch_fields": list(decision.mismatch_fields),
        "tokens": decision.tokens,
        "reason": decision.reason,
    }


def _assert_capability_artifacts_safe(report: StaleKvCapabilityReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV capability artifact leaked raw text field name: {forbidden}")
