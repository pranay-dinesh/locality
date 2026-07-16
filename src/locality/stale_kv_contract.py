from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    STALE_KV_EVIDENCE_SCHEMA,
    TEXT_PAYLOAD_KEYS,
)

STALE_KV_FRESHNESS_CONTRACT_SCHEMA = "locality-stale-kv-freshness-contract-v1"
STALE_KV_FRESHNESS_CONTRACT_CHECK_SCHEMA = "locality-stale-kv-freshness-contract-check-v1"

ContractCheckStatus = Literal["pass", "warn", "fail"]

REQUIRED_NAMESPACE_FIELDS = {
    "model_id",
    "engine_version",
    "tokenizer_id",
    "adapter_id",
    "tenant_scope",
    "cache_generation",
    "source_id",
    "source_version",
    "token_position",
    "attention_mask",
    "kv_layout",
}
REQUIRED_EVENT_TYPES = {"source_version", "source_mutation", "kv_write", "llm_answer"}
REQUIRED_KV_FIELDS = {"kv_block_id", "source_refs", "tokens"}
REQUIRED_ANSWER_FIELDS = {"expected_source_refs", "answer_source_refs"}
REQUIRED_CACHE_EVIDENCE_FIELDS = {"used_kv_blocks", "cache_hits", "runtime_outcome", "cache_outcome"}
REQUIRED_FAIL_CLOSED_OUTCOMES = {"fail_closed", "refused", "recomputed", "invalidated"}


@dataclass(frozen=True)
class FreshnessContractValidationReport:
    generated_at_utc: str
    status: ContractCheckStatus
    contract_path: Path
    evidence_check_path: Path | None
    checks: tuple[dict[str, str], ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def validate_stale_kv_freshness_contract(
    *,
    contract_path: Path,
    out_dir: Path,
    evidence_check_path: Path | None = None,
) -> FreshnessContractValidationReport:
    report = build_stale_kv_freshness_contract_report(
        contract_path=contract_path,
        out_dir=out_dir,
        evidence_check_path=evidence_check_path,
    )
    write_stale_kv_freshness_contract_report(report)
    _assert_contract_artifacts_safe(report)
    return report


def build_stale_kv_freshness_contract_report(
    *,
    contract_path: Path,
    out_dir: Path,
    evidence_check_path: Path | None = None,
) -> FreshnessContractValidationReport:
    contract, contract_error = _load_structured_file(contract_path)
    evidence_check: Any = None
    evidence_error: str | None = None
    if evidence_check_path is not None:
        evidence_check, evidence_error = _load_structured_file(evidence_check_path)

    checks = _contract_checks(
        contract=contract,
        contract_error=contract_error,
        evidence_check=evidence_check,
        evidence_error=evidence_error,
        evidence_check_path=evidence_check_path,
    )
    status = _status_from_checks(checks)
    recommendations = _contract_recommendations(checks)
    out_dir.mkdir(parents=True, exist_ok=True)
    return FreshnessContractValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        contract_path=contract_path,
        evidence_check_path=evidence_check_path,
        checks=checks,
        recommendations=recommendations,
        evidence={
            "contract_schema": _safe_get(contract, "schema"),
            "evidence_check_schema": _safe_get(evidence_check, "schema"),
            "evidence_check_status": _safe_get(evidence_check, "status"),
            "prior_art_boundary": (
                "This contract does not claim KV caching itself is novel. It names the "
                "fail-closed freshness obligations a serving stack or adapter must satisfy "
                "before stale-KV benchmark results can support runtime claims."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_freshness_contract_check.json",
            "markdown": out_dir / "stale_kv_freshness_contract_check.md",
        },
    )


def write_stale_kv_freshness_contract_report(
    report: FreshnessContractValidationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_freshness_contract_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_freshness_contract_markdown(report),
        encoding="utf-8",
    )


def stale_kv_freshness_contract_report_to_dict(
    report: FreshnessContractValidationReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_FRESHNESS_CONTRACT_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "contract": _shareable_path_label(report.contract_path),
            "evidence_check": (
                _shareable_path_label(report.evidence_check_path)
                if report.evidence_check_path is not None
                else None
            ),
        },
        "checks": list(report.checks),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_freshness_contract_markdown(
    report: FreshnessContractValidationReport,
) -> str:
    lines = [
        "# Locality Stale KV Freshness Contract Check",
        "",
        f"Status: `{report.status}`",
        f"Contract: `{_shareable_path_label(report.contract_path)}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---|---|---|",
    ]
    for check in report.checks:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=_escape_table(check["name"]),
                status=_escape_table(check["status"]),
                evidence=_escape_table(check["evidence"]),
                remediation=_escape_table(check["remediation"]),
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
            str(report.evidence["prior_art_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _contract_checks(
    *,
    contract: Any,
    contract_error: str | None,
    evidence_check: Any,
    evidence_error: str | None,
    evidence_check_path: Path | None,
) -> tuple[dict[str, str], ...]:
    if contract_error is not None:
        return (
            _check(
                "contract_readable",
                "fail",
                contract_error,
                "Point --contract at a readable YAML or JSON contract.",
            ),
        )
    if not isinstance(contract, dict):
        return (
            _check(
                "contract_object",
                "fail",
                type(contract).__name__,
                "Contract must be a YAML/JSON object.",
            ),
        )

    checks = [
        _check(
            "contract_schema",
            "pass" if contract.get("schema") == STALE_KV_FRESHNESS_CONTRACT_SCHEMA else "fail",
            str(contract.get("schema")),
            f"Use schema {STALE_KV_FRESHNESS_CONTRACT_SCHEMA}.",
        ),
        _check_set_contains(
            "namespace_required_fields",
            _string_set(_nested(contract, "namespace", "required_fields")),
            REQUIRED_NAMESPACE_FIELDS,
            "Bind cache reuse to model, tokenizer, adapter, tenant, generation, layout, position, and source version.",
        ),
        _check_set_contains(
            "required_event_types",
            _string_set(_nested(contract, "events", "required_event_types")),
            REQUIRED_EVENT_TYPES,
            "Require source_version, source_mutation, kv_write, and llm_answer events.",
        ),
        _check_set_contains(
            "kv_write_required_fields",
            _string_set(_nested(contract, "events", "kv_write_required_fields")),
            REQUIRED_KV_FIELDS,
            "Require kv_block_id, source_refs, and tokens on KV/cache write events.",
        ),
        _check_set_contains(
            "answer_required_fields",
            _string_set(_nested(contract, "events", "answer_required_fields")),
            REQUIRED_ANSWER_FIELDS,
            "Require expected_source_refs and answer_source_refs on answer events.",
        ),
        _check_set_intersects(
            "answer_cache_evidence",
            _string_set(_nested(contract, "events", "answer_cache_evidence_any_of")),
            REQUIRED_CACHE_EVIDENCE_FIELDS,
            "Require used_kv_blocks, cache_hits, runtime_outcome, or cache_outcome evidence.",
        ),
        _check_set_contains(
            "fail_closed_outcomes",
            _string_set(_nested(contract, "fail_closed", "allowed_outcomes")),
            REQUIRED_FAIL_CLOSED_OUTCOMES,
            "Declare fail_closed, refused, recomputed, and invalidated as non-stale outcomes.",
        ),
        _check(
            "default_action_fail_closed",
            (
                "pass"
                if str(_nested(contract, "fail_closed", "default_action")) == "fail_closed"
                else "fail"
            ),
            str(_nested(contract, "fail_closed", "default_action")),
            "Unknown or stale reuse must fail closed by default.",
        ),
        _threshold_check(contract),
        _privacy_check(contract),
        _check(
            "non_mutating_by_default",
            (
                "pass"
                if _nested(contract, "scope", "non_mutating_by_default") is True
                else "fail"
            ),
            str(_nested(contract, "scope", "non_mutating_by_default")),
            "Freshness contract validation must not mutate provider/runtime state by default.",
        ),
    ]
    if evidence_check_path is not None:
        checks.extend(_evidence_join_checks(evidence_check, evidence_error))
    return tuple(checks)


def _evidence_join_checks(evidence_check: Any, evidence_error: str | None) -> list[dict[str, str]]:
    if evidence_error is not None:
        return [
            _check(
                "evidence_check_readable",
                "fail",
                evidence_error,
                "Point --evidence-check at stale_kv_evidence_check.json.",
            )
        ]
    if not isinstance(evidence_check, dict):
        return [
            _check(
                "evidence_check_object",
                "fail",
                type(evidence_check).__name__,
                "Evidence check must be a JSON object.",
            )
        ]
    schema_status: ContractCheckStatus = (
        "pass" if evidence_check.get("schema") == STALE_KV_EVIDENCE_SCHEMA else "fail"
    )
    evidence_status = str(evidence_check.get("status") or "")
    if evidence_status == "pass":
        joined_status: ContractCheckStatus = "pass"
    elif evidence_status == "warn":
        joined_status = "warn"
    else:
        joined_status = "fail"
    return [
        _check(
            "evidence_check_schema",
            schema_status,
            str(evidence_check.get("schema")),
            f"Use evidence schema {STALE_KV_EVIDENCE_SCHEMA}.",
        ),
        _check(
            "evidence_supports_contract",
            joined_status,
            f"evidence status={evidence_status or '<missing>'}",
            "Fix stale-kv-evidence failures before using this trace for runtime claims.",
        ),
    ]


def _threshold_check(contract: dict[str, Any]) -> dict[str, str]:
    kill = _float_value(_nested(contract, "thresholds", "kill_runtime_if_below_percent"))
    prototype = _float_value(_nested(contract, "thresholds", "prototype_runtime_if_at_or_above_percent"))
    provenance = _float_value(
        _nested(contract, "thresholds", "required_answer_provenance_coverage_percent")
    )
    kv_provenance = _float_value(
        _nested(contract, "thresholds", "required_kv_provenance_coverage_percent")
    )
    ok = (
        kill is not None
        and prototype is not None
        and provenance is not None
        and kv_provenance is not None
        and 0.0 <= kill <= 2.0
        and prototype >= 10.0
        and provenance >= 80.0
        and kv_provenance >= 80.0
        and kill < prototype
    )
    evidence = (
        f"kill={kill}, prototype={prototype}, "
        f"answer_provenance={provenance}, kv_provenance={kv_provenance}"
    )
    return _check(
        "thresholds_are_falsifiable",
        "pass" if ok else "fail",
        evidence,
        "Set kill <= 2%, prototype >= 10%, required coverage >= 80%, and kill < prototype.",
    )


def _privacy_check(contract: dict[str, Any]) -> dict[str, str]:
    forbidden = _string_set(_nested(contract, "privacy", "forbidden_payload_fields"))
    missing = sorted(TEXT_PAYLOAD_KEYS - forbidden)
    status: ContractCheckStatus = "pass" if not missing else "fail"
    return _check(
        "privacy_forbids_raw_payloads",
        status,
        "missing=" + ", ".join(missing) if missing else "all raw payload keys forbidden",
        "Forbid raw prompt/completion/source/tool text fields in reports.",
    )


def _check_set_contains(
    name: str,
    actual: set[str],
    required: set[str],
    remediation: str,
) -> dict[str, str]:
    missing = sorted(required - actual)
    return _check(
        name,
        "pass" if not missing else "fail",
        "missing=" + ", ".join(missing) if missing else f"{len(actual)} fields",
        remediation,
    )


def _check_set_intersects(
    name: str,
    actual: set[str],
    accepted: set[str],
    remediation: str,
) -> dict[str, str]:
    matched = sorted(actual & accepted)
    return _check(
        name,
        "pass" if matched else "fail",
        "matched=" + ", ".join(matched) if matched else "no accepted cache evidence field",
        remediation,
    )


def _contract_recommendations(checks: tuple[dict[str, str], ...]) -> tuple[dict[str, str], ...]:
    failing = [check for check in checks if check["status"] == "fail"]
    warning = [check for check in checks if check["status"] == "warn"]
    recommendations: list[dict[str, str]] = []
    if failing:
        recommendations.append(
            {
                "priority": "high",
                "title": "Do not claim freshness-safe KV reuse yet",
                "rationale": f"{len(failing)} contract checks failed.",
            }
        )
    if warning:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Treat runtime economics as incomplete",
                "rationale": f"{len(warning)} checks warned, usually from missing live evidence.",
            }
        )
    if not failing:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Run stale-kv-suite against contract-ready traces",
                "rationale": "The contract is structurally valid enough to score live evidence.",
            }
        )
    recommendations.append(
        {
            "priority": "low",
            "title": "Keep novelty claims contract-scoped",
            "rationale": (
                "Exact KV reuse is existing infrastructure; the defensible claim is fail-closed "
                "freshness evidence for mutable agent sources."
            ),
        }
    )
    return tuple(recommendations)


def _status_from_checks(checks: tuple[dict[str, str], ...]) -> ContractCheckStatus:
    if any(check["status"] == "fail" for check in checks):
        return "fail"
    if any(check["status"] == "warn" for check in checks):
        return "warn"
    return "pass"


def _load_structured_file(path: Path) -> tuple[Any, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, str(exc)
    try:
        if path.suffix.lower() == ".json":
            return json.loads(text), None
        return yaml.safe_load(text), None
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        return None, str(exc)


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _safe_get(payload: Any, key: str) -> str | None:
    if isinstance(payload, dict) and payload.get(key) is not None:
        return str(payload[key])
    return None


def _string_set(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {str(item) for item in value if str(item)}
    return set()


def _float_value(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _check(
    name: str,
    status: ContractCheckStatus,
    evidence: str,
    remediation: str,
) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "evidence": evidence,
        "remediation": remediation,
    }


def _assert_contract_artifacts_safe(report: FreshnessContractValidationReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV freshness contract report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV freshness contract report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV freshness contract report leaked raw text field name: {forbidden}"
            )
    local_path_pattern = re.compile(r"(?i)[a-z]:\\")
    if local_path_pattern.search(serialized):
        raise ValueError("stale KV freshness contract report contains a Windows path")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
