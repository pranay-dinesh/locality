from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


DEFAULT_READINESS_CHECKS = (
    "agent_trace_rows_present",
    "agent_trace_import_diagnostics_present",
    "serving_context_rows_present",
    "agent_serving_join_present",
    "serving_time_overlap_present",
    "serving_cache_evidence_present",
)

WORKFLOW_SIGNAL_FIELDS = (
    "workflow_family",
    "engine_pool",
    "workflow_count",
    "llm_calls_per_workflow",
    "tool_wait_ratio",
    "repeated_prefix_ratio",
    "cache_reuse_score",
    "task_p95_ms",
    "joules_per_task",
    "thermal_debt_per_task",
    "serving_context_count",
    "serving_p95_ttft_ms",
    "serving_p95_tpot_ms",
    "serving_cache_hit_ratio",
    "telemetry_window_max_temp_c",
    "telemetry_window_avg_power_w",
)

IMPORT_DIAGNOSTIC_FIELDS = (
    "source",
    "input_format",
    "event_count",
    "parsed_span_count",
    "recognized_fields",
    "inferred_fields",
    "missing_recommended_fields",
)

READINESS_FIELDS = ("check", "status", "value", "rationale")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a public-safe Locality demo packet from an evidence bundle.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("reports/design_partner_import/evidence_bundle.json"),
        help="Path to evidence_bundle.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/public_demo_packet"),
        help="Output directory for the public demo packet.",
    )
    args = parser.parse_args()

    bundle = _load_bundle(args.bundle)
    result = build_public_demo_packet(bundle, out_dir=args.out, bundle_path=args.bundle)
    print(f"Public demo packet: {result['packet_markdown']}")
    print(f"LinkedIn draft: {result['linkedin_draft']}")
    print(f"Tables: {result['tables_dir']}")


def build_public_demo_packet(
    bundle: dict[str, Any],
    *,
    out_dir: Path,
    bundle_path: Path | None = None,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    readiness_rows = _readiness_rows(bundle)
    diagnostic_rows = _import_diagnostic_rows(bundle)
    workflow_rows = _workflow_signal_rows(bundle)

    _write_csv(tables_dir / "import_readiness.csv", READINESS_FIELDS, readiness_rows)
    _write_csv(
        tables_dir / "agent_trace_import_diagnostics.csv",
        IMPORT_DIAGNOSTIC_FIELDS,
        diagnostic_rows,
    )
    _write_csv(tables_dir / "workflow_signals.csv", WORKFLOW_SIGNAL_FIELDS, workflow_rows)

    packet_markdown = out_dir / "public_demo_packet.md"
    packet_markdown.write_text(
        _packet_markdown(
            bundle,
            readiness_rows=readiness_rows,
            diagnostic_rows=diagnostic_rows,
            workflow_rows=workflow_rows,
            bundle_path=bundle_path,
        ),
        encoding="utf-8",
    )

    linkedin_draft = out_dir / "linkedin_post_draft.md"
    linkedin_draft.write_text(
        _linkedin_draft(
            bundle,
            readiness_rows=readiness_rows,
            workflow_rows=workflow_rows,
        ),
        encoding="utf-8",
    )

    manifest = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "bundle": str(bundle_path) if bundle_path is not None else None,
        "outputs": {
            "packet_markdown": str(packet_markdown),
            "linkedin_draft": str(linkedin_draft),
            "import_readiness_csv": str(tables_dir / "import_readiness.csv"),
            "agent_trace_import_diagnostics_csv": str(
                tables_dir / "agent_trace_import_diagnostics.csv"
            ),
            "workflow_signals_csv": str(tables_dir / "workflow_signals.csv"),
        },
        "readiness_status_counts": _status_counts(readiness_rows),
        "workflow_family_count": len(
            {row["workflow_family"] for row in workflow_rows if row["workflow_family"]}
        ),
    }
    manifest_path = out_dir / "public_demo_packet.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "packet_markdown": str(packet_markdown),
        "linkedin_draft": str(linkedin_draft),
        "tables_dir": str(tables_dir),
        "manifest": str(manifest_path),
    }


def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Evidence bundle not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Evidence bundle must be a JSON object: {path}")
    return payload


def _readiness_rows(bundle: dict[str, Any]) -> list[dict[str, str]]:
    checks = _dict_list(bundle.get("validation_checks"))
    by_name = {str(check.get("name")): check for check in checks}
    rows: list[dict[str, str]] = []
    for name in DEFAULT_READINESS_CHECKS:
        check = by_name.get(name)
        if check is None:
            rows.append(
                {
                    "check": name,
                    "status": "missing",
                    "value": "",
                    "rationale": "Readiness check was not present in the bundle.",
                }
            )
            continue
        rows.append(
            {
                "check": name,
                "status": str(check.get("status", "")),
                "value": _format_scalar(check.get("value")),
                "rationale": str(check.get("rationale", "")),
            }
        )
    return rows


def _import_diagnostic_rows(bundle: dict[str, Any]) -> list[dict[str, str]]:
    advisor = _advisor(bundle)
    rows: list[dict[str, str]] = []
    for diagnostic in _dict_list(advisor.get("agent_trace_import_diagnostics")):
        rows.append(
            {
                "source": str(diagnostic.get("source", "")),
                "input_format": str(diagnostic.get("input_format", "")),
                "event_count": _format_scalar(diagnostic.get("event_count")),
                "parsed_span_count": _format_scalar(diagnostic.get("parsed_span_count")),
                "recognized_fields": _format_list(diagnostic.get("recognized_fields")),
                "inferred_fields": _format_list(diagnostic.get("inferred_fields")),
                "missing_recommended_fields": _format_list(
                    diagnostic.get("missing_recommended_fields")
                ),
            }
        )
    return rows


def _workflow_signal_rows(bundle: dict[str, Any]) -> list[dict[str, str]]:
    advisor = _advisor(bundle)
    candidates = [
        candidate
        for candidate in _dict_list(advisor.get("top_candidates"))
        if candidate.get("source_type") == "agent_trace"
    ]
    rows: list[dict[str, str]] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (str(item.get("workload_label", "")), str(item.get("engine_label", ""))),
    ):
        metrics = candidate.get("metrics") if isinstance(candidate.get("metrics"), dict) else {}
        metadata = (
            candidate.get("config_metadata")
            if isinstance(candidate.get("config_metadata"), dict)
            else {}
        )
        rows.append(
            {
                "workflow_family": str(
                    metadata.get("workflow_family") or candidate.get("workload_label") or ""
                ),
                "engine_pool": str(candidate.get("engine_label") or ""),
                "workflow_count": _format_scalar(metrics.get("workflow_count")),
                "llm_calls_per_workflow": _format_scalar(
                    metrics.get("llm_calls_per_workflow")
                ),
                "tool_wait_ratio": _format_ratio(metrics.get("tool_wait_ratio")),
                "repeated_prefix_ratio": _format_ratio(metrics.get("repeated_prefix_ratio")),
                "cache_reuse_score": _format_scalar(metrics.get("cache_reuse_score")),
                "task_p95_ms": _format_scalar(metrics.get("task_p95_ms")),
                "joules_per_task": _format_scalar(metrics.get("joules_per_task")),
                "thermal_debt_per_task": _format_scalar(
                    metrics.get("thermal_debt_per_task")
                ),
                "serving_context_count": _format_scalar(metrics.get("serving_context_count")),
                "serving_p95_ttft_ms": _format_scalar(metrics.get("serving_p95_ttft_ms")),
                "serving_p95_tpot_ms": _format_scalar(metrics.get("serving_p95_tpot_ms")),
                "serving_cache_hit_ratio": _format_ratio(
                    metrics.get("serving_cache_hit_ratio")
                ),
                "telemetry_window_max_temp_c": _format_scalar(
                    metrics.get("telemetry_window_max_temp_c")
                ),
                "telemetry_window_avg_power_w": _format_scalar(
                    metrics.get("telemetry_window_avg_power_w")
                ),
            }
        )
    return rows


def _packet_markdown(
    bundle: dict[str, Any],
    *,
    readiness_rows: list[dict[str, str]],
    diagnostic_rows: list[dict[str, str]],
    workflow_rows: list[dict[str, str]],
    bundle_path: Path | None,
) -> str:
    advisor = _advisor(bundle)
    lines = [
        "# Locality Public Demo Packet",
        "",
        "Status: generated from a read-only evidence bundle",
        "",
        "## Source",
        "",
        f"- Evidence bundle: `{bundle_path or bundle.get('artifact_paths', {}).get('evidence_bundle_json', '')}`",
        f"- Candidate configs: {advisor.get('candidate_count', 'n/a')}",
        f"- Risk mode: `{advisor.get('risk_mode', 'n/a')}`",
        "",
        "## Screenshot 1: Import Readiness",
        "",
        _markdown_table(READINESS_FIELDS, readiness_rows),
        "",
        "## Screenshot 2: Agent Trace Import Diagnostics",
        "",
        _markdown_table(IMPORT_DIAGNOSTIC_FIELDS, diagnostic_rows),
        "",
        "## Screenshot 3: Workflow Signals",
        "",
        _markdown_table(WORKFLOW_SIGNAL_FIELDS, workflow_rows),
        "",
        "## Safe Caption",
        "",
        (
            "Locality is an early local-first routing lab for agentic LLM fleets. "
            "This packet shows trace import coverage, readiness checks, and "
            "workflow-family signals that can feed offline replay, autotune, and "
            "locality-lease validation against round-robin, static affinity, and "
            "prefix-aware load fallback baselines."
        ),
        "",
        "## Do Not Claim",
        "",
        "- Production autopilot.",
        "- A new inference engine.",
        "- Proven latency or cost wins on real fleets.",
        "- That one serving engine is generally better than another.",
        "",
        "## Useful Files",
        "",
        "- `tables/import_readiness.csv`",
        "- `tables/agent_trace_import_diagnostics.csv`",
        "- `tables/workflow_signals.csv`",
        "- `assets/01_import_readiness.png`",
        "- `assets/02_trace_import_diagnostics.png`",
        "- `assets/03_workflow_signals.png`",
        "- `linkedin_post_draft.md`",
    ]
    return "\n".join(lines) + "\n"


def _linkedin_draft(
    bundle: dict[str, Any],
    *,
    readiness_rows: list[dict[str, str]],
    workflow_rows: list[dict[str, str]],
) -> str:
    advisor = _advisor(bundle)
    workflow_families = sorted({row["workflow_family"] for row in workflow_rows if row["workflow_family"]})
    readiness_ok = all(row["status"] == "pass" for row in readiness_rows)
    family_sentence = (
        f"The sample includes workflow families: {', '.join(workflow_families)}.\n\n"
        if workflow_families
        else ""
    )
    status_text = "passed" if readiness_ok else "surfaced missing evidence in"
    candidate_count = advisor.get("candidate_count", "n/a")
    return (
        "I have been turning Locality into a narrow systems lab for agentic "
        "inference routing.\n\n"
        "The core idea: agent sessions have phases. Static affinity is often too "
        "sticky, round-robin is often too forgetful, and prefix-aware load fallback "
        "is the known baseline a lease has to beat. Locality leases are the "
        "measurable middle only when the trace earns it.\n\n"
        "The current demo imports a sanitized trace packet, joins it with serving "
        "context and GPU telemetry when available, and produces an evidence packet with "
        f"{candidate_count} candidate rows. "
        f"{family_sentence}"
        "The import-readiness checks "
        f"{status_text} the sample, and the report shows exactly which trace fields "
        "were recognized, inferred, or missing.\n\n"
        "This is not an autopilot and not a new inference engine. It is a read-only "
        "evidence loop: replay traces, autotune a candidate policy, validate with "
        "vLLM when possible, and spell out the routing tradeoff before production "
        "traffic changes.\n\n"
        "The current checked-in proof focuses on locality leases for skewed agent "
        "workloads, with round-robin, static affinity, and prefix-aware load "
        "fallback kept as baselines. I am looking for sanitized traces from real "
        "agent systems to see whether the same safe counters are enough to "
        "recommend, confirm, or reject a bounded locality policy.\n"
    )


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> str:
    if not rows:
        return "_No rows found._"
    header = "| " + " | ".join(fieldnames) + " |"
    separator = "| " + " | ".join("---" for _ in fieldnames) + " |"
    body = [
        "| " + " | ".join(_escape_markdown(row.get(field, "")) for field in fieldnames) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _advisor(bundle: dict[str, Any]) -> dict[str, Any]:
    advisor = bundle.get("advisor")
    return advisor if isinstance(advisor, dict) else {}


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _format_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _format_ratio(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return ""
    return f"{value * 100.0:.1f}%"


def _format_list(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    if not value:
        return "none"
    return ", ".join(str(item) for item in value)


def _escape_markdown(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _status_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


if __name__ == "__main__":
    main()
