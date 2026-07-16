from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from typer.testing import CliRunner

from locality import live_connect_sidecar as live_connect_sidecar_module
from locality.agent_gateway import GatewayConfig, GatewayState
from locality.cli import app
from locality.live_connect_archive import (
    LIVE_CONNECT_VALIDATION_ARCHIVE_CHECK_SCHEMA,
    LIVE_CONNECT_VALIDATION_PACKET_MANIFEST_SCHEMA,
)
from locality.live_connect_check import LIVE_CONNECT_CHECK_SCHEMA
from locality.live_connect_check import LIVE_CONNECTOR_POLL_CHECK_SCHEMA
from locality.live_connect_sidecar import (
    LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA,
    LIVE_CONNECTOR_SIDECAR_EVENT_SCHEMA,
    LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA,
)
from locality.live_connect import (
    CURRENT_RECOMMENDATION_SCHEMA,
    LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
    LIVE_CONNECTOR_CONTRACT_SCHEMA,
    LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA,
    LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
    LIVE_CONNECTOR_STATUS_SCHEMA,
    LIVE_EXPERIMENT_PLAN_SCHEMA,
    LIVE_RUNTIME_CONTROL_STATE_SCHEMA,
    LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA,
    LIVE_VALIDATION_HANDOFF_SCHEMA,
    LIVE_WINDOW_REPORT_SCHEMA,
    _record_connector_poll_history,
    build_live_connector_handler,
    read_live_connector_status,
    scrape_metrics_snapshot,
    write_live_window_artifacts,
)


def test_live_connect_writes_current_recommendation_from_trace(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
        provider_context={
            "provider_label": "modal",
            "accelerator_label": "h100",
            "deployment_label": "unit-connect",
        },
    )

    assert artifacts.report_json.exists()
    assert artifacts.report_markdown.exists()
    assert artifacts.recommendation_json.exists()
    assert artifacts.experiment_plan_json.exists()
    assert artifacts.experiment_plan_markdown.exists()
    assert artifacts.runtime_control_state_json.exists()
    assert artifacts.runtime_control_state_markdown.exists()
    assert artifacts.connector_contract_json.exists()
    assert artifacts.connector_contract_markdown.exists()
    assert artifacts.validation_handoff_json.exists()
    assert artifacts.validation_handoff_markdown.exists()
    assert artifacts.snapshot_dir.exists()
    assert artifacts.report["schema"] == LIVE_WINDOW_REPORT_SCHEMA
    assert artifacts.report["status"] == "ready"
    assert artifacts.report["dry_run_only"] is True
    assert artifacts.report["summary"]["request_count"] > 0
    assert artifacts.report["validation_readiness"]["required_status"] == "pass"
    assert artifacts.report["validation_readiness"]["claim_readiness"] == (
        "validation-ready"
    )
    assert artifacts.report["provider_context"]["provider_label"] == "modal"
    assert artifacts.report["provider_context"]["accelerator_label"] == "h100"
    assert artifacts.report["provider_context"]["deployment_label"] == "unit-connect"
    assert artifacts.report["prefix_and_cache_signals"][
        "observed_cold_prefix_recompute_proxy_tokens"
    ] >= 0
    phase_signals = artifacts.report["context_phase_signals"]
    assert phase_signals["phase_count"] == 2
    assert phase_signals["phase_shift_count"] == 1
    assert phase_signals["phase_entry_prefix_tokens"] == 3600
    assert phase_signals["cache_hot_followup_row_count"] == 5
    assert phase_signals["cache_hot_followup_prefix_tokens"] == 9000
    assert phase_signals["prefill_bound_proxy_row_count"] == 6
    assert phase_signals["decode_bound_proxy_row_count"] == 0
    assert phase_signals["response_cache_saved_tokens_proxy"] == 2324
    assert phase_signals["compaction_opportunity_tokens"] == 420
    assert {
        opportunity["name"] for opportunity in phase_signals["policy_opportunities"]
    } >= {
        "phase_locality_lease",
        "phase_release_boundary",
        "context_compaction",
    }
    assert artifacts.recommendation["schema"] == CURRENT_RECOMMENDATION_SCHEMA
    assert artifacts.recommendation["status"] == "ready"
    assert artifacts.recommendation["dry_run_only"] is True
    assert artifacts.recommendation["policy"]["policy_name"] == "phase-locality-lease"
    hypothesis = artifacts.recommendation["optimization_hypothesis"]
    assert hypothesis["status"] == "present"
    assert hypothesis["primary_signals"]["cache_hot_followup_prefix_tokens"] == 9000
    assert hypothesis["primary_signals"]["prefill_bound_proxy_row_count"] == 6
    assert {
        opportunity["name"] for opportunity in hypothesis["policy_opportunities"]
    } >= {"phase_locality_lease", "phase_release_boundary"}
    assert "estimated_locality_cache_value_tokens_delta" in (
        hypothesis["predicted_deltas_vs_best_baseline"]
    )
    assert artifacts.recommendation["connector_control"]["runtime_mutation_allowed"] is False
    assert artifacts.recommendation["connector_control"]["allowed_next_action"] == (
        "collect_controlled_validation"
    )
    plan = artifacts.experiment_plan
    assert plan["schema"] == LIVE_EXPERIMENT_PLAN_SCHEMA
    assert plan["status"] == "ready"
    assert plan["dry_run_only"] is True
    assert plan["provider_context"]["provider_label"] == "modal"
    assert plan["candidate"]["replay_policy"] == "agent-locality-lease"
    assert plan["candidate"]["lease_ms"] == 250
    assert plan["candidate"]["min_prefix_tokens"] == 1600
    assert {
        item["label"] for item in plan["trial_arms"] if item["role"] == "baseline"
    } == {"round-robin", "session-affinity"}
    assert {
        item["name"] for item in plan["success_metrics"] if item["primary"] is True
    } == {"locality_hit_ratio_delta", "warm_ttft_p50_ms_delta"}
    assert plan["promotion_gate"]["human_review_required"] is True
    assert plan["guardrails"][0]["name"] == "no_runtime_mutation"
    assert artifacts.recommendation["experiment_plan"] == plan
    assert artifacts.recommendation["validation_readiness"]["claim_readiness"] == (
        "validation-ready"
    )
    assert artifacts.runtime_control_state["schema"] == LIVE_RUNTIME_CONTROL_STATE_SCHEMA
    assert artifacts.runtime_control_state["state"] == "stabilizing"
    assert artifacts.runtime_control_state["allowed_next_action"] == (
        "continue_observing_until_stable"
    )
    assert artifacts.runtime_control_state["runtime_mutation_allowed"] is False
    assert artifacts.runtime_control_state["candidate"]["replay_policy"] == (
        "agent-locality-lease"
    )
    assert artifacts.runtime_control_state["candidate"]["lease_ms"] == 250
    assert artifacts.runtime_control_state["recommendation"]["claim_readiness"] == (
        "validation-ready"
    )
    assert artifacts.runtime_control_state["validation_handoff"][
        "stable_enough_for_claim"
    ] is False
    assert "history_not_stable" in artifacts.runtime_control_state["risk_flags"]
    assert artifacts.connector_contract["schema"] == LIVE_CONNECTOR_CONTRACT_SCHEMA
    assert artifacts.connector_contract["status"] == "stabilizing"
    assert artifacts.connector_contract["runtime_mutation_allowed"] is False
    assert artifacts.connector_contract["current_state"]["state"] == "stabilizing"
    assert artifacts.connector_contract["current_state"]["allowed_next_action"] == (
        "continue_observing_until_stable"
    )
    assert artifacts.connector_contract["wrapper_behavior"]["primary_action"] == (
        "continue_observing_until_stable"
    )
    assert artifacts.connector_contract["provider_context"]["provider_label"] == "modal"
    assert artifacts.connector_contract["polling_contract"]["control_state_endpoint"] == (
        "/locality/control-state"
    )
    assert artifacts.validation_handoff["schema"] == LIVE_VALIDATION_HANDOFF_SCHEMA
    assert artifacts.validation_handoff["status"] == "ready"
    assert artifacts.validation_handoff["claim_readiness"] == "validation-ready"
    assert artifacts.validation_handoff["optimization_hypothesis"]["primary_signals"][
        "cache_hot_followup_prefix_tokens"
    ] == 9000
    assert artifacts.validation_handoff["experiment_plan"] == plan
    assert artifacts.validation_handoff["provider_context"]["provider_label"] == "modal"
    assert artifacts.validation_handoff["provider_context"]["accelerator_label"] == "h100"
    assert artifacts.validation_handoff["connector_control"]["runtime_mutation_allowed"] is False
    assert artifacts.validation_handoff["connector_control"]["allowed_next_action"] == (
        "collect_controlled_validation"
    )
    assert artifacts.validation_handoff["prediction"]["candidate_replay_policy"] == (
        "agent-locality-lease"
    )
    assert artifacts.validation_handoff["live_probe"]["template_parameters"][
        "lease_ms"
    ] == 250
    assert artifacts.validation_handoff["live_probe"]["template_parameters"][
        "min_prefix_tokens"
    ] == 1600
    collect_commands = artifacts.validation_handoff["commands"]["collect"]
    assert len(collect_commands) == 3
    assert collect_commands[0]["policy"] == "round-robin"
    assert "--workload-shape skewed-agent" in collect_commands[0]["command"]
    assert "--lease-ms 250" in collect_commands[0]["command"]
    assert "--min-prefix-tokens 1600" in collect_commands[0]["command"]
    assert collect_commands[0]["summary_path"].endswith(
        "agent_locality_lease_summary.json"
    )
    assert artifacts.validation_handoff["history_stability"]["status"] == "warming"
    assert artifacts.validation_handoff["history_stability"][
        "stable_enough_for_claim"
    ] is False
    assert "agent-locality-compare" in artifacts.validation_handoff["commands"]["compare"]
    assert "policy-validation-ledger" in artifacts.validation_handoff["commands"]["ledger"]
    assert (artifacts.out_dir / "autolocality" / "best_policy.json").exists()
    assert (artifacts.out_dir / "current_window" / "agent_trace.jsonl").exists()
    assert (artifacts.out_dir / "experiment_plan.json").exists()
    assert (artifacts.out_dir / "runtime_control_state.json").exists()
    assert (artifacts.out_dir / "connector_contract.json").exists()
    assert "Locality Live Experiment Plan" in artifacts.experiment_plan_markdown.read_text(
        encoding="utf-8"
    )
    assert "Locality Runtime Control State" in (
        artifacts.runtime_control_state_markdown.read_text(encoding="utf-8")
    )
    assert "Locality Connector Contract" in (
        artifacts.connector_contract_markdown.read_text(encoding="utf-8")
    )
    assert (artifacts.out_dir / "window_history.jsonl").exists()
    assert (artifacts.out_dir / "window_history.tsv").exists()
    assert (artifacts.out_dir / "window_history_summary.json").exists()
    assert (artifacts.out_dir / "window_history_summary.md").exists()
    assert not list(artifacts.out_dir.rglob("*.tmp"))

    report = json.loads(artifacts.report_json.read_text(encoding="utf-8"))
    assert report["artifacts"]["autolocality_best_policy"] == "autolocality/best_policy.json"
    assert report["artifacts"]["experiment_plan_json"] == "experiment_plan.json"
    assert report["artifacts"]["runtime_control_state_json"] == (
        "runtime_control_state.json"
    )
    assert report["artifacts"]["connector_contract_json"] == "connector_contract.json"
    assert report["artifacts"]["validation_handoff_json"] == "validation_handoff.json"
    assert report["artifacts"]["window_history_jsonl"] == "window_history.jsonl"
    assert report["artifacts"]["window_history_summary_json"] == "window_history_summary.json"
    assert "Exact per-request KV-cache hits" in report["evidence_boundary"]
    assert "Context Phase Signals" in artifacts.report_markdown.read_text(
        encoding="utf-8"
    )
    handoff_markdown = artifacts.validation_handoff_markdown.read_text(encoding="utf-8")
    assert "Optimization Hypothesis" in handoff_markdown
    assert "Experiment Plan" in handoff_markdown
    assert "Runtime mutation allowed" in handoff_markdown
    assert "Provider: `modal`" in handoff_markdown
    history_rows = read_jsonl(artifacts.out_dir / "window_history.jsonl")
    assert len(history_rows) == 1
    assert history_rows[0]["schema"] == "locality-live-window-history-row-v1"
    assert history_rows[0]["claim_readiness"] == "validation-ready"
    assert history_rows[0]["validation_readiness_status"] == "pass"
    assert history_rows[0]["policy_name"] == "phase-locality-lease"
    assert history_rows[0]["context_phase_count"] == 2
    assert history_rows[0]["context_phase_shift_count"] == 1
    assert history_rows[0]["phase_entry_prefix_tokens"] == 3600
    assert history_rows[0]["prefill_bound_proxy_row_count"] == 6
    assert str(history_rows[0]["snapshot_dir"]).startswith("windows/")
    assert "policy_label" in (artifacts.out_dir / "window_history.tsv").read_text(
        encoding="utf-8"
    )
    assert "claim_readiness" in (artifacts.out_dir / "window_history.tsv").read_text(
        encoding="utf-8"
    )
    assert "context_phase_shift_count" in (
        artifacts.out_dir / "window_history.tsv"
    ).read_text(encoding="utf-8")
    history_summary = json.loads(
        (artifacts.out_dir / "window_history_summary.json").read_text(encoding="utf-8")
    )
    assert history_summary["schema"] == "locality-live-window-history-summary-v1"
    assert history_summary["status"] == "stable"
    assert history_summary["window_count"] == 1
    assert history_summary["latest_window"]["claim_readiness"] == "validation-ready"
    assert history_summary["claim_readiness_counts"] == {"validation-ready": 1}
    assert history_summary["readiness_stability"]["status"] == "warming"
    assert history_summary["readiness_stability"]["stable_enough_for_claim"] is False
    assert history_summary["policy_stability"]["policy_flip_count"] == 0
    assert history_summary["latest_window"]["context_phase_count"] == 2
    assert history_summary["context_phase_shift_trend"]["latest"] == 1.0
    assert history_summary["phase_entry_prefix_tokens_trend"]["latest"] == 3600.0

    write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=artifacts.out_dir,
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
        provider_context={
            "provider_label": "modal",
            "accelerator_label": "h100",
            "deployment_label": "unit-connect",
        },
    )
    assert len(read_jsonl(artifacts.out_dir / "window_history.jsonl")) == 2
    history_summary = json.loads(
        (artifacts.out_dir / "window_history_summary.json").read_text(encoding="utf-8")
    )
    assert history_summary["window_count"] == 2
    assert history_summary["claim_readiness_counts"] == {"validation-ready": 2}
    assert history_summary["readiness_stability"]["status"] == "stable"
    assert history_summary["readiness_stability"]["stable_enough_for_claim"] is True
    assert history_summary["policy_stability"]["latest_policy_streak"] == 2
    validation_handoff = json.loads(
        (artifacts.out_dir / "validation_handoff.json").read_text(encoding="utf-8")
    )
    assert validation_handoff["history_stability"]["status"] == "stable"
    assert validation_handoff["history_stability"]["stable_enough_for_claim"] is True
    runtime_control_state = json.loads(
        (artifacts.out_dir / "runtime_control_state.json").read_text(encoding="utf-8")
    )
    assert runtime_control_state["state"] == "validation-ready"
    assert runtime_control_state["allowed_next_action"] == (
        "collect_controlled_validation"
    )
    assert runtime_control_state["validation_handoff"][
        "stable_enough_for_claim"
    ] is True
    connector_contract = json.loads(
        (artifacts.out_dir / "connector_contract.json").read_text(encoding="utf-8")
    )
    assert connector_contract["status"] == "validation-ready"
    assert connector_contract["current_state"]["allowed_next_action"] == (
        "collect_controlled_validation"
    )
    assert connector_contract["wrapper_behavior"]["primary_action"] == (
        "run_policy_comparison"
    )
    checked = CliRunner().invoke(
        app,
        ["connect-check", "--run", str(artifacts.out_dir), "--strict"],
    )
    assert checked.exit_code == 0, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    assert connect_check["schema"] == LIVE_CONNECT_CHECK_SCHEMA
    assert connect_check["status"] == "pass"
    assert connect_check["run_dir"] == "<redacted-live-connect-run>"
    assert connect_check["outputs"]["json"] == "<redacted-json-output>"
    passed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "pass"
    }
    assert "claim_stability" in passed_names
    assert "connector_control_boundary" in passed_names
    assert "optimization_hypothesis_present" in passed_names
    assert "experiment_plan_boundary" in passed_names
    assert "provider_context_consistency" in passed_names
    validation_fixture = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    validated = CliRunner().invoke(
        app,
        [
            "connect-validate",
            "--run",
            str(artifacts.out_dir),
            "--validation",
            str(validation_fixture),
            "--out",
            str(tmp_path / "connect-ledger"),
        ],
    )
    assert validated.exit_code == 0, validated.output
    assert "Verdict: confirmed" in validated.output
    live_ledger = json.loads(
        (tmp_path / "connect-ledger" / "policy_validation_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    assert live_ledger["prediction"]["label"] == "agent-locality-lease@250ms"
    assert live_ledger["verdict"] == "confirmed"
    live_summary = json.loads(
        (
            tmp_path / "connect-ledger" / "live_connect_validation_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert live_summary["schema"] == "locality-live-connect-validation-summary-v1"
    assert live_summary["status"] == "confirmed"
    assert live_summary["connect_check"]["status"] == "pass"
    assert live_summary["provider_context"]["provider_label"] == "modal"
    assert live_summary["provider_context"]["accelerator_label"] == "h100"
    assert live_summary["experiment_plan"]["status"] == "ready"
    assert live_summary["experiment_plan"]["plan_type"] == (
        "controlled_live_policy_comparison"
    )
    assert live_summary["experiment_plan"]["candidate"]["replay_policy"] == (
        "agent-locality-lease"
    )
    assert {
        item["replay_policy"] for item in live_summary["experiment_plan"]["trial_arms"]
    } >= {"round-robin", "session-affinity", "agent-locality-lease"}
    assert {
        item["name"] for item in live_summary["experiment_plan"]["primary_success_metrics"]
    } == {"locality_hit_ratio_delta", "warm_ttft_p50_ms_delta"}
    assert live_summary["plan_evaluation"]["status"] == "mixed"
    assert live_summary["plan_evaluation"]["ledger_verdict"] == "confirmed"
    assert live_summary["plan_evaluation"]["passed_comparison_count"] == 3
    assert live_summary["plan_evaluation"]["tied_comparison_count"] == 1
    assert live_summary["plan_evaluation"]["failed_comparison_count"] == 0
    validation_history = json.loads(
        (artifacts.out_dir / "validation_history_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert validation_history["schema"] == LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA
    assert validation_history["status"] == "mixed"
    assert validation_history["validation_count"] == 1
    assert validation_history["latest_validation"]["verdict"] == "confirmed"
    assert validation_history["latest_validation"]["plan_evaluation_status"] == "mixed"
    assert validation_history["latest_validation"]["candidate_replay_policy"] == (
        "agent-locality-lease"
    )
    assert "plan_evaluation_status" in (
        artifacts.out_dir / "validation_history.tsv"
    ).read_text(encoding="utf-8")
    runtime_control_state = json.loads(
        (artifacts.out_dir / "runtime_control_state.json").read_text(encoding="utf-8")
    )
    assert runtime_control_state["state"] == "hold"
    assert runtime_control_state["allowed_next_action"] == "collect_followup_validation"
    assert runtime_control_state["validation_history"]["status"] == "mixed"
    assert runtime_control_state["validation_history"]["applies_to_current_plan"] is True
    assert runtime_control_state["validation_history"]["latest_plan_evaluation"] == (
        "mixed"
    )
    assert "mixed_validation" in runtime_control_state["risk_flags"]
    connector_contract = json.loads(
        (artifacts.out_dir / "connector_contract.json").read_text(encoding="utf-8")
    )
    assert connector_contract["status"] == "hold"
    assert connector_contract["current_state"]["allowed_next_action"] == (
        "collect_followup_validation"
    )
    assert connector_contract["wrapper_behavior"]["mode"] == "evidence-hold"
    assert connector_contract["wrapper_behavior"]["promotion_allowed"] is False
    status_after_validation = read_live_connector_status(artifacts.out_dir)
    assert status_after_validation["validation_history_status"] == "mixed"
    assert status_after_validation["runtime_control_state_status"] == "hold"
    assert status_after_validation["runtime_control_state"]["allowed_next_action"] == (
        "collect_followup_validation"
    )
    assert status_after_validation["runtime_control_state"][
        "validation_applies_to_current_plan"
    ] is True
    assert status_after_validation["connector_contract_status"] == "hold"
    assert status_after_validation["connector_contract"]["primary_action"] == (
        "collect_followup_validation"
    )
    assert status_after_validation["latest_validation"]["plan_evaluation_status"] == (
        "mixed"
    )
    assert status_after_validation["latest_validation"]["validation_count"] == 1
    assert live_summary["connect_run"] == "<redacted-live-connect-run>"
    assert live_summary["validation_evidence"] == "<redacted-validation-evidence>"
    assert live_summary["validation_metrics"]["predicted_observation"]["label"] == (
        "agent-locality-lease@250ms"
    )
    assert live_summary["prediction"]["context_phase_signals"]["phase_count"] == 2
    assert (
        live_summary["prediction"]["context_phase_signals"][
            "cache_hot_followup_prefix_tokens"
        ]
        == 9000
    )
    deltas = {
        item["baseline_label"]: item
        for item in live_summary["validation_metrics"]["baseline_deltas"]
    }
    assert deltas["round-robin"]["locality_hit_ratio_delta"] == 0.25
    assert deltas["round-robin"]["warm_ttft_p50_ms_delta"] == -9.7
    assert deltas["session-affinity"]["worker_distribution_imbalance_delta"] == -8
    assert (
        tmp_path / "connect-ledger" / "connect_check" / "live_connect_check.json"
    ).exists()
    assert (
        tmp_path / "connect-ledger" / "live_connect_validation_summary.md"
    ).exists()
    summary_md = (
        tmp_path / "connect-ledger" / "live_connect_validation_summary.md"
    ).read_text(encoding="utf-8")
    assert (
        "| round-robin | 0.250 | -9.700 | -17.800 | 16.300 | n/a | n/a | -11 | 0 |"
    ) in summary_md
    assert "## Experiment Plan" in summary_md
    assert "## Plan Evaluation" in summary_md
    assert "Prediction Context Phase Signals" in summary_md
    assert "Provider: `modal`" in summary_md
    assert "Locality Live Window History" in (
        artifacts.out_dir / "window_history_summary.md"
    ).read_text(encoding="utf-8")

    archive_path = tmp_path / "locality-live-validation-packet.zip"
    archived = CliRunner().invoke(
        app,
        [
            "connect-archive",
            "--run",
            str(artifacts.out_dir),
            "--validation-dir",
            str(tmp_path / "connect-ledger"),
            "--out",
            str(archive_path),
        ],
    )
    assert archived.exit_code == 0, archived.output
    assert "Locality Connect Validation Archive" in archived.output
    assert archive_path.exists()
    with zipfile.ZipFile(archive_path) as zipped:
        names = set(zipped.namelist())
        assert {
            "manifest.json",
            "connect/live_window_report.json",
            "connect/current_recommendation.json",
            "connect/experiment_plan.json",
            "connect/runtime_control_state.json",
            "connect/connector_contract.json",
            "connect/validation_handoff.json",
            "connect/validation_history_summary.json",
            "connect/current_window/agent_trace.jsonl",
            "connect/autolocality/best_policy.json",
            "validation/connect_check/live_connect_check.json",
            "validation/trace_check/agent_trace_check.json",
            "validation/policy_validation_ledger.json",
            "validation/live_connect_validation_summary.json",
        }.issubset(names)
        assert "connect/packet/request_dump.jsonl" not in names
        manifest = json.loads(zipped.read("manifest.json").decode("utf-8"))
    assert manifest["schema"] == LIVE_CONNECT_VALIDATION_PACKET_MANIFEST_SCHEMA
    assert manifest["status"] == "confirmed"
    assert manifest["verdict"] == "confirmed"
    assert manifest["connect_check_status"] == "pass"
    assert manifest["trace_check_status"] == "pass"
    assert manifest["connect_run"] == "<redacted-live-connect-run>"
    assert manifest["validation_dir"] == "<redacted-live-validation-dir>"
    assert manifest["provider_context"]["provider_label"] == "modal"
    assert manifest["provider_context"]["accelerator_label"] == "h100"
    assert manifest["experiment_plan"]["status"] == "ready"
    assert manifest["experiment_plan"]["candidate"]["replay_policy"] == (
        "agent-locality-lease"
    )
    assert manifest["plan_evaluation"]["status"] == "mixed"
    assert manifest["planned_refinement"] == {}
    assert manifest["observed_winner"]["label"] == "agent-locality-lease@250ms"
    assert manifest["selected_validation_subject"]["label"] == (
        "agent-locality-lease@250ms"
    )
    assert manifest["privacy"]["stored_prompt_text"] is False
    assert manifest["artifact_count"] == len(manifest["artifacts"])
    assert all("C:\\Users\\" not in artifact["path"] for artifact in manifest["artifacts"])

    archive_check_dir = tmp_path / "archive-check"
    archive_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(archive_path),
            "--out",
            str(archive_check_dir),
            "--strict",
        ],
    )
    assert archive_checked.exit_code == 0, archive_checked.output
    archive_check = json.loads(
        (archive_check_dir / "live_connect_archive_check.json").read_text(
            encoding="utf-8"
        )
    )
    assert archive_check["schema"] == LIVE_CONNECT_VALIDATION_ARCHIVE_CHECK_SCHEMA
    assert archive_check["status"] == "pass"
    passed_archive_checks = {
        check["name"] for check in archive_check["checks"] if check["status"] == "pass"
    }
    assert "manifest_integrity" in passed_archive_checks
    assert "privacy_scan" in passed_archive_checks
    assert "payload_consistency" in passed_archive_checks
    assert "validator_replay" in passed_archive_checks

    stale_history_archive = tmp_path / "stale-history-packet.zip"
    with zipfile.ZipFile(archive_path) as source:
        payloads = {info.filename: source.read(info.filename) for info in source.infolist()}
    history_member = "connect/window_history_summary.json"
    history_payload = json.loads(payloads[history_member].decode("utf-8"))
    history_payload["window_count"] = 999
    payloads[history_member] = json.dumps(history_payload, indent=2).encode("utf-8")
    stale_manifest = json.loads(payloads["manifest.json"].decode("utf-8"))
    for artifact in stale_manifest["artifacts"]:
        if artifact["path"] == history_member:
            artifact["size_bytes"] = len(payloads[history_member])
            artifact["sha256"] = hashlib.sha256(payloads[history_member]).hexdigest()
            break
    payloads["manifest.json"] = json.dumps(
        stale_manifest,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    with zipfile.ZipFile(stale_history_archive, "w") as target:
        for name, payload in payloads.items():
            target.writestr(name, payload)
    stale_history_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(stale_history_archive),
            "--out",
            str(tmp_path / "stale-history-archive-check"),
            "--strict",
        ],
    )
    assert stale_history_checked.exit_code == 2, stale_history_checked.output
    stale_history_check = json.loads(
        (
            tmp_path
            / "stale-history-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    stale_history_failed = {
        check["name"]
        for check in stale_history_check["checks"]
        if check["status"] == "fail"
    }
    assert "validator_replay" in stale_history_failed

    tampered_archive = tmp_path / "tampered-phase-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "validation/live_connect_validation_summary.json":
                summary_payload = json.loads(payload.decode("utf-8"))
                summary_payload["prediction"]["context_phase_signals"][
                    "phase_shift_count"
                ] = 999
                payload = json.dumps(summary_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_archive),
            "--out",
            str(tmp_path / "tampered-archive-check"),
            "--strict",
        ],
    )
    assert tampered_checked.exit_code == 2, tampered_checked.output
    tampered_check = json.loads(
        (
            tmp_path
            / "tampered-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_archive_checks = {
        check["name"] for check in tampered_check["checks"] if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_archive_checks

    tampered_control_archive = tmp_path / "tampered-control-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_control_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "connect/current_recommendation.json":
                recommendation_payload = json.loads(payload.decode("utf-8"))
                recommendation_payload["connector_control"][
                    "runtime_mutation_allowed"
                ] = True
                payload = json.dumps(recommendation_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_control_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_control_archive),
            "--out",
            str(tmp_path / "tampered-control-archive-check"),
            "--strict",
        ],
    )
    assert tampered_control_checked.exit_code == 2, tampered_control_checked.output
    tampered_control_check = json.loads(
        (
            tmp_path
            / "tampered-control-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_control_archive_checks = {
        check["name"]
        for check in tampered_control_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_control_archive_checks

    tampered_evaluation_archive = tmp_path / "tampered-evaluation-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_evaluation_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "validation/live_connect_validation_summary.json":
                summary_payload = json.loads(payload.decode("utf-8"))
                summary_payload["plan_evaluation"]["status"] = "pass"
                payload = json.dumps(summary_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_evaluation_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_evaluation_archive),
            "--out",
            str(tmp_path / "tampered-evaluation-archive-check"),
            "--strict",
        ],
    )
    assert tampered_evaluation_checked.exit_code == 2, tampered_evaluation_checked.output
    tampered_evaluation_check = json.loads(
        (
            tmp_path
            / "tampered-evaluation-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_evaluation_archive_checks = {
        check["name"]
        for check in tampered_evaluation_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_evaluation_archive_checks

    tampered_selected_archive = tmp_path / "tampered-selected-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_selected_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "validation/live_connect_validation_summary.json":
                summary_payload = json.loads(payload.decode("utf-8"))
                summary_payload["validation_metrics"]["selected_observation"][
                    "label"
                ] = "round-robin"
                payload = json.dumps(summary_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_selected_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_selected_archive),
            "--out",
            str(tmp_path / "tampered-selected-archive-check"),
            "--strict",
        ],
    )
    assert tampered_selected_checked.exit_code == 2, tampered_selected_checked.output
    tampered_selected_check = json.loads(
        (
            tmp_path
            / "tampered-selected-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_selected_archive_checks = {
        check["name"]
        for check in tampered_selected_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_selected_archive_checks

    tampered_manifest_archive = tmp_path / "tampered-manifest-selected-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_manifest_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "manifest.json":
                manifest_payload = json.loads(payload.decode("utf-8"))
                manifest_payload["selected_validation_subject"]["label"] = "round-robin"
                payload = json.dumps(manifest_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_manifest_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_manifest_archive),
            "--out",
            str(tmp_path / "tampered-manifest-archive-check"),
            "--strict",
        ],
    )
    assert tampered_manifest_checked.exit_code == 2, tampered_manifest_checked.output
    tampered_manifest_check = json.loads(
        (
            tmp_path
            / "tampered-manifest-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_manifest_archive_checks = {
        check["name"]
        for check in tampered_manifest_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_manifest_archive_checks

    tampered_plan_archive = tmp_path / "tampered-plan-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_plan_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "connect/experiment_plan.json":
                plan_payload = json.loads(payload.decode("utf-8"))
                plan_payload["status"] = "blocked"
                payload = json.dumps(plan_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_plan_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_plan_archive),
            "--out",
            str(tmp_path / "tampered-plan-archive-check"),
            "--strict",
        ],
    )
    assert tampered_plan_checked.exit_code == 2, tampered_plan_checked.output
    tampered_plan_check = json.loads(
        (
            tmp_path
            / "tampered-plan-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_plan_archive_checks = {
        check["name"]
        for check in tampered_plan_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_plan_archive_checks

    tampered_provider_archive = tmp_path / "tampered-provider-packet.zip"
    with zipfile.ZipFile(archive_path) as source, zipfile.ZipFile(
        tampered_provider_archive,
        "w",
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "connect/validation_handoff.json":
                handoff_payload = json.loads(payload.decode("utf-8"))
                handoff_payload["provider_context"]["provider_label"] = "local"
                payload = json.dumps(handoff_payload, indent=2).encode("utf-8")
            target.writestr(info, payload)
    tampered_provider_checked = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(tampered_provider_archive),
            "--out",
            str(tmp_path / "tampered-provider-archive-check"),
            "--strict",
        ],
    )
    assert tampered_provider_checked.exit_code == 2, tampered_provider_checked.output
    tampered_provider_check = json.loads(
        (
            tmp_path
            / "tampered-provider-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    failed_provider_archive_checks = {
        check["name"]
        for check in tampered_provider_check["checks"]
        if check["status"] == "fail"
    }
    assert "payload_consistency" in failed_provider_archive_checks


def test_live_connect_adds_resume_aware_validation_arm_for_pause_trace(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "pause_resume_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(0, 1000, 1600),
    )

    pause_resume = artifacts.recommendation["pause_resume_validation"]
    assert pause_resume["status"] == "resume-aware-candidate"
    assert pause_resume["include_in_live_plan"] is True
    assert pause_resume["candidate"]["replay_policy"] == "resume-aware-locality-lease"

    trial_policies = {arm["replay_policy"] for arm in artifacts.experiment_plan["trial_arms"]}
    assert trial_policies >= {
        "round-robin",
        "session-affinity",
        "agent-locality-lease",
        "resume-aware-locality-lease",
    }
    primary_metrics = {
        metric["name"]
        for metric in artifacts.experiment_plan["success_metrics"]
        if metric["primary"] is True
    }
    assert primary_metrics >= {
        "resume_warm_prefix_tokens_delta",
        "resume_cold_prefix_recompute_tokens_delta",
    }
    assert artifacts.experiment_plan["pause_resume_validation"][
        "include_in_live_plan"
    ] is True

    live_probe = artifacts.validation_handoff["live_probe"]
    assert live_probe["recommended_policy_set"] == [
        "round-robin",
        "session-affinity",
        "agent-locality-lease",
        "resume-aware-locality-lease",
    ]
    collect_commands = artifacts.validation_handoff["commands"]["collect"]
    assert [command["policy"] for command in collect_commands] == [
        "round-robin",
        "session-affinity",
        "agent-locality-lease",
        "resume-aware-locality-lease",
    ]
    assert "--policy resume-aware-locality-lease" in collect_commands[-1]["command"]
    assert (
        artifacts.out_dir / "autolocality" / "pause_resume_lab" / "pause_resume_lab.json"
    ).exists()

    candidate = artifacts.experiment_plan["candidate"]
    resume_candidate = pause_resume["candidate"]
    ordinary_lease_arm = next(
        arm
        for arm in artifacts.experiment_plan["trial_arms"]
        if arm["role"] == "pause-resume-baseline"
    )
    validation_path = tmp_path / "resume-aware-validation.json"
    validation_path.write_text(
        json.dumps(
            {
                "schema": "locality-agent-locality-lease-comparison-v1",
                "summaries": {
                    "round-robin": {
                        "policy": "round-robin",
                        "session_worker_switch_count": 8,
                        "upstream_counts": {"worker-a": 4, "worker-b": 4},
                        "expected_worker_prefix_hit_ratio": 0.45,
                        "warm_ttft_p50_ms": 52.0,
                        "ttft_p95_ms": 110.0,
                        "useful_tokens_per_sec": 80.0,
                        "estimated_cold_prefix_recompute_tokens": 14000,
                        "estimated_worker_prefix_cache_value_tokens": 3000,
                    },
                    "session-affinity": {
                        "policy": "session-affinity",
                        "session_worker_switch_count": 0,
                        "upstream_counts": {"worker-a": 7, "worker-b": 1},
                        "expected_worker_prefix_hit_ratio": 0.72,
                        "warm_ttft_p50_ms": 44.0,
                        "ttft_p95_ms": 96.0,
                        "useful_tokens_per_sec": 93.0,
                        "estimated_cold_prefix_recompute_tokens": 9000,
                        "estimated_worker_prefix_cache_value_tokens": 7000,
                    },
                    "agent-locality-lease": {
                        "policy": "agent-locality-lease",
                        "lease_ms": ordinary_lease_arm["lease_ms"],
                        "agent_locality_min_prefix_tokens": ordinary_lease_arm[
                            "min_prefix_tokens"
                        ],
                        "session_worker_switch_count": 2,
                        "upstream_counts": {"worker-a": 5, "worker-b": 3},
                        "expected_worker_prefix_hit_ratio": 0.68,
                        "warm_ttft_p50_ms": 43.0,
                        "ttft_p95_ms": 91.0,
                        "useful_tokens_per_sec": 101.0,
                        "estimated_cold_prefix_recompute_tokens": 11000,
                        "estimated_worker_prefix_cache_value_tokens": 6200,
                    },
                    "resume-aware-locality-lease": {
                        "policy": "resume-aware-locality-lease",
                        "lease_ms": resume_candidate["lease_ms"],
                        "agent_locality_min_prefix_tokens": resume_candidate[
                            "min_prefix_tokens"
                        ],
                        "session_worker_switch_count": 1,
                        "upstream_counts": {"worker-a": 4, "worker-b": 4},
                        "expected_worker_prefix_hit_ratio": 0.9,
                        "warm_ttft_p50_ms": 34.0,
                        "ttft_p95_ms": 72.0,
                        "useful_tokens_per_sec": 124.0,
                        "estimated_cold_prefix_recompute_tokens": 5000,
                        "estimated_worker_prefix_cache_value_tokens": 11500,
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    validation_out = tmp_path / "resume-aware-ledger"
    validated = CliRunner().invoke(
        app,
        [
            "connect-validate",
            "--run",
            str(artifacts.out_dir),
            "--validation",
            str(validation_path),
            "--out",
            str(validation_out),
            "--allow-unstable",
        ],
    )

    assert validated.exit_code == 0, validated.output
    assert "Verdict: confirmed_refinement" in validated.output
    live_summary = json.loads(
        (validation_out / "live_connect_validation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert live_summary["status"] == "confirmed_refinement"
    assert live_summary["planned_refinement"]["label"] == resume_candidate["label"]
    assert live_summary["observed_winner"]["label"] == resume_candidate["label"]
    assert live_summary["validation_metrics"]["delta_direction"] == (
        "selected_minus_baseline"
    )
    assert live_summary["validation_metrics"]["selected_observation"]["label"] == (
        resume_candidate["label"]
    )
    assert live_summary["plan_evaluation"]["status"] == "pass"
    assert live_summary["plan_evaluation"]["ledger_verdict"] == (
        "confirmed_refinement"
    )
    assert live_summary["plan_evaluation"]["passed_comparison_count"] == 12
    assert live_summary["plan_evaluation"]["failed_comparison_count"] == 0
    assert live_summary["plan_evaluation"]["unknown_comparison_count"] == 0
    markdown = (validation_out / "live_connect_validation_summary.md").read_text(
        encoding="utf-8"
    )
    assert "Planned refinement: `" + resume_candidate["label"] + "`" in markdown
    assert "Direction: `selected_minus_baseline`." in markdown

    validation_history = json.loads(
        (artifacts.out_dir / "validation_history_summary.json").read_text(
            encoding="utf-8"
        )
    )
    latest = validation_history["latest_validation"]
    assert validation_history["status"] == "validated"
    assert latest["verdict"] == "confirmed_refinement"
    assert latest["candidate_replay_policy"] == candidate["replay_policy"]
    assert latest["planned_refinement_replay_policy"] == (
        "resume-aware-locality-lease"
    )
    assert latest["selected_replay_policy"] == "resume-aware-locality-lease"
    assert latest["selected_label"] == resume_candidate["label"]
    runtime_control_state = json.loads(
        (artifacts.out_dir / "runtime_control_state.json").read_text(encoding="utf-8")
    )
    assert runtime_control_state["state"] == "validated"
    assert runtime_control_state["candidate"]["replay_policy"] == (
        "resume-aware-locality-lease"
    )
    assert runtime_control_state["plan_candidate"]["replay_policy"] == (
        candidate["replay_policy"]
    )
    assert runtime_control_state["selected_candidate"]["label"] == (
        resume_candidate["label"]
    )
    status_after_validation = read_live_connector_status(artifacts.out_dir)
    assert status_after_validation["latest_validation"]["selected_replay_policy"] == (
        "resume-aware-locality-lease"
    )
    assert status_after_validation["runtime_control_state"]["candidate"][
        "replay_policy"
    ] == "resume-aware-locality-lease"
    assert status_after_validation["runtime_control_state"]["selected_candidate"][
        "label"
    ] == resume_candidate["label"]

    archive_path = tmp_path / "resume-aware-validation-packet.zip"
    archived = CliRunner().invoke(
        app,
        [
            "connect-archive",
            "--run",
            str(artifacts.out_dir),
            "--validation-dir",
            str(validation_out),
            "--out",
            str(archive_path),
            "--allow-warnings",
        ],
    )
    assert archived.exit_code == 0, archived.output
    with zipfile.ZipFile(archive_path) as zipped:
        manifest = json.loads(zipped.read("manifest.json").decode("utf-8"))
    assert manifest["status"] == "confirmed_refinement"
    assert manifest["verdict"] == "confirmed_refinement"
    assert manifest["experiment_plan"]["candidate"]["replay_policy"] == (
        candidate["replay_policy"]
    )
    assert manifest["planned_refinement"]["label"] == resume_candidate["label"]
    assert manifest["observed_winner"]["label"] == resume_candidate["label"]
    assert manifest["selected_validation_subject"]["label"] == resume_candidate["label"]
    assert manifest["plan_evaluation"]["status"] == "pass"

    checked_archive = CliRunner().invoke(
        app,
        [
            "connect-archive-check",
            "--archive",
            str(archive_path),
            "--out",
            str(tmp_path / "resume-aware-archive-check"),
        ],
    )
    assert checked_archive.exit_code == 0, checked_archive.output
    archive_check = json.loads(
        (
            tmp_path
            / "resume-aware-archive-check"
            / "live_connect_archive_check.json"
        ).read_text(encoding="utf-8")
    )
    assert archive_check["status"] in {"pass", "warn"}
    assert "payload_consistency" in {
        check["name"] for check in archive_check["checks"] if check["status"] != "fail"
    }


def test_live_connect_collecting_before_minimum_requests(tmp_path: Path) -> None:
    trace_dir = tmp_path / "packet"

    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=4,
    )

    assert artifacts.report["status"] == "collecting"
    assert artifacts.report["summary"]["request_count"] == 0
    assert artifacts.report["validation_readiness"]["required_status"] == "warn"
    assert artifacts.report["validation_readiness"]["claim_readiness"] == "smoke-only"
    minimum_request_check = next(
        check
        for check in artifacts.report["validation_readiness"]["checks"]
        if check["name"] == "minimum_request_count"
    )
    assert minimum_request_check["status"] == "warn"
    assert artifacts.recommendation["status"] == "collecting"
    assert artifacts.recommendation["policy"] is None
    assert artifacts.recommendation["optimization_hypothesis"]["status"] == "unavailable"
    assert artifacts.recommendation["connector_control"]["allowed_next_action"] == (
        "continue_observing"
    )
    assert artifacts.recommendation["connector_control"]["runtime_mutation_allowed"] is False
    assert artifacts.experiment_plan["status"] == "collecting"
    assert artifacts.experiment_plan["candidate"] is None
    assert artifacts.experiment_plan["blockers"][0]["name"] == "recommendation_ready"
    assert artifacts.recommendation["experiment_plan"] == artifacts.experiment_plan
    assert artifacts.recommendation["validation_readiness"]["claim_readiness"] == (
        "smoke-only"
    )
    assert artifacts.validation_handoff["status"] == "collecting"
    assert artifacts.validation_handoff["commands"] == {}
    assert artifacts.validation_handoff["blockers"][0]["name"] == "recommendation_ready"
    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])
    assert checked.exit_code == 0, checked.output
    assert "Status: warn" in checked.output
    strict_checked = CliRunner().invoke(
        app,
        ["connect-check", "--run", str(artifacts.out_dir), "--strict"],
    )
    assert strict_checked.exit_code == 2, strict_checked.output
    validation_fixture = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    validated = CliRunner().invoke(
        app,
        [
            "connect-validate",
            "--run",
            str(artifacts.out_dir),
            "--validation",
            str(validation_fixture),
        ],
    )
    assert validated.exit_code == 2, validated.output
    assert "not validation-stable" in validated.output
    assert not (artifacts.out_dir / "autolocality" / "best_policy.json").exists()


def test_live_connect_check_fails_raw_text_artifact(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
    )
    handoff_path = artifacts.out_dir / "validation_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    handoff["prompt"] = "raw private text"
    handoff_path.write_text(json.dumps(handoff, indent=2), encoding="utf-8")

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "raw_text_and_secret_absent" in failed_names


def test_live_connect_check_fails_mutating_recommendation_control(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
    )
    recommendation_path = artifacts.out_dir / "current_recommendation.json"
    recommendation = json.loads(recommendation_path.read_text(encoding="utf-8"))
    recommendation["connector_control"]["runtime_mutation_allowed"] = True
    recommendation_path.write_text(
        json.dumps(recommendation, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "connector_control_boundary" in failed_names


def test_live_connect_check_fails_connector_contract_candidate_mismatch(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
    )
    contract_path = artifacts.out_dir / "connector_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["current_state"]["plan_candidate"] = {
        "label": "round-robin",
        "replay_policy": "round-robin",
    }
    contract["current_state"]["selected_candidate"] = {
        "label": "resume-aware-locality-lease@250ms/min_prefix=0",
        "replay_policy": "resume-aware-locality-lease",
        "lease_ms": 250,
        "min_prefix_tokens": 0,
    }
    contract_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "connector_control_boundary" in failed_names
    boundary_check = next(
        check
        for check in connect_check["checks"]
        if check["name"] == "connector_control_boundary"
    )
    assert "connector_contract.plan_candidate_mismatch" in boundary_check["evidence"]
    assert "connector_contract.selected_candidate_mismatch" in boundary_check["evidence"]


def test_live_connect_check_fails_experiment_plan_mismatch(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        provider_context={"provider_label": "modal"},
    )
    plan_path = artifacts.out_dir / "experiment_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["status"] = "blocked"
    plan_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "experiment_plan_boundary" in failed_names


def test_live_connect_check_fails_provider_context_mismatch(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        provider_context={
            "provider_label": "modal",
            "accelerator_label": "h100",
            "deployment_label": "unit-connect",
        },
    )
    handoff_path = artifacts.out_dir / "validation_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    handoff["provider_context"]["provider_label"] = "local"
    handoff_path.write_text(
        json.dumps(handoff, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "provider_context_consistency" in failed_names


def test_live_connect_check_fails_local_path_provider_context(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        provider_context={"provider_label": "modal"},
    )
    live_report_path = artifacts.out_dir / "live_window_report.json"
    live_report = json.loads(live_report_path.read_text(encoding="utf-8"))
    live_report["provider_context"]["deployment_label"] = (
        r"C:\Users\Alice\private-project"
    )
    live_report_path.write_text(
        json.dumps(live_report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["connect-check", "--run", str(artifacts.out_dir)])

    assert checked.exit_code == 2, checked.output
    connect_check = json.loads(
        (artifacts.out_dir / "live_connect_check.json").read_text(encoding="utf-8")
    )
    failed_names = {
        check["name"] for check in connect_check["checks"] if check["status"] == "fail"
    }
    assert "raw_text_and_secret_absent" in failed_names


def test_live_connector_exposes_read_only_status_endpoints(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    out_dir = tmp_path / "connect"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=out_dir,
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
        provider_context={
            "provider_label": "local",
            "accelerator_label": "test-gpu",
        },
    )
    (out_dir / "validation_history_summary.json").write_text(
        json.dumps(
            {
                "schema": LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA,
                "status": "mixed",
                "validation_count": 1,
                "latest_validation": {
                    "verdict": "confirmed",
                    "plan_id": "locality-live-policy-comparison:unit",
                    "plan_evaluation_status": "mixed",
                    "candidate_replay_policy": "agent-locality-lease",
                    "observed_winner_label": "agent-locality-lease@250ms",
                    "passed_comparison_count": 3,
                    "tied_comparison_count": 1,
                    "failed_comparison_count": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    control_state_path = out_dir / "runtime_control_state.json"
    control_state = json.loads(control_state_path.read_text(encoding="utf-8"))
    control_state["state"] = "hold"
    control_state["allowed_next_action"] = "collect_followup_validation"
    control_state["validation_history"] = {
        "status": "mixed",
        "validation_count": 1,
        "applies_to_current_plan": True,
        "latest_plan_evaluation": "mixed",
        "latest_verdict": "confirmed",
        "observed_winner_label": "agent-locality-lease@250ms",
        "passed_comparison_count": 3,
        "tied_comparison_count": 1,
        "failed_comparison_count": 0,
    }
    control_state["risk_flags"] = ["mixed_validation", "promotion_blocked"]
    control_state_path.write_text(
        json.dumps(control_state, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    connector_contract_path = out_dir / "connector_contract.json"
    connector_contract = json.loads(connector_contract_path.read_text(encoding="utf-8"))
    connector_contract["status"] = "hold"
    connector_contract["current_state"] = {
        **connector_contract["current_state"],
        "state": "hold",
        "allowed_next_action": "collect_followup_validation",
        "risk_flags": ["mixed_validation", "promotion_blocked"],
        "validation_history": control_state["validation_history"],
    }
    connector_contract["wrapper_behavior"] = {
        **connector_contract["wrapper_behavior"],
        "mode": "evidence-hold",
        "primary_action": "collect_followup_validation",
        "allowed_next_action": "collect_followup_validation",
        "traffic_posture": "do_not_promote_candidate",
        "promotion_allowed": False,
    }
    connector_contract_path.write_text(
        json.dumps(connector_contract, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    config = GatewayConfig(
        upstream_base_url="http://127.0.0.1:1/v1",
        trace_dir=trace_dir,
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        build_live_connector_handler(
            state=GatewayState(config=config),
            out_dir=out_dir,
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status = get_json(server.server_port, "/locality/status")
        recommendation = get_json(server.server_port, "/locality/recommendation")
        experiment_plan = get_json(server.server_port, "/locality/experiment-plan")
        runtime_control_state = get_json(server.server_port, "/locality/control-state")
        connector_contract = get_json(server.server_port, "/locality/connector-contract")
        live_window = get_json(server.server_port, "/locality/live-window")
        history_summary = get_json(server.server_port, "/locality/history-summary")
        validation_history = get_json(server.server_port, "/locality/validation-history")
        validation_handoff = get_json(server.server_port, "/locality/validation-handoff")
        health = get_json(server.server_port, "/health")

        assert status["schema"] == LIVE_CONNECTOR_STATUS_SCHEMA
        assert status["status"] == "ready"
        assert status["validation_readiness_status"] == "pass"
        assert status["claim_readiness"] == "validation-ready"
        assert status["provider_context"]["provider_label"] == "local"
        assert status["provider_context"]["accelerator_label"] == "test-gpu"
        assert status["validation_handoff_status"] == "ready"
        assert status["validation_handoff_stability_status"] == "warming"
        assert status["stable_enough_for_claim"] is False
        assert status["endpoints"]["recommendation"] == "/locality/recommendation"
        assert status["endpoints"]["experiment_plan"] == "/locality/experiment-plan"
        assert status["endpoints"]["control_state"] == "/locality/control-state"
        assert status["endpoints"]["connector_contract"] == (
            "/locality/connector-contract"
        )
        assert status["endpoints"]["history_summary"] == "/locality/history-summary"
        assert status["endpoints"]["validation_history"] == "/locality/validation-history"
        assert status["endpoints"]["validation_handoff"] == "/locality/validation-handoff"
        assert status["artifacts"]["window_history_tsv"] == "window_history.tsv"
        assert status["artifacts"]["validation_handoff_json"] == "validation_handoff.json"
        assert status["artifacts"]["experiment_plan_json"] == "experiment_plan.json"
        assert status["artifacts"]["runtime_control_state_json"] == (
            "runtime_control_state.json"
        )
        assert status["artifacts"]["connector_contract_json"] == (
            "connector_contract.json"
        )
        assert status["artifacts"]["window_history_summary_json"] == (
            "window_history_summary.json"
        )
        assert status["artifacts"]["validation_history_summary_json"] == (
            "validation_history_summary.json"
        )
        assert status["dry_run_only"] is True
        assert status["optimization_hypothesis"]["status"] == "present"
        assert status["optimization_hypothesis"]["primary_signals"][
            "cache_hot_followup_prefix_tokens"
        ] == 9000
        assert status["experiment_plan_status"] == "ready"
        assert status["experiment_plan"]["candidate"]["replay_policy"] == (
            "agent-locality-lease"
        )
        assert status["experiment_plan"]["trial_arm_count"] == 3
        assert "warm_ttft_p50_ms_delta" in status["experiment_plan"]["success_metrics"]
        assert status["validation_history_status"] == "mixed"
        assert status["runtime_control_state_status"] == "hold"
        assert status["runtime_control_state"]["allowed_next_action"] == (
            "collect_followup_validation"
        )
        assert status["runtime_control_state"]["validation_history_status"] == "mixed"
        assert status["runtime_control_state"][
            "validation_applies_to_current_plan"
        ] is True
        assert status["connector_contract_status"] == "hold"
        assert status["connector_contract"]["primary_action"] == (
            "collect_followup_validation"
        )
        assert status["latest_validation"]["plan_evaluation_status"] == "mixed"
        assert status["latest_validation"]["validation_count"] == 1
        assert status["connector_control"]["runtime_mutation_allowed"] is False
        assert status["connector_control"]["allowed_next_action"] == (
            "collect_controlled_validation"
        )
        assert recommendation["schema"] == CURRENT_RECOMMENDATION_SCHEMA
        assert recommendation["status"] == "ready"
        assert experiment_plan["schema"] == LIVE_EXPERIMENT_PLAN_SCHEMA
        assert experiment_plan["status"] == "ready"
        assert runtime_control_state["schema"] == LIVE_RUNTIME_CONTROL_STATE_SCHEMA
        assert runtime_control_state["state"] == "hold"
        assert runtime_control_state["allowed_next_action"] == (
            "collect_followup_validation"
        )
        assert connector_contract["schema"] == LIVE_CONNECTOR_CONTRACT_SCHEMA
        assert connector_contract["status"] == "hold"
        assert connector_contract["wrapper_behavior"]["mode"] == "evidence-hold"
        assert recommendation["validation_readiness"]["claim_readiness"] == (
            "validation-ready"
        )
        assert live_window["schema"] == LIVE_WINDOW_REPORT_SCHEMA
        assert live_window["status"] == "ready"
        assert live_window["validation_readiness"]["required_status"] == "pass"
        assert history_summary["schema"] == "locality-live-window-history-summary-v1"
        assert history_summary["window_count"] == 1
        assert validation_history["schema"] == LIVE_VALIDATION_HISTORY_SUMMARY_SCHEMA
        assert validation_history["status"] == "mixed"
        assert validation_handoff["schema"] == LIVE_VALIDATION_HANDOFF_SCHEMA
        assert validation_handoff["status"] == "ready"
        assert health["status"] == "ok"
        poll_dir = tmp_path / "connector-poll"
        polled = CliRunner().invoke(
            app,
            [
                "connect-poll",
                "--connector",
                f"http://127.0.0.1:{server.server_port}",
                "--out",
                str(poll_dir),
                "--watch",
                "--interval-sec",
                "0.01",
                "--max-samples",
                "2",
            ],
        )
        assert polled.exit_code == 0, polled.output
        assert "Locality Connector Poll" in polled.output
        assert "Samples" in polled.output
        poll_snapshot = json.loads(
            (poll_dir / "connector_poll_snapshot.json").read_text(encoding="utf-8")
        )
        assert poll_snapshot["schema"] == LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA
        assert poll_snapshot["status"] == "hold"
        assert len(poll_snapshot["decision_fingerprint"]) == 64
        assert poll_snapshot["current_state"]["allowed_next_action"] == (
            "collect_followup_validation"
        )
        assert poll_snapshot["wrapper_behavior"]["primary_action"] == (
            "collect_followup_validation"
        )
        assert poll_snapshot["automation_hint"]["trigger"] == (
            "collect_followup_validation"
        )
        assert poll_snapshot["automation_hint"]["should_launch_validation"] is True
        action_plan = poll_snapshot["automation_hint"]["action_plan"]
        assert action_plan["schema"] == LIVE_CONNECTOR_ACTION_PLAN_SCHEMA
        assert action_plan["action"] == "collect_followup_validation"
        assert action_plan["runtime_mutation_allowed"] is False
        assert action_plan["operator_review_required"] is False
        assert "validation_history_summary.json" in action_plan["required_artifacts"]
        assert any(
            "connect-validate" in command
            for command in action_plan["command_templates"]
        )
        assert all(
            command.startswith("locality ")
            for command in action_plan["command_templates"]
        )
        assert poll_snapshot["provider_context"]["provider_label"] == "local"
        assert poll_snapshot["runtime_mutation_allowed"] is False
        assert "Locality Connector Poll Snapshot" in (
            poll_dir / "connector_poll_snapshot.md"
        ).read_text(encoding="utf-8")
        poll_history = read_jsonl(poll_dir / "connector_poll_history.jsonl")
        assert len(poll_history) == 2
        assert {row["state"] for row in poll_history} == {"hold"}
        assert poll_history[0]["event"] == "sample"
        assert poll_history[0]["decision_changed"] is False
        assert poll_history[0]["automation_trigger"] == "collect_followup_validation"
        assert poll_history[0]["automation_event"] is True
        assert poll_history[0]["action_plan_action"] == "collect_followup_validation"
        assert poll_history[0]["action_plan_command_count"] == 2
        assert poll_history[0]["action_plan_runtime_mutation_allowed"] is False
        assert poll_history[1]["event"] == "sample"
        assert poll_history[1]["decision_changed"] is False
        assert poll_history[1]["automation_trigger"] == "collect_followup_validation"
        assert poll_history[1]["automation_event"] is False
        assert poll_history[0]["decision_fingerprint"] == poll_history[1][
            "decision_fingerprint"
        ]
        poll_summary = json.loads(
            (poll_dir / "connector_poll_summary.json").read_text(encoding="utf-8")
        )
        assert poll_summary["schema"] == LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA
        assert poll_summary["poll_count"] == 2
        assert poll_summary["state_counts"] == {"hold": 2}
        assert poll_summary["decision_change_count"] == 0
        assert poll_summary["automation_event_count"] == 1
        assert poll_summary["latest_automation"]["trigger"] == (
            "collect_followup_validation"
        )
        assert poll_summary["latest_automation"]["action_plan_action"] == (
            "collect_followup_validation"
        )
        assert poll_summary["latest_automation"]["action_plan_command_count"] == 2
        assert poll_summary["latest_automation"][
            "action_plan_runtime_mutation_allowed"
        ] is False
        assert len(poll_summary["latest_poll"]["decision_fingerprint"]) == 64
        assert "Locality Connector Poll History" in (
            poll_dir / "connector_poll_summary.md"
        ).read_text(encoding="utf-8")
        poll_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--strict",
            ],
        )
        assert poll_checked.exit_code == 0, poll_checked.output
        poll_check = json.loads(
            (poll_dir / "connector_poll_check.json").read_text(encoding="utf-8")
        )
        assert poll_check["schema"] == LIVE_CONNECTOR_POLL_CHECK_SCHEMA
        assert poll_check["status"] == "pass"
        assert {
            check["name"] for check in poll_check["checks"] if check["status"] == "pass"
        } >= {
            "poll_artifacts_present",
            "poll_decision_fingerprints",
            "poll_history_consistency",
            "poll_action_plan_boundary",
            "poll_raw_text_and_secret_absent",
        }
        sidecar_dir = tmp_path / "connector-sidecar"
        sidecar = CliRunner().invoke(
            app,
            [
                "connect-sidecar",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(sidecar_dir),
            ],
        )
        assert sidecar.exit_code == 0, sidecar.output
        assert "Locality Connector Sidecar" in sidecar.output
        sidecar_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        assert len(sidecar_events) == 1
        assert sidecar_events[0]["schema"] == LIVE_CONNECTOR_SIDECAR_EVENT_SCHEMA
        assert sidecar_events[0]["status"] == "dry_run_planned"
        assert sidecar_events[0]["mode"] == "dry-run"
        assert sidecar_events[0]["decision_fingerprint"] == poll_snapshot[
            "decision_fingerprint"
        ]
        assert sidecar_events[0]["runtime_mutation_allowed"] is False
        assert sidecar_events[0]["provider_mutation_allowed"] is False
        assert sidecar_events[0]["poll_dir"] == "<redacted-connector-poll-dir>"
        assert all(
            command["command_template"].startswith("locality ")
            for command in sidecar_events[0]["commands"]
        )
        assert any(
            command["status"] == "placeholder_required"
            for command in sidecar_events[0]["commands"]
        )
        sidecar_again = CliRunner().invoke(
            app,
            [
                "connect-sidecar",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(sidecar_dir),
            ],
        )
        assert sidecar_again.exit_code == 0, sidecar_again.output
        sidecar_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        assert len(sidecar_events) == 2
        assert sidecar_events[1]["status"] == "skipped_duplicate"
        assert sidecar_events[1]["decision_fingerprint"] == poll_snapshot[
            "decision_fingerprint"
        ]
        sidecar_summary = json.loads(
            (sidecar_dir / "sidecar_summary.json").read_text(encoding="utf-8")
        )
        assert sidecar_summary["schema"] == LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA
        assert sidecar_summary["status"] == "pass"
        assert sidecar_summary["event_count"] == 2
        assert sidecar_summary["dry_run_planned_count"] == 1
        assert sidecar_summary["duplicate_skip_count"] == 1
        assert sidecar_summary["latest_event"]["status"] == "skipped_duplicate"
        assert sidecar_summary["processed_decision_fingerprints"] == [
            poll_snapshot["decision_fingerprint"]
        ]
        assert "Locality Connector Sidecar" in (
            sidecar_dir / "sidecar_summary.md"
        ).read_text(encoding="utf-8")
        sidecar_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--strict",
            ],
        )
        assert sidecar_checked.exit_code == 0, sidecar_checked.output
        sidecar_check = json.loads(
            (sidecar_dir / "sidecar_check.json").read_text(encoding="utf-8")
        )
        assert sidecar_check["schema"] == LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA
        assert sidecar_check["status"] == "pass"
        assert sidecar_check["sidecar_dir"] == "<redacted-connector-sidecar-dir>"
        assert {
            check["name"]
            for check in sidecar_check["checks"]
            if check["status"] == "pass"
        } >= {
            "sidecar_artifacts_present",
            "sidecar_artifact_schemas",
            "sidecar_summary_consistency",
            "sidecar_event_tsv_consistency",
            "sidecar_control_boundary",
            "sidecar_raw_text_and_secret_absent",
        }
        sidecar_events_tsv = (sidecar_dir / "sidecar_events.tsv").read_text(
            encoding="utf-8"
        )
        (sidecar_dir / "sidecar_events.tsv").write_text(
            sidecar_events_tsv.replace("skipped_duplicate", "stale_duplicate", 1),
            encoding="utf-8",
        )
        tampered_tsv_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "tampered-sidecar-tsv-check"),
                "--strict",
            ],
        )
        assert tampered_tsv_checked.exit_code == 2, tampered_tsv_checked.output
        tampered_tsv_check = json.loads(
            (tmp_path / "tampered-sidecar-tsv-check" / "sidecar_check.json").read_text(
                encoding="utf-8"
            )
        )
        tampered_tsv_failed = {
            check["name"]
            for check in tampered_tsv_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_event_tsv_consistency" in tampered_tsv_failed
        (sidecar_dir / "sidecar_events.tsv").write_text(
            sidecar_events_tsv,
            encoding="utf-8",
        )
        tampered_sidecar_summary = {
            **sidecar_summary,
            "processed_decision_fingerprints": [],
        }
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(tampered_sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tampered_sidecar_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "tampered-sidecar-check"),
                "--strict",
            ],
        )
        assert tampered_sidecar_checked.exit_code == 2, tampered_sidecar_checked.output
        tampered_sidecar_check = json.loads(
            (tmp_path / "tampered-sidecar-check" / "sidecar_check.json").read_text(
                encoding="utf-8"
            )
        )
        tampered_sidecar_failed = {
            check["name"]
            for check in tampered_sidecar_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_summary_consistency" in tampered_sidecar_failed
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        stale_latest_summary = {
            **sidecar_summary,
            "latest_event": {
                **sidecar_summary["latest_event"],
                "command_count": 999,
            },
        }
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(stale_latest_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        stale_latest_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "stale-latest-sidecar-check"),
                "--strict",
            ],
        )
        assert stale_latest_checked.exit_code == 2, stale_latest_checked.output
        stale_latest_check = json.loads(
            (tmp_path / "stale-latest-sidecar-check" / "sidecar_check.json").read_text(
                encoding="utf-8"
            )
        )
        stale_latest_failed = {
            check["name"]
            for check in stale_latest_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_summary_consistency" in stale_latest_failed
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        stale_artifact_summary = {
            **sidecar_summary,
            "artifacts": {
                **sidecar_summary["artifacts"],
                "sidecar_events_jsonl": "stale_sidecar_events.jsonl",
            },
        }
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(stale_artifact_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        stale_artifact_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "stale-artifact-sidecar-check"),
                "--strict",
            ],
        )
        assert stale_artifact_checked.exit_code == 2, stale_artifact_checked.output
        stale_artifact_check = json.loads(
            (
                tmp_path
                / "stale-artifact-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        stale_artifact_failed = {
            check["name"]
            for check in stale_artifact_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_summary_consistency" in stale_artifact_failed
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        privacy_flag_summary = {
            **sidecar_summary,
            "privacy": {
                **sidecar_summary["privacy"],
                "stored_provider_secret": True,
            },
        }
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(privacy_flag_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        privacy_flag_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "privacy-flag-sidecar-check"),
                "--strict",
            ],
        )
        assert privacy_flag_checked.exit_code == 2, privacy_flag_checked.output
        privacy_flag_check = json.loads(
            (tmp_path / "privacy-flag-sidecar-check" / "sidecar_check.json").read_text(
                encoding="utf-8"
            )
        )
        privacy_flag_failed = {
            check["name"]
            for check in privacy_flag_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in privacy_flag_failed
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        original_sidecar_events_text = (
            sidecar_dir / "sidecar_events.jsonl"
        ).read_text(encoding="utf-8")
        unredacted_output_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        unredacted_output_events[0]["commands"][0]["stdout_tail"] = "raw command output"
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in unredacted_output_events
            ),
            encoding="utf-8",
        )
        unredacted_output_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "unredacted-output-sidecar-check"),
                "--strict",
            ],
        )
        assert unredacted_output_checked.exit_code == 2, (
            unredacted_output_checked.output
        )
        unredacted_output_check = json.loads(
            (
                tmp_path
                / "unredacted-output-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        unredacted_output_failures = {
            check["name"]
            for check in unredacted_output_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in unredacted_output_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        malformed_command_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        malformed_command_events[0]["commands"][0] = (
            "locality connect-poll-check --poll-dir reports/example --strict"
        )
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_command_events
            ),
            encoding="utf-8",
        )
        malformed_command_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-command-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_command_checked.exit_code == 2, (
            malformed_command_checked.output
        )
        malformed_command_check = json.loads(
            (
                tmp_path
                / "malformed-command-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_command_failures = {
            check["name"]
            for check in malformed_command_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_command_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        mutating_command_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        mutating_command_events[0]["commands"][0]["provider_mutation_allowed"] = True
        mutating_command_events[0]["commands"][0]["locality_subcommand"] = (
            "connect-sidecar"
        )
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in mutating_command_events
            ),
            encoding="utf-8",
        )
        mutating_command_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "mutating-command-sidecar-check"),
                "--strict",
            ],
        )
        assert mutating_command_checked.exit_code == 2, (
            mutating_command_checked.output
        )
        mutating_command_check = json.loads(
            (
                tmp_path
                / "mutating-command-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        mutating_command_failures = {
            check["name"]
            for check in mutating_command_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in mutating_command_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        stale_command_count_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        stale_command_count_events[0]["command_count"] = True
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in stale_command_count_events
            ),
            encoding="utf-8",
        )
        stale_command_count_summary = {
            **sidecar_summary,
            "latest_event": {
                **sidecar_summary["latest_event"],
                "command_count": True,
            },
        }
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(stale_command_count_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        stale_command_count_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "stale-command-count-sidecar-check"),
                "--strict",
            ],
        )
        assert stale_command_count_checked.exit_code == 2, (
            stale_command_count_checked.output
        )
        stale_command_count_check = json.loads(
            (
                tmp_path
                / "stale-command-count-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        stale_command_count_failures = {
            check["name"]
            for check in stale_command_count_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in stale_command_count_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        (sidecar_dir / "sidecar_summary.json").write_text(
            json.dumps(sidecar_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        malformed_command_status_events = read_jsonl(
            sidecar_dir / "sidecar_events.jsonl"
        )
        malformed_command_status_events[0]["commands"][0]["status"] = (
            "provider_mutation_planned"
        )
        malformed_command_status_events[0]["commands"][0]["reason"] = ""
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_command_status_events
            ),
            encoding="utf-8",
        )
        malformed_command_status_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-command-status-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_command_status_checked.exit_code == 2, (
            malformed_command_status_checked.output
        )
        malformed_command_status_check = json.loads(
            (
                tmp_path
                / "malformed-command-status-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_command_status_failures = {
            check["name"]
            for check in malformed_command_status_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_command_status_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        malformed_execution_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        malformed_execution_events[0]["commands"][0]["status"] = "executed"
        malformed_execution_events[0]["commands"][0]["returncode"] = True
        malformed_execution_events[0]["commands"][0]["stdout_bytes"] = -1
        malformed_execution_events[0]["commands"][0]["stderr_bytes"] = 0
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_execution_events
            ),
            encoding="utf-8",
        )
        malformed_execution_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-execution-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_execution_checked.exit_code == 2, (
            malformed_execution_checked.output
        )
        malformed_execution_check = json.loads(
            (
                tmp_path
                / "malformed-execution-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_execution_failures = {
            check["name"]
            for check in malformed_execution_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_execution_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        malformed_event_status_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        malformed_event_status_events[1]["status"] = "provider_mutation_planned"
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_event_status_events
            ),
            encoding="utf-8",
        )
        malformed_event_status_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-event-status-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_event_status_checked.exit_code == 2, (
            malformed_event_status_checked.output
        )
        malformed_event_status_check = json.loads(
            (
                tmp_path
                / "malformed-event-status-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_event_status_failures = {
            check["name"]
            for check in malformed_event_status_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_event_status_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        stale_event_schema_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        stale_event_schema_events[0]["action_plan_schema"] = (
            "locality-live-connector-action-plan-v0"
        )
        stale_event_schema_events[0]["snapshot_schema"] = (
            "locality-live-window-report-v1"
        )
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in stale_event_schema_events
            ),
            encoding="utf-8",
        )
        stale_event_schema_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "stale-event-schema-sidecar-check"),
                "--strict",
            ],
        )
        assert stale_event_schema_checked.exit_code == 2, (
            stale_event_schema_checked.output
        )
        stale_event_schema_check = json.loads(
            (
                tmp_path
                / "stale-event-schema-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        stale_event_schema_failures = {
            check["name"]
            for check in stale_event_schema_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in stale_event_schema_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        malformed_fingerprint_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        malformed_fingerprint_events[0]["decision_fingerprint"] = "not-a-digest"
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_fingerprint_events
            ),
            encoding="utf-8",
        )
        malformed_fingerprint_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-fingerprint-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_fingerprint_checked.exit_code == 2, (
            malformed_fingerprint_checked.output
        )
        malformed_fingerprint_check = json.loads(
            (
                tmp_path
                / "malformed-fingerprint-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_fingerprint_failures = {
            check["name"]
            for check in malformed_fingerprint_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_fingerprint_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        malformed_timestamp_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        malformed_timestamp_events[1]["generated_at_utc"] = "2026-01-01 00:00:01"
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in malformed_timestamp_events
            ),
            encoding="utf-8",
        )
        malformed_timestamp_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "malformed-timestamp-sidecar-check"),
                "--strict",
            ],
        )
        assert malformed_timestamp_checked.exit_code == 2, (
            malformed_timestamp_checked.output
        )
        malformed_timestamp_check = json.loads(
            (
                tmp_path
                / "malformed-timestamp-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        malformed_timestamp_failures = {
            check["name"]
            for check in malformed_timestamp_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in malformed_timestamp_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        invalid_action_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        invalid_action_events[0]["automation_trigger"] = "promote_candidate"
        invalid_action_events[0]["action_plan_action"] = "promote_candidate"
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in invalid_action_events
            ),
            encoding="utf-8",
        )
        invalid_action_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "invalid-action-sidecar-check"),
                "--strict",
            ],
        )
        assert invalid_action_checked.exit_code == 2, invalid_action_checked.output
        invalid_action_check = json.loads(
            (
                tmp_path
                / "invalid-action-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        invalid_action_failures = {
            check["name"]
            for check in invalid_action_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in invalid_action_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        mismatched_action_events = read_jsonl(sidecar_dir / "sidecar_events.jsonl")
        mismatched_action_events[0]["automation_trigger"] = (
            "collect_followup_validation"
        )
        mismatched_action_events[0]["action_plan_action"] = (
            "collect_controlled_validation"
        )
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            "".join(
                json.dumps(event, sort_keys=True) + "\n"
                for event in mismatched_action_events
            ),
            encoding="utf-8",
        )
        mismatched_action_checked = CliRunner().invoke(
            app,
            [
                "connect-sidecar-check",
                "--sidecar-dir",
                str(sidecar_dir),
                "--out",
                str(tmp_path / "mismatched-action-sidecar-check"),
                "--strict",
            ],
        )
        assert mismatched_action_checked.exit_code == 2, (
            mismatched_action_checked.output
        )
        mismatched_action_check = json.loads(
            (
                tmp_path
                / "mismatched-action-sidecar-check"
                / "sidecar_check.json"
            ).read_text(encoding="utf-8")
        )
        mismatched_action_failures = {
            check["name"]
            for check in mismatched_action_check["checks"]
            if check["status"] == "fail"
        }
        assert "sidecar_control_boundary" in mismatched_action_failures
        (sidecar_dir / "sidecar_events.jsonl").write_text(
            original_sidecar_events_text,
            encoding="utf-8",
        )
        poll_snapshot_path = poll_dir / "connector_poll_snapshot.json"
        restored_poll_snapshot_text = poll_snapshot_path.read_text(encoding="utf-8")
        tampered_poll_snapshot = json.loads(restored_poll_snapshot_text)
        tampered_action_plan = tampered_poll_snapshot["automation_hint"]["action_plan"]
        tampered_action_plan["command_templates"][0] = (
            "locality connect-sidecar --poll-dir reports/example --execute"
        )
        poll_snapshot_path.write_text(
            json.dumps(tampered_poll_snapshot, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        unsafe_action_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(tmp_path / "unsafe-action-poll-check"),
            ],
        )
        assert unsafe_action_checked.exit_code == 2, unsafe_action_checked.output
        unsafe_action_poll_check = json.loads(
            (
                tmp_path
                / "unsafe-action-poll-check"
                / "connector_poll_check.json"
            ).read_text(encoding="utf-8")
        )
        unsafe_action_failures = {
            check["name"]
            for check in unsafe_action_poll_check["checks"]
            if check["status"] == "fail"
        }
        assert "poll_action_plan_boundary" in unsafe_action_failures
        poll_snapshot_path.write_text(restored_poll_snapshot_text, encoding="utf-8")
        provider_mutation_snapshot = json.loads(restored_poll_snapshot_text)
        provider_mutation_plan = provider_mutation_snapshot["automation_hint"][
            "action_plan"
        ]
        provider_mutation_plan["provider_mutation_allowed"] = True
        poll_snapshot_path.write_text(
            json.dumps(provider_mutation_snapshot, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        provider_mutation_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(tmp_path / "provider-mutation-poll-check"),
            ],
        )
        assert provider_mutation_checked.exit_code == 2, provider_mutation_checked.output
        provider_mutation_poll_check = json.loads(
            (
                tmp_path
                / "provider-mutation-poll-check"
                / "connector_poll_check.json"
            ).read_text(encoding="utf-8")
        )
        provider_mutation_failures = {
            check["name"]
            for check in provider_mutation_poll_check["checks"]
            if check["status"] == "fail"
        }
        assert "poll_action_plan_boundary" in provider_mutation_failures
        poll_snapshot_path.write_text(restored_poll_snapshot_text, encoding="utf-8")
        credential_url_snapshot = json.loads(restored_poll_snapshot_text)
        credential_url_plan = credential_url_snapshot["automation_hint"]["action_plan"]
        credential_url_plan["command_templates"][0] = (
            "locality connect-poll --connector http://user:secret@example.invalid"
        )
        poll_snapshot_path.write_text(
            json.dumps(credential_url_snapshot, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        credential_url_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(tmp_path / "credential-url-poll-check"),
            ],
        )
        assert credential_url_checked.exit_code == 2, credential_url_checked.output
        credential_url_poll_check = json.loads(
            (
                tmp_path
                / "credential-url-poll-check"
                / "connector_poll_check.json"
            ).read_text(encoding="utf-8")
        )
        credential_url_failures = {
            check["name"]
            for check in credential_url_poll_check["checks"]
            if check["status"] == "fail"
        }
        assert "poll_action_plan_boundary" in credential_url_failures
        poll_snapshot_path.write_text(restored_poll_snapshot_text, encoding="utf-8")
        selected_tampered_summary = {
            **poll_summary,
            "latest_poll": {
                **poll_summary["latest_poll"],
                "selected_replay_policy": "resume-aware-locality-lease",
            },
        }
        (poll_dir / "connector_poll_summary.json").write_text(
            json.dumps(selected_tampered_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        selected_tampered_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(tmp_path / "selected-tampered-poll-check"),
            ],
        )
        assert selected_tampered_checked.exit_code == 2, selected_tampered_checked.output
        selected_tampered_poll_check = json.loads(
            (
                tmp_path
                / "selected-tampered-poll-check"
                / "connector_poll_check.json"
            ).read_text(encoding="utf-8")
        )
        selected_tampered_failures = {
            check["name"]
            for check in selected_tampered_poll_check["checks"]
            if check["status"] == "fail"
        }
        assert "poll_history_consistency" in selected_tampered_failures

        poll_summary["decision_change_count"] = 9
        (poll_dir / "connector_poll_summary.json").write_text(
            json.dumps(poll_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tampered_poll_checked = CliRunner().invoke(
            app,
            [
                "connect-poll-check",
                "--poll-dir",
                str(poll_dir),
                "--out",
                str(tmp_path / "tampered-poll-check"),
            ],
        )
        assert tampered_poll_checked.exit_code == 2, tampered_poll_checked.output
        tampered_poll_check = json.loads(
            (tmp_path / "tampered-poll-check" / "connector_poll_check.json").read_text(
                encoding="utf-8"
            )
        )
        failed_poll_checks = {
            check["name"]
            for check in tampered_poll_check["checks"]
            if check["status"] == "fail"
        }
        assert "poll_history_consistency" in failed_poll_checks
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_connector_sidecar_execute_redacts_command_output(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="wrote C:\\Users\\Pranay Dinesh\\secret.txt with sk-live-test-token",
            stderr="see /home/locality/private.log",
        )

    monkeypatch.setattr(live_connect_sidecar_module.subprocess, "run", fake_run)

    result = live_connect_sidecar_module._execute_sidecar_command(
        {
            "command_template": (
                "locality connect-poll-check --poll-dir reports/example --strict"
            ),
            "locality_subcommand": "connect-poll-check",
            "status": "ready_to_execute",
            "reason": "test command",
            "provider_mutation_allowed": False,
        }
    )

    result_text = json.dumps(result, sort_keys=True)
    assert result["status"] == "executed"
    assert result["stdout_tail"] == "<redacted-command-output>"
    assert result["stderr_tail"] == "<redacted-command-output>"
    assert result["stdout_bytes"] > 0
    assert result["stderr_bytes"] > 0
    assert "Pranay Dinesh" not in result_text
    assert "sk-live-test-token" not in result_text
    assert "/home/locality" not in result_text


def test_connector_sidecar_blocks_malformed_operator_review_flag() -> None:
    snapshot = {
        "schema": LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "decision_fingerprint": "a" * 64,
        "automation_hint": {
            "trigger": "collect_followup_validation",
        },
    }
    action_plan = {
        "schema": LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
        "action": "collect_followup_validation",
        "runtime_mutation_allowed": False,
        "operator_review_required": "false",
    }

    error = live_connect_sidecar_module._action_plan_boundary_error(
        snapshot,
        action_plan,
        ["locality connect-poll-check --poll-dir reports/example --strict"],
    )

    assert error == (
        "blocked_unsafe_action_plan",
        "operator_review_required must be a boolean",
    )


def test_connector_sidecar_blocks_credential_like_command_url() -> None:
    safety = live_connect_sidecar_module._locality_command_safety(
        "locality connect-poll --connector http://user:secret@example.invalid"
    )

    assert safety == {
        "safe": False,
        "reason": "credential-like URLs are not allowed",
    }


def test_connector_poll_history_records_decision_changes(tmp_path: Path) -> None:
    base_snapshot = {
        "schema": LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "connector_url": "http://127.0.0.1:8088",
        "status": "stabilizing",
        "decision_fingerprint": "a" * 64,
        "current_state": {
            "state": "stabilizing",
            "allowed_next_action": "continue_observing_until_stable",
            "risk_flags": ["history_not_stable"],
            "candidate": {"replay_policy": "agent-locality-lease"},
            "validation_history": {"status": "missing"},
        },
        "wrapper_behavior": {
            "mode": "stabilize-evidence",
            "primary_action": "continue_observing_until_stable",
            "traffic_posture": "observe_only",
            "promotion_allowed": False,
            "rollback_recommended": False,
        },
        "automation_hint": {
            "trigger": "none",
            "should_notify_operator": False,
            "should_launch_validation": False,
            "should_prepare_review": False,
            "should_revert_external_candidate": False,
        },
        "provider_context": {"provider_label": "local"},
        "control_boundary": "test boundary",
    }
    _record_connector_poll_history(out_dir=tmp_path, snapshot=base_snapshot)
    changed_snapshot = {
        **base_snapshot,
        "generated_at_utc": "2026-01-01T00:00:05+00:00",
        "status": "validation-ready",
        "decision_fingerprint": "b" * 64,
        "current_state": {
            **base_snapshot["current_state"],
            "state": "validation-ready",
            "allowed_next_action": "collect_controlled_validation",
            "risk_flags": ["validation_required"],
        },
        "wrapper_behavior": {
            **base_snapshot["wrapper_behavior"],
            "mode": "controlled-validation",
            "primary_action": "run_policy_comparison",
        },
        "automation_hint": {
            "trigger": "collect_controlled_validation",
            "should_notify_operator": True,
            "should_launch_validation": True,
            "should_prepare_review": False,
            "should_revert_external_candidate": False,
        },
    }
    _record_connector_poll_history(out_dir=tmp_path, snapshot=changed_snapshot)

    rows = read_jsonl(tmp_path / "connector_poll_history.jsonl")
    assert rows[0]["event"] == "sample"
    assert rows[0]["decision_changed"] is False
    assert rows[1]["event"] == "decision_changed"
    assert rows[1]["decision_changed"] is True
    assert rows[1]["automation_trigger"] == "collect_controlled_validation"
    assert rows[1]["automation_event"] is True
    assert rows[1]["should_launch_validation"] is True
    assert rows[1]["previous_decision_fingerprint"] == "a" * 64
    summary = json.loads(
        (tmp_path / "connector_poll_summary.json").read_text(encoding="utf-8")
    )
    assert summary["decision_change_count"] == 1
    assert summary["automation_event_count"] == 1
    assert summary["latest_automation"]["trigger"] == "collect_controlled_validation"
    assert summary["latest_poll"]["event"] == "decision_changed"
    assert summary["state_counts"] == {"stabilizing": 1, "validation-ready": 1}


def test_live_connect_metrics_snapshot_records_names_not_raw_body() -> None:
    snapshot = scrape_metrics_snapshot(None)

    assert snapshot["configured"] is False
    assert snapshot["reachable"] is False
    assert "No metrics URL" in snapshot["source_boundary"]


def test_live_connect_metrics_snapshot_keeps_metric_names_only() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakePrometheusHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        snapshot = scrape_metrics_snapshot(
            f"http://127.0.0.1:{server.server_port}/metrics",
            timeout_sec=5,
        )

        assert snapshot["configured"] is True
        assert snapshot["reachable"] is True
        assert snapshot["sample_count"] == 3
        assert "vllm:prefix_cache_hit_total" in snapshot["relevant_metric_names"]
        assert "sglang_decode_tokens_total" in snapshot["relevant_metric_names"]
        assert "private value" not in json.dumps(snapshot)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class FakePrometheusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = (
            "# HELP vllm:prefix_cache_hit_total private value\n"
            "vllm:prefix_cache_hit_total{worker=\"a\"} 3\n"
            "sglang_decode_tokens_total 11\n"
            "unrelated_metric 1\n"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def get_json(port: int, path: str) -> dict[str, object]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    assert isinstance(payload, dict)
    return payload


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
