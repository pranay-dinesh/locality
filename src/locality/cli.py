from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import shlex
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib import resources
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Literal, Optional, cast
from urllib.error import URLError
from urllib.request import urlopen

import typer
import yaml
from rich.table import Table

from locality.agent_gateway import (
    DEFAULT_AGENT_LOCALITY_LEASE_MS,
    SUPPORTED_AFFINITY_POLICIES,
    GatewayConfig,
    parse_upstream_spec,
    run_gateway_server,
)
from locality.advisor import (
    run_advisor_claim_report,
    run_advisor_dossier,
    run_advisor_dossier_verification,
    run_advisor_evidence_bundle,
    run_advisor_evidence_suite,
    run_advisor_local_bundle,
    run_advisor_matrix_bundle,
    run_advisor_report,
    run_advisor_serving_study,
    run_advisor_study_brief,
)
from locality.analysis.compare import compare_summaries
from locality.analysis.mpc_calibration import (
    MpcCalibrationConfig,
    write_thermal_headroom_mpc_calibration,
)
from locality.autolocality_suite import run_autolocality_suite
from locality.analysis.report import analyze_run
from locality.analysis.robustness import summarize_comparisons
from locality.collector import collect_to_sqlite
from locality.config import (
    AdvisorClaimReportConfig,
    AdvisorConfig,
    AdvisorDossierConfig,
    AdvisorDossierVerificationConfig,
    AdvisorEvidenceBundleConfig,
    AdvisorEvidenceSuiteConfig,
    AdvisorLocalBundleConfig,
    AdvisorMatrixBundleConfig,
    AdvisorServingStudyConfig,
    AdvisorStudyBriefConfig,
    CollectConfig,
    LlmServingExperimentConfig,
    LlmServingMatrixConfig,
    load_collect_config,
    load_llm_serving_experiment_config,
    load_llm_serving_matrix_config,
    load_synthetic_experiment_config,
    load_yaml,
)
from locality.context_waste import (
    ContextWasteReport,
    context_waste_report_to_dict,
    find_recent_agent_trace,
    parse_duration_seconds,
    run_context_waste_scan,
)
from locality.stale_kv_capability import (
    StaleKvCapabilityReport,
    run_stale_kv_capability_check,
    stale_kv_capability_report_to_dict,
)
from locality.stale_kv_capability_cache import (
    StaleKvCapabilityCacheReport,
    run_stale_kv_capability_cache_check,
    stale_kv_capability_cache_report_to_dict,
)
from locality.stale_kv_capability_revocation import (
    StaleKvCapabilityRevocationReport,
    run_stale_kv_capability_revocation_check,
    stale_kv_capability_revocation_report_to_dict,
)
from locality.stale_kv_capability_contract import (
    StaleKvCapabilityContractPacketReport,
    run_stale_kv_capability_contract_packet,
    stale_kv_capability_contract_packet_to_dict,
)
from locality.stale_kv_capability_runtime import (
    StaleKvCapabilityRuntimeReport,
    run_stale_kv_capability_runtime_check,
    stale_kv_capability_runtime_report_to_dict,
)
from locality.stale_kv_capability_proof import (
    StaleKvCapabilityProofReport,
    run_stale_kv_capability_proof_packet,
    stale_kv_capability_proof_report_to_dict,
)
from locality.stale_kv_capability_adversary import (
    StaleKvCapabilityAdversaryReport,
    run_stale_kv_capability_adversary_suite,
    stale_kv_capability_adversary_report_to_dict,
)
from locality.stale_kv_capability_native import (
    StaleKvCapabilityNativeReport,
    run_stale_kv_capability_native_bridge,
    stale_kv_capability_native_report_to_dict,
)
from locality.stale_kv_capability_patch_kit import (
    StaleKvCapabilityPatchKitReport,
    run_stale_kv_capability_patch_kit,
    stale_kv_capability_patch_kit_to_dict,
)
from locality.stale_kv_capability_patch_acceptance import (
    RuntimeTarget,
    StaleKvCapabilityPatchAcceptanceReport,
    run_stale_kv_capability_patch_acceptance,
    stale_kv_capability_patch_acceptance_to_dict,
)
from locality.stale_kv_lmcache_shim import (
    StaleKvLmcacheShimReport,
    run_stale_kv_lmcache_shim_check,
    stale_kv_lmcache_shim_report_to_dict,
)
from locality.stale_kv_lmcache_persistence import (
    StaleKvLmcachePersistenceReport,
    run_stale_kv_lmcache_persistence_check,
    stale_kv_lmcache_persistence_report_to_dict,
)
from locality.stale_kv_lmcache_dossier import (
    StaleKvLmcacheDossierReport,
    run_stale_kv_lmcache_proof_dossier,
    stale_kv_lmcache_dossier_report_to_dict,
)
from locality.stale_kv_lmcache_upstream import (
    StaleKvLmcacheUpstreamReport,
    run_stale_kv_lmcache_upstream_check,
    stale_kv_lmcache_upstream_report_to_dict,
)
from locality.stale_kv_lmcache_patch_candidate import (
    StaleKvLmcachePatchCandidateReport,
    default_lmcache_patch_candidate_path,
    run_stale_kv_lmcache_patch_candidate_check,
    stale_kv_lmcache_patch_candidate_report_to_dict,
)
from locality.stale_kv_lmcache_modal_evidence import (
    ModalLmcacheEvidenceMatrixReport,
    ModalLmcacheEvidenceReport,
    ModalLmcacheHookEffectReport,
    build_modal_lmcache_evidence_matrix,
    modal_lmcache_evidence_matrix_report_to_dict,
    modal_lmcache_evidence_report_to_dict,
    modal_lmcache_hook_effect_report_to_dict,
    validate_modal_lmcache_freshness_evidence,
    validate_modal_lmcache_hook_effect_evidence,
    validate_modal_lmcache_negative_control_evidence,
)
from locality.stale_kv_bench import (
    StaleKvBenchReport,
    StaleKvBenchSuiteReport,
    StaleKvEvidenceReport,
    run_stale_kv_bench,
    run_stale_kv_bench_suite,
    run_stale_kv_evidence_check,
    stale_kv_bench_report_to_dict,
    stale_kv_bench_suite_report_to_dict,
    stale_kv_evidence_report_to_dict,
)
from locality.stale_kv_adapter import (
    StaleKvAdapterReplayReport,
    run_stale_kv_adapter_replay,
    run_stale_kv_adapter_server,
    stale_kv_adapter_replay_report_to_dict,
)
from locality.stale_kv_adapter_client import (
    StaleKvAdapterClientCheckReport,
    run_stale_kv_adapter_client_check,
    stale_kv_adapter_client_check_report_to_dict,
)
from locality.stale_kv_adapter_conformance import (
    StaleKvAdapterConformanceReport,
    run_stale_kv_adapter_conformance,
    stale_kv_adapter_conformance_report_to_dict,
)
from locality.stale_kv_adapter_contract import (
    StaleKvAdapterContractPacketReport,
    run_stale_kv_adapter_contract_packet,
    stale_kv_adapter_contract_packet_to_dict,
)
from locality.stale_kv_contract import (
    FreshnessContractValidationReport,
    stale_kv_freshness_contract_report_to_dict,
    validate_stale_kv_freshness_contract,
)
from locality.stale_kv_guard import (
    StaleKvGuardSimReport,
    run_stale_kv_guard_sim,
    stale_kv_guard_sim_report_to_dict,
)
from locality.stale_kv_namespace import (
    StaleKvNamespaceAuditReport,
    run_stale_kv_namespace_audit,
    stale_kv_namespace_audit_report_to_dict,
)
from locality.stale_kv_oracle import (
    StaleKvOracleBatchReport,
    run_stale_kv_oracle_batch,
    run_stale_kv_oracle_server,
    stale_kv_oracle_batch_report_to_dict,
)
from locality.stale_kv_oracle_enforce import (
    StaleKvOracleEnforceReport,
    run_stale_kv_oracle_enforce_replay,
    stale_kv_oracle_enforce_report_to_dict,
)
from locality.stale_kv_oracle_faults import (
    StaleKvOracleFaultInjectionReport,
    run_stale_kv_oracle_fault_injection,
    stale_kv_oracle_fault_injection_report_to_dict,
)
from locality.stale_kv_oracle_stress import (
    StaleKvOracleStressReport,
    run_stale_kv_oracle_stress,
    stale_kv_oracle_stress_report_to_dict,
)
from locality.stale_kv_runtime_hook import (
    StaleKvRuntimeHookCheckReport,
    run_stale_kv_runtime_hook_check,
    stale_kv_runtime_hook_check_report_to_dict,
)
from locality.stale_kv_runtime_adjustment import (
    StaleKvRuntimeAdjustmentReport,
    run_stale_kv_runtime_adjustment_check,
    stale_kv_runtime_adjustment_report_to_dict,
)
from locality.stale_kv_runtime_bridge import (
    StaleKvRuntimeBridgeReport,
    run_stale_kv_runtime_bridge_check,
    stale_kv_runtime_bridge_report_to_dict,
)
from locality.stale_kv_runtime_executor import (
    StaleKvRuntimeExecutorReport,
    run_stale_kv_runtime_executor_check,
    stale_kv_runtime_executor_report_to_dict,
)
from locality.stale_kv_runtime_proof import (
    StaleKvRuntimeProofReport,
    run_stale_kv_runtime_proof_packet,
    stale_kv_runtime_proof_report_to_dict,
)
from locality.stale_kv_runtime_trace import (
    StaleKvRuntimeTraceReport,
    run_stale_kv_runtime_trace_check,
    stale_kv_runtime_trace_report_to_dict,
)
from locality.stale_kv_oracle_replay import (
    StaleKvOracleReplayReport,
    run_stale_kv_oracle_replay,
    stale_kv_oracle_replay_report_to_dict,
)
from locality.stale_kv_native import (
    StaleKvNativeMergeReport,
    run_stale_kv_native_merge,
    stale_kv_native_merge_report_to_dict,
)
from locality.stale_kv_probe import (
    StaleKvProbeReport,
    run_stale_kv_blackbox_probe,
    stale_kv_probe_report_to_dict,
)
from locality.stale_kv_workflow import (
    StaleKvWorkflowReport,
    run_stale_kv_workflow,
    stale_kv_workflow_report_to_dict,
)
from locality.experiments.controlled_external_experiment import (
    ControlledExternalExperimentConfig,
    ControlledExternalServingExperimentConfig,
    MaxTemperatureAbortConfig,
    StartTemperatureGateConfig,
    run_controlled_external_experiment,
    run_controlled_external_serving_experiment,
)
from locality.experiments.controlled_synthetic_experiment import run_controlled_synthetic_experiment
from locality.experiments.external_experiment import ExternalExperimentConfig, run_external_experiment
from locality.experiments.llm_serving_matrix import run_llm_serving_matrix
from locality.experiments.llm_serving_sim import run_llm_serving_experiment
from locality.experiments.replay import replay_control
from locality.experiments.synthetic_experiment import run_synthetic_experiment
from locality.experiments.webgl_experiment import WebglExperimentConfig, run_webgl_experiment
from locality.logging_utils import console
from locality.live_connect import (
    DEFAULT_CONNECT_ANALYSIS_INTERVAL_SEC,
    DEFAULT_CONNECT_ANALYSIS_WINDOW_SEC,
    DEFAULT_CONNECT_MIN_REQUESTS,
    record_live_validation_history,
    run_live_connector_server,
    write_live_connector_poll_snapshot,
)
from locality.live_connect_archive import (
    LiveConnectArchiveValidationReport,
    create_live_connect_validation_archive,
    validate_live_connect_validation_archive,
)
from locality.live_connect_check import (
    LiveConnectValidationReport,
    LiveConnectorPollValidationReport,
    validate_live_connector_poll,
    validate_live_connect_run,
)
from locality.live_connect_harness_plan import (
    ConnectorSidecarHarnessPlanValidationReport,
    ConnectorSidecarHarnessRunArchiveValidationReport,
    ConnectorSidecarHarnessRunValidationReport,
    build_connector_sidecar_harness_plan,
    create_connector_sidecar_harness_run_archive,
    validate_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_run,
    validate_connector_sidecar_harness_run_archive,
    write_connector_sidecar_harness_plan,
)
from locality.live_connect_modal_harness import (
    ModalConnectorSidecarHarnessValidationReport,
    validate_modal_connector_sidecar_harness_evidence,
)
from locality.live_connect_sidecar import (
    LiveConnectorSidecarValidationReport,
    run_live_connector_sidecar,
    validate_live_connector_sidecar,
)
from locality.pause_resume_lab import (
    DEFAULT_COMPRESSED_GAP_MS,
    DEFAULT_PAUSE_THRESHOLD_MS,
    DEFAULT_RESUME_MAX_PROJECTED_IMBALANCE,
    PAUSE_RESUME_POLICIES,
    TIMELINE_VARIANTS,
    run_pause_resume_lab,
)
from locality.policy_autotune import (
    DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    autolocality_best_policy_to_dict,
    run_policy_autotune,
)
from locality.policy_pack import (
    NO_ROUTING_CHANGE_POLICY,
    PolicyPackValidationReport,
    create_policy_pack_archive,
    validate_policy_pack,
    validate_policy_pack_archive,
    write_policy_pack_manifest,
)
from locality.policy_probe_compare import run_agent_locality_probe_comparison
from locality.policy_proof import run_agent_locality_skewed_proof
from locality.policy_repeat_summary import run_agent_locality_repeat_summary
from locality.policy_replay import (
    DEFAULT_POLICY_SWEEP_LEASE_MS,
    REPLAY_POLICIES,
    run_policy_discovery_suite,
    run_policy_replay_lab,
    run_policy_sweep,
)
from locality.policy_validation import (
    PolicyValidationLedger,
    PolicyValidationObservation,
    policy_validation_ledger_to_dict,
    run_policy_validation_ledger,
)
from locality.telemetry.base import TelemetryProvider
from locality.telemetry.providers import ProviderSelectionError, select_provider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema
from locality.trace_check import TraceCheck, TraceValidationReport, validate_agent_trace
from locality.workloads.synthetic_torch import SyntheticWorkloadConfig, run_synthetic_workload
from locality.workloads.external import ExternalJobSpec
from locality.workloads.external_serving import (
    ExternalServingConfig,
    ExternalServingPhaseSpec,
    ExternalServingRequestSpec,
    ExternalServingScheduler,
    ExternalServingWorkConservingMode,
)
from locality.workloads.external_serving_plan import (
    ExternalServingArrivalMode,
    ExternalServingPlanGeneratorConfig,
    ExternalServingTemplateMode,
    external_serving_plan_summary,
    generate_external_serving_plan_payload,
)

app = typer.Typer(
    name="locality",
    help="Locality context profiler for self-hosted coding agents.",
    no_args_is_help=True,
)
workload_app = typer.Typer(help="Run archived workload research commands.", no_args_is_help=True)
experiment_app = typer.Typer(help="Run archived experiment research commands.", no_args_is_help=True)
advisor_app = typer.Typer(
    help="Generate advanced read-only evidence/advisor reports.", no_args_is_help=True
)
app.add_typer(workload_app, name="workload", hidden=True)
app.add_typer(experiment_app, name="experiment", hidden=True)
app.add_typer(advisor_app, name="advisor", hidden=True)

DEMO_TRACE_PATH = Path("data") / "agent_trace_examples" / "policy_replay_lab"
DEMO_TRACE_RESOURCE = (
    "examples",
    "agent_trace_examples",
    "policy_replay_lab",
    "agent_trace.jsonl",
)
DEMO_PROOF_EVIDENCE_PATH = (
    Path("data")
    / "agent_trace_examples"
    / "agent_locality_skewed_proof"
    / "agent_locality_lease_comparison_summary.json"
)
DEMO_PROOF_EVIDENCE_RESOURCE = (
    "examples",
    "agent_trace_examples",
    "agent_locality_skewed_proof",
    "agent_locality_lease_comparison_summary.json",
)
DEFAULT_DEMO_OUT = Path(".locality") / "demo"
DEFAULT_CONTEXT_WASTE_OUT = Path("reports") / "context_waste_scan"
DEFAULT_STALE_KV_BENCH_OUT = Path("reports") / "stale_kv_bench"
DEFAULT_STALE_KV_SUITE_OUT = Path("reports") / "stale_kv_suite"
DEFAULT_STALE_KV_EVIDENCE_OUT = Path("reports") / "stale_kv_evidence"
DEFAULT_STALE_KV_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"
DEFAULT_STALE_KV_CONTRACT_OUT = Path("reports") / "stale_kv_contract"
DEFAULT_STALE_KV_WORKFLOW_OUT = Path("reports") / "stale_kv_workflow"
DEFAULT_STALE_KV_PROBE_OUT = Path("reports") / "stale_kv_probe"
DEFAULT_STALE_KV_NATIVE_MERGE_OUT = Path("reports") / "stale_kv_native_merge"
DEFAULT_STALE_KV_GUARD_SIM_OUT = Path("reports") / "stale_kv_guard_sim"
DEFAULT_STALE_KV_NAMESPACE_AUDIT_OUT = Path("reports") / "stale_kv_namespace_audit"
DEFAULT_STALE_KV_CAPABILITY_OUT = Path("reports") / "stale_kv_capability"
DEFAULT_STALE_KV_CAPABILITY_CACHE_OUT = Path("reports") / "stale_kv_capability_cache"
DEFAULT_STALE_KV_CAPABILITY_REVOCATION_OUT = Path("reports") / "stale_kv_capability_revocation"
DEFAULT_STALE_KV_CAPABILITY_CONTRACT_OUT = Path("reports") / "stale_kv_capability_contract"
DEFAULT_STALE_KV_CAPABILITY_RUNTIME_OUT = Path("reports") / "stale_kv_capability_runtime"
DEFAULT_STALE_KV_CAPABILITY_PROOF_OUT = Path("reports") / "stale_kv_capability_proof"
DEFAULT_STALE_KV_CAPABILITY_ADVERSARY_OUT = Path("reports") / "stale_kv_capability_adversary"
DEFAULT_STALE_KV_CAPABILITY_NATIVE_OUT = Path("reports") / "stale_kv_capability_native"
DEFAULT_STALE_KV_CAPABILITY_PATCH_KIT_OUT = (
    Path("reports") / "stale_kv_capability_patch_kit"
)
DEFAULT_STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_OUT = (
    Path("reports") / "stale_kv_capability_patch_acceptance"
)
DEFAULT_STALE_KV_LMCACHE_SHIM_OUT = Path("reports") / "stale_kv_lmcache_shim"
DEFAULT_STALE_KV_LMCACHE_PERSISTENCE_OUT = Path("reports") / "stale_kv_lmcache_persistence"
DEFAULT_STALE_KV_LMCACHE_DOSSIER_OUT = Path("reports") / "stale_kv_lmcache_dossier"
DEFAULT_STALE_KV_LMCACHE_UPSTREAM_OUT = Path("reports") / "stale_kv_lmcache_upstream"
DEFAULT_STALE_KV_LMCACHE_PATCH_CANDIDATE_OUT = (
    Path("reports") / "stale_kv_lmcache_patch_candidate"
)
DEFAULT_STALE_KV_LMCACHE_MODAL_EVIDENCE_OUT = (
    Path("reports") / "stale_kv_lmcache_modal_evidence"
)
DEFAULT_STALE_KV_LMCACHE_MODAL_NEGATIVE_CONTROL_OUT = (
    Path("reports") / "stale_kv_lmcache_modal_negative_control"
)
DEFAULT_STALE_KV_LMCACHE_MODAL_HOOK_EFFECT_OUT = (
    Path("reports") / "stale_kv_lmcache_modal_hook_effect"
)
DEFAULT_STALE_KV_LMCACHE_MODAL_EVIDENCE_MATRIX_OUT = (
    Path("reports") / "stale_kv_lmcache_modal_evidence_matrix"
)
DEFAULT_STALE_KV_LMCACHE_FIXTURE = (
    Path("data") / "stale_kv_lmcache_examples" / "fresh_then_stale_requests.jsonl"
)
DEFAULT_STALE_KV_ORACLE_OUT = Path("reports") / "stale_kv_oracle"
DEFAULT_STALE_KV_ADAPTER_REPLAY_OUT = Path("reports") / "stale_kv_adapter_replay"
DEFAULT_STALE_KV_ADAPTER_EVENT_LOG = Path("reports") / "stale_kv_adapter_events.jsonl"
DEFAULT_STALE_KV_ADAPTER_CLIENT_CHECK_OUT = Path("reports") / "stale_kv_adapter_client_check"
DEFAULT_STALE_KV_RUNTIME_HOOK_OUT = Path("reports") / "stale_kv_runtime_hook"
DEFAULT_STALE_KV_RUNTIME_TRACE_OUT = Path("reports") / "stale_kv_runtime_trace"
DEFAULT_STALE_KV_RUNTIME_ADJUSTMENT_OUT = Path("reports") / "stale_kv_runtime_adjustment"
DEFAULT_STALE_KV_RUNTIME_PROOF_OUT = Path("reports") / "stale_kv_runtime_proof"
DEFAULT_STALE_KV_RUNTIME_BRIDGE_OUT = Path("reports") / "stale_kv_runtime_bridge"
DEFAULT_STALE_KV_RUNTIME_EXECUTOR_OUT = Path("reports") / "stale_kv_runtime_executor"
DEFAULT_STALE_KV_ADAPTER_CONFORMANCE_OUT = Path("reports") / "stale_kv_adapter_conformance"
DEFAULT_STALE_KV_ADAPTER_CONTRACT_OUT = Path("reports") / "stale_kv_adapter_contract"
DEFAULT_STALE_KV_ORACLE_REPLAY_OUT = Path("reports") / "stale_kv_oracle_replay"
DEFAULT_STALE_KV_ORACLE_ENFORCE_OUT = Path("reports") / "stale_kv_oracle_enforce"
DEFAULT_STALE_KV_ORACLE_FAULT_OUT = Path("reports") / "stale_kv_oracle_faults"
DEFAULT_STALE_KV_ORACLE_STRESS_OUT = Path("reports") / "stale_kv_oracle_stress"
PACKAGE_NAME = "locality"
LIVE_CONNECT_VALIDATION_SUMMARY_SCHEMA = "locality-live-connect-validation-summary-v1"


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _locality_version() -> str:
    try:
        return package_version(PACKAGE_NAME)
    except PackageNotFoundError:
        return "0.1.0"


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"{PACKAGE_NAME} {_locality_version()}")
        raise typer.Exit()


def _packaged_demo_fixture(
    repo_path: Path,
    resource_parts: tuple[str, ...],
    *,
    stack: ExitStack,
) -> Path:
    if repo_path.exists():
        return repo_path
    try:
        resource = resources.files(PACKAGE_NAME).joinpath(*resource_parts)
        resource_path = stack.enter_context(resources.as_file(resource))
    except (FileNotFoundError, ModuleNotFoundError, AttributeError) as exc:
        raise FileNotFoundError(repo_path) from exc
    if not resource_path.exists():
        raise FileNotFoundError(repo_path)
    return resource_path


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed Locality version and exit.",
    ),
) -> None:
    """Locality context profiler CLI."""


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _sqlite_write_test() -> tuple[bool, str]:
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "doctor.sqlite"
            with connect(db_path) as conn:
                initialize_schema(conn)
                conn.execute(
                    "INSERT INTO runs(run_id, run_name, started_at_ns) VALUES (?, ?, ?)",
                    ("doctor", "doctor", 0),
                )
                conn.commit()
        return True, "pass"
    except sqlite3.Error as exc:
        return False, f"fail ({exc})"


def _dcgm_reachable() -> bool:
    try:
        with urlopen("http://localhost:9400/metrics", timeout=0.25) as response:
            return bool(getattr(response, "status", None) == 200)
    except (OSError, URLError):
        return False


def _nvidia_gpu_detected() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        result = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def _amd_gpu_detected() -> bool:
    amd_smi = shutil.which("amd-smi")
    if amd_smi is not None:
        try:
            result = subprocess.run(
                [amd_smi, "list"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None and result.returncode == 0 and _looks_like_amd_gpu_output(
            result.stdout
        ):
            return True

    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi is None:
        return False
    try:
        result = subprocess.run(
            [rocm_smi, "--showproductname"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and _looks_like_amd_gpu_output(result.stdout)


def _looks_like_amd_gpu_output(output: str) -> bool:
    normalized = output.lower()
    return any(token in normalized for token in ("gpu", "card", "asic", "gfx"))


def _openai_models_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/models"


def _probe_openai_models_endpoint(base_url: str, *, timeout_sec: float = 0.5) -> str:
    url = _openai_models_url(base_url)
    try:
        with urlopen(url, timeout=timeout_sec) as response:
            status = getattr(response, "status", 200)
            if isinstance(status, int) and status >= 400:
                return f"no (HTTP {status} from {url})"
            payload = response.read(1024 * 1024)
    except (OSError, URLError) as exc:
        return f"no ({_short_error(exc)})"
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "yes (reachable, non-JSON response)"
    if isinstance(parsed, dict):
        models = parsed.get("data")
        if isinstance(models, list):
            return f"yes ({len(models)} models)"
    return "yes (reachable)"


def _endpoint_probe_status(*, base_url: str, enabled: bool) -> str:
    if not enabled:
        return "skipped"
    return _probe_openai_models_endpoint(base_url)


def _short_error(exc: BaseException) -> str:
    message = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
    return message[:80]


def _build_provider(provider_name: str) -> TelemetryProvider:
    try:
        selection = select_provider(provider_name)
    except ProviderSelectionError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if selection.notice:
        console.print(f"[yellow]{selection.notice}[/yellow]")
    return selection.provider


def _parse_external_command(value: Any) -> list[str]:
    if isinstance(value, str):
        return shlex.split(value, posix=False)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError("external plan command must be a string or list of strings")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _parse_external_serving_scheduler(value: str) -> ExternalServingScheduler:
    normalized = value.strip().lower().replace("_", "-")
    if normalized not in {"fifo", "decode-first", "phase-aware", "decode-window"}:
        raise ValueError(
            "external serving scheduler must be fifo, decode-first, phase-aware, or decode-window"
        )
    return cast(ExternalServingScheduler, normalized)


def _parse_work_conserving_admission_mode(
    value: str,
) -> ExternalServingWorkConservingMode:
    normalized = value.strip().lower().replace("_", "-")
    if normalized not in {"any-delay", "soft-delay"}:
        raise ValueError("work-conserving admission mode must be any-delay or soft-delay")
    return cast(ExternalServingWorkConservingMode, normalized)


def _parse_external_serving_arrival_mode(value: str) -> ExternalServingArrivalMode:
    normalized = value.strip().lower().replace("_", "-")
    if normalized not in {"burst", "fixed", "poisson"}:
        raise ValueError("arrival mode must be burst, fixed, or poisson")
    return cast(ExternalServingArrivalMode, normalized)


def _parse_external_serving_template_mode(value: str) -> ExternalServingTemplateMode:
    normalized = value.strip().lower().replace("_", "-")
    if normalized not in {"round-robin", "random"}:
        raise ValueError("template mode must be round-robin or random")
    return cast(ExternalServingTemplateMode, normalized)


def _load_external_job_plan(plan_path: Path) -> list[ExternalJobSpec]:
    data = load_yaml(plan_path)
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("external plan must contain a non-empty 'jobs' list")

    jobs: list[ExternalJobSpec] = []
    for index, raw_job in enumerate(raw_jobs):
        if not isinstance(raw_job, dict):
            raise ValueError(f"external plan job {index} must be a mapping")
        workload_class = raw_job.get("workload_class")
        if not isinstance(workload_class, str) or not workload_class:
            raise ValueError(f"external plan job {index} must define workload_class")
        command = _parse_external_command(raw_job.get("command"))
        workload_name = raw_job.get("workload_name")
        label = raw_job.get("label")
        jobs.append(
            ExternalJobSpec(
                command=command,
                workload_class=workload_class,
                workload_name=workload_name if isinstance(workload_name, str) else None,
                label=label if isinstance(label, str) else None,
                warmup=_parse_bool(raw_job.get("warmup", False)),
            )
        )
    return jobs


def _load_external_serving_plan(plan_path: Path) -> ExternalServingConfig:
    data = load_yaml(plan_path)
    raw_requests = data.get("requests")
    if not isinstance(raw_requests, list) or not raw_requests:
        raise ValueError("external serving plan must contain a non-empty 'requests' list")

    requests: list[ExternalServingRequestSpec] = []
    for request_index, raw_request in enumerate(raw_requests):
        if not isinstance(raw_request, dict):
            raise ValueError(f"external serving request {request_index} must be a mapping")
        request_id = raw_request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"external serving request {request_index} must define request_id")
        requests.append(
            ExternalServingRequestSpec(
                request_id=request_id,
                arrival_sec=float(raw_request.get("arrival_sec", 0.0)),
                prompt_tokens=_optional_int(raw_request.get("prompt_tokens")),
                output_tokens=_optional_int(raw_request.get("output_tokens")),
                prefill=_load_external_serving_phases(
                    raw_request.get("prefill", []),
                    phase_type="prefill",
                    request_id=request_id,
                ),
                decode=_load_external_serving_phases(
                    raw_request.get("decode", []),
                    phase_type="decode",
                    request_id=request_id,
                ),
            )
        )

    workload_name = data.get("workload_name", "external-llm-serving")
    workload_class = data.get("workload_class", "external-llm-serving")
    scheduler = _parse_external_serving_scheduler(str(data.get("scheduler", "fifo")))
    decode_window_prefill_wait_sec = float(data.get("decode_window_prefill_wait_sec", 1.0))
    work_conserving_admission = _parse_bool(data.get("work_conserving_admission", False))
    work_conserving_admission_mode = _parse_work_conserving_admission_mode(
        str(data.get("work_conserving_admission_mode", "any-delay"))
    )
    return ExternalServingConfig(
        workload_name=workload_name if isinstance(workload_name, str) else "external-llm-serving",
        workload_class=workload_class
        if isinstance(workload_class, str)
        else "external-llm-serving",
        scheduler=scheduler,
        decode_window_prefill_wait_sec=decode_window_prefill_wait_sec,
        work_conserving_admission=work_conserving_admission,
        work_conserving_admission_mode=work_conserving_admission_mode,
        requests=requests,
    )


def _load_external_serving_phases(
    raw_phases: Any,
    *,
    phase_type: str,
    request_id: str,
) -> list[ExternalServingPhaseSpec]:
    if raw_phases is None:
        return []
    if not isinstance(raw_phases, list):
        raise ValueError(f"{request_id} {phase_type} phases must be a list")
    phases: list[ExternalServingPhaseSpec] = []
    for phase_index, raw_phase in enumerate(raw_phases):
        if not isinstance(raw_phase, dict):
            raise ValueError(f"{request_id} {phase_type} phase {phase_index} must be a mapping")
        phases.append(
            ExternalServingPhaseSpec(
                command=_parse_external_command(raw_phase.get("command")),
                workload_class=str(raw_phase.get("workload_class", phase_type)),
                label=(str(raw_phase["label"]) if raw_phase.get("label") is not None else None),
                prompt_tokens=_optional_int(raw_phase.get("prompt_tokens")),
                output_tokens=_optional_int(raw_phase.get("output_tokens")),
            )
        )
    return phases


def _build_start_temperature_gate(
    *,
    target_temp_c: float,
    tolerance_c: float,
    warmup_command: str | None,
    fine_warmup_command: str | None,
    fine_warmup_within_c: float,
    poll_sec: float,
    overshoot_poll_sec: float | None,
    stable_samples: int,
    hold_warmup_command: str | None,
    hold_warmup_sec_per_c: float | None,
    hold_warmup_min_sec: float,
    hold_warmup_max_sec: float,
    adaptive_warmup_sec_per_c: float | None,
    adaptive_warmup_min_sec: float,
    adaptive_warmup_max_sec: float,
    max_cycles: int,
    warmup_timeout_sec: float | None,
) -> StartTemperatureGateConfig | None:
    if target_temp_c <= 0:
        return None
    return StartTemperatureGateConfig(
        target_temp_c=target_temp_c,
        tolerance_c=tolerance_c,
        warmup_command=shlex.split(warmup_command, posix=False) if warmup_command else [],
        fine_warmup_command=(
            shlex.split(fine_warmup_command, posix=False) if fine_warmup_command else []
        ),
        fine_warmup_within_c=fine_warmup_within_c,
        poll_sec=poll_sec,
        overshoot_poll_sec=overshoot_poll_sec,
        stable_samples=stable_samples,
        hold_warmup_command=(
            shlex.split(hold_warmup_command, posix=False) if hold_warmup_command else []
        ),
        hold_warmup_sec_per_c=hold_warmup_sec_per_c,
        hold_warmup_min_sec=hold_warmup_min_sec,
        hold_warmup_max_sec=hold_warmup_max_sec,
        adaptive_warmup_sec_per_c=adaptive_warmup_sec_per_c,
        adaptive_warmup_min_sec=adaptive_warmup_min_sec,
        adaptive_warmup_max_sec=adaptive_warmup_max_sec,
        max_cycles=max_cycles,
        warmup_timeout_sec=warmup_timeout_sec,
    )


def _build_max_temperature_abort(max_temp_c: float | None) -> MaxTemperatureAbortConfig | None:
    if max_temp_c is None or max_temp_c <= 0:
        return None
    return MaxTemperatureAbortConfig(max_temp_c=max_temp_c)


@app.command("demo")
def demo_cmd(
    out: Path = typer.Option(
        DEFAULT_DEMO_OUT,
        "--out",
        help="Output directory for the no-GPU demo and policy-pack artifact.",
    ),
) -> None:
    """Run the no-GPU Locality demo and write a small policy-pack artifact."""

    try:
        with ExitStack() as stack:
            demo_trace_path = _packaged_demo_fixture(
                DEMO_TRACE_PATH,
                DEMO_TRACE_RESOURCE,
                stack=stack,
            )
            demo_proof_evidence_path = _packaged_demo_fixture(
                DEMO_PROOF_EVIDENCE_PATH,
                DEMO_PROOF_EVIDENCE_RESOURCE,
                stack=stack,
            )
            replay = run_policy_replay_lab(
                trace_path=demo_trace_path,
                out_dir=out / "policy_replay_lab",
            )
            autotune = run_policy_autotune(
                trace_path=demo_trace_path,
                out_dir=out / "policy_autotune",
            )
            proof = run_agent_locality_skewed_proof(
                evidence_path=demo_proof_evidence_path,
                out_dir=out / "agent_locality_skewed_proof",
            )
            _write_demo_policy_pack(
                out=out,
                trace_path=demo_trace_path,
                proof_evidence_path=demo_proof_evidence_path,
                replay=replay,
                autotune=autotune,
                proof=proof,
            )
        validation = validate_policy_pack(pack_dir=out)
    except Exception as exc:
        console.print(f"[red]Demo failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality No-GPU Demo")
    table.add_column("Step", no_wrap=True)
    table.add_column("Path", overflow="fold")
    table.add_row("Replay", str(out / "policy_replay_lab" / "policy_replay_report.md"))
    table.add_row("Autotune", str(out / "policy_autotune" / "policy_autotune_report.md"))
    table.add_row(
        "Proof",
        str(out / "agent_locality_skewed_proof" / "agent_locality_skewed_proof.md"),
    )
    table.add_row("Trace check", str(out / "agent_trace_check.md"))
    table.add_row("Policy pack", str(out / "policy.yaml"))
    table.add_row("Manifest", str(out / "manifest.json"))
    table.add_row("Pack check", str(validation.outputs["markdown"]))
    console.print(table)

    policy_pack = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    routing = policy_pack["routing"]
    recommended_policy = str(routing["policy"])
    winner_label = (
        recommended_policy
        if recommended_policy != "phase-locality-lease"
        else (
            f"{recommended_policy}@{routing['lease_ms']}ms/"
            f"min_prefix={routing['min_prefix_tokens']}"
        )
    )
    console.print(f"Recommended policy: {winner_label}")
    console.print(f"Validation: {validation.status}")
    console.print(str(proof.recommendation["why"]), soft_wrap=True)
    console.print(f"Open the report: {out / 'report.md'}")
    if validation.status != "pass":
        raise typer.Exit(code=2)


@app.command("scan")
def scan_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized coding-agent trace file or directory containing agent_trace.jsonl.",
    ),
    out: Path = typer.Option(
        DEFAULT_CONTEXT_WASTE_OUT,
        "--out",
        help="Output directory for context_waste_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the source trace check warns as well as fails.",
    ),
) -> None:
    """Profile repeated and stale coding-agent context before it burns GPU."""

    try:
        report = run_context_waste_scan(trace_path=trace, out_dir=out)
    except ValueError as exc:
        console.print(f"[red]Context scan failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Context scan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_context_waste_report(report)
    if strict and report.trace_check_status == "warn":
        raise typer.Exit(code=2)


@app.command("report")
def report_cmd(
    source: Optional[Path] = typer.Option(
        None,
        "--source",
        help=(
            "Existing context_waste_report.json, report directory, or sanitized trace. "
            "Defaults to the newest recent runs/**/agent_trace.jsonl."
        ),
    ),
    last: str = typer.Option(
        "1h",
        "--last",
        help="Recent gateway trace window to inspect when --source is omitted.",
    ),
    search_root: Optional[list[Path]] = typer.Option(
        None,
        "--search-root",
        help="Root to search for recent agent_trace.jsonl files. Repeatable.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output directory. Defaults to reports/context_waste_<timestamp>.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the source trace check warns as well as fails.",
    ),
) -> None:
    """Show the latest context-waste report or scan a recent gateway trace."""

    if source is not None:
        report_path = _context_waste_report_path(source)
        if report_path is not None:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            _print_context_waste_payload(payload, report_path=report_path)
            return
        trace_path = source
    else:
        try:
            last_seconds = parse_duration_seconds(last)
        except ValueError as exc:
            console.print(f"[red]Invalid --last:[/red] {exc}")
            raise typer.Exit(code=2) from exc
        roots = tuple(search_root or [Path("runs")])
        recent_trace = find_recent_agent_trace(
            search_roots=roots,
            last_seconds=last_seconds,
        )
        if recent_trace is None:
            console.print("[red]No recent gateway agent_trace.jsonl found.[/red]")
            console.print("Use --source <trace> or widen --last.")
            raise typer.Exit(code=1)
        trace_path = recent_trace

    out_dir = out or Path("reports") / (
        "context_waste_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    try:
        report = run_context_waste_scan(trace_path=trace_path, out_dir=out_dir)
    except ValueError as exc:
        console.print(f"[red]Context report failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Context report failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    _print_context_waste_report(report)
    if strict and report.trace_check_status == "warn":
        raise typer.Exit(code=2)


@app.command("stale-kv-bench")
def stale_kv_bench_cmd(
    scenario: Path = typer.Option(
        ...,
        "--scenario",
        help=(
            "Sanitized mutating-source KV scenario JSONL, or a directory containing "
            "stale_kv_bench.jsonl/events.jsonl."
        ),
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_BENCH_OUT,
        "--out",
        help="Output directory for stale_kv_bench_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when stale answers or stale KV reads are detected.",
    ),
) -> None:
    """Measure stale-answer failures when cached KV outlives mutable sources."""

    try:
        report = run_stale_kv_bench(scenario_path=scenario, out_dir=out)
    except ValueError as exc:
        console.print(f"[red]Stale KV benchmark failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV benchmark failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_bench_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-suite")
def stale_kv_suite_cmd(
    scenarios: Path = typer.Option(
        ...,
        "--scenarios",
        help="Sanitized stale-KV scenario file or directory of JSON/JSONL scenarios.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_SUITE_OUT,
        "--out",
        help="Output directory for stale_kv_bench_suite_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when any scenario fails or warns.",
    ),
) -> None:
    """Run a stale-KV correctness suite across mutating-source scenarios."""

    try:
        report = run_stale_kv_bench_suite(scenario_root=scenarios, out_dir=out)
    except ValueError as exc:
        console.print(f"[red]Stale KV suite failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV suite failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_suite_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-evidence")
def stale_kv_evidence_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized JSON/JSONL trace or directory to check for stale-KV evidence coverage.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_EVIDENCE_OUT,
        "--out",
        help="Output directory for stale_kv_evidence_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when required evidence is missing or optional evidence warns.",
    ),
) -> None:
    """Check whether a trace can support stale-KV correctness claims."""

    try:
        report = run_stale_kv_evidence_check(trace_path=trace, out_dir=out)
    except ValueError as exc:
        console.print(f"[red]Stale KV evidence check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV evidence check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_evidence_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-contract")
def stale_kv_contract_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    evidence_check: Optional[Path] = typer.Option(
        None,
        "--evidence-check",
        help="Optional stale_kv_evidence_check.json to join against the contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT_OUT,
        "--out",
        help="Output directory for stale_kv_freshness_contract_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the contract fails or warns.",
    ),
) -> None:
    """Validate the fail-closed freshness contract for stale-KV runtime claims."""

    try:
        report = validate_stale_kv_freshness_contract(
            contract_path=contract,
            evidence_check_path=evidence_check,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV contract check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV contract check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_contract_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-workflow")
def stale_kv_workflow_cmd(
    scenarios: Path = typer.Option(
        ...,
        "--scenarios",
        help="Sanitized stale-KV scenario file or directory of JSON/JSONL scenarios.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_WORKFLOW_OUT,
        "--out",
        help="Output directory for stale_kv_workflow_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when evidence, contract, or suite status fails or warns.",
    ),
) -> None:
    """Run evidence, contract, and suite checks as one stale-KV decision workflow."""

    try:
        report = run_stale_kv_workflow(
            scenarios_path=scenarios,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV workflow failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV workflow failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_workflow_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-probe")
def stale_kv_probe_cmd(
    target_url: str = typer.Option(
        ...,
        "--target-url",
        help="OpenAI-compatible base URL, for example http://127.0.0.1:8000/v1.",
    ),
    model: str = typer.Option(
        ...,
        "--model",
        help="Model name accepted by the target endpoint.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_PROBE_OUT,
        "--out",
        help="Output directory for probe plan, sanitized trace, workflow, and report.",
    ),
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Actually send two black-box chat-completion requests. Omit for dry-run plan only.",
    ),
    api_key_env: Optional[str] = typer.Option(
        None,
        "--api-key-env",
        help="Optional environment variable containing a bearer token.",
    ),
    timeout_sec: float = typer.Option(
        60.0,
        "--timeout-sec",
        help="HTTP request timeout in seconds.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the probe/workflow fails or warns.",
    ),
) -> None:
    """Probe an OpenAI-compatible endpoint for black-box stale-source behavior."""

    api_key = os.environ.get(api_key_env) if api_key_env else None
    try:
        report = run_stale_kv_blackbox_probe(
            target_url=target_url,
            model=model,
            out_dir=out,
            contract_path=contract,
            execute=execute,
            api_key=api_key,
            timeout_sec=timeout_sec,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV probe failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV probe failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_probe_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-native-merge")
def stale_kv_native_merge_cmd(
    scenarios: Path = typer.Option(
        ...,
        "--scenarios",
        help="Sanitized stale-KV scenario file or directory to upgrade with native cache events.",
    ),
    native_events: Path = typer.Option(
        ...,
        "--native-events",
        help="Runtime cache-event JSON/JSONL file or directory from vLLM, SGLang, LMCache, etc.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_NATIVE_MERGE_OUT,
        "--out",
        help="Output directory for merged scenarios, workflow, and native merge report.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the native merge/workflow fails or warns.",
    ),
) -> None:
    """Join native cache hit/store logs to stale-KV scenarios and rerun the workflow."""

    try:
        report = run_stale_kv_native_merge(
            scenarios_path=scenarios,
            native_events_path=native_events,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV native merge failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV native merge failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_native_merge_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-guard-sim")
def stale_kv_guard_sim_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized stale-KV scenario file or directory to simulate fail-closed decisions.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_GUARD_SIM_OUT,
        "--out",
        help="Output directory for stale_kv_guard_sim_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the guard would invalidate, recompute, or investigate hits.",
    ),
) -> None:
    """Simulate fail-closed reuse/invalidate/recompute decisions for cache hits."""

    try:
        report = run_stale_kv_guard_sim(trace_path=trace, out_dir=out)
    except ValueError as exc:
        console.print(f"[red]Stale KV guard simulation failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV guard simulation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_guard_sim_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-namespace-audit")
def stale_kv_namespace_audit_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized stale-KV scenario file or directory with namespace/cache-hit events.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_NAMESPACE_AUDIT_OUT,
        "--out",
        help="Output directory for stale_kv_namespace_audit_report.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when namespace keys would deny, fail closed, or warn.",
    ),
) -> None:
    """Compile freshness namespace keys and audit cache-hit reuse decisions."""

    try:
        report = run_stale_kv_namespace_audit(
            trace_path=trace,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV namespace audit failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV namespace audit failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_namespace_audit_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-check")
def stale_kv_capability_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file with stored and expected namespace/source refs.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_OUT,
        "--out",
        help="Output directory for KV capability report and sanitized decisions.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless capability tokens distinguish fresh and stale reuse without tampering.",
    ),
) -> None:
    """Compute proof-carrying KV capabilities and verify reuse decisions."""

    try:
        report = run_stale_kv_capability_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-cache-check")
def stale_kv_capability_cache_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file with stored and expected namespace/source refs.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_CACHE_OUT,
        "--out",
        help="Output directory for capability-bound cache report, operations, and nested proof.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action when a capability does not authorize cache reuse.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the cache allows fresh reads and denies stale reads safely.",
    ),
) -> None:
    """Apply proof-carrying KV capabilities as a cache-read guard."""

    try:
        report = run_stale_kv_capability_cache_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            deny_policy=deny_policy,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability cache check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability cache check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_cache_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-revocation-check")
def stale_kv_capability_revocation_check_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL trace with source_version/source_mutation, KV writes, and cache reads.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_REVOCATION_OUT,
        "--out",
        help="Output directory for revocation index report and sanitized decisions.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless source mutations revoke KV blocks and later reads avoid revoked blocks.",
    ),
) -> None:
    """Build a source-to-KV revocation index and verify later cache reads."""

    try:
        report = run_stale_kv_capability_revocation_check(
            trace_path=trace,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability revocation check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability revocation check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_revocation_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-contract")
def stale_kv_capability_contract_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_CONTRACT_OUT,
        "--out",
        help="Output directory for capability contract, schemas, examples, and manifest.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the capability runtime contract packet is safe and complete.",
    ),
) -> None:
    """Export a proof-carrying KV capability runtime contract packet."""

    try:
        report = run_stale_kv_capability_contract_packet(
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability contract export failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability contract export failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_contract_packet_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-runtime-check")
def stale_kv_capability_runtime_check_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL runtime trace with capability checks, KV writes, reads, and revocations.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_RUNTIME_OUT,
        "--out",
        help="Output directory for capability runtime contract verification artifacts.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the trace satisfies the capability runtime contract.",
    ),
) -> None:
    """Verify runtime traces obey proof-carrying KV capability hooks."""

    try:
        report = run_stale_kv_capability_runtime_check(
            trace_path=trace,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability runtime check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability runtime check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_runtime_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-proof")
def stale_kv_capability_proof_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL runtime trace with proof-carrying KV capability events.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_PROOF_OUT,
        "--out",
        help="Output directory for the capability proof packet, claim, and manifest.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the capability proof packet passes all component checks.",
    ),
) -> None:
    """Bundle proof-carrying KV capability runtime evidence into a claim packet."""

    try:
        report = run_stale_kv_capability_proof_packet(
            trace_path=trace,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability proof failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability proof failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_proof_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-adversary-suite")
def stale_kv_capability_adversary_suite_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_ADVERSARY_OUT,
        "--out",
        help="Output directory for generated adversarial traces and suite reports.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every adversarial proof-packet case behaves as expected.",
    ),
) -> None:
    """Run adversarial proof-carrying KV traces against the capability proof packet."""

    try:
        report = run_stale_kv_capability_adversary_suite(
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability adversary suite failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability adversary suite failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_adversary_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-native-bridge")
def stale_kv_capability_native_bridge_cmd(
    native_events: Path = typer.Option(
        ...,
        "--native-events",
        help="JSON/JSONL file or directory with runtime-native KV/cache/source/outcome events.",
    ),
    capability_events: Path = typer.Option(
        ...,
        "--capability-events",
        help="JSON/JSONL file or directory with proof-carrying capability hook events.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_NATIVE_OUT,
        "--out",
        help="Output directory for normalized trace and nested capability proof packet.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the normalized native/capability trace passes proof.",
    ),
) -> None:
    """Bridge native runtime cache logs and capability hook logs into a proof packet."""

    try:
        report = run_stale_kv_capability_native_bridge(
            native_events_path=native_events,
            capability_events_path=capability_events,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability native bridge failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability native bridge failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_native_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-patch-kit")
def stale_kv_capability_patch_kit_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_PATCH_KIT_OUT,
        "--out",
        help="Output directory for runtime hook interface, event schema, outlines, and manifest.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the patch-kit artifacts are safe and complete.",
    ),
) -> None:
    """Export a provider-neutral vLLM/SGLang/LMCache capability patch kit."""

    try:
        report = run_stale_kv_capability_patch_kit(
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability patch kit failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability patch kit failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_patch_kit_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-capability-patch-acceptance")
def stale_kv_capability_patch_acceptance_cmd(
    native_events: Path = typer.Option(
        ...,
        "--native-events",
        help="JSON/JSONL file or directory with patched runtime-native KV/cache events.",
    ),
    capability_events: Path = typer.Option(
        ...,
        "--capability-events",
        help="JSON/JSONL file or directory with capability hook events from the patch.",
    ),
    runtime: str = typer.Option(
        "vllm",
        "--runtime",
        help="Patched runtime target: vllm, sglang, or lmcache.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_OUT,
        "--out",
        help="Output directory for patch acceptance report and nested proof packet.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the patched runtime logs pass acceptance.",
    ),
) -> None:
    """Accept or reject proof-carrying KV logs from a patched runtime."""

    normalized_runtime = runtime.strip().lower()
    if normalized_runtime not in {"vllm", "sglang", "lmcache"}:
        console.print("[red]Stale KV capability patch acceptance failed:[/red] invalid runtime")
        raise typer.Exit(code=2)
    try:
        report = run_stale_kv_capability_patch_acceptance(
            native_events_path=native_events,
            capability_events_path=capability_events,
            contract_path=contract,
            runtime=cast(RuntimeTarget, normalized_runtime),
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV capability patch acceptance failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV capability patch acceptance failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_capability_patch_acceptance_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-shim-check")
def stale_kv_lmcache_shim_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL capability cache-hit requests to run through the LMCache shim.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale or incomplete capability evidence.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_SHIM_OUT,
        "--out",
        help="Output directory for LMCache shim logs and nested acceptance proof.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the LMCache shim and nested acceptance gate pass.",
    ),
) -> None:
    """Run a proof-carrying capability shim at an LMCache-style external KV boundary."""

    try:
        report = run_stale_kv_lmcache_shim_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            deny_policy=deny_policy,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache shim check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache shim check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_shim_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-persistence-check")
def stale_kv_lmcache_persistence_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL warm then after-restart capability requests for the persistent LMCache check.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale or incomplete capability evidence after restart.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_PERSISTENCE_OUT,
        "--out",
        help="Output directory for persistent snapshot, logs, and nested acceptance proof.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless persistent LMCache capability metadata blocks stale reuse.",
    ),
) -> None:
    """Persist LMCache capability metadata, reload it, and prove stale reuse is blocked."""

    try:
        report = run_stale_kv_lmcache_persistence_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            deny_policy=deny_policy,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache persistence check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache persistence check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_persistence_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-upstream-check")
def stale_kv_lmcache_upstream_check_cmd(
    request: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_FIXTURE,
        "--request",
        help="JSON/JSONL warm then stale requests for the upstream LMCache key check.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    lmcache_path: Optional[Path] = typer.Option(
        None,
        "--lmcache-path",
        help="Path to an upstream LMCache source checkout. Uses installed LMCache when omitted.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale or incomplete capability evidence after restart.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_UPSTREAM_OUT,
        "--out",
        help="Output directory for upstream LMCache key-boundary logs and proof.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless upstream LMCache key evidence blocks stale reuse.",
    ),
) -> None:
    """Exercise upstream LMCache CacheEngineKey capability-tag semantics."""

    try:
        report = run_stale_kv_lmcache_upstream_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            lmcache_path=lmcache_path,
            deny_policy=deny_policy,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache upstream check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache upstream check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_upstream_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-patch-candidate-check")
def stale_kv_lmcache_patch_candidate_check_cmd(
    lmcache_path: Path = typer.Option(
        ...,
        "--lmcache-path",
        help="Path to an upstream LMCache source checkout.",
    ),
    patch_path: Optional[Path] = typer.Option(
        None,
        "--patch",
        help="Path to the LMCache request-config hook patch candidate.",
    ),
    lmcache_ref: Optional[str] = typer.Option(
        None,
        "--lmcache-ref",
        help="Optional LMCache git ref to archive and patch, such as origin/dev.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_PATCH_CANDIDATE_OUT,
        "--out",
        help="Output directory for the LMCache patch-candidate proof.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the patch candidate blocks stale store-path reuse.",
    ),
) -> None:
    """Apply the LMCache patch candidate in a temp tree and prove store-path behavior."""

    try:
        report = run_stale_kv_lmcache_patch_candidate_check(
            lmcache_path=lmcache_path,
            patch_path=patch_path or default_lmcache_patch_candidate_path(),
            lmcache_ref=lmcache_ref,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache patch candidate check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache patch candidate check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_patch_candidate_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-modal-evidence-check")
def stale_kv_lmcache_modal_evidence_check_cmd(
    evidence: Path = typer.Option(
        ...,
        "--evidence",
        help="Modal vLLM/LMCache freshness evidence zip or extracted run directory.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_MODAL_EVIDENCE_OUT,
        "--out",
        help="Output directory for the machine-checkable Modal LMCache evidence report.",
    ),
    require_restart: bool = typer.Option(
        False,
        "--require-restart",
        help="Require vLLM stop/start, LMCache disk flush, and disk metadata reload evidence.",
    ),
    min_fresh_requests: int = typer.Option(
        1,
        "--min-fresh-requests",
        help="Minimum fresh burst request count required in summary.json.",
    ),
    min_stale_requests: int = typer.Option(
        1,
        "--min-stale-requests",
        help="Minimum stale burst request count required in summary.json.",
    ),
    min_concurrency: int = typer.Option(
        1,
        "--min-concurrency",
        help="Minimum Modal traffic concurrency required in summary.json.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the Modal LMCache evidence passes every invariant.",
    ),
) -> None:
    """Check real Modal vLLM/LMCache freshness evidence for cache-reuse invariants."""

    try:
        report = validate_modal_lmcache_freshness_evidence(
            evidence_path=evidence,
            out_dir=out,
            require_restart=require_restart,
            min_fresh_requests=min_fresh_requests,
            min_stale_requests=min_stale_requests,
            min_concurrency=min_concurrency,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache Modal evidence check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache Modal evidence check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_modal_evidence_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-modal-negative-control-check")
def stale_kv_lmcache_modal_negative_control_check_cmd(
    evidence: Path = typer.Option(
        ...,
        "--evidence",
        help="Hook-disabled Modal vLLM/LMCache evidence zip or extracted run directory.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_MODAL_NEGATIVE_CONTROL_OUT,
        "--out",
        help="Output directory for the hook-disabled Modal LMCache control report.",
    ),
    require_restart: bool = typer.Option(
        False,
        "--require-restart",
        help="Require vLLM stop/start and LMCache reconnect evidence.",
    ),
    min_fresh_requests: int = typer.Option(
        1,
        "--min-fresh-requests",
        help="Minimum fresh burst request count required in summary.json.",
    ),
    min_stale_requests: int = typer.Option(
        1,
        "--min-stale-requests",
        help="Minimum stale burst request count required in summary.json.",
    ),
    min_concurrency: int = typer.Option(
        1,
        "--min-concurrency",
        help="Minimum Modal traffic concurrency required in summary.json.",
    ),
    min_stale_hit_tokens: int = typer.Option(
        1,
        "--min-stale-hit-tokens",
        help="Minimum stale LMCache hit tokens required when the hook is disabled.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the hook-disabled control reproduces stale reuse.",
    ),
) -> None:
    """Check a hook-disabled Modal LMCache run reproduces unsafe stale reuse."""

    try:
        report = validate_modal_lmcache_negative_control_evidence(
            evidence_path=evidence,
            out_dir=out,
            require_restart=require_restart,
            min_fresh_requests=min_fresh_requests,
            min_stale_requests=min_stale_requests,
            min_concurrency=min_concurrency,
            min_stale_hit_tokens=min_stale_hit_tokens,
        )
    except ValueError as exc:
        console.print(f"[red]Modal LMCache negative-control check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Modal LMCache negative-control check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_modal_evidence_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-modal-hook-effect-check")
def stale_kv_lmcache_modal_hook_effect_check_cmd(
    hook_enabled_evidence: Path = typer.Option(
        ...,
        "--hook-enabled-evidence",
        help="Hook-enabled Modal vLLM/LMCache evidence zip or extracted run directory.",
    ),
    hook_disabled_evidence: Path = typer.Option(
        ...,
        "--hook-disabled-evidence",
        help="Hook-disabled Modal vLLM/LMCache evidence zip or extracted run directory.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_MODAL_HOOK_EFFECT_OUT,
        "--out",
        help="Output directory for the Modal LMCache hook-effect report.",
    ),
    require_restart: bool = typer.Option(
        False,
        "--require-restart",
        help="Require vLLM stop/start and LMCache reconnect evidence.",
    ),
    min_fresh_requests: int = typer.Option(
        1,
        "--min-fresh-requests",
        help="Minimum fresh burst request count required in both summaries.",
    ),
    min_stale_requests: int = typer.Option(
        1,
        "--min-stale-requests",
        help="Minimum stale burst request count required in both summaries.",
    ),
    min_concurrency: int = typer.Option(
        1,
        "--min-concurrency",
        help="Minimum Modal traffic concurrency required in both summaries.",
    ),
    min_hook_disabled_stale_hit_tokens: int = typer.Option(
        1,
        "--min-hook-disabled-stale-hit-tokens",
        help="Minimum stale LMCache hit tokens required in the hook-disabled run.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless matched hook-on/off evidence proves the hook effect.",
    ),
) -> None:
    """Compare matched hook-on/off Modal evidence for stale-reuse blocking."""

    try:
        report = validate_modal_lmcache_hook_effect_evidence(
            hook_enabled_evidence_path=hook_enabled_evidence,
            hook_disabled_evidence_path=hook_disabled_evidence,
            out_dir=out,
            require_restart=require_restart,
            min_fresh_requests=min_fresh_requests,
            min_stale_requests=min_stale_requests,
            min_concurrency=min_concurrency,
            min_hook_disabled_stale_hit_tokens=min_hook_disabled_stale_hit_tokens,
        )
    except ValueError as exc:
        console.print(f"[red]Modal LMCache hook-effect check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Modal LMCache hook-effect check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_modal_hook_effect_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-modal-evidence-matrix")
def stale_kv_lmcache_modal_evidence_matrix_cmd(
    evidence: Optional[list[Path]] = typer.Option(
        None,
        "--evidence",
        help="Modal vLLM/LMCache freshness evidence zip or extracted run directory. Repeatable.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_MODAL_EVIDENCE_MATRIX_OUT,
        "--out",
        help="Output directory for the Modal LMCache evidence matrix.",
    ),
    require_restart: bool = typer.Option(
        False,
        "--require-restart",
        help="Require vLLM restart and LMCache reload/reconnect evidence for every artifact.",
    ),
    min_fresh_requests: int = typer.Option(
        1,
        "--min-fresh-requests",
        min=0,
        help="Minimum fresh burst requests required for every artifact.",
    ),
    min_stale_requests: int = typer.Option(
        1,
        "--min-stale-requests",
        min=0,
        help="Minimum stale burst requests required for every artifact.",
    ),
    min_concurrency: int = typer.Option(
        1,
        "--min-concurrency",
        min=0,
        help="Minimum burst concurrency required for every artifact.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every Modal LMCache evidence artifact passes.",
    ),
) -> None:
    """Build a matrix over multiple Modal vLLM/LMCache freshness artifacts."""

    evidence_paths = tuple(evidence or ())
    if not evidence_paths:
        console.print("[red]At least one --evidence path is required.[/red]")
        raise typer.Exit(code=2)
    try:
        report = build_modal_lmcache_evidence_matrix(
            evidence_paths=evidence_paths,
            out_dir=out,
            require_restart=require_restart,
            min_fresh_requests=min_fresh_requests,
            min_stale_requests=min_stale_requests,
            min_concurrency=min_concurrency,
        )
    except ValueError as exc:
        console.print(f"[red]Modal LMCache evidence matrix failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Modal LMCache evidence matrix failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_modal_evidence_matrix_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-lmcache-proof-dossier")
def stale_kv_lmcache_proof_dossier_cmd(
    request: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_FIXTURE,
        "--request",
        help="JSON/JSONL fresh/stale capability requests for the LMCache proof dossier.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_LMCACHE_DOSSIER_OUT,
        "--out",
        help="Output directory for the LMCache proof dossier packet.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every nested LMCache proof-dossier component passes.",
    ),
) -> None:
    """Bundle the LMCache capability shim and persistence proofs into one claim packet."""

    try:
        report = run_stale_kv_lmcache_proof_dossier(
            request_path=request,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV LMCache proof dossier failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV LMCache proof dossier failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_lmcache_dossier_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle")
def stale_kv_oracle_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL oracle request file with stored and expected namespace/source refs.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ORACLE_OUT,
        "--out",
        help="Output directory for stale_kv_oracle_report.json/.md and decisions JSONL.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when the oracle denies reuse or fails closed.",
    ),
) -> None:
    """Evaluate runtime cache-hit reuse requests with the stale-KV oracle."""

    try:
        report = run_stale_kv_oracle_batch(
            request_path=request,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV oracle failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV oracle failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_oracle_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-adapter-replay")
def stale_kv_adapter_replay_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL oracle cache-hit request file to map to adapter runtime actions.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ADAPTER_REPLAY_OUT,
        "--out",
        help="Output directory for adapter replay report and sanitized action events.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Adapter mode: observe records would-recompute actions; enforce emits fail-closed actions.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for oracle-denied cache hits in enforce mode.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the adapter replay contract passes.",
    ),
) -> None:
    """Map stale-KV oracle decisions to concrete adapter runtime actions."""

    try:
        report = run_stale_kv_adapter_replay(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            mode=mode,
            deny_policy=deny_policy,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV adapter replay failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV adapter replay failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_adapter_replay_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-adapter-client-check")
def stale_kv_adapter_client_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file to send through the adapter client.",
    ),
    target_url: Optional[str] = typer.Option(
        None,
        "--target-url",
        help="Optional adapter base URL or full /v1/stale-kv/adapt endpoint. Omit for in-process reference mode.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ADAPTER_CLIENT_CHECK_OUT,
        "--out",
        help="Output directory for adapter client report and sanitized action events.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Adapter mode: observe records would-recompute actions; enforce emits fail-closed actions.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for oracle-denied or fail-closed cache hits in enforce mode.",
    ),
    timeout_seconds: float = typer.Option(
        5.0,
        "--timeout-seconds",
        min=0.1,
        help="Per-request adapter client timeout when --target-url is supplied.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the adapter client check passes without warnings.",
    ),
) -> None:
    """Exercise the reference stale-KV adapter client boundary."""

    try:
        report = run_stale_kv_adapter_client_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            target_url=target_url,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV adapter client check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV adapter client check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_adapter_client_check_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-hook-check")
def stale_kv_runtime_hook_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file to verify before KV reuse.",
    ),
    target_url: Optional[str] = typer.Option(
        None,
        "--target-url",
        help="Optional adapter base URL or full /v1/stale-kv/adapt endpoint. Omit for in-process reference mode.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_HOOK_OUT,
        "--out",
        help="Output directory for runtime hook report and sanitized decisions.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Hook mode: observe records risky reuse; enforce blocks stale or ambiguous reuse.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale, ambiguous, or fail-closed cache hits in enforce mode.",
    ),
    timeout_seconds: float = typer.Option(
        5.0,
        "--timeout-seconds",
        min=0.1,
        help="Per-request adapter timeout when --target-url is supplied.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the runtime hook check passes without warnings.",
    ),
) -> None:
    """Verify a stale-KV runtime hook blocks unsafe reuse before cache hit reuse."""

    try:
        report = run_stale_kv_runtime_hook_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            target_url=target_url,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime hook check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime hook check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_hook_check_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-trace-check")
def stale_kv_runtime_trace_check_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL runtime trace containing hook decisions and KV/cache reuse events.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_TRACE_OUT,
        "--out",
        help="Output directory for runtime trace hook-coverage report.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every observed KV/cache reuse has a prior non-blocking hook decision.",
    ),
) -> None:
    """Verify runtime traces prove hook invocation before KV/cache reuse."""

    try:
        report = run_stale_kv_runtime_trace_check(
            trace_path=trace,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime trace check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime trace check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_trace_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-adjustment-check")
def stale_kv_runtime_adjustment_check_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL runtime trace containing blocking hook actions and runtime outcomes.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_ADJUSTMENT_OUT,
        "--out",
        help="Output directory for runtime adjustment obedience report.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every blocking hook action has matching adjustment evidence.",
    ),
) -> None:
    """Verify runtime traces prove recompute/reject/invalidate actions were obeyed."""

    try:
        report = run_stale_kv_runtime_adjustment_check(
            trace_path=trace,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime adjustment check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime adjustment check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_adjustment_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-proof")
def stale_kv_runtime_proof_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="JSON/JSONL runtime trace containing hook decisions, KV/cache reuse, and runtime outcomes.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_PROOF_OUT,
        "--out",
        help="Output directory for the runtime proof packet, claim, and manifest.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the runtime proof packet passes without warnings.",
    ),
) -> None:
    """Write a claim-level packet for stale-KV runtime invocation and obedience."""

    try:
        report = run_stale_kv_runtime_proof_packet(
            trace_path=trace,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime proof failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime proof failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_proof_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-bridge-check")
def stale_kv_runtime_bridge_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file to exercise through the bridge.",
    ),
    target_url: Optional[str] = typer.Option(
        None,
        "--target-url",
        help="Optional adapter base URL or full /v1/stale-kv/adapt endpoint. Omit for in-process reference mode.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_BRIDGE_OUT,
        "--out",
        help="Output directory for bridge trace, report, and nested proof packet.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Bridge mode: observe records would-recompute actions; enforce emits fail-closed outcomes.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale, ambiguous, or fail-closed cache hits in enforce mode.",
    ),
    timeout_seconds: float = typer.Option(
        5.0,
        "--timeout-seconds",
        min=0.1,
        help="Per-request adapter timeout when --target-url is supplied.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the bridge emits a passing proof-compatible trace.",
    ),
) -> None:
    """Exercise the reference runtime bridge and prove the emitted trace."""

    try:
        report = run_stale_kv_runtime_bridge_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            target_url=target_url,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime bridge check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime bridge check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_bridge_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-runtime-executor-check")
def stale_kv_runtime_executor_check_cmd(
    request: Path = typer.Option(
        ...,
        "--request",
        help="JSON/JSONL runtime cache-hit request file to execute through the reference KV cache.",
    ),
    target_url: Optional[str] = typer.Option(
        None,
        "--target-url",
        help="Optional adapter base URL or full /v1/stale-kv/adapt endpoint. Omit for in-process reference mode.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_RUNTIME_EXECUTOR_OUT,
        "--out",
        help="Output directory for executor trace, cache-operation report, and nested proof packet.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Executor mode: observe records would-recompute actions; enforce applies non-reuse operations.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for stale, ambiguous, or fail-closed cache hits in enforce mode.",
    ),
    timeout_seconds: float = typer.Option(
        5.0,
        "--timeout-seconds",
        min=0.1,
        help="Per-request adapter timeout when --target-url is supplied.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the executor applies actions and the nested proof passes.",
    ),
) -> None:
    """Apply adapter actions to a mutable reference KV cache and prove the trace."""

    try:
        report = run_stale_kv_runtime_executor_check(
            request_path=request,
            contract_path=contract,
            out_dir=out,
            target_url=target_url,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV runtime executor check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV runtime executor check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_runtime_executor_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle-replay")
def stale_kv_oracle_replay_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized stale-KV scenario file or directory to replay through the oracle.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ORACLE_REPLAY_OUT,
        "--out",
        help="Output directory for oracle replay report and sanitized decisions JSONL.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when replay finds stale answers the oracle would prevent.",
    ),
) -> None:
    """Counterfactually replay cache hits through the stale-KV oracle."""

    try:
        report = run_stale_kv_oracle_replay(
            trace_path=trace,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV oracle replay failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV oracle replay failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_oracle_replay_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle-enforce")
def stale_kv_oracle_enforce_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized stale-KV scenario file or directory to transform through oracle enforcement.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ORACLE_ENFORCE_OUT,
        "--out",
        help="Output directory for enforced trace and before/after reports.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero when enforcement changes stale-answer metrics or warns.",
    ),
) -> None:
    """Write an oracle-enforced trace and compare before/after stale-KV metrics."""

    try:
        report = run_stale_kv_oracle_enforce_replay(
            trace_path=trace,
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV oracle enforcement replay failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV oracle enforcement replay failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_oracle_enforce_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle-stress")
def stale_kv_oracle_stress_cmd(
    cases: int = typer.Option(
        24,
        "--cases",
        min=2,
        help="Number of deterministic stale/fresh oracle stress cases to generate.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ORACLE_STRESS_OUT,
        "--out",
        help="Output directory for generated stress cases and reports.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every generated stale/fresh invariant passes.",
    ),
) -> None:
    """Stress the stale-KV oracle with deterministic generated stale/fresh cases."""

    try:
        report = run_stale_kv_oracle_stress(
            contract_path=contract,
            out_dir=out,
            cases=cases,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV oracle stress failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV oracle stress failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_oracle_stress_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle-faults")
def stale_kv_oracle_faults_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ORACLE_FAULT_OUT,
        "--out",
        help="Output directory for generated oracle fault requests and reports.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every generated oracle-boundary fault passes.",
    ),
) -> None:
    """Fault-inject the stale-KV oracle request boundary."""

    try:
        report = run_stale_kv_oracle_fault_injection(
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV oracle fault injection failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV oracle fault injection failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_oracle_fault_injection_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-adapter-server")
def stale_kv_adapter_server_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Adapter sidecar bind host."),
    port: int = typer.Option(8092, "--port", help="Adapter sidecar bind port."),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Adapter mode: observe records would-recompute actions; enforce emits fail-closed actions.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Runtime action for oracle-denied cache hits in enforce mode.",
    ),
    event_log: Optional[Path] = typer.Option(
        DEFAULT_STALE_KV_ADAPTER_EVENT_LOG,
        "--event-log",
        help="Optional JSONL file for sanitized adapter action events.",
    ),
) -> None:
    """Run a local stale-KV adapter action sidecar."""

    console.print(f"Stale KV adapter listening on http://{host}:{port}/v1/stale-kv/adapt")
    try:
        run_stale_kv_adapter_server(
            host=host,
            port=port,
            contract_path=contract,
            mode=mode,
            deny_policy=deny_policy,
            event_log_path=event_log,
        )
    except KeyboardInterrupt:
        console.print("Stale KV adapter stopped.")


@app.command("stale-kv-adapter-conformance")
def stale_kv_adapter_conformance_cmd(
    target_url: str = typer.Option(
        ...,
        "--target-url",
        help="Adapter base URL or full /v1/stale-kv/adapt endpoint to test.",
    ),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ADAPTER_CONFORMANCE_OUT,
        "--out",
        help="Output directory for adapter conformance report and generated requests.",
    ),
    mode: Literal["observe", "enforce"] = typer.Option(
        "enforce",
        "--mode",
        help="Expected adapter mode.",
    ),
    deny_policy: Literal["recompute", "reject", "invalidate"] = typer.Option(
        "recompute",
        "--deny-policy",
        help="Expected runtime action for oracle-denied cache hits in enforce mode.",
    ),
    timeout_seconds: float = typer.Option(
        5.0,
        "--timeout-seconds",
        min=0.1,
        help="Per-request adapter conformance timeout.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless every live adapter conformance probe passes.",
    ),
) -> None:
    """Run deterministic stale-KV adapter conformance probes against a live endpoint."""

    try:
        report = run_stale_kv_adapter_conformance(
            target_url=target_url,
            contract_path=contract,
            out_dir=out,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV adapter conformance failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV adapter conformance failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_adapter_conformance_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-adapter-contract")
def stale_kv_adapter_contract_cmd(
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    out: Path = typer.Option(
        DEFAULT_STALE_KV_ADAPTER_CONTRACT_OUT,
        "--out",
        help="Output directory for adapter contract, OpenAPI, examples, and manifest.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero unless the adapter contract packet is safe and complete.",
    ),
) -> None:
    """Export a shareable stale-KV adapter integration contract packet."""

    try:
        report = run_stale_kv_adapter_contract_packet(
            contract_path=contract,
            out_dir=out,
        )
    except ValueError as exc:
        console.print(f"[red]Stale KV adapter contract export failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Stale KV adapter contract export failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_stale_kv_adapter_contract_packet_report(report)
    if strict and report.status != "pass":
        raise typer.Exit(code=2)


@app.command("stale-kv-oracle-server")
def stale_kv_oracle_server_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Oracle bind host."),
    port: int = typer.Option(8091, "--port", help="Oracle bind port."),
    contract: Path = typer.Option(
        DEFAULT_STALE_KV_CONTRACT,
        "--contract",
        help="YAML/JSON fail-closed stale-KV freshness contract.",
    ),
    decision_log: Optional[Path] = typer.Option(
        None,
        "--decision-log",
        help="Optional JSONL file for sanitized oracle decisions.",
    ),
) -> None:
    """Run a local read-only stale-KV freshness oracle sidecar."""

    console.print(f"Stale KV oracle listening on http://{host}:{port}/v1/stale-kv/decide")
    try:
        run_stale_kv_oracle_server(
            host=host,
            port=port,
            contract_path=contract,
            decision_log_path=decision_log,
        )
    except KeyboardInterrupt:
        console.print("Stale KV oracle stopped.")


@app.command("policy-pack")
def policy_pack_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized agent trace file or directory to replay and autotune.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output directory for profile.json, policy.yaml, replay CSV, and report.",
    ),
    worker: list[str] = typer.Option(
        [],
        "--worker",
        help="Optional worker id. Repeat to override inferred workers.",
    ),
    lease_ms: list[int] = typer.Option(
        [],
        "--lease-ms",
        help="Lease candidate in milliseconds. Repeatable; defaults to built-in grid.",
    ),
    min_prefix_tokens: list[int] = typer.Option(
        [],
        "--min-prefix-tokens",
        help="Minimum reusable-prefix token candidate. Repeatable; defaults to built-in grid.",
    ),
) -> None:
    """Emit a report-only runtime policy pack from a sanitized agent trace."""

    lease_candidates = tuple(lease_ms) if lease_ms else DEFAULT_POLICY_SWEEP_LEASE_MS
    min_prefix_candidates = (
        tuple(min_prefix_tokens) if min_prefix_tokens else DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS
    )
    try:
        replay = run_policy_replay_lab(
            trace_path=trace,
            out_dir=out / "policy_replay_lab",
            workers=worker,
        )
        autotune = run_policy_autotune(
            trace_path=trace,
            out_dir=out / "policy_autotune",
            workers=worker,
            lease_ms_candidates=lease_candidates,
            min_prefix_tokens_candidates=min_prefix_candidates,
        )
        _write_trace_policy_pack(
            out=out,
            trace_path=trace,
            replay=replay,
            autotune=autotune,
        )
        validation = validate_policy_pack(pack_dir=out)
    except Exception as exc:
        console.print(f"[red]Policy pack failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    policy_pack = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    routing = policy_pack["routing"]
    recommended_policy = str(routing["policy"])
    winner_label = (
        recommended_policy
        if recommended_policy != "phase-locality-lease"
        else (
            f"{recommended_policy}@{routing['lease_ms']}ms/"
            f"min_prefix={routing['min_prefix_tokens']}"
        )
    )
    table = Table(title="Locality Policy Pack")
    table.add_column("Artifact", no_wrap=True)
    table.add_column("Path", overflow="fold")
    table.add_row("Profile", str(out / "profile.json"))
    table.add_row("Trace check", str(out / "agent_trace_check.md"))
    table.add_row("Policy", str(out / "policy.yaml"))
    table.add_row("Manifest", str(out / "manifest.json"))
    table.add_row("Replay CSV", str(out / "replay_results.csv"))
    if (out / "packet_summary.json").exists():
        table.add_row("Packet summary", str(out / "packet_summary.json"))
    table.add_row("Report", str(out / "report.md"))
    table.add_row("Pack check", str(validation.outputs["markdown"]))
    console.print(table)
    console.print(f"Recommended policy: {winner_label}")
    console.print(f"Validation: {validation.status}")
    console.print(f"Open the report: {out / 'report.md'}")
    if validation.status == "fail":
        raise typer.Exit(code=2)


@app.command("policy-pack-check")
def policy_pack_check_cmd(
    pack: Path = typer.Option(
        ...,
        "--pack",
        help="Policy pack directory or .zip archive containing profile.json and policy.yaml.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for policy_pack_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a report-only runtime policy pack before sharing or applying it."""

    try:
        if pack.is_file() and pack.suffix.lower() == ".zip":
            validation = validate_policy_pack_archive(
                archive_path=pack,
                out_dir=out or pack.parent / f"{pack.stem}_policy_pack_check",
            )
        else:
            validation = validate_policy_pack(pack_dir=pack, out_dir=out)
    except Exception as exc:
        console.print(f"[red]Policy pack check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_policy_pack_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


@app.command("policy-pack-archive")
def policy_pack_archive_cmd(
    pack: Path = typer.Option(
        ...,
        "--pack",
        help="Validated policy pack directory to archive.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output .zip path for the shareable policy pack archive.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Refuse to archive packs with warnings as well as failures.",
    ),
) -> None:
    """Validate and zip a report-only runtime policy pack for sharing."""

    try:
        archive = create_policy_pack_archive(pack_dir=pack, archive_path=out, strict=strict)
    except ValueError as exc:
        console.print(f"[red]Policy pack archive failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Policy pack archive failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Policy Pack Archive")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Archive", str(archive.archive_path))
    table.add_row("Validation", archive.validation.status)
    table.add_row("Artifacts", str(archive.artifact_count))
    console.print(table)
    console.print(f"Archive: {archive.archive_path}")


def _print_policy_pack_validation(validation: PolicyPackValidationReport) -> None:
    table = Table(title="Locality Policy Pack Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("trace-check")
def trace_check_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized agent trace file or directory containing agent_trace.jsonl.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for agent_trace_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Preflight an agent trace for privacy, replayability, and routing signal."""

    try:
        validation = validate_agent_trace(trace_path=trace, out_dir=out)
    except Exception as exc:
        console.print(f"[red]Trace check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_trace_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_trace_validation(validation: TraceValidationReport) -> None:
    table = Table(title="Locality Agent Trace Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


def _print_context_waste_report(report: ContextWasteReport) -> None:
    payload = context_waste_report_to_dict(report)
    _print_context_waste_payload(payload, report_path=report.outputs["markdown"])


def _print_context_waste_payload(payload: dict[str, Any], *, report_path: Path) -> None:
    metrics = {
        str(metric.get("name")): metric
        for metric in payload.get("metrics", [])
        if isinstance(metric, dict)
    }
    table = Table(title="Locality Context Waste")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Basis", no_wrap=True)
    for name in (
        "repeated_context_traffic_percent",
        "cacheable_prefix_tokens",
        "duplicate_request_tokens",
        "stale_context_tokens",
        "missed_cache_reuse_tokens",
        "tool_gap_prewarm_tokens",
        "estimated_wasted_prefill_ms",
    ):
        metric = metrics.get(name)
        if metric is None:
            continue
        value = metric.get("value")
        unit = str(metric.get("unit", ""))
        if isinstance(value, (int, float)):
            rendered_value = f"{float(value):.3f}".rstrip("0").rstrip(".")
            if unit.startswith("percent"):
                rendered_value += "%"
        else:
            rendered_value = str(value)
        table.add_row(str(metric.get("label", name)), rendered_value, str(metric.get("basis", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Action", no_wrap=True)
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Evidence", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("action", "")),
            str(item.get("priority", "")),
            str(item.get("evidence", "")),
        )
    console.print(recommendation_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report_path}")


def _print_stale_kv_bench_report(report: StaleKvBenchReport) -> None:
    payload = stale_kv_bench_report_to_dict(report)
    metrics = {
        str(metric.get("name")): metric
        for metric in payload.get("metrics", [])
        if isinstance(metric, dict)
    }
    table = Table(title="Locality Stale KV Benchmark")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Unit")
    table.add_column("Basis", no_wrap=True)
    for name in (
        "stale_answer_rate_percent",
        "stale_answer_count",
        "stale_kv_read_count",
        "tokens_at_risk",
        "fail_closed_event_count",
        "recompute_tokens",
        "recompute_fraction_percent",
    ):
        metric = metrics.get(name)
        if metric is None:
            continue
        value = metric.get("value")
        rendered_value = (
            f"{float(value):.3f}".rstrip("0").rstrip(".")
            if isinstance(value, (int, float))
            else str(value)
        )
        table.add_row(
            str(metric.get("label", name)),
            rendered_value,
            str(metric.get("unit", "")),
            str(metric.get("basis", "")),
        )
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_suite_report(report: StaleKvBenchSuiteReport) -> None:
    payload = stale_kv_bench_suite_report_to_dict(report)
    metrics = {
        str(metric.get("name")): metric
        for metric in payload.get("metrics", [])
        if isinstance(metric, dict)
    }
    table = Table(title="Locality Stale KV Suite")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Unit")
    table.add_column("Basis", no_wrap=True)
    for name in (
        "scenario_failure_rate_percent",
        "suite_stale_answer_rate_percent",
        "suite_conditional_false_hit_rate_percent",
        "suite_tokens_at_risk",
        "suite_fail_closed_event_count",
        "suite_recompute_tokens",
    ):
        metric = metrics.get(name)
        if metric is None:
            continue
        value = metric.get("value")
        rendered_value = (
            f"{float(value):.3f}".rstrip("0").rstrip(".")
            if isinstance(value, (int, float))
            else str(value)
        )
        table.add_row(
            str(metric.get("label", name)),
            rendered_value,
            str(metric.get("unit", "")),
            str(metric.get("basis", "")),
        )
    console.print(table)

    scenario_table = Table(title="Scenarios")
    scenario_table.add_column("Scenario")
    scenario_table.add_column("Status", no_wrap=True)
    scenario_table.add_column("Stale Rate", justify="right")
    scenario_table.add_column("False-Hit Rate", justify="right")
    scenario_table.add_column("Tokens At Risk", justify="right")
    for item in payload.get("scenario_reports", []):
        if not isinstance(item, dict):
            continue
        scenario_table.add_row(
            str(item.get("scenario", "")),
            str(item.get("status", "")),
            f"{float(item.get('stale_answer_rate_percent', 0.0)):.3f}%",
            f"{float(item.get('conditional_false_hit_rate_percent', 0.0)):.3f}%",
            f"{float(item.get('tokens_at_risk', 0.0)):.0f}",
        )
    console.print(scenario_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_evidence_report(report: StaleKvEvidenceReport) -> None:
    payload = stale_kv_evidence_report_to_dict(report)
    check_table = Table(title="Locality Stale KV Evidence")
    check_table.add_column("Check")
    check_table.add_column("Status", no_wrap=True)
    check_table.add_column("Evidence", overflow="fold")
    for item in payload.get("checks", []):
        if not isinstance(item, dict):
            continue
        check_table.add_row(
            str(item.get("name", "")),
            str(item.get("status", "")),
            str(item.get("evidence", "")),
        )
    console.print(check_table)

    metrics = {
        str(metric.get("name")): metric
        for metric in payload.get("metrics", [])
        if isinstance(metric, dict)
    }
    metric_table = Table(title="Coverage")
    metric_table.add_column("Metric")
    metric_table.add_column("Value", justify="right")
    metric_table.add_column("Unit")
    for name in (
        "answer_provenance_coverage_percent",
        "cache_hit_coverage_percent",
        "cache_outcome_coverage_percent",
        "kv_provenance_coverage_percent",
        "kv_token_coverage_percent",
        "recompute_evidence_coverage_percent",
        "timing_coverage_percent",
    ):
        metric = metrics.get(name)
        if metric is None:
            continue
        value = metric.get("value")
        rendered_value = (
            f"{float(value):.3f}".rstrip("0").rstrip(".")
            if isinstance(value, (int, float))
            else str(value)
        )
        metric_table.add_row(
            str(metric.get("label", name)),
            rendered_value,
            str(metric.get("unit", "")),
        )
    console.print(metric_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_contract_report(report: FreshnessContractValidationReport) -> None:
    payload = stale_kv_freshness_contract_report_to_dict(report)
    check_table = Table(title="Locality Stale KV Freshness Contract")
    check_table.add_column("Check")
    check_table.add_column("Status", no_wrap=True)
    check_table.add_column("Evidence", overflow="fold")
    for item in payload.get("checks", []):
        if not isinstance(item, dict):
            continue
        check_table.add_row(
            str(item.get("name", "")),
            str(item.get("status", "")),
            str(item.get("evidence", "")),
        )
    console.print(check_table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_workflow_report(report: StaleKvWorkflowReport) -> None:
    payload = stale_kv_workflow_report_to_dict(report)
    table = Table(title="Locality Stale KV Workflow")
    table.add_column("Component")
    table.add_column("Status", no_wrap=True)
    table.add_column("Report", overflow="fold")
    components = payload.get("component_reports", {})
    if isinstance(components, dict):
        for name in ("evidence", "contract", "suite"):
            item = components.get(name)
            if not isinstance(item, dict):
                continue
            table.add_row(
                name,
                str(item.get("status", "")),
                str(item.get("markdown", "")),
            )
    console.print(table)

    decision = payload.get("decision", {})
    decision_table = Table(title="Decision")
    decision_table.add_column("Action")
    decision_table.add_column("Rationale", overflow="fold")
    if isinstance(decision, dict):
        decision_table.add_row(
            str(decision.get("action", "")),
            str(decision.get("rationale", "")),
        )
    console.print(decision_table)
    console.print(f"Status: {payload.get('status')}")
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_probe_report(report: StaleKvProbeReport) -> None:
    payload = stale_kv_probe_report_to_dict(report)
    table = Table(title="Locality Stale KV Black-Box Probe")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Status", str(payload.get("status", "")))
    evidence = payload.get("evidence", {})
    if isinstance(evidence, dict):
        table.add_row("Workflow Decision", str(evidence.get("workflow_decision", "")))
    console.print(table)

    calls = payload.get("calls", [])
    if isinstance(calls, list) and calls:
        call_table = Table(title="Calls")
        call_table.add_column("Label")
        call_table.add_column("Latency ms", justify="right")
        call_table.add_column("Observed Version")
        for item in calls:
            if not isinstance(item, dict):
                continue
            call_table.add_row(
                str(item.get("label", "")),
                f"{float(item.get('latency_ms', 0.0)):.3f}",
                str(item.get("observed_version", "")),
            )
        console.print(call_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_native_merge_report(report: StaleKvNativeMergeReport) -> None:
    payload = stale_kv_native_merge_report_to_dict(report)
    table = Table(title="Locality Stale KV Native Cache Merge")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    evidence = payload.get("evidence", {})
    if isinstance(evidence, dict):
        table.add_row("Workflow Decision", str(evidence.get("workflow_decision", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Native Events", str(summary.get("native_event_count", 0)))
        table.add_row("Native Hits", str(summary.get("native_hit_count", 0)))
        table.add_row("Native Stores", str(summary.get("native_store_count", 0)))
        table.add_row("Upgraded Answers", str(summary.get("upgraded_answer_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_guard_sim_report(report: StaleKvGuardSimReport) -> None:
    payload = stale_kv_guard_sim_report_to_dict(report)
    table = Table(title="Locality Stale KV Guard Simulation")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Cache Decisions", str(summary.get("cache_decision_count", 0)))
        table.add_row("Reuse", str(summary.get("reuse_decision_count", 0)))
        table.add_row("Invalidate", str(summary.get("invalidate_decision_count", 0)))
        table.add_row("Recompute", str(summary.get("recompute_decision_count", 0)))
        table.add_row("Investigate", str(summary.get("investigate_decision_count", 0)))
        table.add_row(
            "Preventable Stale Answers",
            str(summary.get("preventable_stale_answer_count", 0)),
        )
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_namespace_audit_report(report: StaleKvNamespaceAuditReport) -> None:
    payload = stale_kv_namespace_audit_report_to_dict(report)
    table = Table(title="Locality Stale KV Namespace Audit")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Cache Decisions", str(summary.get("cache_decision_count", 0)))
        table.add_row("Allow Reuse", str(summary.get("allow_reuse_count", 0)))
        table.add_row("Deny Reuse", str(summary.get("deny_reuse_count", 0)))
        table.add_row(
            "Deny Missing Namespace",
            str(summary.get("deny_missing_namespace_count", 0)),
        )
        table.add_row("Namespace Rotations", str(summary.get("namespace_rotation_count", 0)))
        table.add_row("Stale Hits Denied", str(summary.get("stale_hit_denied_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_capability_report(report: StaleKvCapabilityReport) -> None:
    payload = stale_kv_capability_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Evidence Complete", str(summary.get("evidence_complete_count", 0)))
        table.add_row("Missing Evidence", str(summary.get("missing_evidence_count", 0)))
        table.add_row("Capability Matches", str(summary.get("capability_match_count", 0)))
        table.add_row("Capability Mismatches", str(summary.get("capability_mismatch_count", 0)))
        table.add_row("Reuse Allowed", str(summary.get("reuse_allowed_count", 0)))
        table.add_row("Reuse Denied", str(summary.get("reuse_denied_count", 0)))
        table.add_row("Invalid Stored Capabilities", str(summary.get("invalid_stored_capability_count", 0)))
        table.add_row("Invalid Expected Capabilities", str(summary.get("invalid_expected_capability_count", 0)))
        table.add_row("False Allows", str(summary.get("false_allow_count", 0)))
        table.add_row("Oracle Disagreements", str(summary.get("oracle_disagreement_count", 0)))
        table.add_row("Tokens Allowed", str(summary.get("tokens_allowed", 0)))
        table.add_row("Tokens Denied", str(summary.get("tokens_denied", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_capability_cache_report(report: StaleKvCapabilityCacheReport) -> None:
    payload = stale_kv_capability_cache_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Cache")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Cache Reads", str(summary.get("cache_read_count", 0)))
        table.add_row("Cache Reads Denied", str(summary.get("cache_read_denied_count", 0)))
        table.add_row("Cache Writes", str(summary.get("cache_write_count", 0)))
        table.add_row("Cache Evictions", str(summary.get("cache_evict_count", 0)))
        table.add_row("Request Rejects", str(summary.get("request_reject_count", 0)))
        table.add_row("Capability Matches", str(summary.get("capability_match_count", 0)))
        table.add_row("Capability Mismatches", str(summary.get("capability_mismatch_count", 0)))
        table.add_row("Missing-Evidence Denies", str(summary.get("missing_evidence_deny_count", 0)))
        table.add_row("Tampered-Capability Denies", str(summary.get("tampered_capability_deny_count", 0)))
        table.add_row("Stale-Capability Denies", str(summary.get("stale_capability_deny_count", 0)))
        table.add_row("Unsafe Reads", str(summary.get("unsafe_read_count", 0)))
        table.add_row("Nested Proof", str(summary.get("proof_status", "")))
        table.add_row("Tokens Reused", str(summary.get("tokens_reused", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
        table.add_row("Tokens Rejected", str(summary.get("tokens_rejected", 0)))
        table.add_row("Tokens Invalidated", str(summary.get("tokens_invalidated", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Runtime trace: {report.outputs['runtime_trace_jsonl']}")
    console.print(f"Operations: {report.outputs['operations_jsonl']}")
    console.print(f"Proof: {report.proof_report.outputs['markdown']}")


def _print_stale_kv_capability_revocation_report(
    report: StaleKvCapabilityRevocationReport,
) -> None:
    payload = stale_kv_capability_revocation_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Revocation")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("KV Writes", str(summary.get("kv_write_count", 0)))
        table.add_row("Source Updates", str(summary.get("source_update_count", 0)))
        table.add_row("Source Mutations", str(summary.get("source_mutation_count", 0)))
        table.add_row("Revocations", str(summary.get("revocation_count", 0)))
        table.add_row("Cache Reads", str(summary.get("cache_read_event_count", 0)))
        table.add_row("Allowed Reads", str(summary.get("allowed_read_count", 0)))
        table.add_row("Reads After Revocation", str(summary.get("post_revocation_read_count", 0)))
        table.add_row("Unknown-Block Reads", str(summary.get("unknown_block_read_count", 0)))
        table.add_row("Tokens Revoked", str(summary.get("tokens_revoked", 0)))
        table.add_row("Tokens Read Allowed", str(summary.get("tokens_read_allowed", 0)))
        table.add_row(
            "Tokens Read After Revocation",
            str(summary.get("tokens_read_after_revocation", 0)),
        )
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_capability_contract_packet_report(
    report: StaleKvCapabilityContractPacketReport,
) -> None:
    payload = stale_kv_capability_contract_packet_to_dict(report)
    table = Table(title="Locality Stale KV Capability Contract")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Check Endpoint", str(summary.get("capability_check_endpoint", "")))
        table.add_row("Mutation Endpoint", str(summary.get("source_mutation_endpoint", "")))
        table.add_row("Namespace Fields", str(summary.get("required_namespace_field_count", 0)))
        table.add_row("Runtime Obligations", str(summary.get("runtime_obligation_count", 0)))
        table.add_row("Examples", str(summary.get("example_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_capability_runtime_report(
    report: StaleKvCapabilityRuntimeReport,
) -> None:
    payload = stale_kv_capability_runtime_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Runtime")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("KV Writes", str(summary.get("kv_write_count", 0)))
        table.add_row("Capability Checks", str(summary.get("capability_check_count", 0)))
        table.add_row("Cache Reads", str(summary.get("cache_read_count", 0)))
        table.add_row("Protected Cache Reads", str(summary.get("protected_cache_read_count", 0)))
        table.add_row("Missing Capability Checks", str(summary.get("missing_capability_check_count", 0)))
        table.add_row("Denied-Read Violations", str(summary.get("denied_read_violation_count", 0)))
        table.add_row("Source Mutations", str(summary.get("source_mutation_count", 0)))
        table.add_row("Revocations Required", str(summary.get("revocation_required_count", 0)))
        table.add_row("Missing Revocations", str(summary.get("missing_revocation_count", 0)))
        table.add_row("Reads After Revocation", str(summary.get("read_after_revocation_count", 0)))
        table.add_row("Unsafe Events", str(summary.get("unsafe_event_count", 0)))
        table.add_row(
            "Direct Evidence",
            f"{float(summary.get('direct_evidence_percent', 0.0)):.3f}%",
        )
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Read checks: {report.outputs['reads_jsonl']}")
    console.print(f"Revocation checks: {report.outputs['revocations_jsonl']}")


def _print_stale_kv_capability_proof_report(
    report: StaleKvCapabilityProofReport,
) -> None:
    payload = stale_kv_capability_proof_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Proof")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    claim = payload.get("claim", {})
    summary = claim.get("summary", {}) if isinstance(claim, dict) else {}
    if isinstance(summary, dict):
        table.add_row(
            "Direct Capability Evidence",
            f"{float(summary.get('direct_capability_evidence_percent', 0.0)):.3f}%",
        )
        table.add_row("KV Writes", str(summary.get("kv_write_count", 0)))
        table.add_row("Capability Checks", str(summary.get("capability_check_count", 0)))
        table.add_row("Protected Cache Reads", str(summary.get("protected_cache_read_count", 0)))
        table.add_row("Denied-Read Violations", str(summary.get("denied_read_violation_count", 0)))
        table.add_row("Revocations Required", str(summary.get("revocation_required_count", 0)))
        table.add_row("Revocations Observed", str(summary.get("revocation_observed_count", 0)))
        table.add_row("Missing Revocations", str(summary.get("missing_revocation_count", 0)))
        table.add_row("Runtime Unsafe Reuse", str(summary.get("runtime_proof_unsafe_reuse_count", 0)))
        table.add_row("Tokens Protected", str(summary.get("tokens_protected", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Claim: {report.outputs['claim_json']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_capability_adversary_report(
    report: StaleKvCapabilityAdversaryReport,
) -> None:
    payload = stale_kv_capability_adversary_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Adversary Suite")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Cases", str(summary.get("case_count", 0)))
        table.add_row("Expected Pass", str(summary.get("expected_pass_count", 0)))
        table.add_row("Expected Fail", str(summary.get("expected_fail_count", 0)))
        table.add_row("Passed Cases", str(summary.get("passed_case_count", 0)))
        table.add_row("Failed Cases", str(summary.get("failed_case_count", 0)))
        table.add_row("False Allows", str(summary.get("false_allow_count", 0)))
        table.add_row("False Blocks", str(summary.get("false_block_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Results: {report.outputs['results_jsonl']}")
    console.print(f"Generated traces: {report.generated_trace_dir}")


def _print_stale_kv_capability_native_report(
    report: StaleKvCapabilityNativeReport,
) -> None:
    payload = stale_kv_capability_native_report_to_dict(report)
    table = Table(title="Locality Stale KV Capability Native Bridge")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Native Events", str(summary.get("native_event_count", 0)))
        table.add_row("Capability Events", str(summary.get("capability_event_count", 0)))
        table.add_row("Normalized Events", str(summary.get("normalized_event_count", 0)))
        table.add_row("Native KV Writes", str(summary.get("native_kv_write_count", 0)))
        table.add_row("Native Cache Reads", str(summary.get("native_cache_read_count", 0)))
        table.add_row("Native Evicts", str(summary.get("native_evict_count", 0)))
        table.add_row("Source Mutations", str(summary.get("source_mutation_count", 0)))
        table.add_row("Capability Checks", str(summary.get("capability_check_count", 0)))
        table.add_row("Invalid Capabilities", str(summary.get("invalid_capability_count", 0)))
        table.add_row("Nested Proof", str(summary.get("proof_status", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Normalized trace: {report.outputs['normalized_trace_jsonl']}")
    console.print(f"Proof: {report.proof_report.outputs['markdown']}")


def _print_stale_kv_capability_patch_kit_report(
    report: StaleKvCapabilityPatchKitReport,
) -> None:
    payload = stale_kv_capability_patch_kit_to_dict(report)
    table = Table(title="Locality Stale KV Capability Patch Kit")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        runtime_targets = summary.get("runtime_targets", [])
        target_text = (
            ", ".join(str(target) for target in runtime_targets)
            if isinstance(runtime_targets, list)
            else ""
        )
        table.add_row("Runtime Targets", target_text)
        table.add_row("Hooks", str(summary.get("hook_count", 0)))
        table.add_row("Required Events", str(summary.get("required_event_count", 0)))
        table.add_row("Verification Gates", str(summary.get("verification_command_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Hook interface: {report.outputs['runtime_hook_interface_py']}")
    console.print(f"Event schema: {report.outputs['runtime_event_schema_json']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_capability_patch_acceptance_report(
    report: StaleKvCapabilityPatchAcceptanceReport,
) -> None:
    payload = stale_kv_capability_patch_acceptance_to_dict(report)
    table = Table(title="Patch Acceptance")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Runtime", str(payload.get("runtime", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        missing_events = summary.get("missing_event_types", [])
        missing_text = (
            ", ".join(str(event_type) for event_type in missing_events)
            if isinstance(missing_events, list)
            else ""
        )
        table.add_row("Normalized Events", str(summary.get("normalized_event_count", 0)))
        table.add_row("Runtime Label Events", str(summary.get("runtime_label_count", 0)))
        table.add_row("Capability Checks", str(summary.get("capability_check_count", 0)))
        table.add_row("Protected Cache Reads", str(summary.get("protected_cache_read_count", 0)))
        table.add_row("Denied-Read Violations", str(summary.get("denied_read_violation_count", 0)))
        table.add_row("Missing Events", missing_text or "none")
        table.add_row("Nested Bridge", str(summary.get("nested_bridge_status", "")))
        table.add_row("Nested Proof", str(summary.get("nested_proof_status", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Nested bridge: {report.native_bridge_report.outputs['markdown']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_lmcache_shim_report(report: StaleKvLmcacheShimReport) -> None:
    payload = stale_kv_lmcache_shim_report_to_dict(report)
    table = Table(title="LMCache Capability Shim")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("LMCache Stores", str(summary.get("lmcache_store_count", 0)))
        table.add_row("LMCache Hits", str(summary.get("lmcache_hit_count", 0)))
        table.add_row("LMCache Evicts", str(summary.get("lmcache_evict_count", 0)))
        table.add_row("Runtime Recomputes", str(summary.get("runtime_recompute_count", 0)))
        table.add_row("Capability Allows", str(summary.get("capability_allow_count", 0)))
        table.add_row("Capability Denies", str(summary.get("capability_deny_count", 0)))
        table.add_row("Unsafe Denied Reads", str(summary.get("unsafe_denied_read_count", 0)))
        table.add_row("Nested Acceptance", str(summary.get("acceptance_status", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Native events: {report.outputs['native_events_jsonl']}")
    console.print(f"Capability events: {report.outputs['capability_events_jsonl']}")
    console.print(f"Acceptance: {report.acceptance_report.outputs['markdown']}")


def _print_stale_kv_lmcache_persistence_report(
    report: StaleKvLmcachePersistenceReport,
) -> None:
    payload = stale_kv_lmcache_persistence_report_to_dict(report)
    table = Table(title="LMCache Persistence")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Restarts", str(summary.get("restart_count", 0)))
        table.add_row("Persisted Blocks", str(summary.get("persisted_block_count", 0)))
        table.add_row("Restored Blocks", str(summary.get("restored_block_count", 0)))
        table.add_row("LMCache Hits", str(summary.get("lmcache_hit_count", 0)))
        table.add_row("LMCache Evicts", str(summary.get("lmcache_evict_count", 0)))
        table.add_row(
            "Stale Denied After Restart",
            str(summary.get("stale_denied_after_restart_count", 0)),
        )
        table.add_row("Unsafe Restored Reads", str(summary.get("unsafe_restored_read_count", 0)))
        table.add_row("Nested Acceptance", str(summary.get("acceptance_status", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Snapshot: {report.outputs['snapshot_json']}")
    console.print(f"Native events: {report.outputs['native_events_jsonl']}")
    console.print(f"Acceptance: {report.acceptance_report.outputs['markdown']}")


def _print_stale_kv_lmcache_upstream_report(
    report: StaleKvLmcacheUpstreamReport,
) -> None:
    payload = stale_kv_lmcache_upstream_report_to_dict(report)
    table = Table(title="LMCache Upstream Key Boundary")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    source = payload.get("source", {})
    if isinstance(source, dict):
        lmcache = source.get("lmcache", {})
        if isinstance(lmcache, dict):
            table.add_row("LMCache Source", str(lmcache.get("source_label", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Restarts", str(summary.get("restart_count", 0)))
        table.add_row("LMCache Stores", str(summary.get("lmcache_store_count", 0)))
        table.add_row("LMCache Hits", str(summary.get("lmcache_hit_count", 0)))
        table.add_row("LMCache Evicts", str(summary.get("lmcache_evict_count", 0)))
        table.add_row(
            "Stale Denied After Restart",
            str(summary.get("stale_denied_after_restart_count", 0)),
        )
        table.add_row("Capability-Tagged Keys", str(summary.get("capability_tagged_key_count", 0)))
        table.add_row("Key Roundtrip Failures", str(summary.get("key_roundtrip_failure_count", 0)))
        table.add_row("Method Patch", str(summary.get("method_patch_status", "")))
        table.add_row(
            "Engine Lookup Hooks",
            str(summary.get("engine_lookup_path_exercised_count", 0)),
        )
        table.add_row(
            "Baseline Stale Hit Tokens",
            str(summary.get("baseline_untagged_stale_hit_tokens", 0)),
        )
        table.add_row("Patched Fresh Hit Tokens", str(summary.get("patched_fresh_hit_tokens", 0)))
        table.add_row("Patched Stale Hit Tokens", str(summary.get("patched_stale_hit_tokens", 0)))
        table.add_row("Nested Acceptance", str(summary.get("acceptance_status", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Snapshot: {report.outputs['snapshot_json']}")
    console.print(f"Native events: {report.outputs['native_events_jsonl']}")
    console.print(f"Acceptance: {report.acceptance_report.outputs['markdown']}")


def _print_stale_kv_lmcache_patch_candidate_report(
    report: StaleKvLmcachePatchCandidateReport,
) -> None:
    payload = stale_kv_lmcache_patch_candidate_report_to_dict(report)
    table = Table(title="LMCache Patch Candidate Proof")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    source = payload.get("source", {})
    if isinstance(source, dict):
        lmcache = source.get("lmcache", {})
        patch = source.get("patch", {})
        if isinstance(lmcache, dict):
            table.add_row("LMCache Source", str(lmcache.get("source_label", "")))
            table.add_row("LMCache Ref", str(lmcache.get("ref") or "auto"))
        if isinstance(patch, dict):
            table.add_row("Patch SHA-256", str(patch.get("sha256", ""))[:16] + "...")
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row(
            "Baseline Stale Hit Tokens",
            str(summary.get("baseline_untagged_stale_hit_tokens", 0)),
        )
        table.add_row("Patched Fresh Hit Tokens", str(summary.get("patched_fresh_hit_tokens", 0)))
        table.add_row("Patched Stale Hit Tokens", str(summary.get("patched_stale_hit_tokens", 0)))
        table.add_row("TokenDatabase Hook Loaded", str(summary.get("token_database_hook_loaded", "")))
        table.add_row(
            "LMCacheEngine Monkeypatched",
            str(summary.get("lmcache_engine_lookup_monkeypatched", "")),
        )
        table.add_row(
            "Real Storage Contains",
            str(summary.get("storage_manager_batched_contains_real_method", "")),
        )
        table.add_row("Benchmark Iterations", str(summary.get("benchmark_iterations", 0)))
        table.add_row(
            "Baseline Key us/key",
            f"{float(summary.get('baseline_key_construction_us_per_key', 0.0)):.3f}",
        )
        table.add_row(
            "Hooked Key us/key",
            f"{float(summary.get('hooked_key_construction_us_per_key', 0.0)):.3f}",
        )
        table.add_row(
            "Hook Overhead us/key",
            f"{float(summary.get('hook_overhead_us_per_key', 0.0)):.3f}",
        )
        table.add_row(
            "Hook Overhead %",
            f"{float(summary.get('hook_overhead_pct', 0.0)):.2f}",
        )
        table.add_row(
            "LMCacheEngine.store Monkeypatched",
            str(summary.get("lmcache_engine_store_monkeypatched", "")),
        )
        table.add_row(
            "Store Capability Tag",
            str(summary.get("store_path_stored_key_capability_tag_present", "")),
        )
        table.add_row(
            "Store Fresh Lookup Tokens",
            str(summary.get("store_path_fresh_lookup_hit_tokens", 0)),
        )
        table.add_row(
            "Store Stale Lookup Tokens",
            str(summary.get("store_path_stale_lookup_hit_tokens", 0)),
        )
        table.add_row(
            "Store Fresh Retrieve Tokens",
            str(summary.get("store_path_fresh_retrieve_tokens", 0)),
        )
        table.add_row(
            "Store Stale Retrieve Tokens",
            str(summary.get("store_path_stale_retrieve_tokens", 0)),
        )
    console.print(table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_lmcache_modal_evidence_report(
    report: ModalLmcacheEvidenceReport,
) -> None:
    payload = modal_lmcache_evidence_report_to_dict(report)
    title = (
        "Modal LMCache Negative Control"
        if "negative-control" in str(payload.get("schema", ""))
        else "Modal LMCache Freshness Evidence"
    )
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Evidence", str(payload.get("evidence_path", "")))
    table.add_row("Summary Member", str(payload.get("summary_member", "")))
    table.add_row("Require Restart", str(payload.get("require_restart", "")))
    metrics = payload.get("metrics", {})
    if isinstance(metrics, dict):
        table.add_row("Model", str(metrics.get("model", "")))
        table.add_row("GPU", str(metrics.get("gpu", "")))
        table.add_row("Concurrency", str(metrics.get("concurrency", 0)))
        table.add_row("Fresh Requests", str(metrics.get("fresh_requests", 0)))
        table.add_row("Stale Requests", str(metrics.get("stale_requests", 0)))
        table.add_row("Fresh Hit Tokens", str(metrics.get("fresh_hit_tokens", 0)))
        table.add_row("Stale Hit Tokens", str(metrics.get("stale_hit_tokens", 0)))
        table.add_row(
            "Fresh After Stale Hit Tokens",
            str(metrics.get("fresh_after_stale_hit_tokens", 0)),
        )
        table.add_row("Storage Backend", str(metrics.get("storage_backend", "")))
        table.add_row("Server Restarts", str(metrics.get("server_restart_count", 0)))
        table.add_row(
            "Request Config Hook Enabled",
            str(metrics.get("request_configs_hook_enabled", "")),
        )
    console.print(table)

    checks_table = Table(title="Modal LMCache Checks")
    checks_table.add_column("Status", no_wrap=True)
    checks_table.add_column("Check")
    checks_table.add_column("Evidence", overflow="fold")
    for check in payload.get("checks", []):
        if not isinstance(check, dict):
            continue
        checks_table.add_row(
            str(check.get("status", "")),
            str(check.get("name", "")),
            str(check.get("evidence", "")),
        )
    console.print(checks_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_lmcache_modal_hook_effect_report(
    report: ModalLmcacheHookEffectReport,
) -> None:
    payload = modal_lmcache_hook_effect_report_to_dict(report)
    comparison = payload.get("comparison", {})
    table = Table(title="Modal LMCache Hook Effect")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    if isinstance(comparison, dict):
        table.add_row("Comparable", str(comparison.get("comparable", "")))
        table.add_row(
            "Hook Enabled Stale Hits",
            str(comparison.get("hook_enabled_stale_hit_tokens", 0)),
        )
        table.add_row(
            "Hook Disabled Stale Hits",
            str(comparison.get("hook_disabled_stale_hit_tokens", 0)),
        )
        table.add_row(
            "Stale Hit Delta",
            str(comparison.get("stale_hit_delta_tokens", 0)),
        )
        table.add_row(
            "Hook Enabled Fresh Hits",
            str(comparison.get("hook_enabled_fresh_hit_tokens", 0)),
        )
        table.add_row(
            "Hook Disabled Fresh Hits",
            str(comparison.get("hook_disabled_fresh_hit_tokens", 0)),
        )
    console.print(table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Hook-enabled report: {report.hook_enabled_report.outputs['markdown']}")
    console.print(f"Hook-disabled report: {report.hook_disabled_report.outputs['markdown']}")


def _print_stale_kv_lmcache_modal_evidence_matrix_report(
    report: ModalLmcacheEvidenceMatrixReport,
) -> None:
    payload = modal_lmcache_evidence_matrix_report_to_dict(report)
    table = Table(title="Modal LMCache Evidence Matrix")
    table.add_column("Status", no_wrap=True)
    table.add_column("Backend", no_wrap=True)
    table.add_column("Fresh", justify="right")
    table.add_column("Stale", justify="right")
    table.add_column("Conc", justify="right")
    table.add_column("Fresh Hits", justify="right")
    table.add_column("Stale Hits", justify="right")
    table.add_column("Restarts", justify="right")
    for row in payload.get("rows", []):
        if not isinstance(row, dict):
            continue
        table.add_row(
            str(row.get("status", "")),
            str(row.get("storage_backend", "")),
            str(row.get("fresh_requests", "")),
            str(row.get("stale_requests", "")),
            str(row.get("concurrency", "")),
            str(row.get("fresh_hit_tokens", "")),
            str(row.get("stale_hit_tokens", "")),
            str(row.get("server_restart_count", "")),
        )
    console.print(table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Matrix JSON: {report.outputs['json']}")


def _print_stale_kv_lmcache_dossier_report(
    report: StaleKvLmcacheDossierReport,
) -> None:
    payload = stale_kv_lmcache_dossier_report_to_dict(report)
    table = Table(title="LMCache Proof Dossier")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    component_status = payload.get("component_status", {})
    if isinstance(component_status, dict):
        table.add_row("Patch Kit", str(component_status.get("patch_kit", "")))
        table.add_row("Shim", str(component_status.get("lmcache_shim", "")))
        table.add_row("Shim Acceptance", str(component_status.get("lmcache_shim_acceptance", "")))
        table.add_row("Persistence", str(component_status.get("lmcache_persistence", "")))
        table.add_row(
            "Persistence Acceptance",
            str(component_status.get("lmcache_persistence_acceptance", "")),
        )
        table.add_row(
            "Upstream Patch Candidate",
            str(component_status.get("lmcache_upstream_patch_candidate", "")),
        )
    claim = payload.get("claim", {})
    if isinstance(claim, dict):
        summary = claim.get("summary", {})
        if isinstance(summary, dict):
            table.add_row("LMCache Hits", str(summary.get("lmcache_hit_count", 0)))
            table.add_row("Stale Denials", str(summary.get("stale_denial_count", 0)))
            table.add_row(
                "Stale Denied After Restart",
                str(summary.get("stale_denied_after_restart_count", 0)),
            )
            table.add_row(
                "Modal Redis Stress Fresh Hits",
                str(summary.get("modal_redis_stress_fresh_hit_tokens", 0)),
            )
            table.add_row(
                "Modal Redis Stress Stale Hits",
                str(summary.get("modal_redis_stress_stale_hit_tokens", 0)),
            )
            table.add_row(
                "Modal Matrix Fresh Hits",
                str(summary.get("modal_evidence_matrix_total_fresh_hit_tokens", 0)),
            )
            table.add_row(
                "Modal Matrix Stale Hits",
                str(summary.get("modal_evidence_matrix_total_stale_hit_tokens", 0)),
            )
            table.add_row("Unsafe Restored Reads", str(summary.get("unsafe_restored_read_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Claim: {report.outputs['claim_json']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_oracle_report(report: StaleKvOracleBatchReport) -> None:
    payload = stale_kv_oracle_batch_report_to_dict(report)
    table = Table(title="Locality Stale KV Oracle")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Decisions", str(summary.get("decision_count", 0)))
        table.add_row("Allow Reuse", str(summary.get("allow_reuse_count", 0)))
        table.add_row("Deny Reuse", str(summary.get("deny_reuse_count", 0)))
        table.add_row(
            "Deny Missing Namespace",
            str(summary.get("deny_missing_namespace_count", 0)),
        )
        table.add_row("Enforced", str(summary.get("enforced_count", 0)))
        table.add_row("Tokens Denied", str(summary.get("tokens_denied", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_adapter_replay_report(report: StaleKvAdapterReplayReport) -> None:
    payload = stale_kv_adapter_replay_report_to_dict(report)
    table = Table(title="Locality Stale KV Adapter Replay")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Oracle Enforced", str(summary.get("oracle_enforced_count", 0)))
        table.add_row("Reuse Actions", str(summary.get("adapter_reuse_count", 0)))
        table.add_row("Observe Reuse Actions", str(summary.get("adapter_observe_reuse_count", 0)))
        table.add_row("Recompute Actions", str(summary.get("adapter_recompute_count", 0)))
        table.add_row("Reject Actions", str(summary.get("adapter_reject_count", 0)))
        table.add_row("Invalidate Actions", str(summary.get("adapter_invalidate_count", 0)))
        table.add_row("Fail-Closed Actions", str(summary.get("fail_closed_action_count", 0)))
        table.add_row("Contract Violations", str(summary.get("adapter_violation_count", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_adapter_client_check_report(
    report: StaleKvAdapterClientCheckReport,
) -> None:
    payload = stale_kv_adapter_client_check_report_to_dict(report)
    table = Table(title="Locality Stale KV Adapter Client")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    table.add_row("Target", str(payload.get("target_url", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Remote Calls", str(summary.get("remote_request_count", 0)))
        table.add_row("Local Decisions", str(summary.get("local_decision_count", 0)))
        table.add_row(
            "Transport Fallbacks",
            str(summary.get("fail_closed_transport_count", 0)),
        )
        table.add_row("Malformed Fallbacks", str(summary.get("malformed_response_count", 0)))
        table.add_row("Reuse Actions", str(summary.get("adapter_reuse_count", 0)))
        table.add_row("Recompute Actions", str(summary.get("adapter_recompute_count", 0)))
        table.add_row("Reject Actions", str(summary.get("adapter_reject_count", 0)))
        table.add_row("Invalidate Actions", str(summary.get("adapter_invalidate_count", 0)))
        table.add_row("Contract Violations", str(summary.get("adapter_violation_count", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_runtime_hook_check_report(
    report: StaleKvRuntimeHookCheckReport,
) -> None:
    payload = stale_kv_runtime_hook_check_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Hook")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    table.add_row("Target", str(payload.get("target_url", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Remote Calls", str(summary.get("remote_request_count", 0)))
        table.add_row("Local Decisions", str(summary.get("local_decision_count", 0)))
        table.add_row("Reuse Allowed", str(summary.get("reuse_allowed_count", 0)))
        table.add_row("Reuse Blocked", str(summary.get("reuse_blocked_count", 0)))
        table.add_row("Stale Reuse Prevented", str(summary.get("stale_reuse_prevented_count", 0)))
        table.add_row("Observed Risky Reuse", str(summary.get("observed_risky_reuse_count", 0)))
        table.add_row("Unsafe Reuse", str(summary.get("unsafe_reuse_count", 0)))
        table.add_row("Contract Mismatches", str(summary.get("contract_mismatch_count", 0)))
        table.add_row("Transport Fallbacks", str(summary.get("fail_closed_transport_count", 0)))
        table.add_row("Fresh Reuse Blocked", str(summary.get("fresh_reuse_blocked_count", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_runtime_trace_report(
    report: StaleKvRuntimeTraceReport,
) -> None:
    payload = stale_kv_runtime_trace_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Trace")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Hook Decisions", str(summary.get("hook_decision_count", 0)))
        table.add_row("Cache Reuse Events", str(summary.get("cache_reuse_event_count", 0)))
        table.add_row("Protected Reuse", str(summary.get("protected_reuse_count", 0)))
        table.add_row("Hook Coverage", f"{float(summary.get('hook_coverage_percent', 0.0)):.1f}%")
        table.add_row("Missing Hooks", str(summary.get("missing_hook_decision_count", 0)))
        table.add_row("Late Hooks", str(summary.get("late_hook_decision_count", 0)))
        table.add_row("Denied-Reuse Violations", str(summary.get("denied_reuse_violation_count", 0)))
        table.add_row("Blocking Hooks", str(summary.get("blocking_hook_count", 0)))
        table.add_row(
            "Blocked Without Reuse",
            str(summary.get("blocking_hook_without_reuse_count", 0)),
        )
        table.add_row("Unsafe Reuse", str(summary.get("unsafe_reuse_count", 0)))
        table.add_row("Tokens Protected", str(summary.get("tokens_protected", 0)))
        table.add_row("Tokens Unprotected", str(summary.get("tokens_unprotected", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_runtime_adjustment_report(
    report: StaleKvRuntimeAdjustmentReport,
) -> None:
    payload = stale_kv_runtime_adjustment_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Adjustment")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Blocking Actions", str(summary.get("adjustment_required_count", 0)))
        table.add_row("Adjustments Verified", str(summary.get("adjustment_verified_count", 0)))
        table.add_row("Adjustments Missing", str(summary.get("adjustment_missing_count", 0)))
        table.add_row("Denied-Reuse Violations", str(summary.get("denied_reuse_violation_count", 0)))
        table.add_row("Unsafe Adjustments", str(summary.get("unsafe_adjustment_count", 0)))
        table.add_row(
            "Verification",
            f"{float(summary.get('adjustment_verification_percent', 0.0)):.1f}%",
        )
        table.add_row(
            "Recompute Verified",
            f"{summary.get('recompute_verified_count', 0)}/{summary.get('recompute_required_count', 0)}",
        )
        table.add_row(
            "Reject Verified",
            f"{summary.get('reject_verified_count', 0)}/{summary.get('reject_required_count', 0)}",
        )
        table.add_row(
            "Invalidate Verified",
            f"{summary.get('invalidate_verified_count', 0)}/{summary.get('invalidate_required_count', 0)}",
        )
        table.add_row("Tokens Adjusted", str(summary.get("tokens_adjusted", 0)))
        table.add_row("Tokens Missing Adjustment", str(summary.get("tokens_missing_adjustment", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_runtime_proof_report(
    report: StaleKvRuntimeProofReport,
) -> None:
    payload = stale_kv_runtime_proof_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Proof")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    component_status = payload.get("component_status", {})
    if isinstance(component_status, dict):
        table.add_row(
            "Pre-Reuse Hook Invocation",
            str(component_status.get("pre_reuse_hook_invocation", "")),
        )
        table.add_row(
            "Blocking Action Obedience",
            str(component_status.get("blocking_action_obedience", "")),
        )
    claim = payload.get("claim", {})
    summary = claim.get("summary", {}) if isinstance(claim, dict) else {}
    if isinstance(summary, dict):
        table.add_row("Hook Coverage", f"{float(summary.get('hook_coverage_percent', 0.0)):.1f}%")
        table.add_row(
            "Adjustment Verification",
            f"{float(summary.get('adjustment_verification_percent', 0.0)):.1f}%",
        )
        table.add_row("Unsafe Reuse", str(summary.get("unsafe_reuse_count", 0)))
        table.add_row("Missing Hooks", str(summary.get("missing_hook_decision_count", 0)))
        table.add_row("Late Hooks", str(summary.get("late_hook_decision_count", 0)))
        table.add_row("Denied-Reuse Violations", str(summary.get("denied_reuse_violation_count", 0)))
        table.add_row("Missing Adjustments", str(summary.get("adjustment_missing_count", 0)))
        table.add_row("Tokens Protected", str(summary.get("tokens_protected", 0)))
        table.add_row("Tokens Adjusted", str(summary.get("tokens_adjusted", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Claim: {report.outputs['claim_json']}")
    console.print(f"Manifest: {report.outputs['manifest_json']}")


def _print_stale_kv_runtime_bridge_report(
    report: StaleKvRuntimeBridgeReport,
) -> None:
    payload = stale_kv_runtime_bridge_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Bridge")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    table.add_row("Target", str(payload.get("target_url", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Hook Events", str(summary.get("hook_event_count", 0)))
        table.add_row("Runtime Outcomes", str(summary.get("runtime_outcome_event_count", 0)))
        table.add_row("Nested Proof", str(summary.get("proof_status", "")))
        table.add_row("Reuse Actions", str(summary.get("adapter_reuse_count", 0)))
        table.add_row("Recompute Actions", str(summary.get("adapter_recompute_count", 0)))
        table.add_row("Reject Actions", str(summary.get("adapter_reject_count", 0)))
        table.add_row("Invalidate Actions", str(summary.get("adapter_invalidate_count", 0)))
        table.add_row("Transport Fallbacks", str(summary.get("fail_closed_transport_count", 0)))
        table.add_row("Malformed Fallbacks", str(summary.get("malformed_response_count", 0)))
        table.add_row("Tokens Reused", str(summary.get("tokens_reused", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
        table.add_row("Tokens Rejected", str(summary.get("tokens_rejected", 0)))
        table.add_row("Tokens Invalidated", str(summary.get("tokens_invalidated", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Runtime trace: {report.outputs['runtime_trace_jsonl']}")
    console.print(f"Proof: {report.proof_report.outputs['markdown']}")


def _print_stale_kv_runtime_executor_report(
    report: StaleKvRuntimeExecutorReport,
) -> None:
    payload = stale_kv_runtime_executor_report_to_dict(report)
    table = Table(title="Locality Stale KV Runtime Executor")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    table.add_row("Target", str(payload.get("target_url", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Requests", str(summary.get("request_count", 0)))
        table.add_row("Cache Reads", str(summary.get("cache_read_count", 0)))
        table.add_row("Cache Writes", str(summary.get("cache_write_count", 0)))
        table.add_row("Cache Evictions", str(summary.get("cache_evict_count", 0)))
        table.add_row("Request Rejects", str(summary.get("request_reject_count", 0)))
        table.add_row("Skipped Reuse", str(summary.get("skip_reuse_count", 0)))
        table.add_row("Blocked Reuse Obeyed", str(summary.get("blocked_reuse_obeyed_count", 0)))
        table.add_row("Unsafe Blocked Reads", str(summary.get("unsafe_blocked_read_count", 0)))
        table.add_row("Nested Proof", str(summary.get("proof_status", "")))
        table.add_row("Tokens Reused", str(summary.get("tokens_reused", 0)))
        table.add_row("Tokens Recomputed", str(summary.get("tokens_recomputed", 0)))
        table.add_row("Tokens Rejected", str(summary.get("tokens_rejected", 0)))
        table.add_row("Tokens Invalidated", str(summary.get("tokens_invalidated", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")
    console.print(f"Runtime trace: {report.outputs['runtime_trace_jsonl']}")
    console.print(f"Operations: {report.outputs['operations_jsonl']}")
    console.print(f"Proof: {report.proof_report.outputs['markdown']}")


def _print_stale_kv_adapter_conformance_report(
    report: StaleKvAdapterConformanceReport,
) -> None:
    payload = stale_kv_adapter_conformance_report_to_dict(report)
    table = Table(title="Locality Stale KV Adapter Conformance")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    table.add_row("Mode", str(payload.get("mode", "")))
    table.add_row("Deny Policy", str(payload.get("deny_policy", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Cases", str(summary.get("case_count", 0)))
        table.add_row("Passed Cases", str(summary.get("passed_case_count", 0)))
        table.add_row("Failed Cases", str(summary.get("failed_case_count", 0)))
        table.add_row("Transport Errors", str(summary.get("transport_error_count", 0)))
        table.add_row("Expected Enforcement", str(summary.get("enforce_expected_case_count", 0)))
        table.add_row("Observed Reuse", str(summary.get("observed_reuse_count", 0)))
        table.add_row("Observed Recompute", str(summary.get("observed_recompute_count", 0)))
        table.add_row("Observed Reject", str(summary.get("observed_reject_count", 0)))
        table.add_row("Observed Invalidate", str(summary.get("observed_invalidate_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_adapter_contract_packet_report(
    report: StaleKvAdapterContractPacketReport,
) -> None:
    payload = stale_kv_adapter_contract_packet_to_dict(report)
    table = Table(title="Locality Stale KV Adapter Contract")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Endpoint", str(summary.get("endpoint", "")))
        table.add_row("Health Endpoint", str(summary.get("health_endpoint", "")))
        table.add_row("Namespace Fields", str(summary.get("required_namespace_field_count", 0)))
        table.add_row("Examples", str(summary.get("example_count", 0)))
        table.add_row("Conformance", str(summary.get("conformance_command", "")))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_oracle_replay_report(report: StaleKvOracleReplayReport) -> None:
    payload = stale_kv_oracle_replay_report_to_dict(report)
    table = Table(title="Locality Stale KV Oracle Replay")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Oracle Decisions", str(summary.get("oracle_decision_count", 0)))
        table.add_row("Allow Reuse", str(summary.get("allow_reuse_count", 0)))
        table.add_row("Deny Reuse", str(summary.get("deny_reuse_count", 0)))
        table.add_row(
            "Deny Missing Namespace",
            str(summary.get("deny_missing_namespace_count", 0)),
        )
        table.add_row("Stale Answers", str(summary.get("stale_answer_event_count", 0)))
        table.add_row(
            "Stale Answers Prevented",
            str(summary.get("stale_answer_prevented_count", 0)),
        )
        table.add_row("Tokens Denied", str(summary.get("tokens_denied", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_oracle_enforce_report(report: StaleKvOracleEnforceReport) -> None:
    payload = stale_kv_oracle_enforce_report_to_dict(report)
    table = Table(title="Locality Stale KV Oracle Enforcement Replay")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row(
            "Original Stale Rate",
            f"{float(summary.get('original_stale_answer_rate_percent', 0.0)):.3f}%",
        )
        table.add_row(
            "Enforced Stale Rate",
            f"{float(summary.get('enforced_stale_answer_rate_percent', 0.0)):.3f}%",
        )
        table.add_row(
            "Stale Rate Delta",
            f"{float(summary.get('stale_answer_rate_delta_percent', 0.0)):.3f} pp",
        )
        table.add_row("Oracle Denied Answers", str(summary.get("oracle_denied_answer_count", 0)))
        table.add_row("Recompute Tokens Added", str(summary.get("recompute_tokens_added", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_oracle_stress_report(report: StaleKvOracleStressReport) -> None:
    payload = stale_kv_oracle_stress_report_to_dict(report)
    table = Table(title="Locality Stale KV Oracle Stress")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Generated Cases", str(summary.get("scenario_count", 0)))
        table.add_row("Stale Cases", str(summary.get("stale_case_count", 0)))
        table.add_row("Fresh Cases", str(summary.get("fresh_case_count", 0)))
        table.add_row("Expected Denials", str(summary.get("expected_denied_answer_count", 0)))
        table.add_row("Oracle Denials", str(summary.get("oracle_denied_answer_count", 0)))
        table.add_row("Missed Stale Denials", str(summary.get("missed_stale_denial_count", 0)))
        table.add_row("False Positive Denials", str(summary.get("false_positive_denial_count", 0)))
        table.add_row(
            "Enforced Stale Rate",
            f"{float(summary.get('enforced_stale_answer_rate_percent', 0.0)):.3f}%",
        )
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _print_stale_kv_oracle_fault_injection_report(
    report: StaleKvOracleFaultInjectionReport,
) -> None:
    payload = stale_kv_oracle_fault_injection_report_to_dict(report)
    table = Table(title="Locality Stale KV Oracle Fault Injection")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", str(payload.get("status", "")))
    summary = payload.get("summary", {})
    if isinstance(summary, dict):
        table.add_row("Fault Cases", str(summary.get("case_count", 0)))
        table.add_row("Allow Controls", str(summary.get("allow_control_case_count", 0)))
        table.add_row("Source Version Faults", str(summary.get("source_version_fault_count", 0)))
        table.add_row("Namespace Drift", str(summary.get("namespace_drift_case_count", 0)))
        table.add_row("Missing Namespace", str(summary.get("missing_namespace_case_count", 0)))
        table.add_row("Incomplete Requests", str(summary.get("incomplete_request_case_count", 0)))
        table.add_row("Correct Actions", str(summary.get("correct_action_count", 0)))
        table.add_row("Correct Enforcement", str(summary.get("correct_enforcement_count", 0)))
        table.add_row("Diagnostic Matches", str(summary.get("diagnostic_match_count", 0)))
        table.add_row("Failed Cases", str(summary.get("failed_case_count", 0)))
    console.print(table)

    recommendation_table = Table(title="Recommendations")
    recommendation_table.add_column("Priority", no_wrap=True)
    recommendation_table.add_column("Title")
    recommendation_table.add_column("Rationale", overflow="fold")
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        recommendation_table.add_row(
            str(item.get("priority", "")),
            str(item.get("title", "")),
            str(item.get("rationale", "")),
        )
    console.print(recommendation_table)
    console.print(f"Report: {report.outputs['markdown']}")


def _context_waste_report_path(source: Path) -> Path | None:
    if source.is_file() and source.name == "context_waste_report.json":
        return source
    if source.is_dir():
        candidate = source / "context_waste_report.json"
        if candidate.exists():
            return candidate
    return None


def _write_demo_policy_pack(
    *,
    out: Path,
    trace_path: Path,
    proof_evidence_path: Path,
    replay: Any,
    autotune: Any,
    proof: Any,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    validate_agent_trace(trace_path=trace_path, out_dir=out)
    winner = autotune.winner
    lease_ms = winner.lease_ms if winner.lease_ms is not None else DEFAULT_AGENT_LOCALITY_LEASE_MS
    min_prefix_tokens = winner.min_prefix_tokens if winner.min_prefix_tokens is not None else 0
    generated_at = datetime.now(UTC).isoformat()
    profile = {
        "schema": "locality-agent-performance-profile-v1",
        "generated_at": generated_at,
        "source": {
            "trace": _shareable_path_label(
                trace_path,
                placeholder="<bundled-demo-trace>",
            ),
            "proof_evidence": _shareable_path_label(
                proof_evidence_path,
                placeholder="<bundled-demo-proof-evidence>",
            ),
        },
        "workload": {
            "kind": "bundled-demo",
            "request_count": replay.request_count,
            "routed_request_count": replay.routed_request_count,
            "session_count": max(
                result.session_count for result in replay.policies.values()
            ),
            "live_validation_shape": proof.workload_shape,
            "live_validation_model": proof.model,
        },
        "signals": {
            "recommended_policy": winner.policy_name,
            "lease_ms": lease_ms,
            "min_prefix_tokens": min_prefix_tokens,
            "worker_count": len(replay.worker_ids),
        },
    }
    policy_pack = {
        "schema": "locality-runtime-policy-pack-v1",
        "generated_at": generated_at,
        "mode": "report-only",
        "routing": {
            "policy": winner.policy_name,
            "lease_ms": lease_ms,
            "min_prefix_tokens": min_prefix_tokens,
        },
        "safe_optimizations": {
            "deterministic_response_dedup": "report-only",
            "canonicalize_prompt_layout": "report-only",
            "context_compaction": "report-only",
        },
        "evidence": {
            "profile": "profile.json",
            "trace_check_json": "agent_trace_check.json",
            "trace_check_report": "agent_trace_check.md",
            "replay_results": "replay_results.csv",
            "report": "report.md",
            "policy_replay_report": "policy_replay_lab/policy_replay_report.md",
            "policy_autotune_report": "policy_autotune/policy_autotune_report.md",
            "policy_autotune_results": "policy_autotune/results.tsv",
            "policy_autotune_progress": "policy_autotune/progress.json",
            "policy_autotune_best_policy": "policy_autotune/best_policy.json",
            "agent_locality_proof": (
                "agent_locality_skewed_proof/agent_locality_skewed_proof.md"
            ),
        },
    }
    (out / "profile.json").write_text(
        json.dumps(profile, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out / "policy.yaml").write_text(
        yaml.safe_dump(policy_pack, sort_keys=False),
        encoding="utf-8",
    )
    _write_demo_replay_csv(out / "replay_results.csv", replay)
    (out / "report.md").write_text(
        _render_demo_report(
            pack_dir=out,
            replay=replay,
            autotune=autotune,
            proof=proof,
            lease_ms=lease_ms,
            min_prefix_tokens=min_prefix_tokens,
        ),
        encoding="utf-8",
    )
    write_policy_pack_manifest(pack_dir=out)


def _write_demo_replay_csv(path: Path, replay: Any) -> None:
    rows = [
        "policy,worker_counts,session_worker_switch_count,worker_imbalance,"
        "estimated_locality_cache_value_tokens,estimated_missed_locality_cache_value_tokens"
    ]
    for policy, result in replay.policies.items():
        worker_counts = "|".join(
            f"{worker}:{count}" for worker, count in sorted(result.worker_counts.items())
        )
        rows.append(
            ",".join(
                (
                    policy,
                    worker_counts,
                    str(result.session_worker_switch_count),
                    str(result.worker_distribution_imbalance),
                    str(result.estimated_locality_cache_value_tokens),
                    str(result.estimated_missed_locality_cache_value_tokens),
                )
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _weak_routing_evidence_reason(validation: TraceValidationReport) -> str | None:
    weak_checks = {
        check.name
        for check in validation.checks
        if check.status == "warn"
        and check.name in {"routing_context_present", "locality_signal_present"}
    }
    if "routing_context_present" in weak_checks:
        return "insufficient-worker-routing-evidence"
    if "locality_signal_present" in weak_checks:
        return "insufficient-locality-signal"
    return None


def _shareable_path_label(path: Path, *, placeholder: str) -> str:
    if path.is_absolute() or ".." in path.parts:
        return placeholder
    return path.as_posix()


def _source_packet_summary_path(trace_path: Path) -> Path | None:
    candidates = (
        (trace_path / "packet_summary.json",)
        if trace_path.is_dir()
        else (trace_path.parent / "packet_summary.json",)
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _write_trace_policy_pack(
    *,
    out: Path,
    trace_path: Path,
    replay: Any,
    autotune: Any,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    trace_validation = validate_agent_trace(trace_path=trace_path, out_dir=out)
    winner = autotune.winner
    weak_routing_reason = _weak_routing_evidence_reason(trace_validation)
    if weak_routing_reason is None:
        recommended_policy = winner.policy_name
        lease_ms = winner.lease_ms if winner.lease_ms is not None else DEFAULT_AGENT_LOCALITY_LEASE_MS
        min_prefix_tokens = winner.min_prefix_tokens if winner.min_prefix_tokens is not None else 0
    else:
        recommended_policy = NO_ROUTING_CHANGE_POLICY
        lease_ms = 0
        min_prefix_tokens = 0
    generated_at = datetime.now(UTC).isoformat()
    session_count = max(result.session_count for result in replay.policies.values())
    source_packet_summary = _source_packet_summary_path(trace_path)
    profile = {
        "schema": "locality-agent-performance-profile-v1",
        "generated_at": generated_at,
        "source": {
            "trace": _shareable_path_label(trace_path, placeholder="<redacted-trace-source>"),
        },
        "workload": {
            "kind": "sanitized-trace",
            "request_count": replay.request_count,
            "routed_request_count": replay.routed_request_count,
            "session_count": session_count,
        },
        "signals": {
            "recommended_policy": recommended_policy,
            "lease_ms": lease_ms,
            "min_prefix_tokens": min_prefix_tokens,
            "worker_count": len(replay.worker_ids),
            "offline_winner": winner.policy_name,
            "routing_recommendation_reason": weak_routing_reason or "offline-autotune",
        },
    }
    evidence = {
        "profile": "profile.json",
        "trace_check_json": "agent_trace_check.json",
        "trace_check_report": "agent_trace_check.md",
        "replay_results": "replay_results.csv",
        "report": "report.md",
        "policy_replay_report": "policy_replay_lab/policy_replay_report.md",
        "policy_autotune_report": "policy_autotune/policy_autotune_report.md",
        "policy_autotune_results": "policy_autotune/results.tsv",
        "policy_autotune_progress": "policy_autotune/progress.json",
        "policy_autotune_best_policy": "policy_autotune/best_policy.json",
    }
    if source_packet_summary is not None:
        evidence["packet_summary"] = "packet_summary.json"
    policy_pack = {
        "schema": "locality-runtime-policy-pack-v1",
        "generated_at": generated_at,
        "mode": "report-only",
        "routing": {
            "policy": recommended_policy,
            "lease_ms": lease_ms,
            "min_prefix_tokens": min_prefix_tokens,
            "reason": weak_routing_reason or "offline-autotune",
            "offline_winner": winner.policy_name,
        },
        "safe_optimizations": {
            "deterministic_response_dedup": "report-only",
            "canonicalize_prompt_layout": "report-only",
            "context_compaction": "report-only",
        },
        "evidence": evidence,
    }
    (out / "profile.json").write_text(
        json.dumps(profile, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out / "policy.yaml").write_text(
        yaml.safe_dump(policy_pack, sort_keys=False),
        encoding="utf-8",
    )
    _write_demo_replay_csv(out / "replay_results.csv", replay)
    if source_packet_summary is not None:
        shutil.copyfile(source_packet_summary, out / "packet_summary.json")
    (out / "report.md").write_text(
        _render_trace_policy_pack_report(
            pack_dir=out,
            trace_path=trace_path,
            trace_validation=trace_validation,
            replay=replay,
            autotune=autotune,
            recommended_policy=recommended_policy,
            weak_routing_reason=weak_routing_reason,
            lease_ms=lease_ms,
            min_prefix_tokens=min_prefix_tokens,
        ),
        encoding="utf-8",
    )
    write_policy_pack_manifest(pack_dir=out)


def _render_trace_policy_pack_report(
    *,
    pack_dir: Path,
    trace_path: Path,
    trace_validation: TraceValidationReport,
    replay: Any,
    autotune: Any,
    recommended_policy: str,
    weak_routing_reason: str | None,
    lease_ms: int,
    min_prefix_tokens: int,
) -> str:
    lines = [
        "# Locality Policy Pack Report",
        "",
        f"Input trace: `{_shareable_path_label(trace_path, placeholder='<redacted-trace-source>')}`",
        "",
        "This report runs a sanitized trace through Locality's offline replay and "
        "autotune loop, then emits a report-only runtime policy pack. It is a "
        "decision aid, not an automatic production config change.",
        "",
        "## Recommended Policy",
        "",
        "```yaml",
        "routing:",
        f"  policy: {recommended_policy}",
        f"  lease_ms: {lease_ms}",
        f"  min_prefix_tokens: {min_prefix_tokens}",
        f"  reason: {weak_routing_reason or 'offline-autotune'}",
        f"  offline_winner: {autotune.winner.policy_name}",
        "```",
        "",
        (
            "Locality is not recommending a routing change from this trace yet. "
            "The offline replay still ran, but the source trace needs stronger "
            f"evidence first: `{weak_routing_reason}`."
            if weak_routing_reason is not None
            else str(autotune.recommendation["reason"])
        ),
        "",
        "## Source Trace Evidence",
        "",
        *_trace_evidence_table_lines(trace_validation),
        "",
        "## Offline Replay",
        "",
        "| Policy | Worker Counts | Switches | Imbalance | Locality Tokens | Missed Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy, result in replay.policies.items():
        worker_counts = " / ".join(
            str(count) for _, count in sorted(result.worker_counts.items())
        )
        lines.append(
            "| "
            f"`{policy}` | {worker_counts} | {result.session_worker_switch_count} | "
            f"{result.worker_distribution_imbalance} | "
            f"{result.estimated_locality_cache_value_tokens} | "
            f"{result.estimated_missed_locality_cache_value_tokens} |"
        )
    lines.extend(
        [
            "",
            "## What The Pack Contains",
            "",
            "- `profile.json`: sanitized workload profile and selected policy signals.",
            "- `agent_trace_check.json` / `agent_trace_check.md`: source trace preflight.",
            "- `policy.yaml`: report-only runtime policy pack.",
            "- `manifest.json`: SHA-256 integrity manifest for generated artifacts.",
            "- `replay_results.csv`: policy comparison table for quick inspection.",
            *(
                [
                    "- `packet_summary.json`: packet-probe timing, token, worker, telemetry, and privacy summary.",
                ]
                if (pack_dir / "packet_summary.json").exists()
                else []
            ),
            "- `policy_replay_lab/`: full replay JSON and Markdown.",
            (
                "- `policy_autotune/`: full autotune JSON/Markdown plus "
                "`results.tsv`, `progress.json`, and `best_policy.json`."
            ),
            "",
            *_policy_pack_verification_lines(pack_dir),
            "",
            "## Caveat",
            "",
            "This pack is offline evidence. Validate it against a local or Modal "
            "OpenAI-compatible backend before changing live routing behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def _trace_evidence_table_lines(trace_validation: TraceValidationReport) -> list[str]:
    rows = [
        ("Routing context", _trace_validation_check(trace_validation, "routing_context_present")),
        ("Locality signal", _trace_validation_check(trace_validation, "locality_signal_present")),
        ("Context phase evidence", _trace_validation_check(trace_validation, "context_phase_evidence")),
    ]
    lines = [
        "| Signal | Status | Evidence |",
        "|---|---:|---|",
    ]
    for label, check in rows:
        status = check.status if check is not None else "missing"
        evidence = check.evidence if check is not None else "trace check did not emit this signal"
        lines.append(
            f"| {label} | `{status}` | {_markdown_table_cell(evidence)} |"
        )
    lines.extend(
        [
            "",
            "These are sanitized proxy signals for policy discovery. They are not exact "
            "engine KV-cache events or proof that a live scheduler will improve.",
        ]
    )
    return lines


def _trace_validation_check(
    trace_validation: TraceValidationReport,
    name: str,
) -> TraceCheck | None:
    for check in trace_validation.checks:
        if check.name == name:
            return check
    return None


def _markdown_table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _render_demo_report(
    *,
    pack_dir: Path,
    replay: Any,
    autotune: Any,
    proof: Any,
    lease_ms: int,
    min_prefix_tokens: int,
) -> str:
    lines = [
        "# Locality Demo Report",
        "",
        "This no-GPU demo runs the bundled sanitized trace through Locality's offline "
        "context/locality validation path, autotunes a phase-locality lease, and packages the checked-in "
        "skewed Modal/vLLM evidence into a report-only runtime policy pack.",
        "This pack is offline evidence and not an automatic production config change.",
        "",
        "## Recommended Policy",
        "",
        "```yaml",
        "routing:",
        "  policy: phase-locality-lease",
        f"  lease_ms: {lease_ms}",
        f"  min_prefix_tokens: {min_prefix_tokens}",
        "```",
        "",
        "The policy pack is report-only. It is meant to explain what Locality would "
        "try first against a self-hosted OpenAI-compatible backend.",
        "",
        "## Offline Replay",
        "",
        "| Policy | Worker Counts | Switches | Imbalance | Locality Tokens | Missed Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy, result in replay.policies.items():
        worker_counts = " / ".join(
            str(count) for _, count in sorted(result.worker_counts.items())
        )
        lines.append(
            "| "
            f"`{policy}` | {worker_counts} | {result.session_worker_switch_count} | "
            f"{result.worker_distribution_imbalance} | "
            f"{result.estimated_locality_cache_value_tokens} | "
            f"{result.estimated_missed_locality_cache_value_tokens} |"
        )
    lines.extend(
        [
            "",
            "## Autotune",
            "",
            f"Recommended candidate: `{autotune.winner.policy_name}` with "
            f"`lease_ms={lease_ms}` and `min_prefix_tokens={min_prefix_tokens}`.",
            "",
            str(autotune.recommendation["reason"]),
            "",
            (
                "AutoLocality artifacts are in `policy_autotune/results.tsv`, "
                "`policy_autotune/progress.json`, and "
                "`policy_autotune/best_policy.json`."
            ),
            "",
            *_policy_pack_verification_lines(pack_dir),
            "",
            "## Checked-In Live Proof",
            "",
            "| Policy | Worker Split | Switches | p95 Latency | Duration |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for observation in proof.observations:
        split = " / ".join(
            str(count) for _, count in sorted(observation.upstream_counts.items())
        )
        lines.append(
            "| "
            f"`{observation.policy}` | {split} | "
            f"{observation.session_worker_switch_count} | "
            f"{observation.latency_p95_ms:.3f} ms | "
            f"{observation.duration_sec:.3f} s |"
        )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            proof.caveat,
            "",
            "This demo is an OSS starting point, not a production routing claim. "
            "Use real sanitized traces and a live validation packet before changing "
            "a production system.",
            "",
        ]
    )
    return "\n".join(lines)


def _policy_pack_verification_lines(pack_dir: Path) -> list[str]:
    archive_path = pack_dir.with_suffix(".zip")
    pack_label = _shareable_path_label(pack_dir, placeholder="<policy-pack-dir>")
    archive_label = _shareable_path_label(archive_path, placeholder="<policy-pack.zip>")
    return [
        "## Verify And Share",
        "",
        "Validate the directory before relying on it:",
        "",
        "```powershell",
        f"python -m locality.cli policy-pack-check --pack {pack_label}",
        "```",
        "",
        "Create a one-file archive for review:",
        "",
        "```powershell",
        f"python -m locality.cli policy-pack-archive --pack {pack_label} --out {archive_label}",
        "```",
        "",
        "Verify the archive itself:",
        "",
        "```powershell",
        f"python -m locality.cli policy-pack-check --pack {archive_label}",
        "```",
    ]


@app.command("doctor")
def doctor(
    probe_endpoints: bool = typer.Option(
        True,
        "--probe-endpoints/--skip-endpoints",
        help="Probe local OpenAI-compatible /models endpoints with short timeouts.",
    ),
    openai_base_url: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--openai-base-url",
        help="Local vLLM/SGLang/OpenAI-compatible base URL to probe.",
    ),
    ollama_base_url: str = typer.Option(
        "http://127.0.0.1:11434/v1",
        "--ollama-base-url",
        help="Ollama OpenAI-compatible base URL to probe.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON for issue reports and CI diagnostics.",
    ),
    include_hostname: bool = typer.Option(
        False,
        "--include-hostname",
        help="Include the local hostname in JSON output. Table output always shows it.",
    ),
) -> None:
    """Check the local environment without requiring GPU hardware."""

    sqlite_ok, sqlite_status = _sqlite_write_test()
    nvidia_smi_detected = shutil.which("nvidia-smi") is not None
    rocm_smi_detected = shutil.which("rocm-smi") is not None
    amd_smi_detected = shutil.which("amd-smi") is not None
    ollama_detected = shutil.which("ollama") is not None
    modal_detected = shutil.which("modal") is not None or _module_available("modal")
    hostname = socket.gethostname()
    hostname_result = hostname if (not json_output or include_hostname) else "<redacted-hostname>"

    checks = [
        ("python_version", "Python version", sys.version.split()[0]),
        ("os", "OS", f"{platform.system()} {platform.release()}"),
        ("hostname", "Hostname", hostname_result),
        ("nvidia_gpu_detected", "NVIDIA GPU detected", _yes_no(_nvidia_gpu_detected())),
        ("nvidia_smi_detected", "nvidia-smi detected", _yes_no(nvidia_smi_detected)),
        ("nvml_import_works", "NVML import works", _yes_no(_module_available("pynvml"))),
        ("dcgm_exporter_reachable", "DCGM exporter reachable", _yes_no(_dcgm_reachable())),
        ("amd_gpu_detected", "AMD GPU detected", _yes_no(_amd_gpu_detected())),
        ("rocm_smi_detected", "rocm-smi detected", _yes_no(rocm_smi_detected)),
        ("amd_smi_detected", "amd-smi detected", _yes_no(amd_smi_detected)),
        ("sqlite_write_test", "SQLite write test", sqlite_status),
        ("torch_installed", "Torch installed", _yes_no(_module_available("torch"))),
        ("vllm_installed", "vLLM installed", _yes_no(_module_available("vllm"))),
        ("sglang_installed", "SGLang installed", _yes_no(_module_available("sglang"))),
        ("ollama_executable", "Ollama executable", _yes_no(ollama_detected)),
        (
            "ollama_models_endpoint",
            "Ollama /v1/models",
            _endpoint_probe_status(base_url=ollama_base_url, enabled=probe_endpoints),
        ),
        (
            "openai_compatible_models_endpoint",
            "OpenAI-compatible /v1/models",
            _endpoint_probe_status(base_url=openai_base_url, enabled=probe_endpoints),
        ),
        ("modal_cli_installed", "Modal CLI installed", _yes_no(modal_detected)),
    ]
    if json_output:
        report = {
            "schema": "locality-doctor-v1",
            "status": "pass" if sqlite_ok else "fail",
            "probe_endpoints": probe_endpoints,
            "checks": [
                {"name": name, "label": label, "result": result}
                for name, label, result in checks
            ],
        }
        typer.echo(json.dumps(report, indent=2, sort_keys=True))
    else:
        table = Table(title="Locality Doctor")
        table.add_column("Check")
        table.add_column("Result")
        for _, label, result in checks:
            table.add_row(label, result)
        console.print(table)

    if not sqlite_ok:
        raise typer.Exit(code=1)


@app.command("agent-gateway")
def agent_gateway_cmd(
    upstream_base_url: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--upstream-base-url",
        help="OpenAI-compatible upstream base URL, for example a local vLLM /v1 endpoint.",
    ),
    upstream: Optional[list[str]] = typer.Option(
        None,
        "--upstream",
        help="Repeatable upstream target as id=url. Replaces --upstream-base-url when set.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Gateway bind host."),
    port: int = typer.Option(8088, "--port", help="Gateway bind port."),
    trace_dir: Optional[Path] = typer.Option(
        None,
        "--trace-dir",
        help="Directory for sanitized Locality packet traces.",
    ),
    engine: str = typer.Option("openai-compatible", "--engine", help="Trace engine label."),
    gpu_pool: str = typer.Option(
        "locality-local-gateway",
        "--gpu-pool",
        help="Trace GPU pool label.",
    ),
    worker_id: str = typer.Option(
        "local-upstream-worker",
        "--worker-id",
        help="Trace upstream worker label.",
    ),
    developer_role_mode: Literal["system", "preserve"] = typer.Option(
        "system",
        "--developer-role-mode",
        help="Map developer messages to system for broad vLLM/SGLang compatibility.",
    ),
    affinity_policy: str = typer.Option(
        "observe-only",
        "--affinity-policy",
        help=(
            "Gateway routing policy. Use observe-only for one upstream, or "
            "round-robin/session-affinity/agent-locality-lease for "
            "multi-upstream local experiments."
        ),
    ),
    response_cache: bool = typer.Option(
        True,
        "--response-cache/--no-response-cache",
        help="Deduplicate deterministic repeated chat-completion payloads.",
    ),
    api_key_env: Optional[str] = typer.Option(
        None,
        "--api-key-env",
        help="Optional environment variable containing a bearer token for upstream.",
    ),
    timeout_sec: float = typer.Option(300.0, "--timeout-sec", help="Upstream timeout."),
) -> None:
    """Run a thin local OpenAI-compatible Locality Gateway."""

    _run_gateway_cli(
        upstream_base_url=upstream_base_url,
        upstream=upstream,
        host=host,
        port=port,
        trace_dir=trace_dir,
        engine=engine,
        gpu_pool=gpu_pool,
        worker_id=worker_id,
        developer_role_mode=developer_role_mode,
        affinity_policy=affinity_policy,
        response_cache=response_cache,
        api_key_env=api_key_env,
        timeout_sec=timeout_sec,
    )


@app.command("gateway")
def gateway_cmd(
    target_url: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--target-url",
        help="OpenAI-compatible target URL, for example vLLM, SGLang, Ollama, or a rented endpoint.",
    ),
    upstream: Optional[list[str]] = typer.Option(
        None,
        "--upstream",
        help="Repeatable upstream target as id=url for multi-worker locality experiments.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Gateway bind host."),
    port: int = typer.Option(8088, "--port", help="Gateway bind port."),
    trace_dir: Optional[Path] = typer.Option(
        None,
        "--trace-dir",
        help="Directory for sanitized Locality packet traces.",
    ),
    engine: str = typer.Option("openai-compatible", "--engine", help="Trace engine label."),
    gpu_pool: str = typer.Option(
        "locality-local-gateway",
        "--gpu-pool",
        help="Trace GPU pool label.",
    ),
    worker_id: str = typer.Option(
        "local-upstream-worker",
        "--worker-id",
        help="Trace upstream worker label.",
    ),
    developer_role_mode: Literal["system", "preserve"] = typer.Option(
        "system",
        "--developer-role-mode",
        help="Map developer messages to system for broad vLLM/SGLang compatibility.",
    ),
    affinity_policy: str = typer.Option(
        "observe-only",
        "--affinity-policy",
        help="Observe by default; use locality policies only for local experiments.",
    ),
    response_cache: bool = typer.Option(
        True,
        "--response-cache/--no-response-cache",
        help="Deduplicate deterministic repeated chat-completion payloads.",
    ),
    api_key_env: Optional[str] = typer.Option(
        None,
        "--api-key-env",
        help="Optional environment variable containing a bearer token for upstream.",
    ),
    timeout_sec: float = typer.Option(300.0, "--timeout-sec", help="Upstream timeout."),
    watch: bool = typer.Option(
        False,
        "--watch",
        help="Keep the gateway running and writing sanitized traces until interrupted.",
    ),
) -> None:
    """Profile OpenAI-compatible coding-agent traffic through a local gateway."""

    if watch:
        console.print("Watching traffic; interrupt the process to stop the gateway.")
    _run_gateway_cli(
        upstream_base_url=target_url,
        upstream=upstream,
        host=host,
        port=port,
        trace_dir=trace_dir,
        engine=engine,
        gpu_pool=gpu_pool,
        worker_id=worker_id,
        developer_role_mode=developer_role_mode,
        affinity_policy=affinity_policy,
        response_cache=response_cache,
        api_key_env=api_key_env,
        timeout_sec=timeout_sec,
    )


def _run_gateway_cli(
    *,
    upstream_base_url: str,
    upstream: list[str] | None,
    host: str,
    port: int,
    trace_dir: Path | None,
    engine: str,
    gpu_pool: str,
    worker_id: str,
    developer_role_mode: Literal["system", "preserve"],
    affinity_policy: str,
    response_cache: bool,
    api_key_env: str | None,
    timeout_sec: float,
) -> None:
    if affinity_policy not in SUPPORTED_AFFINITY_POLICIES:
        console.print(f"[red]Unsupported affinity policy:[/red] {affinity_policy}")
        raise typer.Exit(code=2)
    affinity_policy_value = cast(
        Literal[
            "observe-only",
            "round-robin",
            "session-affinity",
            "agent-locality-lease",
            "resume-aware-locality-lease",
        ],
        affinity_policy,
    )
    run_dir = trace_dir or Path("runs") / (
        "locality_gateway_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    try:
        upstreams = tuple(parse_upstream_spec(value) for value in (upstream or []))
    except ValueError as exc:
        console.print(f"[red]Invalid upstream:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    upstream_api_key = os.environ.get(api_key_env) if api_key_env else None
    config = GatewayConfig(
        upstream_base_url=upstream_base_url,
        trace_dir=run_dir,
        engine=engine,
        gpu_pool=gpu_pool,
        worker_id=worker_id,
        developer_role_mode=developer_role_mode,
        affinity_policy=affinity_policy_value,
        upstreams=upstreams,
        enable_response_cache=response_cache,
        upstream_api_key=upstream_api_key,
        request_timeout_sec=timeout_sec,
    )
    upstream_label = (
        ", ".join(f"{item.upstream_id}={item.base_url}" for item in upstreams)
        if upstreams
        else upstream_base_url
    )
    console.print(
        f"Locality Gateway: http://{host}:{port}/v1 -> {upstream_label}",
        soft_wrap=True,
    )
    console.print(f"Writing sanitized packet traces to {run_dir}", soft_wrap=True)
    run_gateway_server(config, host=host, port=port)


@app.command("connect")
def connect_cmd(
    target: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--target",
        help="OpenAI-compatible upstream base URL, for example a local vLLM /v1 endpoint.",
    ),
    upstream: Optional[list[str]] = typer.Option(
        None,
        "--upstream",
        help="Repeatable upstream target as id=url. Replaces --target when set.",
    ),
    metrics_url: Optional[str] = typer.Option(
        None,
        "--metrics",
        help="Optional Prometheus metrics URL from vLLM, SGLang, NIM, or a provider sidecar.",
    ),
    provider_label: Optional[str] = typer.Option(
        None,
        "--provider-label",
        help="Optional coarse provider label for reports, for example modal, brev, or local.",
    ),
    accelerator_label: Optional[str] = typer.Option(
        None,
        "--accelerator-label",
        help="Optional coarse accelerator label for reports, for example h100 or a10g.",
    ),
    deployment_label: Optional[str] = typer.Option(
        None,
        "--deployment-label",
        help="Optional sanitized deployment label for grouping connector evidence.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Connector bind host."),
    port: int = typer.Option(8088, "--port", help="Connector bind port."),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output directory for packet traces and live-window artifacts.",
    ),
    trace_dir: Optional[Path] = typer.Option(
        None,
        "--trace-dir",
        help="Directory for sanitized packet traces. Defaults to <out>/packet.",
    ),
    engine: str = typer.Option("openai-compatible", "--engine", help="Trace engine label."),
    gpu_pool: str = typer.Option(
        "locality-live-connector",
        "--gpu-pool",
        help="Trace GPU pool label.",
    ),
    worker_id: str = typer.Option(
        "local-upstream-worker",
        "--worker-id",
        help="Trace upstream worker label.",
    ),
    developer_role_mode: Literal["system", "preserve"] = typer.Option(
        "system",
        "--developer-role-mode",
        help="Map developer messages to system for broad vLLM/SGLang compatibility.",
    ),
    affinity_policy: str = typer.Option(
        "observe-only",
        "--affinity-policy",
        help=(
            "Proxy routing policy. Defaults to observe-only so connect starts as "
            "an advisory loop, not a production mutator."
        ),
    ),
    response_cache: bool = typer.Option(
        False,
        "--response-cache/--no-response-cache",
        help=(
            "Optionally serve deterministic duplicate requests from the connector cache. "
            "Disabled by default in live advisory mode."
        ),
    ),
    api_key_env: Optional[str] = typer.Option(
        None,
        "--api-key-env",
        help="Optional environment variable containing a bearer token for upstream.",
    ),
    timeout_sec: float = typer.Option(300.0, "--timeout-sec", help="Upstream timeout."),
    analysis_interval_sec: float = typer.Option(
        DEFAULT_CONNECT_ANALYSIS_INTERVAL_SEC,
        "--analysis-interval-sec",
        help="Seconds between live-window artifact refreshes.",
    ),
    analysis_window_sec: Optional[float] = typer.Option(
        DEFAULT_CONNECT_ANALYSIS_WINDOW_SEC,
        "--analysis-window-sec",
        help="Recent seconds to analyze. Use 0 to analyze all rows since connector start.",
    ),
    min_requests: int = typer.Option(
        DEFAULT_CONNECT_MIN_REQUESTS,
        "--min-requests",
        help="Minimum replayable LLM rows before AutoLocality runs on a live window.",
    ),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help="Repeatable worker id for AutoLocality replay. Usually inferred from traces.",
    ),
    lease_ms: Optional[list[int]] = typer.Option(
        None,
        "--lease-ms",
        help="Agent locality lease duration candidate in milliseconds. Repeat to define the grid.",
    ),
    min_prefix_tokens: Optional[list[int]] = typer.Option(
        None,
        "--min-prefix-tokens",
        help="Minimum cacheable prefix-token candidate for phase-locality leases.",
    ),
) -> None:
    """Run the live recommendation connector for OpenAI-compatible inference endpoints."""

    if affinity_policy not in SUPPORTED_AFFINITY_POLICIES:
        console.print(f"[red]Unsupported affinity policy:[/red] {affinity_policy}")
        raise typer.Exit(code=2)
    if analysis_interval_sec <= 0:
        console.print("[red]Invalid interval:[/red] --analysis-interval-sec must be > 0")
        raise typer.Exit(code=2)
    if analysis_window_sec is not None and analysis_window_sec < 0:
        console.print("[red]Invalid window:[/red] --analysis-window-sec must be >= 0")
        raise typer.Exit(code=2)
    if min_requests < 1:
        console.print("[red]Invalid request count:[/red] --min-requests must be >= 1")
        raise typer.Exit(code=2)
    lease_candidates = tuple(lease_ms or DEFAULT_POLICY_SWEEP_LEASE_MS)
    prefix_candidates = tuple(min_prefix_tokens or DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS)
    if any(candidate < 0 for candidate in lease_candidates):
        console.print("[red]Invalid lease candidate:[/red] --lease-ms values must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in prefix_candidates):
        console.print(
            "[red]Invalid prefix candidate:[/red] --min-prefix-tokens values must be >= 0"
        )
        raise typer.Exit(code=2)

    run_dir = out or Path("runs") / (
        "locality_connect_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    packet_trace_dir = trace_dir or (run_dir / "packet")
    try:
        upstreams = tuple(parse_upstream_spec(value) for value in (upstream or []))
    except ValueError as exc:
        console.print(f"[red]Invalid upstream:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    affinity_policy_value = cast(
        Literal[
            "observe-only",
            "round-robin",
            "session-affinity",
            "agent-locality-lease",
        ],
        affinity_policy,
    )
    upstream_api_key = os.environ.get(api_key_env) if api_key_env else None
    config = GatewayConfig(
        upstream_base_url=target,
        trace_dir=packet_trace_dir,
        engine=engine,
        gpu_pool=gpu_pool,
        worker_id=worker_id,
        developer_role_mode=developer_role_mode,
        affinity_policy=affinity_policy_value,
        upstreams=upstreams,
        enable_response_cache=response_cache,
        upstream_api_key=upstream_api_key,
        request_timeout_sec=timeout_sec,
    )
    upstream_label = (
        ", ".join(f"{item.upstream_id}={item.base_url}" for item in upstreams)
        if upstreams
        else target
    )
    effective_analysis_window_sec = (
        None
        if analysis_window_sec is not None and analysis_window_sec <= 0
        else analysis_window_sec
    )
    console.print(
        f"Locality Connect: http://{host}:{port}/v1 -> {upstream_label}",
        soft_wrap=True,
    )
    console.print(
        "Mode: dry-run advisory. It writes recommendations but does not apply "
        "production routing changes by default.",
        soft_wrap=True,
    )
    console.print(f"Packet traces: {packet_trace_dir}", soft_wrap=True)
    console.print(f"Live-window artifacts: {run_dir}", soft_wrap=True)
    if metrics_url:
        console.print(f"Metrics: {metrics_url}", soft_wrap=True)
    provider_context = {
        key: value
        for key, value in {
            "provider_label": provider_label,
            "accelerator_label": accelerator_label,
            "deployment_label": deployment_label,
        }.items()
        if value
    }
    run_live_connector_server(
        gateway_config=config,
        host=host,
        port=port,
        out_dir=run_dir,
        metrics_url=metrics_url,
        analysis_interval_sec=analysis_interval_sec,
        analysis_window_sec=effective_analysis_window_sec,
        min_requests=min_requests,
        workers=worker or (),
        lease_ms_candidates=lease_candidates,
        min_prefix_tokens_candidates=prefix_candidates,
        default_lease_ms=DEFAULT_AGENT_LOCALITY_LEASE_MS,
        provider_context=provider_context,
    )


@app.command("connect-poll")
def connect_poll_cmd(
    connector: str = typer.Option(
        "http://127.0.0.1:8088",
        "--connector",
        help="Locality Connect root URL, for example http://127.0.0.1:8088.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output directory for connector_poll_snapshot.json and .md.",
    ),
    timeout_sec: float = typer.Option(
        5.0,
        "--timeout-sec",
        help="HTTP timeout for polling Locality connector endpoints.",
    ),
    watch: bool = typer.Option(
        False,
        "--watch/--once",
        help="Keep polling and appending connector_poll_history until stopped.",
    ),
    interval_sec: float = typer.Option(
        5.0,
        "--interval-sec",
        help="Seconds between polls when --watch is enabled.",
    ),
    max_samples: Optional[int] = typer.Option(
        None,
        "--max-samples",
        help="Optional maximum poll count for watch mode, useful for smoke tests.",
    ),
) -> None:
    """Poll a running Locality connector and write a provider-sandbox snapshot."""

    if timeout_sec <= 0:
        console.print("[red]Invalid timeout:[/red] --timeout-sec must be > 0")
        raise typer.Exit(code=2)
    if interval_sec <= 0:
        console.print("[red]Invalid interval:[/red] --interval-sec must be > 0")
        raise typer.Exit(code=2)
    if max_samples is not None and max_samples < 1:
        console.print("[red]Invalid sample count:[/red] --max-samples must be >= 1")
        raise typer.Exit(code=2)
    output_dir = out or Path("reports") / (
        "locality_connector_poll_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    sample_count = 0
    snapshot: dict[str, Any] | None = None
    try:
        while True:
            snapshot = write_live_connector_poll_snapshot(
                connector_url=connector,
                out_dir=output_dir,
                timeout_sec=timeout_sec,
            )
            sample_count += 1
            if not watch:
                break
            if max_samples is not None and sample_count >= max_samples:
                break
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        if snapshot is None:
            console.print("[yellow]Connector poll interrupted before first sample.[/yellow]")
            raise typer.Exit(code=130) from None
    except ValueError as exc:
        console.print(f"[red]Connector poll failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Connector poll failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if snapshot is None:
        console.print("[red]Connector poll failed:[/red] no sample was collected")
        raise typer.Exit(code=1)

    state = _json_dict_value(snapshot.get("current_state"))
    behavior = _json_dict_value(snapshot.get("wrapper_behavior"))
    automation = _json_dict_value(snapshot.get("automation_hint"))
    provider_context = _json_dict_value(snapshot.get("provider_context"))
    table = Table(title="Locality Connector Poll")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("State", str(snapshot.get("status")))
    table.add_row("Allowed next action", str(state.get("allowed_next_action")))
    table.add_row("Wrapper action", str(behavior.get("primary_action")))
    table.add_row("Automation", str(automation.get("trigger")))
    table.add_row("Provider", str(provider_context.get("provider_label") or "n/a"))
    table.add_row("Runtime mutation", str(snapshot.get("runtime_mutation_allowed")))
    table.add_row("Decision", str(snapshot.get("decision_fingerprint", ""))[:12])
    table.add_row("Samples", str(sample_count))
    console.print(table)
    console.print(f"Snapshot: {output_dir / 'connector_poll_snapshot.md'}")
    console.print(f"History: {output_dir / 'connector_poll_summary.md'}")


@app.command("connect-poll-check")
def connect_poll_check_cmd(
    poll_dir: Path = typer.Option(
        ...,
        "--poll-dir",
        help="Directory produced by `locality connect-poll`.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for connector_poll_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate connector-poll artifacts before trusting sidecar automation hints."""

    try:
        validation = validate_live_connector_poll(poll_dir=poll_dir, out_dir=out)
    except Exception as exc:
        console.print(f"[red]Connector poll check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_live_connector_poll_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_live_connector_poll_validation(
    validation: LiveConnectorPollValidationReport,
) -> None:
    table = Table(title="Locality Connector Poll Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-sidecar-plan")
def connect_sidecar_plan_cmd(
    target: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--target",
        help="Existing OpenAI-compatible sandbox endpoint to place behind Locality Connect.",
    ),
    model: str = typer.Option(
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--model",
        help="Model name for the sanitized packet probe.",
    ),
    provider_label: str = typer.Option(
        "local",
        "--provider-label",
        help="Coarse provider label for the harness plan, for example local, modal, ollama, or sglang.",
    ),
    accelerator_label: Optional[str] = typer.Option(
        None,
        "--accelerator-label",
        help="Optional coarse accelerator label, for example l4, h100, or m2.",
    ),
    deployment_label: Optional[str] = typer.Option(
        None,
        "--deployment-label",
        help="Optional sanitized deployment label for grouping evidence.",
    ),
    out: Path = typer.Option(
        Path("reports") / "locality_connector_sidecar_harness_plan",
        "--out",
        help="Output directory for connector_sidecar_harness_plan.json and .md.",
    ),
    run_root: Path = typer.Option(
        Path("runs") / "locality_connector_sidecar_harness",
        "--run-root",
        help="Relative root used in planned commands for connect, poll, and sidecar artifacts.",
    ),
    calls: int = typer.Option(
        12,
        "--calls",
        help="Sanitized packet probe call count in the planned workload.",
    ),
    max_tokens: int = typer.Option(
        96,
        "--max-tokens",
        help="Max output tokens per planned probe request.",
    ),
    static_context_repetitions: int = typer.Option(
        48,
        "--static-context-repetitions",
        help="Repeated static context blocks for the planned probe workload.",
    ),
    min_requests: int = typer.Option(
        DEFAULT_CONNECT_MIN_REQUESTS,
        "--min-requests",
        help="Minimum replayable rows before Locality Connect produces recommendations.",
    ),
    lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--lease-ms",
        help="Agent locality lease candidate included in the planned connector run.",
    ),
    min_prefix_tokens: int = typer.Option(
        1600,
        "--min-prefix-tokens",
        help="Minimum prefix-token candidate included in the planned connector run.",
    ),
    poll_samples: int = typer.Option(
        2,
        "--poll-samples",
        help="Number of connector poll samples in the planned run.",
    ),
    sidecar_iterations: int = typer.Option(
        2,
        "--sidecar-iterations",
        help="Number of dry-run sidecar iterations in the planned run.",
    ),
    connect_port: int = typer.Option(
        8088,
        "--connect-port",
        help="Locality Connect port used in the planned commands.",
    ),
) -> None:
    """Write a dry-run connector sidecar harness plan for a sandbox endpoint."""

    if "@" in target:
        console.print("[red]Invalid target:[/red] target URL must not include credentials")
        raise typer.Exit(code=2)
    for label, value in (
        ("--calls", calls),
        ("--max-tokens", max_tokens),
        ("--static-context-repetitions", static_context_repetitions),
        ("--min-requests", min_requests),
        ("--lease-ms", lease_ms),
        ("--min-prefix-tokens", min_prefix_tokens),
        ("--poll-samples", poll_samples),
        ("--sidecar-iterations", sidecar_iterations),
    ):
        if value < 0:
            console.print(f"[red]Invalid value:[/red] {label} must be >= 0")
            raise typer.Exit(code=2)
    if calls < 1 or max_tokens < 1 or min_requests < 1 or poll_samples < 1:
        console.print(
            "[red]Invalid plan:[/red] calls, max tokens, min requests, and poll samples must be >= 1"
        )
        raise typer.Exit(code=2)
    if sidecar_iterations < 1:
        console.print("[red]Invalid plan:[/red] sidecar iterations must be >= 1")
        raise typer.Exit(code=2)
    if connect_port < 1 or connect_port > 65535:
        console.print("[red]Invalid port:[/red] --connect-port must be 1-65535")
        raise typer.Exit(code=2)
    try:
        plan = build_connector_sidecar_harness_plan(
            target_url=target,
            model=model,
            provider_label=provider_label,
            accelerator_label=accelerator_label,
            deployment_label=deployment_label,
            plan_dir=out,
            out_root=run_root,
            calls=calls,
            max_tokens=max_tokens,
            static_context_repetitions=static_context_repetitions,
            min_requests=min_requests,
            lease_ms=lease_ms,
            min_prefix_tokens=min_prefix_tokens,
            poll_samples=poll_samples,
            sidecar_iterations=sidecar_iterations,
            connect_port=connect_port,
        )
        outputs = write_connector_sidecar_harness_plan(out_dir=out, plan=plan)
    except Exception as exc:
        console.print(f"[red]Connector sidecar plan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Connector Sidecar Harness Plan")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Provider", provider_label)
    table.add_row("Target", target)
    table.add_row("Run root", str(run_root))
    table.add_row("Commands", str(len(plan["command_steps"])))
    table.add_row("Runtime mutation", str(plan["runtime_mutation_allowed"]))
    table.add_row("Sidecar mode", str(plan["sidecar_execute_mode"]))
    console.print(table)
    console.print(f"Plan: {outputs['markdown']}")


@app.command("connect-sidecar-plan-check")
def connect_sidecar_plan_check_cmd(
    plan: Path = typer.Option(
        ...,
        "--plan",
        help="Plan JSON or directory produced by `locality connect-sidecar-plan`.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for connector_sidecar_harness_plan_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a connector sidecar harness plan before running it."""

    try:
        validation = validate_connector_sidecar_harness_plan(
            plan_path=plan,
            out_dir=out,
        )
    except Exception as exc:
        console.print(f"[red]Connector sidecar plan check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_connector_sidecar_harness_plan_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_connector_sidecar_harness_plan_validation(
    validation: ConnectorSidecarHarnessPlanValidationReport,
) -> None:
    table = Table(title="Connector Sidecar Harness Plan Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-sidecar-run-check")
def connect_sidecar_run_check_cmd(
    plan: Path = typer.Option(
        ...,
        "--plan",
        help="Plan JSON or directory produced by `locality connect-sidecar-plan`.",
    ),
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        help="Workspace root used to resolve relative artifact paths in the plan.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for connector_sidecar_harness_run_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate artifacts produced by running a connector sidecar harness plan."""

    try:
        validation = validate_connector_sidecar_harness_run(
            plan_path=plan,
            workspace_dir=workspace,
            out_dir=out,
        )
    except Exception as exc:
        console.print(f"[red]Connector sidecar run check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_connector_sidecar_harness_run_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_connector_sidecar_harness_run_validation(
    validation: ConnectorSidecarHarnessRunValidationReport,
) -> None:
    table = Table(title="Connector Sidecar Harness Run Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-sidecar-run-archive")
def connect_sidecar_run_archive_cmd(
    plan: Path = typer.Option(
        ...,
        "--plan",
        help="Plan JSON or directory produced by `locality connect-sidecar-plan`.",
    ),
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        help="Workspace root used to resolve relative artifact paths in the plan.",
    ),
    out: Path = typer.Option(
        Path("reports") / "connector_sidecar_harness_run.zip",
        "--out",
        help="Output zip path for the checked connector sidecar harness run packet.",
    ),
    strict: bool = typer.Option(
        True,
        "--strict/--no-strict",
        help="Require a fully passing run check before writing the archive.",
    ),
) -> None:
    """Create a shareable dry-run connector sidecar harness packet."""

    try:
        result = create_connector_sidecar_harness_run_archive(
            plan_path=plan,
            workspace_dir=workspace,
            archive_path=out,
            strict=strict,
        )
    except Exception as exc:
        console.print(f"[red]Connector sidecar run archive failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Connector Sidecar Harness Run Archive")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Archive", str(result.archive_path))
    table.add_row("Run check", result.run_validation.status)
    table.add_row("Artifacts", str(result.artifact_count))
    table.add_row("Mode", "dry-run evidence packet")
    table.add_row("Provider mutation", "false")
    table.add_row("Runtime mutation", "false")
    console.print(table)


@app.command("connect-sidecar-run-archive-check")
def connect_sidecar_run_archive_check_cmd(
    archive: Path = typer.Option(
        ...,
        "--archive",
        help="Zip produced by `locality connect-sidecar-run-archive`.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help=(
            "Optional output directory for "
            "connector_sidecar_harness_run_archive_check.json and .md."
        ),
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a shareable connector sidecar harness packet."""

    try:
        validation = validate_connector_sidecar_harness_run_archive(
            archive_path=archive,
            out_dir=out,
        )
    except Exception as exc:
        console.print(f"[red]Connector sidecar run archive check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_connector_sidecar_harness_run_archive_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_connector_sidecar_harness_run_archive_validation(
    validation: ConnectorSidecarHarnessRunArchiveValidationReport,
) -> None:
    table = Table(title="Connector Sidecar Harness Run Archive Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-sidecar")
def connect_sidecar_cmd(
    poll_dir: Optional[Path] = typer.Option(
        None,
        "--poll-dir",
        help="Directory produced by `locality connect-poll`.",
    ),
    connector: Optional[str] = typer.Option(
        None,
        "--connector",
        help="Optional Locality Connect root URL to poll before processing sidecar actions.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output directory for sidecar_events and sidecar_summary artifacts.",
    ),
    timeout_sec: float = typer.Option(
        5.0,
        "--timeout-sec",
        help="HTTP timeout when --connector is used.",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--execute",
        help=(
            "Record a safe execution plan by default. Use --execute only for concrete "
            "Locality evidence commands with no placeholders."
        ),
    ),
    watch: bool = typer.Option(
        False,
        "--watch/--once",
        help="Keep processing connector decisions until stopped.",
    ),
    interval_sec: float = typer.Option(
        5.0,
        "--interval-sec",
        help="Seconds between sidecar iterations when --watch is enabled.",
    ),
    max_samples: Optional[int] = typer.Option(
        None,
        "--max-samples",
        help="Optional maximum sidecar iterations for watch mode.",
    ),
) -> None:
    """Run a safe connector sidecar loop over Locality poll action plans."""

    if poll_dir is None and connector is None:
        console.print("[red]Invalid sidecar input:[/red] provide --poll-dir or --connector")
        raise typer.Exit(code=2)
    if timeout_sec <= 0:
        console.print("[red]Invalid timeout:[/red] --timeout-sec must be > 0")
        raise typer.Exit(code=2)
    if interval_sec <= 0:
        console.print("[red]Invalid interval:[/red] --interval-sec must be > 0")
        raise typer.Exit(code=2)
    if max_samples is not None and max_samples < 1:
        console.print("[red]Invalid sample count:[/red] --max-samples must be >= 1")
        raise typer.Exit(code=2)
    output_dir = out or Path("reports") / (
        "locality_connector_sidecar_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    sample_count = 0
    report = None
    try:
        while True:
            report = run_live_connector_sidecar(
                out_dir=output_dir,
                poll_dir=poll_dir,
                connector_url=connector,
                timeout_sec=timeout_sec,
                execute=not dry_run,
            )
            sample_count += 1
            if not watch:
                break
            if max_samples is not None and sample_count >= max_samples:
                break
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        if report is None:
            console.print("[yellow]Connector sidecar interrupted before first sample.[/yellow]")
            raise typer.Exit(code=130) from None
    except ValueError as exc:
        console.print(f"[red]Connector sidecar failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Connector sidecar failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if report is None:
        console.print("[red]Connector sidecar failed:[/red] no sample was processed")
        raise typer.Exit(code=1)

    event = report.event
    table = Table(title="Locality Connector Sidecar")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Mode", str(event.get("mode")))
    table.add_row("Status", str(event.get("status")))
    table.add_row("Reason", str(event.get("reason")))
    table.add_row("Automation", str(event.get("automation_trigger")))
    table.add_row("Action plan", str(event.get("action_plan_action")))
    table.add_row("Commands", str(event.get("command_count")))
    table.add_row("Runtime mutation", str(event.get("runtime_mutation_allowed")))
    table.add_row("Decision", str(event.get("decision_fingerprint", ""))[:12])
    table.add_row("Iterations", str(sample_count))
    console.print(table)
    console.print(f"Summary: {report.outputs['summary_markdown']}")
    console.print(f"Events: {report.outputs['events_jsonl']}")


@app.command("connect-sidecar-check")
def connect_sidecar_check_cmd(
    sidecar_dir: Path = typer.Option(
        ...,
        "--sidecar-dir",
        help="Directory produced by `locality connect-sidecar`.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for sidecar_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate connector sidecar artifacts before sharing automation evidence."""

    try:
        validation = validate_live_connector_sidecar(sidecar_dir=sidecar_dir, out_dir=out)
    except Exception as exc:
        console.print(f"[red]Connector sidecar check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_live_connector_sidecar_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_live_connector_sidecar_validation(
    validation: LiveConnectorSidecarValidationReport,
) -> None:
    table = Table(title="Locality Connector Sidecar Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-sidecar-harness-check")
def connect_sidecar_harness_check_cmd(
    evidence: Path = typer.Option(
        ...,
        "--evidence",
        help="Modal connector-sidecar harness zip or extracted directory.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for modal_connector_sidecar_harness_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a Modal connector-sidecar harness evidence packet."""

    try:
        validation = validate_modal_connector_sidecar_harness_evidence(
            evidence_path=evidence,
            out_dir=out,
        )
    except Exception as exc:
        console.print(f"[red]Connector sidecar harness check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_modal_connector_sidecar_harness_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_modal_connector_sidecar_harness_validation(
    validation: ModalConnectorSidecarHarnessValidationReport,
) -> None:
    table = Table(title="Modal Connector Sidecar Harness Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-check")
def connect_check_cmd(
    run: Path = typer.Option(
        ...,
        "--run",
        help="Locality Connect run directory containing live-window artifacts.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for live_connect_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a Locality Connect run before sharing or trusting policy claims."""

    try:
        validation = validate_live_connect_run(run_dir=run, out_dir=out)
    except Exception as exc:
        console.print(f"[red]Live connect check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_live_connect_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_live_connect_validation(validation: LiveConnectValidationReport) -> None:
    table = Table(title="Locality Connect Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


@app.command("connect-validate")
def connect_validate_cmd(
    run: Path = typer.Option(
        ...,
        "--run",
        help="Locality Connect run directory containing AutoLocality artifacts.",
    ),
    validation: Path = typer.Option(
        ...,
        "--validation",
        help="Policy comparison summary JSON, usually agent_locality_lease_comparison_summary.json.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output validation ledger directory. Defaults to <run>/policy_validation_ledger.",
    ),
    require_stable: bool = typer.Option(
        True,
        "--require-stable/--allow-unstable",
        help="Require connect-check to pass before joining validation evidence.",
    ),
) -> None:
    """Join a Locality Connect prediction to live validation evidence."""

    output_dir = out or run / "policy_validation_ledger"
    try:
        connect_validation = validate_live_connect_run(
            run_dir=run,
            out_dir=output_dir / "connect_check",
        )
    except Exception as exc:
        console.print(f"[red]Live connect check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if connect_validation.status == "fail" or (
        require_stable and connect_validation.status == "warn"
    ):
        console.print(
            f"[red]Connect run is not validation-stable:[/red] {connect_validation.status}"
        )
        console.print(f"Report: {connect_validation.outputs['markdown']}")
        raise typer.Exit(code=2)

    prediction = run / "autolocality" / "best_policy.json"
    if not prediction.exists():
        console.print(
            "[red]Missing live prediction:[/red] "
            f"{prediction}. Wait for AutoLocality to produce a ready handoff."
        )
        raise typer.Exit(code=2)

    try:
        ledger = run_policy_validation_ledger(
            prediction_path=prediction,
            validation_path=validation,
            out_dir=output_dir,
        )
    except Exception as exc:
        console.print(f"[red]Live connect validation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _write_connect_validation_summary(
        run=run,
        validation=validation,
        connect_validation=connect_validation,
        ledger=ledger,
        out_dir=output_dir,
    )
    console.print(f"Connect check: {connect_validation.status}")
    console.print(f"Verdict: {ledger.verdict}")
    console.print(ledger.reason, soft_wrap=True)
    console.print(f"Report: {ledger.out_dir}")


@app.command("connect-archive")
def connect_archive_cmd(
    run: Path = typer.Option(
        ...,
        "--run",
        help="Locality Connect run directory already joined with validation evidence.",
    ),
    validation_dir: Path = typer.Option(
        ...,
        "--validation-dir",
        help="Output directory produced by `locality connect-validate`.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output .zip path for the live validation packet.",
    ),
    allow_warnings: bool = typer.Option(
        False,
        "--allow-warnings",
        help="Archive smoke packets even when connector or trace checks warn.",
    ),
) -> None:
    """Archive a checked Locality Connect validation packet for review."""

    try:
        archive = create_live_connect_validation_archive(
            run_dir=run,
            validation_dir=validation_dir,
            archive_path=out,
            strict=not allow_warnings,
        )
    except ValueError as exc:
        console.print(f"[red]Live connect archive failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        console.print(f"[red]Live connect archive failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Connect Validation Archive")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Archive", str(archive.archive_path))
    table.add_row("Connect check", archive.connect_validation.status)
    table.add_row("Trace check", archive.trace_validation.status)
    table.add_row("Artifacts", str(archive.artifact_count))
    console.print(table)
    console.print(f"Archive: {archive.archive_path}")


@app.command("connect-archive-check")
def connect_archive_check_cmd(
    archive: Path = typer.Option(
        ...,
        "--archive",
        help="Locality Connect validation packet .zip produced by connect-archive.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Optional output directory for live_connect_archive_check.json and .md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit non-zero on warnings as well as failures.",
    ),
) -> None:
    """Validate a zipped Locality Connect validation packet before trusting it."""

    try:
        validation = validate_live_connect_validation_archive(
            archive_path=archive,
            out_dir=out or archive.parent / f"{archive.stem}_connect_archive_check",
        )
    except Exception as exc:
        console.print(f"[red]Live connect archive check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_live_connect_archive_validation(validation)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        raise typer.Exit(code=2)


def _print_live_connect_archive_validation(
    validation: LiveConnectArchiveValidationReport,
) -> None:
    table = Table(title="Locality Connect Validation Archive Check")
    table.add_column("Check")
    table.add_column("Status", no_wrap=True)
    table.add_column("Evidence")
    for check in validation.checks:
        style = {
            "pass": "green",
            "warn": "yellow",
            "fail": "red",
        }[check.status]
        table.add_row(check.name, f"[{style}]{check.status}[/{style}]", check.evidence)
    console.print(table)
    console.print(f"Status: {validation.status}")
    console.print(f"Report: {validation.outputs['markdown']}")


def _write_connect_validation_summary(
    *,
    run: Path,
    validation: Path,
    connect_validation: LiveConnectValidationReport,
    ledger: PolicyValidationLedger,
    out_dir: Path,
) -> None:
    payload = _connect_validation_summary_to_dict(
        run=run,
        validation=validation,
        connect_validation=connect_validation,
        ledger=ledger,
    )
    (out_dir / "live_connect_validation_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "live_connect_validation_summary.md").write_text(
        _render_connect_validation_summary(payload),
        encoding="utf-8",
    )
    record_live_validation_history(
        run_dir=run,
        validation_summary=payload,
        validation_dir=out_dir,
    )


def _connect_validation_summary_to_dict(
    *,
    run: Path,
    validation: Path,
    connect_validation: LiveConnectValidationReport,
    ledger: PolicyValidationLedger,
) -> dict[str, Any]:
    ledger_payload = policy_validation_ledger_to_dict(ledger)
    ledger_prediction = _json_dict_value(ledger_payload.get("prediction"))
    observed = _json_dict_value(ledger_payload.get("observed_winner"))
    planned_refinement = _json_dict_value(ledger_payload.get("planned_refinement"))
    live_report = _optional_json_object(run / "live_window_report.json")
    experiment_plan = _optional_json_object(run / "experiment_plan.json")
    validation_metrics = _json_dict_value(ledger_payload.get("validation_metrics"))
    experiment_plan_summary = _connect_validation_experiment_plan_summary(
        experiment_plan
    )
    return {
        "schema": LIVE_CONNECT_VALIDATION_SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "status": ledger.verdict,
        "mode": "live-connect-validation-summary",
        "connect_run": _shareable_path_label(
            run,
            placeholder="<redacted-live-connect-run>",
        ),
        "validation_evidence": _shareable_path_label(
            validation,
            placeholder="<redacted-validation-evidence>",
        ),
        "provider_context": _json_dict_value(live_report.get("provider_context")),
        "experiment_plan": experiment_plan_summary,
        "plan_evaluation": _connect_validation_plan_evaluation(
            experiment_plan=experiment_plan_summary,
            validation_metrics=validation_metrics,
            ledger_verdict=ledger.verdict,
        ),
        "connect_check": {
            "status": connect_validation.status,
            "claim_stability_status": _validation_check_status(
                connect_validation,
                "claim_stability",
            ),
            "raw_text_scan_status": _validation_check_status(
                connect_validation,
                "raw_text_and_secret_absent",
            ),
        },
        "prediction": {
            "policy": ledger_prediction.get("policy"),
            "lease_ms": ledger_prediction.get("lease_ms"),
            "label": ledger_prediction.get("label"),
            "context_phase_signals": ledger.prediction_context_phase_signals,
        },
        "planned_refinement": planned_refinement or None,
        "observed_winner": observed or None,
        "validation_metrics": validation_metrics,
        "verdict": ledger.verdict,
        "reason": ledger.reason,
        "artifacts": {
            "connect_check_json": "connect_check/live_connect_check.json",
            "connect_check_markdown": "connect_check/live_connect_check.md",
            "policy_validation_ledger_json": "policy_validation_ledger.json",
            "policy_validation_ledger_markdown": "policy_validation_ledger.md",
            "summary_json": "live_connect_validation_summary.json",
            "summary_markdown": "live_connect_validation_summary.md",
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "connector check status, policy labels, aggregate validation metrics, "
                "and redacted artifact labels only"
            ),
        },
    }


def _optional_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _json_dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _json_list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _connect_validation_experiment_plan_summary(
    plan: dict[str, Any],
) -> dict[str, Any]:
    candidate = _json_dict_value(plan.get("candidate"))
    return {
        "schema": plan.get("schema"),
        "status": plan.get("status", "missing"),
        "plan_id": plan.get("plan_id"),
        "plan_type": plan.get("plan_type"),
        "dry_run_only": plan.get("dry_run_only"),
        "candidate": {
            "label": candidate.get("label"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
        }
        if candidate
        else None,
        "trial_arms": [
            {
                "label": item.get("label"),
                "role": item.get("role"),
                "replay_policy": item.get("replay_policy"),
                "lease_ms": item.get("lease_ms"),
                "min_prefix_tokens": item.get("min_prefix_tokens"),
            }
            for item in _json_list_value(plan.get("trial_arms"))
            if isinstance(item, dict)
        ],
        "primary_success_metrics": [
            {
                "name": item.get("name"),
                "direction": item.get("direction"),
                "source": item.get("source"),
            }
            for item in _json_list_value(plan.get("success_metrics"))
            if isinstance(item, dict) and item.get("primary") is True
        ],
        "promotion_gate": _json_dict_value(plan.get("promotion_gate")),
        "guardrails": [
            {
                "name": item.get("name"),
                "status": item.get("status"),
                "requirement": item.get("requirement"),
            }
            for item in _json_list_value(plan.get("guardrails"))
            if isinstance(item, dict)
        ],
        "blockers": [
            {
                "name": item.get("name"),
                "reason": item.get("reason"),
            }
            for item in _json_list_value(plan.get("blockers"))
            if isinstance(item, dict)
        ],
    }


def _connect_validation_plan_evaluation(
    *,
    experiment_plan: dict[str, Any],
    validation_metrics: dict[str, Any],
    ledger_verdict: str,
) -> dict[str, Any]:
    metric_results = [
        _plan_metric_result(
            metric=metric,
            baseline_deltas=[
                item
                for item in _json_list_value(validation_metrics.get("baseline_deltas"))
                if isinstance(item, dict)
            ],
        )
        for metric in _json_list_value(experiment_plan.get("primary_success_metrics"))
        if isinstance(metric, dict)
    ]
    comparison_statuses = [
        baseline["status"]
        for metric in metric_results
        for baseline in _json_list_value(metric.get("baseline_results"))
        if isinstance(baseline, dict)
    ]
    pass_count = comparison_statuses.count("pass")
    tie_count = comparison_statuses.count("tie")
    fail_count = comparison_statuses.count("fail")
    unknown_count = comparison_statuses.count("unknown")
    return {
        "status": _plan_evaluation_status(
            pass_count=pass_count,
            tie_count=tie_count,
            fail_count=fail_count,
            unknown_count=unknown_count,
            comparison_count=len(comparison_statuses),
        ),
        "ledger_verdict": ledger_verdict,
        "delta_direction": validation_metrics.get("delta_direction"),
        "primary_metric_count": len(metric_results),
        "comparison_count": len(comparison_statuses),
        "passed_comparison_count": pass_count,
        "tied_comparison_count": tie_count,
        "failed_comparison_count": fail_count,
        "unknown_comparison_count": unknown_count,
        "metric_results": metric_results,
        "evidence_boundary": (
            "Plan evaluation checks primary planned metrics against each validation "
            "baseline using the validation metric delta direction. For planned "
            "refinements this may be selected-minus-baseline rather than the "
            "original prediction-minus-baseline. Ties and missing metrics are not "
            "treated as wins."
        ),
    }


def _plan_metric_result(
    *,
    metric: dict[str, Any],
    baseline_deltas: list[dict[str, Any]],
) -> dict[str, Any]:
    name = str(metric.get("name") or "")
    direction = str(metric.get("direction") or "")
    baseline_results = [
        {
            "baseline_label": item.get("baseline_label"),
            "delta": item.get(name),
            "status": _plan_metric_delta_status(
                delta=item.get(name),
                direction=direction,
            ),
        }
        for item in baseline_deltas
    ]
    statuses = [
        str(item["status"]) for item in baseline_results if item.get("status") is not None
    ]
    return {
        "name": name,
        "direction": direction,
        "status": _plan_metric_status(statuses),
        "baseline_results": baseline_results,
    }


def _plan_metric_delta_status(*, delta: Any, direction: str) -> str:
    number = _summary_number_value(delta)
    if number is None or direction not in {"increase", "decrease"}:
        return "unknown"
    if number == 0:
        return "tie"
    if direction == "increase":
        return "pass" if number > 0 else "fail"
    return "pass" if number < 0 else "fail"


def _plan_metric_status(statuses: list[str]) -> str:
    if not statuses or all(status == "unknown" for status in statuses):
        return "unknown"
    if all(status == "pass" for status in statuses):
        return "pass"
    if any(status == "fail" for status in statuses):
        return "fail" if not any(status == "pass" for status in statuses) else "mixed"
    return "mixed"


def _plan_evaluation_status(
    *,
    pass_count: int,
    tie_count: int,
    fail_count: int,
    unknown_count: int,
    comparison_count: int,
) -> str:
    if comparison_count == 0 or unknown_count == comparison_count:
        return "unknown"
    if fail_count > 0:
        return "fail" if pass_count == 0 and tie_count == 0 else "mixed"
    if tie_count > 0 or unknown_count > 0:
        return "mixed"
    return "pass"


def _summary_number_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _summary_optional_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)


def _render_connect_validation_summary(payload: dict[str, Any]) -> str:
    prediction = cast(dict[str, Any], payload["prediction"])
    provider_context = _json_dict_value(payload.get("provider_context"))
    experiment_plan = _json_dict_value(payload.get("experiment_plan"))
    plan_evaluation = _json_dict_value(payload.get("plan_evaluation"))
    plan_candidate = _json_dict_value(experiment_plan.get("candidate"))
    planned_refinement = _json_dict_value(payload.get("planned_refinement"))
    observed = payload.get("observed_winner")
    observed_label = (
        cast(dict[str, Any], observed).get("label")
        if isinstance(observed, dict)
        else "none"
    )
    artifacts = cast(dict[str, str], payload["artifacts"])
    metrics = cast(dict[str, Any], payload.get("validation_metrics", {}))
    selected_observation = _json_dict_value(metrics.get("selected_observation"))
    metric_deltas = [
        item
        for item in metrics.get("baseline_deltas", [])
        if isinstance(item, dict)
    ]
    phase = prediction.get("context_phase_signals")
    phase_lines = (
        [
            "## Prediction Context Phase Signals",
            "",
            "| Signal | Value |",
            "|---|---:|",
            f"| Distinct context phases | {phase.get('phase_count')} |",
            f"| Same-session phase shifts | {phase.get('phase_shift_count')} |",
            f"| Phase-entry prefix tokens | {phase.get('phase_entry_prefix_tokens')} |",
            f"| Cache-hot follow-up prefix tokens | {phase.get('cache_hot_followup_prefix_tokens')} |",
            f"| Prefill-bound proxy rows | {phase.get('prefill_bound_proxy_row_count')} |",
            f"| Decode-bound proxy rows | {phase.get('decode_bound_proxy_row_count')} |",
            f"| Response-cache saved token proxy | {phase.get('response_cache_saved_tokens_proxy')} |",
            f"| Missed duplicate-response token proxy | {phase.get('response_cache_missed_duplicate_tokens_proxy')} |",
            f"| Compaction opportunity tokens | {phase.get('compaction_opportunity_tokens')} |",
            "",
        ]
        if isinstance(phase, dict)
        else []
    )
    lines = [
        "# Locality Live Connect Validation Summary",
        "",
        f"Status: `{payload['status']}`",
        f"Connect check: `{cast(dict[str, Any], payload['connect_check'])['status']}`",
        f"Predicted winner: `{prediction['label']}`",
        *(
            [
                "Planned refinement: `"
                + _summary_optional_text(planned_refinement.get("label"))
                + "`"
            ]
            if planned_refinement
            else []
        ),
        f"Observed winner: `{observed_label}`",
        f"Selected validation subject: `{_summary_optional_text(selected_observation.get('label'))}`",
        f"Provider: `{_summary_optional_text(provider_context.get('provider_label'))}`",
        f"Accelerator: `{_summary_optional_text(provider_context.get('accelerator_label'))}`",
        f"Deployment: `{_summary_optional_text(provider_context.get('deployment_label'))}`",
        f"Experiment plan: `{_summary_optional_text(experiment_plan.get('plan_id'))}`",
        f"Plan status: `{_summary_optional_text(experiment_plan.get('status'))}`",
        f"Plan evaluation: `{_summary_optional_text(plan_evaluation.get('status'))}`",
        "",
        str(payload["reason"]),
        "",
        "## Experiment Plan",
        "",
        f"Plan type: `{_summary_optional_text(experiment_plan.get('plan_type'))}`",
        f"Candidate: `{_summary_optional_text(plan_candidate.get('label'))}`",
        "",
        "| Arm | Role | Policy |",
        "|---|---|---|",
        *[
            "| {label} | {role} | {policy} |".format(
                label=_summary_optional_text(item.get("label")),
                role=_summary_optional_text(item.get("role")),
                policy=_summary_optional_text(item.get("replay_policy")),
            )
            for item in _json_list_value(experiment_plan.get("trial_arms"))
            if isinstance(item, dict)
        ],
        "",
        "| Primary Metric | Direction | Source |",
        "|---|---|---|",
        *[
            "| {name} | {direction} | {source} |".format(
                name=_summary_optional_text(item.get("name")),
                direction=_summary_optional_text(item.get("direction")),
                source=_summary_optional_text(item.get("source")),
            )
            for item in _json_list_value(
                experiment_plan.get("primary_success_metrics")
            )
            if isinstance(item, dict)
        ],
        "",
        "## Plan Evaluation",
        "",
        (
            "Primary metric comparisons: "
            f"`{_summary_optional_text(plan_evaluation.get('passed_comparison_count'))}` pass, "
            f"`{_summary_optional_text(plan_evaluation.get('tied_comparison_count'))}` tie, "
            f"`{_summary_optional_text(plan_evaluation.get('failed_comparison_count'))}` fail, "
            f"`{_summary_optional_text(plan_evaluation.get('unknown_comparison_count'))}` unknown."
        ),
        "",
        "| Metric | Direction | Status | Baseline | Delta | Result |",
        "|---|---|---|---|---:|---|",
        *[
            "| {metric} | {direction} | {metric_status} | {baseline} | {delta} | {status} |".format(
                metric=_summary_optional_text(metric.get("name")),
                direction=_summary_optional_text(metric.get("direction")),
                metric_status=_summary_optional_text(metric.get("status")),
                baseline=_summary_optional_text(baseline.get("baseline_label")),
                delta=_format_summary_metric(baseline.get("delta")),
                status=_summary_optional_text(baseline.get("status")),
            )
            for metric in _json_list_value(plan_evaluation.get("metric_results"))
            if isinstance(metric, dict)
            for baseline in _json_list_value(metric.get("baseline_results"))
            if isinstance(baseline, dict)
        ],
        "",
        *phase_lines,
        "## Validation Deltas",
        "",
        f"Direction: `{_summary_optional_text(metrics.get('delta_direction'))}`.",
        "",
        (
            "| Baseline | Prefix hit | Warm TTFT | p95 TTFT | Tokens/sec | "
            "Resume warm | Resume cold | Switches | Imbalance |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[
            (
                "| {baseline} | {prefix} | {warm} | {ttft} | {tps} | "
                "{resume_warm} | {resume_cold} | {switches} | {imbalance} |"
            ).format(
                baseline=item.get("baseline_label"),
                prefix=_format_summary_metric(item.get("locality_hit_ratio_delta")),
                warm=_format_summary_metric(item.get("warm_ttft_p50_ms_delta")),
                ttft=_format_summary_metric(item.get("ttft_p95_ms_delta")),
                tps=_format_summary_metric(item.get("useful_tokens_per_sec_delta")),
                resume_warm=_format_summary_metric(
                    item.get("resume_warm_prefix_tokens_delta")
                ),
                resume_cold=_format_summary_metric(
                    item.get("resume_cold_prefix_recompute_tokens_delta")
                ),
                switches=_format_summary_metric(
                    item.get("session_worker_switch_count_delta")
                ),
                imbalance=_format_summary_metric(
                    item.get("worker_distribution_imbalance_delta")
                ),
            )
            for item in metric_deltas
        ],
        "",
        "## Artifacts",
        "",
    ]
    for label, path in artifacts.items():
        lines.append(f"- `{label}`: `{path}`")
    lines.extend(
        [
            "",
            "## Privacy",
            "",
            "This summary stores policy labels, aggregate validation metrics, "
            "and redacted artifact labels only.",
            "",
        ]
    )
    return "\n".join(lines)


def _connect_validation_metric_summary(
    ledger: PolicyValidationLedger,
) -> dict[str, Any]:
    return _json_dict_value(
        policy_validation_ledger_to_dict(ledger).get("validation_metrics")
    )


def _validation_observation_summary(
    observation: PolicyValidationObservation,
) -> dict[str, Any]:
    return {
        "label": _validation_policy_label(
            observation.policy,
            observation.lease_ms,
            observation.min_prefix_tokens,
        ),
        "policy": observation.policy,
        "lease_ms": observation.lease_ms,
        "min_prefix_tokens": observation.min_prefix_tokens,
        "locality_hit_ratio": observation.locality_hit_ratio,
        "warm_ttft_p50_ms": observation.warm_ttft_p50_ms,
        "ttft_p95_ms": observation.ttft_p95_ms,
        "useful_tokens_per_sec": observation.useful_tokens_per_sec,
        "estimated_cold_prefix_recompute_tokens": (
            observation.estimated_cold_prefix_recompute_tokens
        ),
        "estimated_worker_prefix_cache_value_tokens": (
            observation.estimated_worker_prefix_cache_value_tokens
        ),
        "session_worker_switch_count": observation.session_worker_switch_count,
        "worker_distribution_imbalance": observation.worker_distribution_imbalance,
    }


def _validation_observation_delta(
    *,
    predicted: PolicyValidationObservation,
    baseline: PolicyValidationObservation,
) -> dict[str, Any]:
    return {
        "baseline_label": _validation_policy_label(
            baseline.policy,
            baseline.lease_ms,
            baseline.min_prefix_tokens,
        ),
        "locality_hit_ratio_delta": _optional_number_delta(
            predicted.locality_hit_ratio,
            baseline.locality_hit_ratio,
        ),
        "warm_ttft_p50_ms_delta": _optional_number_delta(
            predicted.warm_ttft_p50_ms,
            baseline.warm_ttft_p50_ms,
        ),
        "ttft_p95_ms_delta": _optional_number_delta(
            predicted.ttft_p95_ms,
            baseline.ttft_p95_ms,
        ),
        "useful_tokens_per_sec_delta": _optional_number_delta(
            predicted.useful_tokens_per_sec,
            baseline.useful_tokens_per_sec,
        ),
        "estimated_cold_prefix_recompute_tokens_delta": _optional_number_delta(
            predicted.estimated_cold_prefix_recompute_tokens,
            baseline.estimated_cold_prefix_recompute_tokens,
        ),
        "estimated_worker_prefix_cache_value_tokens_delta": _optional_number_delta(
            predicted.estimated_worker_prefix_cache_value_tokens,
            baseline.estimated_worker_prefix_cache_value_tokens,
        ),
        "resume_cold_prefix_recompute_tokens_delta": _optional_number_delta(
            predicted.estimated_cold_prefix_recompute_tokens,
            baseline.estimated_cold_prefix_recompute_tokens,
        ),
        "resume_warm_prefix_tokens_delta": _optional_number_delta(
            predicted.estimated_worker_prefix_cache_value_tokens,
            baseline.estimated_worker_prefix_cache_value_tokens,
        ),
        "session_worker_switch_count_delta": _optional_number_delta(
            predicted.session_worker_switch_count,
            baseline.session_worker_switch_count,
        ),
        "worker_distribution_imbalance_delta": _optional_number_delta(
            predicted.worker_distribution_imbalance,
            baseline.worker_distribution_imbalance,
        ),
    }


def _matching_validation_observation(
    observations: tuple[PolicyValidationObservation, ...],
    *,
    policy: str,
    lease_ms: int | None,
) -> PolicyValidationObservation | None:
    policy_only_match: PolicyValidationObservation | None = None
    for observation in observations:
        if observation.policy != policy:
            continue
        if lease_ms is None or observation.lease_ms == lease_ms:
            return observation
        policy_only_match = observation
    return policy_only_match


def _optional_number_delta(
    predicted: float | int | None,
    baseline: float | int | None,
) -> float | int | None:
    if predicted is None or baseline is None:
        return None
    delta = predicted - baseline
    return round(delta, 6) if isinstance(delta, float) else delta


def _format_summary_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _validation_check_status(
    validation: LiveConnectValidationReport,
    name: str,
) -> str:
    for check in validation.checks:
        if check.name == name:
            return check.status
    return "missing"


def _validation_policy_label(
    policy: str,
    lease_ms: int | None,
    min_prefix_tokens: int | None = None,
) -> str:
    if policy == "agent-locality-lease" and lease_ms is not None:
        return f"{policy}@{lease_ms}ms"
    if policy == "resume-aware-locality-lease":
        label = f"{policy}@{lease_ms}ms" if lease_ms is not None else policy
        if min_prefix_tokens is not None:
            return f"{label}/min_prefix={min_prefix_tokens}"
        return label
    return policy


@app.command("collect", hidden=True)
def collect_cmd(
    config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML collect config."),
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database path."),
    run_name: Optional[str] = typer.Option(None, "--run-name", help="Human-readable run name."),
    provider: Optional[str] = typer.Option(None, "--provider", help="Telemetry provider name."),
    interval_sec: Optional[float] = typer.Option(
        None, "--interval-sec", help="Sampling interval in seconds."
    ),
    duration_sec: Optional[float] = typer.Option(
        None, "--duration-sec", help="Collection duration in seconds."
    ),
    notes: Optional[str] = typer.Option(None, "--notes", help="Optional run notes."),
) -> None:
    """Collect telemetry samples to SQLite."""

    try:
        collect_config = load_collect_config(config)
        updates: dict[str, object] = {}
        if db is not None:
            updates["output_db"] = db
        if run_name is not None:
            updates["run_name"] = run_name
        if provider is not None:
            updates["provider"] = provider
        if interval_sec is not None:
            updates["interval_sec"] = interval_sec
        if duration_sec is not None:
            updates["duration_sec"] = duration_sec
        if notes is not None:
            updates["notes"] = notes
        collect_config = collect_config.model_copy(update=updates)
        collect_config = CollectConfig.model_validate(collect_config.model_dump())
    except Exception as exc:
        console.print(f"[red]Invalid collect configuration:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    telemetry_provider = _build_provider(collect_config.provider)
    if not telemetry_provider.is_available():
        console.print(f"[red]Provider unavailable:[/red] {telemetry_provider.name}")
        raise typer.Exit(code=1)

    result = collect_to_sqlite(
        db_path=collect_config.output_db,
        run_name=collect_config.run_name,
        provider=telemetry_provider,
        interval_sec=collect_config.interval_sec,
        duration_sec=collect_config.duration_sec,
        config=collect_config.model_dump(mode="json"),
        notes=collect_config.notes,
    )

    console.print(
        f"Collected [bold]{result.gpu_sample_count}[/bold] GPU samples "
        f"for run [bold]{result.run_id}[/bold] into {collect_config.output_db}"
    )


@app.command("analyze", hidden=True)
def analyze_cmd(
    db: Path = typer.Option(..., "--db", help="SQLite database path."),
    run_id: str = typer.Option("latest", "--run-id", help="Run id or 'latest'."),
    out: Path = typer.Option(..., "--out", help="Output report directory."),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
) -> None:
    """Analyze a collected run and create summary artifacts."""

    try:
        result = analyze_run(
            db_path=db, run_id=run_id, out_dir=out, debt_threshold_c=debt_threshold_c
        )
    except Exception as exc:
        console.print(f"[red]Analysis failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"Analyzed run [bold]{result['run_id']}[/bold] into {out}")
    console.print("Wrote summary.json, summary.md, and plots.")


@advisor_app.command("report")
def advisor_report_cmd(
    source: list[Path] = typer.Option(
        ...,
        "--source",
        help=(
            "Advisor source: agent trace JSONL, matrix_summary.json, serving_summary.json, "
            "summary.json, live-engine metrics, or a report directory. Repeatable."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output advisor report directory."),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB to attach local GPU context.",
    ),
    telemetry_run_id: str = typer.Option(
        "latest",
        "--telemetry-run-id",
        help="Telemetry run id or 'latest'.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility joules/token.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water/token estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help=(
            "Optional current policy/config label for current-vs-recommended "
            "comparisons. If omitted, advisor tries to infer fifo/no-control/baseline."
        ),
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
) -> None:
    """Generate a read-only agent-aware GPU fleet suitability matrix."""

    try:
        config = AdvisorConfig(
            sources=source,
            out_dir=out,
            telemetry_db=telemetry_db,
            telemetry_run_id=telemetry_run_id,
            cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
            facility_pue=facility_pue,
            facility_wue_l_per_kwh=facility_wue_l_per_kwh,
            slo_ms=slo_ms,
            current_policy=current_policy,
            risk_mode=risk_mode,
        )
        summary = run_advisor_report(config)
    except Exception as exc:
        console.print(f"[red]Advisor report failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Agent-Aware GPU Fleet Advisor")
    table.add_column("Rank", justify="right")
    table.add_column("Candidate")
    table.add_column("Workload")
    table.add_column("Score", justify="right")
    table.add_column("Confidence", justify="right")
    for rank, candidate in enumerate(summary["candidates"][:5], start=1):
        table.add_row(
            str(rank),
            str(candidate["engine_label"]),
            str(candidate["workload_label"]),
            f"{float(candidate['score']):.1f}",
            f"{float(candidate['confidence']):.3f}",
        )
    console.print(table)
    console.print(f"Advisor report: {out}")


@advisor_app.command("bundle")
def advisor_bundle_cmd(
    source: list[Path] = typer.Option(
        ...,
        "--source",
        help=(
            "Evidence source: matrix_summary.json, serving_summary.json, summary.json, "
            "live-engine benchmark JSON, Prometheus metrics, or a report directory. Repeatable."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output evidence bundle directory."),
    title: str = typer.Option(
        "Locality Evidence Bundle",
        "--title",
        help="Title for evidence_bundle.md.",
    ),
    advisor_report_dir_name: str = typer.Option(
        "advisor_report",
        "--advisor-report-dir-name",
        help="Subdirectory under --out where the advisor report artifacts are written.",
    ),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB to attach local GPU context.",
    ),
    telemetry_run_id: str = typer.Option(
        "latest",
        "--telemetry-run-id",
        help="Telemetry run id or 'latest'.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility joules/token.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water/token estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
) -> None:
    """Generate a shareable advisor evidence bundle with manifest and provenance."""

    try:
        config = AdvisorEvidenceBundleConfig(
            sources=source,
            out_dir=out,
            title=title,
            advisor_report_dir_name=advisor_report_dir_name,
            telemetry_db=telemetry_db,
            telemetry_run_id=telemetry_run_id,
            cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
            facility_pue=facility_pue,
            facility_wue_l_per_kwh=facility_wue_l_per_kwh,
            slo_ms=slo_ms,
            current_policy=current_policy,
            risk_mode=risk_mode,
        )
        bundle = run_advisor_evidence_bundle(config)
    except Exception as exc:
        console.print(f"[red]Advisor evidence bundle failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Evidence Bundle")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    advisor = bundle["advisor"]
    table.add_row("Candidate configs", str(advisor["candidate_count"]))
    table.add_row("Eligible configs", str(advisor["eligible_count"]))
    table.add_row("Risk mode", str(advisor["risk_mode"]))
    table.add_row("Sources", str(len(bundle["source_inventory"])))
    console.print(table)
    console.print(f"Evidence bundle: {out}")


@advisor_app.command("import-check")
def advisor_import_check_cmd(
    source: list[Path] = typer.Option(
        ...,
        "--source",
        help=(
            "Sanitized design-partner source directory or file. Repeatable. "
            "Common files include agent_trace.jsonl, cache_events.jsonl, "
            "serving_requests.jsonl, vllm_benchmark.json, sglang_benchmark.json, "
            "and Prometheus metrics."
        ),
    ),
    out: Path = typer.Option(
        Path("reports/design_partner_import"),
        "--out",
        help="Output import evidence bundle directory.",
    ),
    title: str = typer.Option(
        "Locality Design-Partner Import Evidence",
        "--title",
        help="Title for evidence_bundle.md.",
    ),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB to attach local GPU context.",
    ),
    telemetry_run_id: str = typer.Option(
        "latest",
        "--telemetry-run-id",
        help="Telemetry run id or 'latest'.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
    strict_readiness: bool = typer.Option(
        False,
        "--strict-readiness",
        help="Exit non-zero when agent import readiness checks warn or fail.",
    ),
) -> None:
    """Validate a sanitized agent-serving evidence packet and write a bundle."""

    try:
        config = AdvisorEvidenceBundleConfig(
            sources=source,
            out_dir=out,
            title=title,
            advisor_report_dir_name="advisor_report",
            telemetry_db=telemetry_db,
            telemetry_run_id=telemetry_run_id,
            slo_ms=slo_ms,
            current_policy=current_policy,
            risk_mode=risk_mode,
        )
        bundle = run_advisor_evidence_bundle(config)
    except Exception as exc:
        console.print(f"[red]Advisor import check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    advisor = bundle["advisor"]
    source_counts = advisor.get("source_type_counts", {})
    agent_rows = source_counts.get("agent_trace", 0) if isinstance(source_counts, dict) else 0
    cache_rows = source_counts.get("cache_events", 0) if isinstance(source_counts, dict) else 0
    telemetry_artifact_rows = (
        source_counts.get("telemetry_artifact", 0) if isinstance(source_counts, dict) else 0
    )
    serving_rows = (
        sum(
            int(source_counts.get(kind, 0))
            for kind in (
                "serving_request_trace",
                "live_engine_benchmark",
                "prometheus_snapshot",
                "serving_summary",
                "analysis_summary",
            )
        )
        if isinstance(source_counts, dict)
        else 0
    )
    telemetry_evidence = []
    if advisor.get("telemetry_context"):
        telemetry_evidence.append("sqlite")
    if telemetry_artifact_rows:
        telemetry_evidence.append("file")

    table = Table(title="Locality Design-Partner Import Check")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Candidate configs", str(advisor["candidate_count"]))
    table.add_row("Agent trace rows", str(agent_rows))
    table.add_row("Cache event rows", str(cache_rows))
    table.add_row("Serving context rows", str(serving_rows))
    table.add_row("Telemetry artifact rows", str(telemetry_artifact_rows))
    table.add_row("Telemetry evidence", ", ".join(telemetry_evidence) or "none")
    table.add_row("Risk mode", str(advisor["risk_mode"]))
    table.add_row("Sources", str(len(bundle["source_inventory"])))
    console.print(table)

    readiness_names = {
        "agent_trace_rows_present",
        "agent_trace_import_diagnostics_present",
        "serving_context_rows_present",
        "agent_serving_join_present",
        "serving_time_overlap_present",
        "serving_cache_evidence_present",
        "cache_events_present",
        "cache_event_import_diagnostics_present",
        "gpu_telemetry_evidence_present",
        "agent_gpu_telemetry_window_present",
    }
    readiness_checks = [
        check
        for check in bundle.get("validation_checks", [])
        if isinstance(check, dict) and check.get("name") in readiness_names
    ]
    if readiness_checks:
        readiness_table = Table(title="Import Readiness Checks")
        readiness_table.add_column("Check")
        readiness_table.add_column("Status", justify="center")
        readiness_table.add_column("Value", justify="right")
        status_styles = {"pass": "green", "warn": "yellow", "fail": "red"}
        for check in readiness_checks:
            status = str(check.get("status", "unknown"))
            style = status_styles.get(status)
            status_text = f"[{style}]{status}[/{style}]" if style else status
            readiness_table.add_row(
                str(check.get("name", "")),
                status_text,
                str(check.get("value", "")),
            )
        console.print(readiness_table)

    console.print(f"Advisor summary: {out / 'advisor_report' / 'advisor_summary.md'}")
    console.print(f"Suitability matrix: {out / 'advisor_report' / 'suitability_matrix.csv'}")
    console.print(f"Evidence bundle: {out / 'evidence_bundle.md'}")

    optional_cache_readiness = {
        "cache_events_present",
        "cache_event_import_diagnostics_present",
        "gpu_telemetry_evidence_present",
        "agent_gpu_telemetry_window_present",
    }
    strict_failures = [
        check
        for check in readiness_checks
        if str(check.get("status", "")) != "pass"
        and str(check.get("name", "")) not in optional_cache_readiness
    ]
    if strict_readiness and strict_failures:
        failed_names = ", ".join(str(check.get("name")) for check in strict_failures)
        console.print(f"[red]Strict import readiness failed:[/red] {failed_names}")
        raise typer.Exit(code=2)


@advisor_app.command("local-bundle")
def advisor_local_bundle_cmd(
    source: Optional[list[Path]] = typer.Option(
        None,
        "--source",
        help=(
            "Optional advisor source to combine with local telemetry: matrix/report "
            "directory, live-engine benchmark JSON, Prometheus metrics, or summary JSON. Repeatable."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output local evidence bundle directory."),
    title: str = typer.Option(
        "Locality Local Evidence Bundle",
        "--title",
        help="Title for evidence_bundle.md.",
    ),
    provider: str = typer.Option(
        "auto",
        "--provider",
        help="Telemetry provider for the local smoke: auto, nvidia-smi, or mock.",
    ),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB path. Defaults to <out>/local_telemetry.sqlite.",
    ),
    run_name: str = typer.Option(
        "advisor_local_smoke",
        "--run-name",
        help="Human-readable telemetry run name.",
    ),
    interval_sec: float = typer.Option(
        1.0,
        "--interval-sec",
        help="Telemetry sampling interval in seconds.",
    ),
    duration_sec: float = typer.Option(
        30.0,
        "--duration-sec",
        help="Telemetry collection duration in seconds.",
    ),
    debt_threshold_c: float = typer.Option(
        75.0,
        "--debt-threshold-c",
        help="Temperature threshold for local thermal debt analysis.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility joules/token.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water/token estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
) -> None:
    """Collect local telemetry, analyze it, and emit an advisor evidence bundle."""

    try:
        config = AdvisorLocalBundleConfig(
            sources=source or [],
            out_dir=out,
            title=title,
            provider=provider,
            interval_sec=interval_sec,
            duration_sec=duration_sec,
            run_name=run_name,
            telemetry_db=telemetry_db,
            debt_threshold_c=debt_threshold_c,
            cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
            facility_pue=facility_pue,
            facility_wue_l_per_kwh=facility_wue_l_per_kwh,
            slo_ms=slo_ms,
            current_policy=current_policy,
            risk_mode=risk_mode,
        )
        bundle = run_advisor_local_bundle(config)
    except Exception as exc:
        console.print(f"[red]Advisor local bundle failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Local Evidence Bundle")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    advisor = bundle["advisor"]
    local_context = bundle["local_context"]
    table.add_row("Provider", str(local_context["provider_used"]))
    table.add_row("GPU samples", str(local_context["gpu_sample_count"]))
    table.add_row("Candidate configs", str(advisor["candidate_count"]))
    table.add_row("Eligible configs", str(advisor["eligible_count"]))
    table.add_row("Risk mode", str(advisor["risk_mode"]))
    console.print(table)
    console.print(f"Local evidence bundle: {out}")


@advisor_app.command("matrix-bundle")
def advisor_matrix_bundle_cmd(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional LLM serving matrix YAML config.",
    ),
    out: Path = typer.Option(..., "--out", help="Output matrix evidence bundle directory."),
    title: str = typer.Option(
        "Locality Matrix Evidence Bundle",
        "--title",
        help="Title for evidence_bundle.md.",
    ),
    matrix_report_dir_name: str = typer.Option(
        "matrix_report",
        "--matrix-report-dir-name",
        help="Subdirectory under --out where matrix artifacts are written.",
    ),
    policy: Optional[list[str]] = typer.Option(
        None,
        "--policy",
        help=("Policy to run in the matrix. Repeat to sweep. Overrides policies from --config."),
    ),
    extra_source: Optional[list[Path]] = typer.Option(
        None,
        "--extra-source",
        help=(
            "Optional extra advisor source to include in the bundle, such as "
            "live-engine benchmark JSON or Prometheus metrics. Repeatable."
        ),
    ),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB to attach local GPU context.",
    ),
    telemetry_run_id: str = typer.Option(
        "latest",
        "--telemetry-run-id",
        help="Telemetry run id or 'latest'.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility joules/token.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water/token estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
) -> None:
    """Run an LLM-serving matrix and package a shareable advisor evidence bundle."""

    try:
        matrix_config = load_llm_serving_matrix_config(config)
        if policy:
            matrix_config = matrix_config.model_copy(update={"policies": policy})
            matrix_config = LlmServingMatrixConfig.model_validate(matrix_config.model_dump())
        bundle_config = AdvisorMatrixBundleConfig(
            matrix=matrix_config,
            extra_sources=extra_source or [],
            out_dir=out,
            title=title,
            matrix_report_dir_name=matrix_report_dir_name,
            telemetry_db=telemetry_db,
            telemetry_run_id=telemetry_run_id,
            cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
            facility_pue=facility_pue,
            facility_wue_l_per_kwh=facility_wue_l_per_kwh,
            slo_ms=slo_ms,
            current_policy=current_policy,
            risk_mode=risk_mode,
        )
        bundle = run_advisor_matrix_bundle(bundle_config)
    except Exception as exc:
        console.print(f"[red]Advisor matrix bundle failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Matrix Evidence Bundle")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    advisor = bundle["advisor"]
    matrix_context = bundle["matrix_context"]
    table.add_row("Scenarios", str(matrix_context["scenario_count"]))
    table.add_row("Policy runs", str(matrix_context["run_count"]))
    table.add_row("Matrix verdict", str(matrix_context["verdict"]))
    table.add_row("Candidate configs", str(advisor["candidate_count"]))
    table.add_row("Eligible configs", str(advisor["eligible_count"]))
    table.add_row("Risk mode", str(advisor["risk_mode"]))
    console.print(table)
    console.print(f"Matrix evidence bundle: {out}")


@advisor_app.command("evidence-suite")
def advisor_evidence_suite_cmd(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional LLM serving matrix YAML config.",
    ),
    out: Path = typer.Option(..., "--out", help="Output evidence suite directory."),
    title: str = typer.Option(
        "Locality Evidence Suite",
        "--title",
        help="Title for suite_summary.md.",
    ),
    policy: Optional[list[str]] = typer.Option(
        None,
        "--policy",
        help="Policy to run in the matrix. Repeat to sweep. Overrides policies from --config.",
    ),
    extra_source: Optional[list[Path]] = typer.Option(
        None,
        "--extra-source",
        help="Optional extra advisor source, such as live-engine JSON or metrics. Repeatable.",
    ),
    include_local: bool = typer.Option(
        True,
        "--include-local/--no-local",
        help="Whether to collect/analyze local telemetry and include a local bundle.",
    ),
    provider: str = typer.Option(
        "auto",
        "--provider",
        help="Telemetry provider for the local suite step: auto, nvidia-smi, or mock.",
    ),
    duration_sec: float = typer.Option(
        30.0,
        "--duration-sec",
        help="Local telemetry collection duration in seconds.",
    ),
    interval_sec: float = typer.Option(
        1.0,
        "--interval-sec",
        help="Local telemetry sampling interval in seconds.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility joules/token.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water/token estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "balanced",
        "--risk-mode",
        help=(
            "Ranking mode: balanced, thermal-safe, slo-safe, or production-safe. "
            "Strict modes rank eligible candidates first."
        ),
    ),
    claim_min_score_delta: float = typer.Option(
        1.0,
        "--claim-min-score-delta",
        help="Minimum advisor score improvement for a supported claim.",
    ),
    claim_min_confidence: float = typer.Option(
        0.75,
        "--claim-min-confidence",
        help="Minimum confidence required for supported claims.",
    ),
) -> None:
    """Run matrix, optional local telemetry, and claim synthesis in one workflow."""

    try:
        matrix_config = load_llm_serving_matrix_config(config)
        if policy:
            matrix_config = matrix_config.model_copy(update={"policies": policy})
            matrix_config = LlmServingMatrixConfig.model_validate(matrix_config.model_dump())
        suite = run_advisor_evidence_suite(
            AdvisorEvidenceSuiteConfig(
                matrix=matrix_config,
                extra_sources=extra_source or [],
                out_dir=out,
                title=title,
                include_local=include_local,
                local_provider=provider,
                local_interval_sec=interval_sec,
                local_duration_sec=duration_sec,
                cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
                facility_pue=facility_pue,
                facility_wue_l_per_kwh=facility_wue_l_per_kwh,
                slo_ms=slo_ms,
                current_policy=current_policy,
                risk_mode=risk_mode,
                claim_min_score_delta=claim_min_score_delta,
                claim_min_confidence=claim_min_confidence,
            )
        )
    except Exception as exc:
        console.print(f"[red]Advisor evidence suite failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Evidence Suite")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    matrix_context = suite["matrix_context"]
    table.add_row("Scenarios", str(matrix_context["scenario_count"]))
    table.add_row("Policy runs", str(matrix_context["run_count"]))
    table.add_row("Matrix verdict", str(matrix_context["verdict"]))
    table.add_row("Claim bundles", str(len(suite["claim_bundles"])))
    for status, count in sorted(suite["claim_status_counts"].items()):
        table.add_row(f"Claims {status}", str(count))
    console.print(table)
    console.print(f"Evidence suite: {out}")


@advisor_app.command("serving-study")
def advisor_serving_study_cmd(
    comparison: list[Path] = typer.Option(
        ...,
        "--comparison",
        help="External-serving comparison directory or comparison.json. Repeatable.",
    ),
    bundle: list[Path] = typer.Option(
        [],
        "--bundle",
        help="Additional evidence bundle directory or evidence_bundle.json. Repeatable.",
    ),
    out: Path = typer.Option(..., "--out", help="Output serving study directory."),
    title: str = typer.Option(
        "Locality Serving Study",
        "--title",
        help="Title for the serving study, claim report, and dossier.",
    ),
    matched_threshold_c: float = typer.Option(
        2.0,
        "--matched-threshold-c",
        help="First-start temperature match threshold for robustness summary.",
    ),
    post_warmup_threshold_c: float = typer.Option(
        2.0,
        "--post-warmup-threshold-c",
        help="Post-warmup temperature match threshold for robustness summary.",
    ),
    telemetry_db: Optional[Path] = typer.Option(
        None,
        "--telemetry-db",
        help="Optional SQLite telemetry DB to attach to the serving evidence bundle.",
    ),
    telemetry_run_id: str = typer.Option(
        "latest",
        "--telemetry-run-id",
        help="Telemetry run id or latest.",
    ),
    cost_per_gpu_hour_usd: float = typer.Option(
        0.0,
        "--cost-per-gpu-hour-usd",
        help="Optional cost basis for cost-per-token estimates.",
    ),
    facility_pue: float = typer.Option(
        1.20,
        "--facility-pue",
        help="Facility PUE multiplier for derived facility energy.",
    ),
    facility_wue_l_per_kwh: float = typer.Option(
        1.0,
        "--facility-wue-l-per-kwh",
        help="Facility WUE for derived water estimates.",
    ),
    slo_ms: Optional[float] = typer.Option(
        None,
        "--slo-ms",
        help="Optional request latency SLO used for advisor risk flags.",
    ),
    current_policy: Optional[str] = typer.Option(
        None,
        "--current-policy",
        help="Optional current policy/config label for current-vs-recommended comparisons.",
    ),
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = typer.Option(
        "production-safe",
        "--risk-mode",
        help="Ranking mode for the serving evidence bundle.",
    ),
    claim_min_score_delta: float = typer.Option(
        1.0,
        "--claim-min-score-delta",
        help="Minimum advisor score improvement for a supported claim.",
    ),
    claim_min_confidence: float = typer.Option(
        0.75,
        "--claim-min-confidence",
        help="Minimum confidence required for supported claims.",
    ),
) -> None:
    """Build robustness, claims, dossier, and verification from serving comparisons."""

    try:
        study = run_advisor_serving_study(
            AdvisorServingStudyConfig(
                comparisons=comparison,
                bundles=bundle,
                out_dir=out,
                title=title,
                matched_threshold_c=matched_threshold_c,
                post_warmup_threshold_c=post_warmup_threshold_c,
                telemetry_db=telemetry_db,
                telemetry_run_id=telemetry_run_id,
                cost_per_gpu_hour_usd=cost_per_gpu_hour_usd,
                facility_pue=facility_pue,
                facility_wue_l_per_kwh=facility_wue_l_per_kwh,
                slo_ms=slo_ms,
                current_policy=current_policy,
                risk_mode=risk_mode,
                claim_min_score_delta=claim_min_score_delta,
                claim_min_confidence=claim_min_confidence,
            )
        )
    except Exception as exc:
        console.print(f"[red]Advisor serving study failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Serving Study")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Comparison reports", str(study.get("comparison_count")))
    table.add_row("Serving candidates", str(study.get("serving_candidate_count")))
    table.add_row("Eligible candidates", str(study.get("serving_eligible_count")))
    table.add_row("Top robustness policy", str(study.get("top_robustness_policy")))
    table.add_row("Dossier verdict", str(study.get("dossier_verdict")))
    table.add_row("Verification", str(study.get("verification_overall_status")))
    for status, count in sorted(study["claim_status_counts"].items()):
        table.add_row(f"Claims {status}", str(count))
    console.print(table)
    console.print(f"Serving study: {out}")


def _format_cli_number(value: Any, *, suffix: str = "") -> str:
    try:
        return f"{float(value):.3f}{suffix}"
    except (TypeError, ValueError):
        return "n/a"


def _format_cli_pct(value: Any) -> str:
    return _format_cli_number(value, suffix="%")


def _cli_delta_pct(value: Any) -> str:
    try:
        return f"{float(value):+.1f}%"
    except (TypeError, ValueError):
        return "n/a"


@advisor_app.command("brief")
def advisor_brief_cmd(
    study: Path = typer.Option(
        ...,
        "--study",
        help="Serving study directory or serving_study_summary.json.",
    ),
    out: Path = typer.Option(..., "--out", help="Output study brief directory."),
    title: str = typer.Option(
        "Locality Study Brief",
        "--title",
        help="Title for study_brief.md.",
    ),
) -> None:
    """Write a concise operator/public brief from a verified serving study."""

    try:
        brief = run_advisor_study_brief(
            AdvisorStudyBriefConfig(study=study, out_dir=out, title=title)
        )
    except Exception as exc:
        console.print(f"[red]Advisor brief failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    status = brief["evidence_status"]
    key = brief["key_result"]
    table = Table(title="Locality Study Brief")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Dossier verdict", str(status.get("dossier_verdict")))
    table.add_row("Verification", str(status.get("verification_overall_status")))
    table.add_row("Top policy", str(key.get("policy")))
    table.add_row(
        "Req/s delta",
        _format_cli_pct(key.get("llm_requests_per_sec_delta_pct")),
    )
    table.add_row(
        "Thermal debt delta C*s",
        _format_cli_number(key.get("thermal_debt_delta_c_s")),
    )
    console.print(table)
    console.print(f"Brief: {out}")


@advisor_app.command("claim-report")
def advisor_claim_report_cmd(
    bundle: list[Path] = typer.Option(
        ...,
        "--bundle",
        help="Evidence bundle directory or evidence_bundle.json. Repeatable.",
    ),
    robustness_report: list[Path] = typer.Option(
        [],
        "--robustness-report",
        help=("Optional comparison_robustness.json or robustness report directory. Repeatable."),
    ),
    out: Path = typer.Option(..., "--out", help="Output claim report directory."),
    title: str = typer.Option(
        "Locality Claim Report",
        "--title",
        help="Title for claim_report.md.",
    ),
    min_score_delta: float = typer.Option(
        1.0,
        "--min-score-delta",
        help="Minimum advisor score improvement required for a supported current-vs-recommended claim.",
    ),
    min_confidence: float = typer.Option(
        0.75,
        "--min-confidence",
        help="Minimum confidence required for supported claims.",
    ),
) -> None:
    """Synthesize cautious external-facing claims from evidence bundles."""

    try:
        report = run_advisor_claim_report(
            AdvisorClaimReportConfig(
                bundles=bundle,
                robustness_reports=robustness_report,
                out_dir=out,
                title=title,
                min_score_delta=min_score_delta,
                min_confidence=min_confidence,
            )
        )
    except Exception as exc:
        console.print(f"[red]Advisor claim report failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Claim Report")
    table.add_column("Status")
    table.add_column("Claims", justify="right")
    status_counts: dict[str, int] = {}
    for claim in report["claims"]:
        status = str(claim["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    for status in sorted(status_counts):
        table.add_row(status, str(status_counts[status]))
    console.print(table)
    console.print(f"Claim report: {out}")


@advisor_app.command("dossier")
def advisor_dossier_cmd(
    claim_report: Path = typer.Option(
        ...,
        "--claim-report",
        help="Claim report directory or claim_report.json.",
    ),
    bundle: list[Path] = typer.Option(
        [],
        "--bundle",
        help=(
            "Evidence bundle directory or evidence_bundle.json. Repeatable. "
            "When omitted, paths are read from the claim report config."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output dossier directory."),
    title: str = typer.Option(
        "Locality Evidence Dossier",
        "--title",
        help="Title for dossier.md.",
    ),
) -> None:
    """Write a shareable study dossier from claims and evidence bundles."""

    try:
        dossier = run_advisor_dossier(
            AdvisorDossierConfig(
                claim_report=claim_report,
                bundles=bundle,
                out_dir=out,
                title=title,
            )
        )
    except Exception as exc:
        console.print(f"[red]Advisor dossier failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Evidence Dossier")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Verdict", str(dossier["dossier_verdict"]))
    table.add_row(
        "Evidence bundles",
        str(len(dossier["bundle_summaries"])),
    )
    for status, count in sorted(dossier["claim_report"]["claim_status_counts"].items()):
        table.add_row(f"Claims {status}", str(count))
    table.add_row("Matrix summaries", str(len(dossier["matrix_evidence"])))
    table.add_row("Local telemetry bundles", str(len(dossier["local_telemetry"])))
    console.print(table)
    console.print(f"Dossier: {out}")


@advisor_app.command("verify-dossier")
def advisor_verify_dossier_cmd(
    dossier: Path = typer.Option(
        ...,
        "--dossier",
        help="Dossier directory or dossier_summary.json.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output verification report directory.",
    ),
    title: str = typer.Option(
        "Locality Dossier Verification",
        "--title",
        help="Title for verification_summary.md.",
    ),
) -> None:
    """Verify dossier artifacts, hashes, and claim consistency."""

    try:
        verification = run_advisor_dossier_verification(
            AdvisorDossierVerificationConfig(
                dossier=dossier,
                out_dir=out,
                title=title,
            )
        )
    except Exception as exc:
        console.print(f"[red]Advisor dossier verification failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Locality Dossier Verification")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Overall status", str(verification["overall_status"]))
    for status, count in sorted(verification["status_counts"].items()):
        table.add_row(f"Checks {status}", str(count))
    console.print(table)
    console.print(f"Dossier verification: {out}")


@app.command("calibrate-mpc", hidden=True)
def calibrate_mpc_cmd(
    summary: list[Path] = typer.Option(
        ...,
        "--summary",
        help="Run summary.json or phase_fingerprints.json to calibrate from. Repeatable.",
    ),
    out: Path = typer.Option(..., "--out", help="Output calibration directory."),
    safe_temp_limit_c: float = typer.Option(
        57.0,
        "--safe-temp-limit-c",
        help="Safe action temperature limit for generated thermal-headroom MPC config.",
    ),
    debt_threshold_c: float = typer.Option(
        54.0,
        "--debt-threshold-c",
        help="Thermal debt threshold for generated thermal-headroom MPC config.",
    ),
    peak_margin_c: float = typer.Option(
        0.5,
        "--peak-margin-c",
        help="Safety margin added to measured phase peak rises.",
    ),
    min_action_temp_rise_c: float = typer.Option(
        0.1,
        "--min-action-temp-rise-c",
        help="Minimum calibrated action temperature rise.",
    ),
    max_action_temp_rise_c: Optional[float] = typer.Option(
        None,
        "--max-action-temp-rise-c",
        help="Optional cap for calibrated action temperature rise.",
    ),
    debt_soft_cap_c_s: float = typer.Option(
        5.0,
        "--debt-soft-cap-c-s",
        help="Thermal debt soft cap used by generated thermal-headroom MPC config.",
    ),
    soft_debt_guard_class: list[str] = typer.Option(
        ["prefill"],
        "--soft-debt-guard-class",
        help="Workload class guarded by soft debt. Repeatable; defaults to prefill.",
    ),
    soft_debt_guard_debt_source: str = typer.Option(
        "recent",
        "--soft-debt-guard-debt-source",
        help="Debt value used by soft guard in generated MPC config: total or recent.",
    ),
    unlock_prefill_mode: str = typer.Option(
        "all",
        "--unlock-prefill-mode",
        help="Which calibrated prefills bypass soft debt as decode-unlocking work: all or none.",
    ),
) -> None:
    """Generate a thermal-headroom MPC config from phase-fingerprint reports."""

    try:
        result = write_thermal_headroom_mpc_calibration(
            summary_paths=summary,
            out_dir=out,
            config=MpcCalibrationConfig(
                safe_temp_limit_c=safe_temp_limit_c,
                debt_threshold_c=debt_threshold_c,
                peak_margin_c=peak_margin_c,
                min_action_temp_rise_c=min_action_temp_rise_c,
                max_action_temp_rise_c=max_action_temp_rise_c,
                debt_soft_cap_c_s=debt_soft_cap_c_s,
                soft_debt_guard_classes=tuple(soft_debt_guard_class),
                soft_debt_guard_debt_source=soft_debt_guard_debt_source,
                unlock_prefill_mode=unlock_prefill_mode,
            ),
        )
    except Exception as exc:
        console.print(f"[red]MPC calibration failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    calibration = result["calibration"]
    console.print(
        "Calibrated thermal-headroom MPC from "
        f"[bold]{calibration['source_count']}[/bold] source(s), "
        f"{calibration['phase_count']} phase keys."
    )
    console.print(f"Config: {out / 'thermal_headroom_mpc_calibrated.yaml'}")


@app.command("replay-control", hidden=True)
def replay_control_cmd(
    db: Path = typer.Option(..., "--db", help="SQLite database path."),
    run_id: str = typer.Option("latest", "--run-id", help="Run id or 'latest'."),
    policy: str = typer.Option(
        "thermal-credit", "--policy", help="noop, reactive-threshold, or thermal-credit."
    ),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional policy YAML config."),
    out: Path = typer.Option(..., "--out", help="Output replay report directory."),
    temperature_offset_c: float = typer.Option(
        0.0,
        "--temperature-offset-c",
        help="Counterfactual offset added to recorded GPU temperatures during replay.",
    ),
) -> None:
    """Replay an observation-only control policy on recorded telemetry/events."""

    try:
        result = replay_control(
            db_path=db,
            run_id=run_id,
            policy_name=policy,
            config_path=config,
            out_dir=out,
            temperature_offset_c=temperature_offset_c,
        )
    except Exception as exc:
        console.print(f"[red]Replay failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Replay [bold]{result.policy_name}[/bold] on run [bold]{result.run_id}[/bold]: "
        f"{result.decision_count} decisions, {result.delayed_count} delayed."
    )
    console.print(f"Report: {result.out_dir}")


@app.command("policy-replay-lab")
def policy_replay_lab_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized gateway agent_trace.jsonl path, or a directory containing it.",
    ),
    out: Path = typer.Option(..., "--out", help="Output policy replay report directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in the trace."
        ),
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when a trace row has locality signal but no lease field.",
    ),
) -> None:
    """Replay sanitized agent gateway traces across offline routing policies."""

    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    try:
        report = run_policy_replay_lab(
            trace_path=trace,
            out_dir=out,
            workers=worker or (),
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]Policy replay failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Policy Replay Lab")
    table.add_column("Policy", no_wrap=True)
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Leases", justify="right")
    table.add_column("Tokens", justify="right")
    for policy in REPLAY_POLICIES:
        result = report.policies[policy]
        table.add_row(
            policy,
            str(result.session_worker_switch_count),
            str(result.worker_distribution_imbalance),
            str(result.locality_lease_reuse_count),
            str(result.estimated_locality_cache_value_tokens),
        )
    console.print(table)
    console.print(f"Recommendation: {report.recommendation['preferred_policy']}")
    console.print(str(report.recommendation["reason"]), soft_wrap=True)
    console.print(f"Report: {report.out_dir}")


@app.command("pause-resume-lab")
def pause_resume_lab_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized gateway agent_trace.jsonl path, or a directory containing it.",
    ),
    out: Path = typer.Option(..., "--out", help="Output pause/resume lab directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in the trace."
        ),
    ),
    pause_threshold_ms: int = typer.Option(
        DEFAULT_PAUSE_THRESHOLD_MS,
        "--pause-threshold-ms",
        help="Same-session gap treated as a pause/resume boundary.",
    ),
    compressed_gap_ms: int = typer.Option(
        DEFAULT_COMPRESSED_GAP_MS,
        "--compressed-gap-ms",
        help="Counterfactual same-session gap used for pause-compressed replay.",
    ),
    resume_max_projected_imbalance: int = typer.Option(
        DEFAULT_RESUME_MAX_PROJECTED_IMBALANCE,
        "--resume-max-projected-imbalance",
        help="Maximum projected worker-count imbalance allowed for resume-aware routing.",
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when a trace row has locality signal but no lease field.",
    ),
) -> None:
    """Compare real pause timing with compressed-pause replay."""

    if pause_threshold_ms < 0:
        console.print("[red]Invalid pause threshold:[/red] must be >= 0")
        raise typer.Exit(code=2)
    if compressed_gap_ms < 0:
        console.print("[red]Invalid compressed gap:[/red] must be >= 0")
        raise typer.Exit(code=2)
    if resume_max_projected_imbalance < 0:
        console.print("[red]Invalid resume imbalance:[/red] must be >= 0")
        raise typer.Exit(code=2)
    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    try:
        report = run_pause_resume_lab(
            trace_path=trace,
            out_dir=out,
            workers=worker or (),
            pause_threshold_ms=pause_threshold_ms,
            compressed_gap_ms=compressed_gap_ms,
            resume_max_projected_imbalance=resume_max_projected_imbalance,
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]Pause/resume lab failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Pause/Resume Evidence Lab")
    table.add_column("Variant", no_wrap=True)
    table.add_column("Policy", no_wrap=True)
    table.add_column("Resume warm", justify="right")
    table.add_column("Resume cold", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Switches", justify="right")
    for variant in TIMELINE_VARIANTS:
        for policy in PAUSE_RESUME_POLICIES:
            result = report.results[variant][policy]
            table.add_row(
                variant,
                policy,
                str(result.estimated_resume_warm_prefix_tokens),
                str(result.estimated_resume_cold_prefix_recompute_tokens),
                str(result.worker_distribution_imbalance),
                str(result.session_worker_switch_count),
            )
    console.print(table)
    console.print(f"Status: {report.recommendation['status']}")
    console.print(str(report.recommendation["why"]), soft_wrap=True)
    console.print(
        "Winners: "
        f"real={report.recommendation['real_pause_winner']}, "
        f"compressed={report.recommendation['compressed_pause_winner']}"
    )
    console.print(f"Report: {report.out_dir}")


@app.command("policy-sweep")
def policy_sweep_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized gateway agent_trace.jsonl path, or a directory containing it.",
    ),
    out: Path = typer.Option(..., "--out", help="Output policy sweep report directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in the trace."
        ),
    ),
    lease_ms: Optional[list[int]] = typer.Option(
        None,
        "--lease-ms",
        help=(
            "Agent locality lease duration candidate in milliseconds. Repeat to define "
            "the grid; defaults to Locality's built-in deterministic sweep."
        ),
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when loading rows before candidate overrides are applied.",
    ),
) -> None:
    """Sweep lease durations and discover the best bounded locality policy."""

    candidates = tuple(lease_ms or DEFAULT_POLICY_SWEEP_LEASE_MS)
    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in candidates):
        console.print("[red]Invalid lease candidate:[/red] --lease-ms values must be >= 0")
        raise typer.Exit(code=2)
    try:
        report = run_policy_sweep(
            trace_path=trace,
            out_dir=out,
            workers=worker or (),
            lease_ms_candidates=candidates,
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]Policy sweep failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Policy Sweep")
    table.add_column("Lease ms", justify="right")
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Leases", justify="right")
    table.add_column("Tokens", justify="right")
    for candidate in report.candidates:
        result = candidate.result
        table.add_row(
            str(candidate.lease_ms),
            str(result.session_worker_switch_count),
            str(result.worker_distribution_imbalance),
            str(result.locality_lease_reuse_count),
            str(result.estimated_locality_cache_value_tokens),
        )
    console.print(table)
    console.print(f"Discovered lease: {report.winner.lease_ms} ms")
    console.print(str(report.recommendation["reason"]), soft_wrap=True)
    console.print(f"Report: {report.out_dir}")


@app.command("policy-discovery-suite")
def policy_discovery_suite_cmd(
    trace_dir: Path = typer.Option(
        ...,
        "--trace-dir",
        help=(
            "Directory containing scenario subdirectories with agent_trace.jsonl files, "
            "or a single directory containing agent_trace.jsonl."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output policy discovery suite directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in each trace."
        ),
    ),
    lease_ms: Optional[list[int]] = typer.Option(
        None,
        "--lease-ms",
        help=(
            "Agent locality lease duration candidate in milliseconds. Repeat to define "
            "the grid; defaults to Locality's built-in deterministic sweep."
        ),
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when loading rows before candidate overrides are applied.",
    ),
) -> None:
    """Run a multi-scenario offline policy discovery suite."""

    candidates = tuple(lease_ms or DEFAULT_POLICY_SWEEP_LEASE_MS)
    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in candidates):
        console.print("[red]Invalid lease candidate:[/red] --lease-ms values must be >= 0")
        raise typer.Exit(code=2)
    try:
        report = run_policy_discovery_suite(
            trace_dir=trace_dir,
            out_dir=out,
            workers=worker or (),
            lease_ms_candidates=candidates,
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]Policy discovery suite failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Policy Discovery Suite")
    table.add_column("Scenario", no_wrap=True)
    table.add_column("Winner", no_wrap=True)
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Tokens", justify="right")
    for scenario in report.scenarios:
        winner = scenario.winner
        label = winner.policy if winner.lease_ms is None else f"{winner.policy}@{winner.lease_ms}ms"
        table.add_row(
            scenario.name,
            label,
            str(winner.result.session_worker_switch_count),
            str(winner.result.worker_distribution_imbalance),
            str(winner.result.estimated_locality_cache_value_tokens),
        )
    console.print(table)
    console.print(str(report.recommendation["headline"]), soft_wrap=True)
    console.print(f"Report: {report.out_dir}")


@app.command("autolocality-suite")
def autolocality_suite_cmd(
    trace_dir: Path = typer.Option(
        ...,
        "--trace-dir",
        help=(
            "Directory containing scenario subdirectories with agent_trace.jsonl files, "
            "or a single directory containing agent_trace.jsonl."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output AutoLocality suite directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in each trace."
        ),
    ),
    lease_ms: Optional[list[int]] = typer.Option(
        None,
        "--lease-ms",
        help=(
            "Agent locality lease duration candidate in milliseconds. Repeat to define "
            "the grid; defaults to Locality's built-in deterministic sweep."
        ),
    ),
    min_prefix_tokens: Optional[list[int]] = typer.Option(
        None,
        "--min-prefix-tokens",
        help=(
            "Minimum cacheable prefix-token candidate required to create/refresh a "
            "phase-locality lease. Repeat to define the grid."
        ),
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when loading rows before candidate overrides are applied.",
    ),
) -> None:
    """Run AutoLocality autotune across a scenario suite."""

    lease_candidates = tuple(lease_ms or DEFAULT_POLICY_SWEEP_LEASE_MS)
    prefix_candidates = tuple(min_prefix_tokens or DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS)
    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in lease_candidates):
        console.print("[red]Invalid lease candidate:[/red] --lease-ms values must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in prefix_candidates):
        console.print(
            "[red]Invalid prefix candidate:[/red] --min-prefix-tokens values must be >= 0"
        )
        raise typer.Exit(code=2)
    try:
        report = run_autolocality_suite(
            trace_dir=trace_dir,
            out_dir=out,
            workers=worker or (),
            lease_ms_candidates=lease_candidates,
            min_prefix_tokens_candidates=prefix_candidates,
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]AutoLocality suite failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="AutoLocality Suite")
    table.add_column("Scenario", no_wrap=True)
    table.add_column("Winner", no_wrap=True)
    table.add_column("Best baseline", no_wrap=True)
    table.add_column("Token delta", justify="right")
    table.add_column("Imbal delta", justify="right")
    for scenario in report.scenarios:
        best_policy = scenario.best_policy
        delta = best_policy["baseline_deltas"]["best_baseline"]
        table.add_row(
            scenario.name,
            str(best_policy["policy"]["label"]),
            str(best_policy["best_baseline"]["label"]),
            str(delta["estimated_locality_cache_value_tokens_delta"]),
            str(delta["worker_distribution_imbalance_delta"]),
        )
    console.print(table)
    console.print(str(report.recommendation["headline"]), soft_wrap=True)
    console.print(f"Report: {report.out_dir}")
    console.print(
        "AutoLocality suite artifacts: "
        f"{report.out_dir / 'suite_results.tsv'}, "
        f"{report.out_dir / 'failure_modes.md'}"
    )


@app.command("policy-validation-ledger")
def policy_validation_ledger_cmd(
    prediction: Path = typer.Option(
        ...,
        "--prediction",
        help=(
            "Policy replay, sweep, autotune, AutoLocality best-policy, or "
            "AutoLocality suite JSON report."
        ),
    ),
    validation: Path = typer.Option(
        ...,
        "--validation",
        help="Live or recorded policy comparison JSON with per-policy summaries.",
    ),
    out: Path = typer.Option(..., "--out", help="Output validation ledger directory."),
    scenario: Optional[str] = typer.Option(
        None,
        "--scenario",
        help="Scenario name to validate when --prediction is an AutoLocality suite report.",
    ),
) -> None:
    """Join replay prediction to live/recorded validation evidence."""

    try:
        ledger = run_policy_validation_ledger(
            prediction_path=prediction,
            validation_path=validation,
            out_dir=out,
            prediction_scenario=scenario,
        )
    except Exception as exc:
        console.print(f"[red]Policy validation ledger failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Policy Validation Ledger")
    table.add_column("Policy", no_wrap=True)
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Prefix hit", justify="right")
    table.add_column("Warm TTFT", justify="right")
    for observation in ledger.observations:
        label = (
            observation.policy
            if observation.lease_ms is None
            else f"{observation.policy}@{observation.lease_ms}ms"
        )
        table.add_row(
            label,
            str(observation.session_worker_switch_count)
            if observation.session_worker_switch_count is not None
            else "n/a",
            str(observation.worker_distribution_imbalance)
            if observation.worker_distribution_imbalance is not None
            else "n/a",
            f"{observation.locality_hit_ratio:.3f}"
            if observation.locality_hit_ratio is not None
            else "n/a",
            f"{observation.warm_ttft_p50_ms:.3f}"
            if observation.warm_ttft_p50_ms is not None
            else "n/a",
        )
    console.print(table)
    console.print(f"Verdict: {ledger.verdict}")
    console.print(ledger.reason, soft_wrap=True)
    console.print(f"Report: {ledger.out_dir}")


@app.command("policy-autotune")
def policy_autotune_cmd(
    trace: Path = typer.Option(
        ...,
        "--trace",
        help="Sanitized gateway agent trace path, or a directory containing agent_trace.jsonl.",
    ),
    out: Path = typer.Option(..., "--out", help="Output policy autotune report directory."),
    worker: Optional[list[str]] = typer.Option(
        None,
        "--worker",
        help=(
            "Repeatable worker id for replay. When omitted, workers are inferred from "
            "sanitized upstream/worker ids in the trace."
        ),
    ),
    lease_ms: Optional[list[int]] = typer.Option(
        None,
        "--lease-ms",
        help=(
            "Agent locality lease duration candidate in milliseconds. Repeat to define "
            "the grid; defaults to Locality's built-in deterministic sweep."
        ),
    ),
    min_prefix_tokens: Optional[list[int]] = typer.Option(
        None,
        "--min-prefix-tokens",
        help=(
            "Minimum cacheable prefix-token candidate required to create/refresh a "
            "phase-locality lease. Repeat to define the grid."
        ),
    ),
    default_lease_ms: int = typer.Option(
        DEFAULT_AGENT_LOCALITY_LEASE_MS,
        "--default-lease-ms",
        help="Lease duration to use when loading rows before candidate overrides are applied.",
    ),
) -> None:
    """Autotune phase-locality lease parameters from sanitized traces."""

    lease_candidates = tuple(lease_ms or DEFAULT_POLICY_SWEEP_LEASE_MS)
    prefix_candidates = tuple(min_prefix_tokens or DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS)
    if default_lease_ms < 0:
        console.print("[red]Invalid lease duration:[/red] --default-lease-ms must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in lease_candidates):
        console.print("[red]Invalid lease candidate:[/red] --lease-ms values must be >= 0")
        raise typer.Exit(code=2)
    if any(candidate < 0 for candidate in prefix_candidates):
        console.print(
            "[red]Invalid prefix candidate:[/red] --min-prefix-tokens values must be >= 0"
        )
        raise typer.Exit(code=2)
    try:
        report = run_policy_autotune(
            trace_path=trace,
            out_dir=out,
            workers=worker or (),
            lease_ms_candidates=lease_candidates,
            min_prefix_tokens_candidates=prefix_candidates,
            default_lease_ms=default_lease_ms,
        )
    except Exception as exc:
        console.print(f"[red]Policy autotune failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Policy Autotune")
    table.add_column("Candidate", no_wrap=True)
    table.add_column("Tokens", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Switches", justify="right")
    table.add_column("Retention", justify="right")
    for candidate in sorted(
        report.candidates,
        key=lambda item: (
            -item.result.estimated_locality_cache_value_tokens,
            item.result.worker_distribution_imbalance,
            item.result.session_worker_switch_count,
            item.lease_ms if item.lease_ms is not None else 0,
            -(item.min_prefix_tokens or 0),
        ),
    )[:8]:
        label = (
            candidate.policy_name
            if candidate.policy_name != "phase-locality-lease"
            else f"{candidate.policy_name}@{candidate.lease_ms}ms/{candidate.min_prefix_tokens}"
        )
        table.add_row(
            label,
            str(candidate.result.estimated_locality_cache_value_tokens),
            str(candidate.result.worker_distribution_imbalance),
            str(candidate.result.session_worker_switch_count),
            f"{candidate.locality_retention_ratio:.3f}"
            if candidate.locality_retention_ratio is not None
            else "n/a",
        )
    console.print(table)
    winner = report.winner
    best_policy = autolocality_best_policy_to_dict(report)
    best_baseline = best_policy["best_baseline"]
    best_baseline_delta = best_policy["baseline_deltas"]["best_baseline"]
    winner_label = (
        winner.policy_name
        if winner.policy_name != "phase-locality-lease"
        else f"{winner.policy_name}@{winner.lease_ms}ms/min_prefix={winner.min_prefix_tokens}"
    )
    console.print(f"Recommended policy: {winner_label}")
    console.print(
        "Best baseline: "
        f"{best_baseline['label']} "
        f"(winner locality-token delta "
        f"{best_baseline_delta['estimated_locality_cache_value_tokens_delta']:+d}, "
        f"imbalance delta "
        f"{best_baseline_delta['worker_distribution_imbalance_delta']:+d})"
    )
    console.print(str(report.recommendation["reason"]), soft_wrap=True)
    console.print(f"Report: {report.out_dir}")
    console.print(
        "AutoLocality artifacts: "
        f"{report.out_dir / 'results.tsv'}, "
        f"{report.out_dir / 'progress.json'}, "
        f"{report.out_dir / 'best_policy.json'}, "
        f"{report.out_dir / 'pause_resume_lab'}"
    )


@app.command("agent-locality-proof")
def agent_locality_proof_cmd(
    evidence: Path = typer.Option(
        ...,
        "--evidence",
        help=(
            "Modal agent-locality lease evidence zip, directory, or "
            "agent_locality_lease_comparison_summary.json path."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output proof report directory."),
    run_url: Optional[str] = typer.Option(
        None,
        "--run-url",
        help="Optional Modal run URL to include in the proof artifact.",
    ),
) -> None:
    """Package skewed agent locality lease evidence into a concise proof report."""

    try:
        proof = run_agent_locality_skewed_proof(
            evidence_path=evidence,
            out_dir=out,
            run_url=run_url,
        )
    except Exception as exc:
        console.print(f"[red]Agent locality proof failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Agent Locality Skewed Proof")
    table.add_column("Policy", no_wrap=True)
    table.add_column("Split", justify="right")
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("p95 latency", justify="right")
    table.add_column("Duration", justify="right")
    for observation in proof.observations:
        split = " / ".join(
            str(count) for _, count in sorted(observation.upstream_counts.items())
        )
        table.add_row(
            observation.policy,
            split,
            str(observation.session_worker_switch_count),
            str(observation.worker_request_imbalance),
            f"{observation.latency_p95_ms:.3f} ms",
            f"{observation.duration_sec:.3f} s",
        )
    console.print(table)
    console.print(f"Recommendation: {proof.recommendation['policy_label']}")
    console.print(str(proof.recommendation["why"]), soft_wrap=True)
    console.print(f"Report: {proof.out_dir}")


@app.command("agent-locality-repeat-summary")
def agent_locality_repeat_summary_cmd(
    evidence: list[Path] = typer.Option(
        ...,
        "--evidence",
        "-e",
        help=(
            "Modal agent-locality lease evidence zip, directory, or "
            "agent_locality_lease_comparison_summary.json path. Repeat for each run."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output repeat summary directory."),
    expect_negative_control: bool = typer.Option(
        False,
        "--expect-negative-control",
        help=(
            "Treat the inputs as a no/weak-locality holdout and exit nonzero if "
            "the lease is promoted or reusable prefix locality is present."
        ),
    ),
) -> None:
    """Aggregate repeated skewed agent-locality evidence packets."""

    try:
        summary = run_agent_locality_repeat_summary(
            evidence_paths=evidence,
            out_dir=out,
            expected_control=(
                "negative-control" if expect_negative_control else "auto"
            ),
        )
    except Exception as exc:
        console.print(f"[red]Agent locality repeat summary failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Agent Locality Repeat Summary")
    table.add_column("Run", justify="right")
    table.add_column("p95 rank", justify="right")
    table.add_column("Duration rank", justify="right")
    table.add_column("Lease p95", justify="right")
    table.add_column("vs affinity", justify="right")
    table.add_column("vs RR", justify="right")
    table.add_column("Switches", justify="right")
    for run in summary.runs:
        lease = run.policies["agent-locality-lease"]
        table.add_row(
            str(run.index),
            str(run.lease_p95_rank),
            str(run.lease_duration_rank),
            f"{lease.latency_p95_ms:.3f} ms",
            _cli_delta_pct(run.lease_vs_session_affinity["latency_p95_ms"]["delta_pct"]),
            _cli_delta_pct(run.lease_vs_round_robin["latency_p95_ms"]["delta_pct"]),
            str(lease.session_worker_switch_count),
        )
    console.print(table)
    console.print(f"Status: {summary.recommendation['status']}")
    console.print(str(summary.recommendation["why"]), soft_wrap=True)
    console.print(
        "Win counts: "
        f"p95 best {summary.win_counts['lease_p95_best_count']}/{summary.run_count}, "
        f"duration best {summary.win_counts['lease_duration_best_count']}/"
        f"{summary.run_count}"
    )
    console.print(
        "Control: "
        f"{summary.control_assessment['status']} "
        f"({summary.control_assessment['expectation']})"
    )
    console.print(f"Report: {summary.out_dir}")
    if summary.control_assessment["status"] == "fail":
        raise typer.Exit(code=2)


@app.command("agent-locality-compare")
def agent_locality_compare_cmd(
    summary: list[str] = typer.Option(
        ...,
        "--summary",
        help=(
            "Single-policy summary path as path or policy=path. Repeat for "
            "round-robin, session-affinity, and agent-locality-lease."
        ),
    ),
    out: Path = typer.Option(..., "--out", help="Output comparison report directory."),
) -> None:
    """Compare single-policy agent-locality probe summaries."""

    try:
        comparison = run_agent_locality_probe_comparison(
            summary_specs=summary,
            out_dir=out,
        )
    except Exception as exc:
        console.print(f"[red]Agent locality comparison failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Agent Locality Probe Comparison")
    table.add_column("Policy", no_wrap=True)
    table.add_column("Split", justify="right")
    table.add_column("Switches", justify="right")
    table.add_column("Imbal", justify="right")
    table.add_column("Prefix hit", justify="right")
    table.add_column("p95 TTFT", justify="right")
    table.add_column("p95 latency", justify="right")
    table.add_column("Duration", justify="right")
    for observation in comparison.observations:
        split = " / ".join(
            str(count) for _, count in sorted(observation.upstream_counts.items())
        )
        table.add_row(
            observation.policy,
            split,
            str(observation.session_worker_switch_count),
            str(observation.worker_request_imbalance),
            f"{observation.expected_worker_prefix_hit_ratio * 100:.1f}%",
            f"{observation.ttft_p95_ms:.3f} ms",
            f"{observation.latency_p95_ms:.3f} ms",
            f"{observation.duration_sec:.3f} s",
        )
    console.print(table)
    console.print(
        f"Recommendation: {comparison.recommendation['status']} "
        f"/ {comparison.recommendation['policy']}"
    )
    console.print(str(comparison.recommendation["why"]), soft_wrap=True)
    console.print(f"Report: {comparison.out_dir}")


@app.command("compare-runs", hidden=True)
def compare_runs_cmd(
    run: list[str] = typer.Option(
        ...,
        "--run",
        help="Run summary as label=path/to/summary.json. Repeat for each run.",
    ),
    out: Path = typer.Option(..., "--out", help="Output comparison directory."),
    reference_label: Optional[str] = typer.Option(
        None,
        "--reference-label",
        help="Optional label to use for aggregate delta columns, such as reactive60.",
    ),
) -> None:
    """Compare analyzed runs using throughput, latency, debt, and energy estimates."""

    try:
        rows = compare_summaries(summary_specs=run, out_dir=out, reference_label=reference_label)
    except Exception as exc:
        console.print(f"[red]Comparison failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Run Comparison")
    table.add_column("Run")
    table.add_column("Jobs/sec", justify="right")
    table.add_column("Max C", justify="right")
    table.add_column("Debt C*s", justify="right")
    for row in rows:
        table.add_row(
            row["label"],
            f"{row['jobs_per_sec']:.3f}",
            f"{row['max_temp_c']:.3f}",
            f"{row['thermal_debt_c_s']:.3f}",
        )
    console.print(table)
    console.print(f"Report: {out}")


@app.command("summarize-comparisons", hidden=True)
def summarize_comparisons_cmd(
    comparison: list[Path] = typer.Option(
        ...,
        "--comparison",
        help="Comparison report directory or comparison.json path. Repeat for each report.",
    ),
    out: Path = typer.Option(..., "--out", help="Output robustness summary directory."),
    matched_threshold_c: float = typer.Option(
        2.0,
        "--matched-threshold-c",
        help="First-start temperature match threshold to summarize.",
    ),
    post_warmup_threshold_c: float = typer.Option(
        2.0,
        "--post-warmup-threshold-c",
        help="Post-warmup temperature match threshold to summarize.",
    ),
) -> None:
    """Summarize robustness across existing comparison reports."""

    try:
        result = summarize_comparisons(
            comparison_paths=comparison,
            out_dir=out,
            matched_threshold_c=matched_threshold_c,
            post_warmup_threshold_c=post_warmup_threshold_c,
        )
    except Exception as exc:
        console.print(f"[red]Robustness summary failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Comparison Robustness")
    table.add_column("Policy")
    table.add_column("Reports", justify="right")
    table.add_column("Paired N", justify="right")
    table.add_column("Mean jobs %", justify="right")
    table.add_column("Req/s %", justify="right")
    table.add_column("p95 req %", justify="right")
    table.add_column("Worst jobs %", justify="right")
    table.add_column("Wins", justify="right")
    table.add_column("Pareto clean", justify="right")
    for row in result["summary"]:
        mean_jobs = row["paired_jobs_per_sec_delta_pct_weighted_mean"]
        mean_requests = row.get("llm_requests_per_sec_delta_pct_weighted_mean")
        p95_requests = row.get("llm_request_p95_latency_delta_pct_weighted_mean")
        worst_jobs = row["worst_paired_jobs_per_sec_delta_pct"]
        table.add_row(
            row["label"],
            str(row["report_count"]),
            str(row["paired_n"]),
            f"{mean_jobs:.3f}" if mean_jobs is not None else "n/a",
            f"{mean_requests:.3f}" if mean_requests is not None else "n/a",
            f"{p95_requests:.3f}" if p95_requests is not None else "n/a",
            f"{worst_jobs:.3f}" if worst_jobs is not None else "n/a",
            f"{row['paired_win_count']}/{row['paired_n']}",
            str(row["pareto_clean_report_count"]),
        )
    console.print(table)
    console.print(f"Report: {out}")


@workload_app.command("synthetic")
def workload_synthetic_cmd(
    db: Path = typer.Option(..., "--db", help="SQLite database path."),
    run_name: str = typer.Option("synthetic", "--run-name", help="Human-readable run name."),
    duration_sec: float = typer.Option(
        10.0, "--duration-sec", help="Workload duration in seconds."
    ),
    mode: str = typer.Option(
        "idle", "--mode", help="matmul, memory, sawtooth, mixed, stochastic, trace, or idle."
    ),
    matrix_size: int = typer.Option(
        2048, "--matrix-size", help="Square matrix size for hot modes."
    ),
    precision: str = typer.Option("fp16", "--precision", help="fp32, fp16, or bf16."),
    duty_cycle: float = typer.Option(
        1.0, "--duty-cycle", help="Active fraction for sustained hot modes."
    ),
    hot_sec: float = typer.Option(5.0, "--hot-sec", help="Sawtooth hot phase length."),
    cool_sec: float = typer.Option(5.0, "--cool-sec", help="Sawtooth cool phase length."),
    cycles: Optional[int] = typer.Option(None, "--cycles", help="Sawtooth cycle count."),
    shuffle_phases: bool = typer.Option(
        False, "--shuffle-phases", help="Shuffle mixed hot phase order per cycle."
    ),
    phase_seed: Optional[int] = typer.Option(
        None, "--phase-seed", help="Seed for shuffled mixed phases."
    ),
    stochastic_seed: Optional[int] = typer.Option(
        None, "--stochastic-seed", help="Seed for stochastic mode."
    ),
    stochastic_matmul_probability: float = typer.Option(
        0.5,
        "--stochastic-matmul-probability",
        help="Probability that a stochastic hot phase is matmul.",
    ),
    stochastic_idle_probability: float = typer.Option(
        0.2,
        "--stochastic-idle-probability",
        help="Probability of an idle gap before a stochastic hot phase.",
    ),
    stochastic_min_hot_sec: float = typer.Option(
        2.0,
        "--stochastic-min-hot-sec",
        help="Minimum stochastic hot phase length.",
    ),
    stochastic_max_hot_sec: float = typer.Option(
        8.0,
        "--stochastic-max-hot-sec",
        help="Maximum stochastic hot phase length.",
    ),
    stochastic_min_idle_sec: float = typer.Option(
        0.0,
        "--stochastic-min-idle-sec",
        help="Minimum stochastic idle gap length.",
    ),
    stochastic_max_idle_sec: float = typer.Option(
        2.0,
        "--stochastic-max-idle-sec",
        help="Maximum stochastic idle gap length.",
    ),
    stochastic_min_matrix_size: Optional[int] = typer.Option(
        None,
        "--stochastic-min-matrix-size",
        help="Minimum stochastic matrix size.",
    ),
    stochastic_max_matrix_size: Optional[int] = typer.Option(
        None,
        "--stochastic-max-matrix-size",
        help="Maximum stochastic matrix size.",
    ),
) -> None:
    """Run a synthetic workload and log workload events."""

    config = SyntheticWorkloadConfig(
        mode=mode,  # type: ignore[arg-type]
        duration_sec=duration_sec,
        matrix_size=matrix_size,
        precision=precision,  # type: ignore[arg-type]
        duty_cycle=duty_cycle,
        hot_sec=hot_sec,
        cool_sec=cool_sec,
        cycles=cycles,
        shuffle_phases=shuffle_phases,
        phase_seed=phase_seed,
        stochastic_seed=stochastic_seed,
        stochastic_matmul_probability=stochastic_matmul_probability,
        stochastic_idle_probability=stochastic_idle_probability,
        stochastic_min_hot_sec=stochastic_min_hot_sec,
        stochastic_max_hot_sec=stochastic_max_hot_sec,
        stochastic_min_idle_sec=stochastic_min_idle_sec,
        stochastic_max_idle_sec=stochastic_max_idle_sec,
        stochastic_min_matrix_size=stochastic_min_matrix_size,
        stochastic_max_matrix_size=stochastic_max_matrix_size,
        workload_name=run_name,
    )

    try:
        with connect(db) as conn:
            initialize_schema(conn)
            run_id = create_run(
                conn,
                run_name=run_name,
                config={"command": "workload synthetic", **asdict(config)},
            )
        result = run_synthetic_workload(db_path=db, run_id=run_id, config=config)
        with connect(db) as conn:
            finalize_run(conn, run_id)
    except Exception as exc:
        console.print(f"[red]Synthetic workload failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Logged synthetic workload run [bold]{run_id}[/bold]: "
        f"{result.iterations} iterations in {result.duration_sec:.2f}s"
    )


@experiment_app.command("synthetic")
def experiment_synthetic_cmd(
    config: Path = typer.Option(..., "--config", help="Synthetic experiment YAML config."),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite database path."),
    run_name: Optional[str] = typer.Option(None, "--run-name", help="Override run name."),
    out: Optional[Path] = typer.Option(None, "--out", help="Override report directory."),
) -> None:
    """Run telemetry collection and a synthetic workload together."""

    try:
        experiment_config = load_synthetic_experiment_config(config)
        updates: dict[str, object] = {}
        if db is not None:
            updates["output_db"] = db
        if run_name is not None:
            updates["experiment_name"] = run_name
        if updates:
            experiment_config = experiment_config.model_copy(update=updates)
        if out is not None:
            experiment_config.analysis.out_dir = out
        result = run_synthetic_experiment(experiment_config)
    except Exception as exc:
        console.print(f"[red]Synthetic experiment failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Synthetic experiment [bold]{result.run_id}[/bold] complete: "
        f"{result.gpu_sample_count} GPU samples, "
        f"{result.workload_iterations} workload iterations."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


@experiment_app.command("controlled-synthetic")
def experiment_controlled_synthetic_cmd(
    config: Path = typer.Option(..., "--config", help="Synthetic experiment YAML config."),
    policy: str = typer.Option(
        "thermal-credit", "--policy", help="reactive-threshold or thermal-credit."
    ),
    policy_config: Optional[Path] = typer.Option(
        None, "--policy-config", help="Optional policy YAML config."
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite database path."),
    run_name: Optional[str] = typer.Option(None, "--run-name", help="Override run name."),
    out: Optional[Path] = typer.Option(None, "--out", help="Override report directory."),
) -> None:
    """Run a synthetic workload with live observation-only admission delays."""

    try:
        experiment_config = load_synthetic_experiment_config(config)
        updates: dict[str, object] = {}
        if db is not None:
            updates["output_db"] = db
        if run_name is not None:
            updates["experiment_name"] = run_name
        if updates:
            experiment_config = experiment_config.model_copy(update=updates)
        if out is not None:
            experiment_config.analysis.out_dir = out
        result = run_controlled_synthetic_experiment(
            config=experiment_config,
            policy_name=policy,
            policy_config_path=policy_config,
        )
    except Exception as exc:
        console.print(f"[red]Controlled synthetic experiment failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    stats = result.controller_stats
    console.print(
        f"Controlled synthetic experiment [bold]{result.run_id}[/bold] complete: "
        f"{result.workload_iterations} jobs, {stats.delayed_count}/{stats.decision_count} delayed, "
        f"{stats.total_delay_ms} ms total delay."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


@experiment_app.command("external")
def experiment_external_cmd(
    command: str = typer.Option(
        ..., "--command", help="External command to run as one workload job."
    ),
    db: Path = typer.Option(Path("runs/external.sqlite"), "--db", help="SQLite database path."),
    run_name: str = typer.Option("external", "--run-name", help="Human-readable run name."),
    workload_class: str = typer.Option(
        "external", "--workload-class", help="Workload class tag for events."
    ),
    provider: str = typer.Option("auto", "--provider", help="Telemetry provider."),
    interval_sec: float = typer.Option(
        1.0, "--interval-sec", help="Telemetry interval in seconds."
    ),
    timeout_sec: Optional[float] = typer.Option(
        None, "--timeout-sec", help="Optional command timeout."
    ),
    repeat_count: int = typer.Option(1, "--repeat-count", help="Number of external jobs to run."),
    cooldown_sec: float = typer.Option(
        0.0, "--cooldown-sec", help="Cooldown seconds between jobs."
    ),
    out: Path = typer.Option(Path("reports/external"), "--out", help="Output report directory."),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
) -> None:
    """Run telemetry collection around an external workload command."""

    try:
        command_args = shlex.split(command, posix=False)
        result = run_external_experiment(
            ExternalExperimentConfig(
                command=command_args,
                run_name=run_name,
                output_db=db,
                out_dir=out,
                workload_class=workload_class,
                provider=provider,
                interval_sec=interval_sec,
                timeout_sec=timeout_sec,
                repeat_count=repeat_count,
                cooldown_sec=cooldown_sec,
                debt_threshold_c=debt_threshold_c,
            )
        )
    except Exception as exc:
        console.print(f"[red]External experiment failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"External experiment [bold]{result.run_id}[/bold] complete: "
        f"{result.gpu_sample_count} GPU samples, "
        f"{result.workload.successful_count}/{result.workload.job_count} jobs succeeded, "
        f"return code {result.workload.returncode}."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


@experiment_app.command("controlled-external")
def experiment_controlled_external_cmd(
    command: str = typer.Option(
        ..., "--command", help="External command to run for each workload job."
    ),
    policy: str = typer.Option(
        "thermal-credit", "--policy", help="reactive-threshold or thermal-credit."
    ),
    policy_config: Optional[Path] = typer.Option(
        None, "--policy-config", help="Optional policy YAML config."
    ),
    db: Path = typer.Option(
        Path("runs/controlled_external.sqlite"), "--db", help="SQLite database path."
    ),
    run_name: str = typer.Option(
        "controlled_external", "--run-name", help="Human-readable run name."
    ),
    workload_class: str = typer.Option(
        "external", "--workload-class", help="Workload class tag for events."
    ),
    provider: str = typer.Option("auto", "--provider", help="Telemetry provider."),
    interval_sec: float = typer.Option(
        1.0, "--interval-sec", help="Telemetry interval in seconds."
    ),
    timeout_sec: Optional[float] = typer.Option(
        None, "--timeout-sec", help="Optional command timeout."
    ),
    repeat_count: int = typer.Option(1, "--repeat-count", help="Number of external jobs to run."),
    cooldown_sec: float = typer.Option(
        0.0, "--cooldown-sec", help="Cooldown seconds between jobs."
    ),
    out: Path = typer.Option(
        Path("reports/controlled_external"), "--out", help="Output report directory."
    ),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
    max_temp_abort_c: Optional[float] = typer.Option(
        None,
        "--max-temp-abort-c",
        help="Abort before the next external job if primary GPU temperature is at or above this C.",
    ),
    start_temp_target_c: float = typer.Option(
        0.0,
        "--start-temp-target-c",
        help="In-process GPU start temperature target before the first controlled job; disabled at 0.",
    ),
    start_temp_tolerance_c: float = typer.Option(
        1.0,
        "--start-temp-tolerance-c",
        help="Allowed +/- C band for the in-process start temperature gate.",
    ),
    start_temp_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-warmup-command",
        help="Command to pulse when the GPU is colder than the start temperature band.",
    ),
    start_temp_fine_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-fine-warmup-command",
        help="Shorter command to pulse when the GPU is near the start temperature band.",
    ),
    start_temp_fine_warmup_within_c: float = typer.Option(
        4.0,
        "--start-temp-fine-warmup-within-c",
        help="Use the fine warmup command when below the band by no more than this many C.",
    ),
    start_temp_poll_sec: float = typer.Option(
        2.0,
        "--start-temp-poll-sec",
        help="Seconds to wait between start temperature checks.",
    ),
    start_temp_overshoot_poll_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-overshoot-poll-sec",
        help="Seconds to wait after sampling above the start temperature band.",
    ),
    start_temp_stable_samples: int = typer.Option(
        1,
        "--start-temp-stable-samples",
        help="Consecutive in-band samples required before starting controlled work.",
    ),
    start_temp_hold_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-hold-warmup-command",
        help="Command to pulse between in-band stable samples to hold the start band.",
    ),
    start_temp_hold_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-hold-warmup-sec-per-c",
        help="Use {duration_sec} hold pulses scaled by C below the top of the band.",
    ),
    start_temp_hold_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-hold-warmup-min-sec",
        help="Minimum start hold pulse duration.",
    ),
    start_temp_hold_warmup_max_sec: float = typer.Option(
        0.20,
        "--start-temp-hold-warmup-max-sec",
        help="Maximum start hold pulse duration.",
    ),
    start_temp_adaptive_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-adaptive-warmup-sec-per-c",
        help="Use {duration_sec} warmup command pulses scaled by C below the start band.",
    ),
    start_temp_adaptive_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-adaptive-warmup-min-sec",
        help="Minimum adaptive start warmup pulse duration.",
    ),
    start_temp_adaptive_warmup_max_sec: float = typer.Option(
        1.0,
        "--start-temp-adaptive-warmup-max-sec",
        help="Maximum adaptive start warmup pulse duration.",
    ),
    start_temp_max_cycles: int = typer.Option(
        90,
        "--start-temp-max-cycles",
        help="Maximum start temperature gate checks before failing.",
    ),
    start_temp_warmup_timeout_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-warmup-timeout-sec",
        help="Optional timeout for each start temperature warmup command.",
    ),
) -> None:
    """Run a repeated external workload with live observation-only admission delays."""

    try:
        command_args = shlex.split(command, posix=False)
        result = run_controlled_external_experiment(
            config=ControlledExternalExperimentConfig(
                command=command_args,
                run_name=run_name,
                output_db=db,
                out_dir=out,
                workload_class=workload_class,
                provider=provider,
                interval_sec=interval_sec,
                timeout_sec=timeout_sec,
                repeat_count=repeat_count,
                cooldown_sec=cooldown_sec,
                debt_threshold_c=debt_threshold_c,
                max_temperature_abort=_build_max_temperature_abort(max_temp_abort_c),
                start_temperature_gate=_build_start_temperature_gate(
                    target_temp_c=start_temp_target_c,
                    tolerance_c=start_temp_tolerance_c,
                    warmup_command=start_temp_warmup_command,
                    fine_warmup_command=start_temp_fine_warmup_command,
                    fine_warmup_within_c=start_temp_fine_warmup_within_c,
                    poll_sec=start_temp_poll_sec,
                    overshoot_poll_sec=start_temp_overshoot_poll_sec,
                    stable_samples=start_temp_stable_samples,
                    hold_warmup_command=start_temp_hold_warmup_command,
                    hold_warmup_sec_per_c=start_temp_hold_warmup_sec_per_c,
                    hold_warmup_min_sec=start_temp_hold_warmup_min_sec,
                    hold_warmup_max_sec=start_temp_hold_warmup_max_sec,
                    adaptive_warmup_sec_per_c=(start_temp_adaptive_warmup_sec_per_c),
                    adaptive_warmup_min_sec=start_temp_adaptive_warmup_min_sec,
                    adaptive_warmup_max_sec=start_temp_adaptive_warmup_max_sec,
                    max_cycles=start_temp_max_cycles,
                    warmup_timeout_sec=start_temp_warmup_timeout_sec,
                ),
            ),
            policy_name=policy,
            policy_config_path=policy_config,
            progress_callback=console.print,
        )
    except Exception as exc:
        console.print(f"[red]Controlled external experiment failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    stats = result.controller_stats
    console.print(
        f"Controlled external experiment [bold]{result.run_id}[/bold] complete: "
        f"{result.workload.successful_count}/{result.workload.job_count} jobs succeeded, "
        f"{stats.delayed_count}/{stats.decision_count} delayed, "
        f"{stats.total_delay_ms} ms total delay."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


@experiment_app.command("controlled-external-plan")
def experiment_controlled_external_plan_cmd(
    plan: Path = typer.Option(..., "--plan", help="YAML plan with per-job external commands."),
    policy: str = typer.Option(
        "thermal-credit", "--policy", help="reactive-threshold or thermal-credit."
    ),
    policy_config: Optional[Path] = typer.Option(
        None, "--policy-config", help="Optional policy YAML config."
    ),
    db: Path = typer.Option(
        Path("runs/controlled_external_plan.sqlite"), "--db", help="SQLite database path."
    ),
    run_name: str = typer.Option(
        "controlled_external_plan", "--run-name", help="Human-readable run name."
    ),
    workload_class: str = typer.Option(
        "external-plan", "--workload-class", help="Run-level workload class tag."
    ),
    provider: str = typer.Option("auto", "--provider", help="Telemetry provider."),
    interval_sec: float = typer.Option(
        1.0, "--interval-sec", help="Telemetry interval in seconds."
    ),
    timeout_sec: Optional[float] = typer.Option(
        None, "--timeout-sec", help="Optional per-job command timeout."
    ),
    repeat_count: int = typer.Option(
        1, "--repeat-count", help="Number of times to repeat the plan."
    ),
    cooldown_sec: float = typer.Option(
        0.0, "--cooldown-sec", help="Cooldown seconds between planned jobs."
    ),
    out: Path = typer.Option(
        Path("reports/controlled_external_plan"), "--out", help="Output report directory."
    ),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
    max_temp_abort_c: Optional[float] = typer.Option(
        None,
        "--max-temp-abort-c",
        help="Abort before the next planned job if primary GPU temperature is at or above this C.",
    ),
    start_temp_target_c: float = typer.Option(
        0.0,
        "--start-temp-target-c",
        help="In-process GPU start temperature target before the first controlled job; disabled at 0.",
    ),
    start_temp_tolerance_c: float = typer.Option(
        1.0,
        "--start-temp-tolerance-c",
        help="Allowed +/- C band for the in-process start temperature gate.",
    ),
    start_temp_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-warmup-command",
        help="Command to pulse when the GPU is colder than the start temperature band.",
    ),
    start_temp_fine_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-fine-warmup-command",
        help="Shorter command to pulse when the GPU is near the start temperature band.",
    ),
    start_temp_fine_warmup_within_c: float = typer.Option(
        4.0,
        "--start-temp-fine-warmup-within-c",
        help="Use the fine warmup command when below the band by no more than this many C.",
    ),
    start_temp_poll_sec: float = typer.Option(
        2.0,
        "--start-temp-poll-sec",
        help="Seconds to wait between start temperature checks.",
    ),
    start_temp_overshoot_poll_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-overshoot-poll-sec",
        help="Seconds to wait after sampling above the start temperature band.",
    ),
    start_temp_stable_samples: int = typer.Option(
        1,
        "--start-temp-stable-samples",
        help="Consecutive in-band samples required before starting controlled work.",
    ),
    start_temp_hold_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-hold-warmup-command",
        help="Command to pulse between in-band stable samples to hold the start band.",
    ),
    start_temp_hold_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-hold-warmup-sec-per-c",
        help="Use {duration_sec} hold pulses scaled by C below the top of the band.",
    ),
    start_temp_hold_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-hold-warmup-min-sec",
        help="Minimum start hold pulse duration.",
    ),
    start_temp_hold_warmup_max_sec: float = typer.Option(
        0.20,
        "--start-temp-hold-warmup-max-sec",
        help="Maximum start hold pulse duration.",
    ),
    start_temp_adaptive_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-adaptive-warmup-sec-per-c",
        help="Use {duration_sec} warmup command pulses scaled by C below the start band.",
    ),
    start_temp_adaptive_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-adaptive-warmup-min-sec",
        help="Minimum adaptive start warmup pulse duration.",
    ),
    start_temp_adaptive_warmup_max_sec: float = typer.Option(
        1.0,
        "--start-temp-adaptive-warmup-max-sec",
        help="Maximum adaptive start warmup pulse duration.",
    ),
    start_temp_max_cycles: int = typer.Option(
        90,
        "--start-temp-max-cycles",
        help="Maximum start temperature gate checks before failing.",
    ),
    start_temp_warmup_timeout_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-warmup-timeout-sec",
        help="Optional timeout for each start temperature warmup command.",
    ),
) -> None:
    """Run a planned sequence of external jobs with live admission delays."""

    try:
        jobs = _load_external_job_plan(plan)
        result = run_controlled_external_experiment(
            config=ControlledExternalExperimentConfig(
                command=[],
                jobs=jobs,
                run_name=run_name,
                output_db=db,
                out_dir=out,
                workload_class=workload_class,
                provider=provider,
                interval_sec=interval_sec,
                timeout_sec=timeout_sec,
                repeat_count=repeat_count,
                cooldown_sec=cooldown_sec,
                debt_threshold_c=debt_threshold_c,
                max_temperature_abort=_build_max_temperature_abort(max_temp_abort_c),
                start_temperature_gate=_build_start_temperature_gate(
                    target_temp_c=start_temp_target_c,
                    tolerance_c=start_temp_tolerance_c,
                    warmup_command=start_temp_warmup_command,
                    fine_warmup_command=start_temp_fine_warmup_command,
                    fine_warmup_within_c=start_temp_fine_warmup_within_c,
                    poll_sec=start_temp_poll_sec,
                    overshoot_poll_sec=start_temp_overshoot_poll_sec,
                    stable_samples=start_temp_stable_samples,
                    hold_warmup_command=start_temp_hold_warmup_command,
                    hold_warmup_sec_per_c=start_temp_hold_warmup_sec_per_c,
                    hold_warmup_min_sec=start_temp_hold_warmup_min_sec,
                    hold_warmup_max_sec=start_temp_hold_warmup_max_sec,
                    adaptive_warmup_sec_per_c=(start_temp_adaptive_warmup_sec_per_c),
                    adaptive_warmup_min_sec=start_temp_adaptive_warmup_min_sec,
                    adaptive_warmup_max_sec=start_temp_adaptive_warmup_max_sec,
                    max_cycles=start_temp_max_cycles,
                    warmup_timeout_sec=start_temp_warmup_timeout_sec,
                ),
            ),
            policy_name=policy,
            policy_config_path=policy_config,
            progress_callback=console.print,
        )
    except Exception as exc:
        console.print(f"[red]Controlled external plan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    stats = result.controller_stats
    console.print(
        f"Controlled external plan [bold]{result.run_id}[/bold] complete: "
        f"{result.workload.successful_count}/{result.workload.job_count} jobs succeeded, "
        f"{stats.delayed_count}/{stats.decision_count} delayed, "
        f"{stats.total_delay_ms} ms total delay."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


@experiment_app.command("generate-external-serving-plan")
def experiment_generate_external_serving_plan_cmd(
    template: Path = typer.Option(
        Path("configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm_chunked_mlp.yaml"),
        "--template",
        help="External-serving template YAML to expand.",
    ),
    out: Path = typer.Option(
        Path("configs/external_serving_plan.generated.yaml"),
        "--out",
        help="Generated external-serving plan YAML.",
    ),
    request_count: int = typer.Option(
        12,
        "--request-count",
        help="Number of requests to generate.",
    ),
    arrival_mode: str = typer.Option(
        "fixed",
        "--arrival-mode",
        help="Arrival mode: burst, fixed, or poisson.",
    ),
    interarrival_sec: float = typer.Option(
        0.5,
        "--interarrival-sec",
        help="Seconds between requests for fixed arrival mode.",
    ),
    arrival_rate_rps: Optional[float] = typer.Option(
        None,
        "--arrival-rate-rps",
        help="Mean request arrival rate for poisson mode.",
    ),
    arrival_start_sec: float = typer.Option(
        0.0,
        "--arrival-start-sec",
        help="First possible request arrival time.",
    ),
    jitter_sec: float = typer.Option(
        0.0,
        "--jitter-sec",
        help="Uniform +/- jitter added to generated arrivals.",
    ),
    seed: int = typer.Option(0, "--seed", help="Deterministic generation seed."),
    template_mode: str = typer.Option(
        "round-robin",
        "--template-mode",
        help="Template request selection mode: round-robin or random.",
    ),
    request_id_prefix: str = typer.Option(
        "req",
        "--request-id-prefix",
        help="Prefix for generated request IDs.",
    ),
) -> None:
    """Generate a larger request-arrival external-serving plan from a template."""

    try:
        template_payload = load_yaml(template)
        generator_config = ExternalServingPlanGeneratorConfig(
            request_count=request_count,
            arrival_mode=_parse_external_serving_arrival_mode(arrival_mode),
            interarrival_sec=interarrival_sec,
            arrival_rate_rps=arrival_rate_rps,
            arrival_start_sec=arrival_start_sec,
            jitter_sec=jitter_sec,
            seed=seed,
            template_mode=_parse_external_serving_template_mode(template_mode),
            request_id_prefix=request_id_prefix,
        )
        plan = generate_external_serving_plan_payload(
            template_payload,
            generator_config,
        )
        summary = external_serving_plan_summary(plan)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        summary_path = out.with_suffix(".summary.json")
        summary_path.write_text(
            json.dumps(
                {
                    "plan": str(out),
                    "template": str(template),
                    "generator": plan["generated_from"],
                    "summary": summary,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        console.print(f"[red]Generate external serving plan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Generated External Serving Plan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Plan", str(out))
    table.add_row("Summary", str(summary_path))
    table.add_row("Requests", str(summary["request_count"]))
    table.add_row("Prefill phases", str(summary["prefill_phase_count"]))
    table.add_row("Decode phases", str(summary["decode_phase_count"]))
    table.add_row("Arrival max s", str(summary["arrival_max_sec"]))
    console.print(table)


@experiment_app.command("controlled-external-serving")
def experiment_controlled_external_serving_cmd(
    plan: Path = typer.Option(..., "--plan", help="YAML request/phase serving plan."),
    policy: str = typer.Option(
        "thermal-credit",
        "--policy",
        help="reactive-threshold, thermal-credit, or thermal-headroom-mpc.",
    ),
    policy_config: Optional[Path] = typer.Option(
        None, "--policy-config", help="Optional policy YAML config."
    ),
    scheduler: str = typer.Option(
        "phase-aware",
        "--scheduler",
        help="fifo, decode-first, phase-aware, or decode-window.",
    ),
    decode_window_prefill_wait_sec: float = typer.Option(
        1.0,
        "--decode-window-prefill-wait-sec",
        help="Seconds a ready prefill may wait before decode-window prioritizes it.",
    ),
    work_conserving_admission: bool = typer.Option(
        False,
        "--work-conserving-admission",
        help=(
            "When every ready phase is delayed by the admission policy, admit one "
            "ready phase instead of sleeping."
        ),
    ),
    work_conserving_admission_mode: str = typer.Option(
        "any-delay",
        "--work-conserving-admission-mode",
        help="Fallback mode: any-delay or soft-delay.",
    ),
    db: Path = typer.Option(
        Path("runs/controlled_external_serving.sqlite"), "--db", help="SQLite database path."
    ),
    run_name: str = typer.Option(
        "controlled_external_serving", "--run-name", help="Human-readable run name."
    ),
    provider: str = typer.Option("auto", "--provider", help="Telemetry provider."),
    interval_sec: float = typer.Option(
        1.0, "--interval-sec", help="Telemetry interval in seconds."
    ),
    timeout_sec: Optional[float] = typer.Option(
        None, "--timeout-sec", help="Optional per-phase command timeout."
    ),
    cooldown_sec: float = typer.Option(
        0.0, "--cooldown-sec", help="Cooldown seconds between selected phases."
    ),
    out: Path = typer.Option(
        Path("reports/controlled_external_serving"), "--out", help="Output report directory."
    ),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
    max_temp_abort_c: Optional[float] = typer.Option(
        None,
        "--max-temp-abort-c",
        help="Abort before the next serving phase if primary GPU temperature is at or above this C.",
    ),
    start_temp_target_c: float = typer.Option(
        0.0,
        "--start-temp-target-c",
        help="In-process GPU start temperature target before the first controlled job; disabled at 0.",
    ),
    start_temp_tolerance_c: float = typer.Option(
        1.0,
        "--start-temp-tolerance-c",
        help="Allowed +/- C band for the in-process start temperature gate.",
    ),
    start_temp_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-warmup-command",
        help="Command to pulse when the GPU is colder than the start temperature band.",
    ),
    start_temp_fine_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-fine-warmup-command",
        help="Shorter command to pulse when the GPU is near the start temperature band.",
    ),
    start_temp_fine_warmup_within_c: float = typer.Option(
        4.0,
        "--start-temp-fine-warmup-within-c",
        help="Use the fine warmup command when below the band by no more than this many C.",
    ),
    start_temp_poll_sec: float = typer.Option(
        2.0,
        "--start-temp-poll-sec",
        help="Seconds to wait between start temperature checks.",
    ),
    start_temp_overshoot_poll_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-overshoot-poll-sec",
        help="Seconds to wait after sampling above the start temperature band.",
    ),
    start_temp_stable_samples: int = typer.Option(
        1,
        "--start-temp-stable-samples",
        help="Consecutive in-band samples required before starting controlled work.",
    ),
    start_temp_hold_warmup_command: Optional[str] = typer.Option(
        None,
        "--start-temp-hold-warmup-command",
        help="Command to pulse between in-band stable samples to hold the start band.",
    ),
    start_temp_hold_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-hold-warmup-sec-per-c",
        help="Use {duration_sec} hold pulses scaled by C below the top of the band.",
    ),
    start_temp_hold_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-hold-warmup-min-sec",
        help="Minimum start hold pulse duration.",
    ),
    start_temp_hold_warmup_max_sec: float = typer.Option(
        0.20,
        "--start-temp-hold-warmup-max-sec",
        help="Maximum start hold pulse duration.",
    ),
    start_temp_adaptive_warmup_sec_per_c: Optional[float] = typer.Option(
        None,
        "--start-temp-adaptive-warmup-sec-per-c",
        help="Use {duration_sec} warmup command pulses scaled by C below the start band.",
    ),
    start_temp_adaptive_warmup_min_sec: float = typer.Option(
        0.02,
        "--start-temp-adaptive-warmup-min-sec",
        help="Minimum adaptive start warmup pulse duration.",
    ),
    start_temp_adaptive_warmup_max_sec: float = typer.Option(
        1.0,
        "--start-temp-adaptive-warmup-max-sec",
        help="Maximum adaptive start warmup pulse duration.",
    ),
    start_temp_max_cycles: int = typer.Option(
        90,
        "--start-temp-max-cycles",
        help="Maximum start temperature gate checks before failing.",
    ),
    start_temp_warmup_timeout_sec: Optional[float] = typer.Option(
        None,
        "--start-temp-warmup-timeout-sec",
        help="Optional timeout for each start temperature warmup command.",
    ),
) -> None:
    """Run a request-aware external LLM-style serving loop with live admission control."""

    try:
        serving = _load_external_serving_plan(plan)
        serving = replace(
            serving,
            scheduler=_parse_external_serving_scheduler(scheduler),
            decode_window_prefill_wait_sec=decode_window_prefill_wait_sec,
            work_conserving_admission=work_conserving_admission,
            work_conserving_admission_mode=_parse_work_conserving_admission_mode(
                work_conserving_admission_mode
            ),
            timeout_sec=timeout_sec,
            cooldown_sec=cooldown_sec,
        )
        result = run_controlled_external_serving_experiment(
            config=ControlledExternalServingExperimentConfig(
                serving=serving,
                run_name=run_name,
                output_db=db,
                out_dir=out,
                provider=provider,
                interval_sec=interval_sec,
                debt_threshold_c=debt_threshold_c,
                max_temperature_abort=_build_max_temperature_abort(max_temp_abort_c),
                start_temperature_gate=_build_start_temperature_gate(
                    target_temp_c=start_temp_target_c,
                    tolerance_c=start_temp_tolerance_c,
                    warmup_command=start_temp_warmup_command,
                    fine_warmup_command=start_temp_fine_warmup_command,
                    fine_warmup_within_c=start_temp_fine_warmup_within_c,
                    poll_sec=start_temp_poll_sec,
                    overshoot_poll_sec=start_temp_overshoot_poll_sec,
                    stable_samples=start_temp_stable_samples,
                    hold_warmup_command=start_temp_hold_warmup_command,
                    hold_warmup_sec_per_c=start_temp_hold_warmup_sec_per_c,
                    hold_warmup_min_sec=start_temp_hold_warmup_min_sec,
                    hold_warmup_max_sec=start_temp_hold_warmup_max_sec,
                    adaptive_warmup_sec_per_c=(start_temp_adaptive_warmup_sec_per_c),
                    adaptive_warmup_min_sec=start_temp_adaptive_warmup_min_sec,
                    adaptive_warmup_max_sec=start_temp_adaptive_warmup_max_sec,
                    max_cycles=start_temp_max_cycles,
                    warmup_timeout_sec=start_temp_warmup_timeout_sec,
                ),
            ),
            policy_name=policy,
            policy_config_path=policy_config,
            progress_callback=console.print,
        )
    except Exception as exc:
        console.print(f"[red]Controlled external serving failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    stats = result.controller_stats
    console.print(
        f"Controlled external serving [bold]{result.run_id}[/bold] complete: "
        f"{result.workload.completed_request_count}/{result.workload.request_count} requests, "
        f"{result.workload.successful_count}/{result.workload.job_count} jobs succeeded, "
        f"{stats.delayed_count}/{stats.decision_count} delayed decisions, "
        f"{result.workload.scheduler_delay_ms_slept} ms actual scheduler delay, "
        f"{result.workload.scheduler_work_conserving_admit_count} work-conserving admits."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


def _stable44_runner_script() -> Path:
    repo_candidate = (
        Path(__file__).resolve().parents[2] / "scripts" / "run_stable44_chunked_matrix.py"
    )
    if repo_candidate.exists():
        return repo_candidate
    cwd_candidate = Path.cwd() / "scripts" / "run_stable44_chunked_matrix.py"
    if cwd_candidate.exists():
        return cwd_candidate
    raise FileNotFoundError("scripts/run_stable44_chunked_matrix.py was not found")


def _build_stable44_chunked_matrix_command(
    *,
    tag: str,
    python_exe: Optional[str],
    plan: Path,
    run_root: Path,
    report_root: Path,
    start_temp_target_c: float,
    start_temp_tolerance_c: float,
    start_temp_stable_samples: int,
    start_temp_max_cycles: int,
    outer_timeout_sec: float,
    per_phase_timeout_sec: float,
    max_temp_abort_c: float,
    debt_threshold_c: float,
    interval_sec: float,
    decode_window_prefill_wait_sec: float,
    shuffle: bool,
    seed: int,
    dry_run: bool,
    skip_runs: bool,
    stop_on_failure: bool,
    include_latency_guard: bool,
    include_balanced_guard: bool,
    include_soft_guard: bool,
    include_work_conserving_guard: bool,
    include_safe_work_conserving_guard: bool,
    only_leg: list[str] | None,
) -> list[str]:
    script = _stable44_runner_script()
    command = [
        sys.executable,
        str(script),
        "--tag",
        tag,
        "--plan",
        str(plan),
        "--run-root",
        str(run_root),
        "--report-root",
        str(report_root),
        "--start-temp-target-c",
        str(start_temp_target_c),
        "--start-temp-tolerance-c",
        str(start_temp_tolerance_c),
        "--start-temp-stable-samples",
        str(start_temp_stable_samples),
        "--start-temp-max-cycles",
        str(start_temp_max_cycles),
        "--outer-timeout-sec",
        str(outer_timeout_sec),
        "--per-phase-timeout-sec",
        str(per_phase_timeout_sec),
        "--max-temp-abort-c",
        str(max_temp_abort_c),
        "--debt-threshold-c",
        str(debt_threshold_c),
        "--interval-sec",
        str(interval_sec),
        "--decode-window-prefill-wait-sec",
        str(decode_window_prefill_wait_sec),
        "--seed",
        str(seed),
    ]
    if python_exe is not None:
        command.extend(["--python", python_exe])
    if shuffle:
        command.append("--shuffle")
    if dry_run:
        command.append("--dry-run")
    if skip_runs:
        command.append("--skip-runs")
    if stop_on_failure:
        command.append("--stop-on-failure")
    if include_latency_guard:
        command.append("--include-latency-guard")
    if include_balanced_guard:
        command.append("--include-balanced-guard")
    if include_soft_guard:
        command.append("--include-soft-guard")
    if include_work_conserving_guard:
        command.append("--include-work-conserving-guard")
    if include_safe_work_conserving_guard:
        command.append("--include-safe-work-conserving-guard")
    for leg_label in only_leg or []:
        command.extend(["--only-leg", leg_label])
    return command


def _format_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def _build_summarize_comparisons_command(
    *,
    comparisons: list[Path],
    out: Path,
    matched_threshold_c: float,
    post_warmup_threshold_c: float,
) -> list[str]:
    command = [sys.executable, "-m", "locality.cli", "summarize-comparisons"]
    for comparison in comparisons:
        command.extend(["--comparison", str(comparison)])
    command.extend(
        [
            "--out",
            str(out),
            "--matched-threshold-c",
            str(matched_threshold_c),
            "--post-warmup-threshold-c",
            str(post_warmup_threshold_c),
        ]
    )
    return command


@experiment_app.command("stable44-chunked-matrix")
def experiment_stable44_chunked_matrix_cmd(
    tag: str = typer.Option(..., "--tag", help="Unique run/report prefix."),
    python_exe: Optional[str] = typer.Option(
        None,
        "--python",
        help="Python executable used by the child controlled-serving legs.",
    ),
    plan: Path = typer.Option(
        Path("configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm_chunked_mlp.yaml"),
        "--plan",
        help="External-serving plan for the four-leg matrix.",
    ),
    run_root: Path = typer.Option(Path("runs"), "--run-root", help="Run DB root."),
    report_root: Path = typer.Option(Path("reports"), "--report-root", help="Report root."),
    start_temp_target_c: float = typer.Option(44.0, "--start-temp-target-c"),
    start_temp_tolerance_c: float = typer.Option(1.0, "--start-temp-tolerance-c"),
    start_temp_stable_samples: int = typer.Option(2, "--start-temp-stable-samples"),
    start_temp_max_cycles: int = typer.Option(240, "--start-temp-max-cycles"),
    outer_timeout_sec: float = typer.Option(300.0, "--outer-timeout-sec"),
    per_phase_timeout_sec: float = typer.Option(20.0, "--per-phase-timeout-sec"),
    max_temp_abort_c: float = typer.Option(62.0, "--max-temp-abort-c"),
    debt_threshold_c: float = typer.Option(54.0, "--debt-threshold-c"),
    interval_sec: float = typer.Option(0.1, "--interval-sec"),
    decode_window_prefill_wait_sec: float = typer.Option(
        1.0,
        "--decode-window-prefill-wait-sec",
    ),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle leg order."),
    seed: int = typer.Option(0, "--seed", help="Shuffle seed."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print child commands only."),
    skip_runs: bool = typer.Option(
        False,
        "--skip-runs",
        help="Skip leg execution and compare existing leg summaries.",
    ),
    stop_on_failure: bool = typer.Option(
        False,
        "--stop-on-failure",
        help="Abort immediately if a leg fails.",
    ),
    include_latency_guard: bool = typer.Option(
        False,
        "--include-latency-guard",
        help="Append the request-age SLO urgency MPC leg to the matrix.",
    ),
    include_balanced_guard: bool = typer.Option(
        False,
        "--include-balanced-guard",
        help="Append the debt-aware request-age SLO urgency MPC leg to the matrix.",
    ),
    include_soft_guard: bool = typer.Option(
        False,
        "--include-soft-guard",
        help="Append the tapered request-age SLO urgency MPC leg to the matrix.",
    ),
    include_work_conserving_guard: bool = typer.Option(
        False,
        "--include-work-conserving-guard",
        help="Append the latency guard with work-conserving all-delayed fallback.",
    ),
    include_safe_work_conserving_guard: bool = typer.Option(
        False,
        "--include-safe-work-conserving-guard",
        help="Append the latency guard with soft-delay-only work-conserving fallback.",
    ),
    only_leg: list[str] | None = typer.Option(
        None,
        "--only-leg",
        help=(
            "Run only the named stable44 leg. Repeat to select a focused subset, "
            "for example FIFO plus reactive."
        ),
    ),
) -> None:
    """Run the stable44 local external-serving protocol."""

    command = _build_stable44_chunked_matrix_command(
        tag=tag,
        python_exe=python_exe,
        plan=plan,
        run_root=run_root,
        report_root=report_root,
        start_temp_target_c=start_temp_target_c,
        start_temp_tolerance_c=start_temp_tolerance_c,
        start_temp_stable_samples=start_temp_stable_samples,
        start_temp_max_cycles=start_temp_max_cycles,
        outer_timeout_sec=outer_timeout_sec,
        per_phase_timeout_sec=per_phase_timeout_sec,
        max_temp_abort_c=max_temp_abort_c,
        debt_threshold_c=debt_threshold_c,
        interval_sec=interval_sec,
        decode_window_prefill_wait_sec=decode_window_prefill_wait_sec,
        shuffle=shuffle,
        seed=seed,
        dry_run=dry_run,
        skip_runs=skip_runs,
        stop_on_failure=stop_on_failure,
        include_latency_guard=include_latency_guard,
        include_balanced_guard=include_balanced_guard,
        include_soft_guard=include_soft_guard,
        include_work_conserving_guard=include_work_conserving_guard,
        include_safe_work_conserving_guard=include_safe_work_conserving_guard,
        only_leg=only_leg,
    )

    try:
        completed: subprocess.CompletedProcess[Any]
        if dry_run:
            completed = subprocess.run(
                command,
                check=False,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        else:
            completed = subprocess.run(command, check=False)
    except Exception as exc:
        console.print(f"[red]Stable44 chunked matrix failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    if dry_run and completed.stdout:
        console.print(completed.stdout.rstrip())
    if completed.returncode != 0:
        raise typer.Exit(code=completed.returncode)
    console.print(
        f"Stable44 chunked matrix {'dry run' if dry_run else 'run'} complete: "
        f"{report_root / f'{tag}_comparison'}",
        soft_wrap=True,
    )


@experiment_app.command("stable44-chunked-repeats")
def experiment_stable44_chunked_repeats_cmd(
    tag: str = typer.Option(..., "--tag", help="Prefix for repeat tags and output."),
    repeat_count: int = typer.Option(3, "--repeat-count", help="Number of repeats to run."),
    seed_start: int = typer.Option(41, "--seed-start", help="Seed for repeat 1."),
    seed_stride: int = typer.Option(1, "--seed-stride", help="Seed increment per repeat."),
    python_exe: Optional[str] = typer.Option(
        None,
        "--python",
        help="Python executable used by the child controlled-serving legs.",
    ),
    plan: Path = typer.Option(
        Path("configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm_chunked_mlp.yaml"),
        "--plan",
        help="External-serving plan for each repeat.",
    ),
    run_root: Path = typer.Option(Path("runs"), "--run-root", help="Run DB root."),
    report_root: Path = typer.Option(Path("reports"), "--report-root", help="Report root."),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Output robustness directory. Defaults to <report-root>/<tag>_robustness.",
    ),
    start_temp_target_c: float = typer.Option(44.0, "--start-temp-target-c"),
    start_temp_tolerance_c: float = typer.Option(1.0, "--start-temp-tolerance-c"),
    start_temp_stable_samples: int = typer.Option(2, "--start-temp-stable-samples"),
    start_temp_max_cycles: int = typer.Option(240, "--start-temp-max-cycles"),
    outer_timeout_sec: float = typer.Option(300.0, "--outer-timeout-sec"),
    per_phase_timeout_sec: float = typer.Option(20.0, "--per-phase-timeout-sec"),
    max_temp_abort_c: float = typer.Option(62.0, "--max-temp-abort-c"),
    debt_threshold_c: float = typer.Option(54.0, "--debt-threshold-c"),
    interval_sec: float = typer.Option(0.1, "--interval-sec"),
    decode_window_prefill_wait_sec: float = typer.Option(
        1.0,
        "--decode-window-prefill-wait-sec",
    ),
    matched_threshold_c: float = typer.Option(2.0, "--matched-threshold-c"),
    post_warmup_threshold_c: float = typer.Option(2.0, "--post-warmup-threshold-c"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle leg order in each repeat."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print repeat commands only."),
    skip_runs: bool = typer.Option(
        False,
        "--skip-runs",
        help="Skip child leg execution and compare existing repeat summaries.",
    ),
    stop_on_failure: bool = typer.Option(
        False,
        "--stop-on-failure",
        help="Abort the repeat sweep on the first failed child command.",
    ),
    include_latency_guard: bool = typer.Option(False, "--include-latency-guard"),
    include_balanced_guard: bool = typer.Option(False, "--include-balanced-guard"),
    include_soft_guard: bool = typer.Option(False, "--include-soft-guard"),
    include_work_conserving_guard: bool = typer.Option(False, "--include-work-conserving-guard"),
    include_safe_work_conserving_guard: bool = typer.Option(
        False,
        "--include-safe-work-conserving-guard",
    ),
    only_leg: list[str] | None = typer.Option(
        None,
        "--only-leg",
        help=(
            "Stable44 leg label to include. Repeat for a focused policy pair. "
            "Defaults to chunked_fifo_noop and chunked_reactive54_fifo."
        ),
    ),
) -> None:
    """Run repeated stable44 comparisons and aggregate robustness."""

    if repeat_count < 1:
        console.print("[red]--repeat-count must be at least 1[/red]")
        raise typer.Exit(code=1)
    selected_legs = only_leg or ["chunked_fifo_noop", "chunked_reactive54_fifo"]
    out_dir = out or (report_root / f"{tag}_robustness")
    repeats: list[dict[str, Any]] = []
    commands: list[list[str]] = []
    expected_comparisons: list[Path] = []
    for index in range(1, repeat_count + 1):
        repeat_tag = f"{tag}_rep{index:02d}"
        seed = seed_start + ((index - 1) * seed_stride)
        comparison_dir = report_root / f"{repeat_tag}_comparison"
        command = _build_stable44_chunked_matrix_command(
            tag=repeat_tag,
            python_exe=python_exe,
            plan=plan,
            run_root=run_root,
            report_root=report_root,
            start_temp_target_c=start_temp_target_c,
            start_temp_tolerance_c=start_temp_tolerance_c,
            start_temp_stable_samples=start_temp_stable_samples,
            start_temp_max_cycles=start_temp_max_cycles,
            outer_timeout_sec=outer_timeout_sec,
            per_phase_timeout_sec=per_phase_timeout_sec,
            max_temp_abort_c=max_temp_abort_c,
            debt_threshold_c=debt_threshold_c,
            interval_sec=interval_sec,
            decode_window_prefill_wait_sec=decode_window_prefill_wait_sec,
            shuffle=shuffle,
            seed=seed,
            dry_run=False,
            skip_runs=skip_runs,
            stop_on_failure=stop_on_failure,
            include_latency_guard=include_latency_guard,
            include_balanced_guard=include_balanced_guard,
            include_soft_guard=include_soft_guard,
            include_work_conserving_guard=include_work_conserving_guard,
            include_safe_work_conserving_guard=include_safe_work_conserving_guard,
            only_leg=selected_legs,
        )
        commands.append(command)
        expected_comparisons.append(comparison_dir)
        repeats.append(
            {
                "index": index,
                "tag": repeat_tag,
                "seed": seed,
                "comparison_dir": str(comparison_dir),
                "command": _format_command(command),
                "status": "planned",
            }
        )

    robustness_command = _build_summarize_comparisons_command(
        comparisons=expected_comparisons,
        out=out_dir,
        matched_threshold_c=matched_threshold_c,
        post_warmup_threshold_c=post_warmup_threshold_c,
    )
    if dry_run:
        for command in commands:
            console.print(_format_command(command))
        console.print(_format_command(robustness_command))
        console.print(
            f"Stable44 chunked repeats dry run complete: {out_dir}",
            soft_wrap=True,
        )
        return

    completed_comparisons: list[Path] = []
    for repeat, command, comparison_dir in zip(
        repeats,
        commands,
        expected_comparisons,
        strict=True,
    ):
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            repeat["status"] = "failed"
            repeat["returncode"] = completed.returncode
            if stop_on_failure:
                break
            continue
        comparison_json = comparison_dir / "comparison.json"
        if comparison_json.exists():
            repeat["status"] = "completed"
            completed_comparisons.append(comparison_dir)
        else:
            repeat["status"] = "missing-comparison"

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tag": tag,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "repeat_count": repeat_count,
        "completed_count": len(completed_comparisons),
        "seed_start": seed_start,
        "seed_stride": seed_stride,
        "plan": str(plan),
        "run_root": str(run_root),
        "report_root": str(report_root),
        "out_dir": str(out_dir),
        "only_leg": selected_legs,
        "repeats": repeats,
    }
    (out_dir / "stable44_repeats_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if not completed_comparisons:
        console.print("[red]No repeat comparisons completed; robustness not written.[/red]")
        raise typer.Exit(code=1)

    robustness = summarize_comparisons(
        comparison_paths=completed_comparisons,
        out_dir=out_dir,
        matched_threshold_c=matched_threshold_c,
        post_warmup_threshold_c=post_warmup_threshold_c,
    )
    table = Table(title="Stable44 Repeat Robustness")
    table.add_column("Policy")
    table.add_column("Reports", justify="right")
    table.add_column("Req/s %", justify="right")
    table.add_column("p95 req %", justify="right")
    table.add_column("Debt C*s", justify="right")
    for row in robustness.get("summary", [])[:5]:
        table.add_row(
            str(row.get("label")),
            str(row.get("report_count")),
            f"{float(row.get('llm_requests_per_sec_delta_pct_mean') or 0.0):.3f}",
            f"{float(row.get('llm_request_p95_latency_delta_pct_weighted_mean') or 0.0):.3f}",
            f"{float(row.get('thermal_debt_delta_c_s_weighted_mean') or 0.0):.3f}",
        )
    console.print(table)
    console.print(f"Stable44 repeats complete: {out_dir}")


@experiment_app.command("llm-serving-sim")
def experiment_llm_serving_sim_cmd(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional LLM serving simulation YAML config.",
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="Override SQLite database path."),
    run_name: Optional[str] = typer.Option(None, "--run-name", help="Override run name."),
    out: Optional[Path] = typer.Option(None, "--out", help="Override report directory."),
    policy: Optional[list[str]] = typer.Option(
        None,
        "--policy",
        help="Policy to run: fifo, reactive-threshold, or thermal-credit. Repeat to sweep.",
    ),
) -> None:
    """Run a deterministic LLM-style serving simulation with thermal policies."""

    try:
        experiment_config = load_llm_serving_experiment_config(config)
        updates: dict[str, object] = {}
        if db is not None:
            updates["output_db"] = db
        if run_name is not None:
            updates["experiment_name"] = run_name
        if out is not None:
            updates["out_dir"] = out
        if policy:
            updates["policies"] = policy
        if updates:
            experiment_config = experiment_config.model_copy(update=updates)
            experiment_config = LlmServingExperimentConfig.model_validate(
                experiment_config.model_dump()
            )
        result = run_llm_serving_experiment(experiment_config)
    except Exception as exc:
        console.print(f"[red]LLM serving simulation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="LLM Serving Simulation")
    table.add_column("Policy")
    table.add_column("Goodput req/s", justify="right")
    table.add_column("p95 ms", justify="right")
    table.add_column("Max C", justify="right")
    table.add_column("Debt C*s", justify="right")
    for policy_result in result.policy_results:
        summary = policy_result.summary
        table.add_row(
            policy_result.policy_name,
            f"{summary['goodput_requests_per_sec']:.3f}",
            f"{summary['latency_ms']['p95'] or 0.0:.3f}",
            f"{summary['thermal']['max_temp_c'] or 0.0:.3f}",
            f"{summary['thermal']['thermal_debt_c_s']:.3f}",
        )
    console.print(table)
    console.print(
        "Hypothesis result: "
        f"[bold]{result.comparison['hypothesis_result']['verdict']}[/bold] "
        f"({result.comparison['hypothesis_result']['reason']})"
    )
    console.print(f"Report: {result.out_dir}")


@experiment_app.command("llm-serving-matrix")
def experiment_llm_serving_matrix_cmd(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional LLM serving matrix YAML config.",
    ),
    out: Optional[Path] = typer.Option(None, "--out", help="Override report directory."),
    policy: Optional[list[str]] = typer.Option(
        None,
        "--policy",
        help=(
            "Policy to run: fifo, slo-fifo, cheapest-phase-first, temp-aware, "
            "reactive-threshold, or thermal-credit. Repeat to sweep."
        ),
    ),
) -> None:
    """Run a multi-seed/load LLM-serving robustness matrix."""

    try:
        matrix_config = load_llm_serving_matrix_config(config)
        updates: dict[str, object] = {}
        if out is not None:
            updates["out_dir"] = out
        if policy:
            updates["policies"] = policy
        if updates:
            matrix_config = matrix_config.model_copy(update=updates)
            matrix_config = LlmServingMatrixConfig.model_validate(matrix_config.model_dump())
        result = run_llm_serving_matrix(matrix_config)
    except Exception as exc:
        console.print(f"[red]LLM serving matrix failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    overall = result.summary["overall"]
    table = Table(title="LLM Serving Matrix")
    table.add_column("Policy")
    table.add_column("N", justify="right")
    table.add_column("Goodput mean", justify="right")
    table.add_column("Debt mean", justify="right")
    table.add_column("p95 mean", justify="right")
    for row in result.summary["aggregate"]:
        table.add_row(
            row["policy_name"],
            str(row["n"]),
            f"{row['goodput_requests_per_sec_mean'] or 0.0:.3f}",
            f"{row['thermal_debt_c_s_mean'] or 0.0:.3f}",
            f"{row['p95_latency_ms_mean'] or 0.0:.3f}",
        )
    console.print(table)
    console.print(f"Matrix verdict: [bold]{overall['verdict']}[/bold] ({overall['reason']})")
    console.print(
        f"Scenarios: {result.scenario_count}, policy runs: {result.run_count}. "
        f"Report: {result.out_dir}"
    )


@experiment_app.command("webgl")
def experiment_webgl_cmd(
    db: Path = typer.Option(Path("runs/webgl.sqlite"), "--db", help="SQLite database path."),
    run_name: str = typer.Option("webgl_stress", "--run-name", help="Human-readable run name."),
    duration_sec: float = typer.Option(30.0, "--duration-sec", help="Stress duration in seconds."),
    instances: int = typer.Option(1, "--instances", help="Number of browser windows to launch."),
    cycles: int = typer.Option(1, "--cycles", help="Number of hot WebGL jobs to run."),
    cool_sec: float = typer.Option(0.0, "--cool-sec", help="Cool-down seconds between cycles."),
    provider: str = typer.Option("auto", "--provider", help="Telemetry provider."),
    interval_sec: float = typer.Option(
        1.0, "--interval-sec", help="Telemetry interval in seconds."
    ),
    browser_path: Optional[Path] = typer.Option(
        None, "--browser-path", help="Optional Edge/Chrome path."
    ),
    out: Path = typer.Option(Path("reports/webgl"), "--out", help="Output report directory."),
    debt_threshold_c: float = typer.Option(
        75.0, "--debt-threshold-c", help="Thermal debt threshold."
    ),
) -> None:
    """Run a browser WebGL stress experiment with synchronized telemetry."""

    try:
        result = run_webgl_experiment(
            WebglExperimentConfig(
                run_name=run_name,
                output_db=db,
                out_dir=out,
                duration_sec=duration_sec,
                instances=instances,
                cycles=cycles,
                cool_sec=cool_sec,
                provider=provider,
                interval_sec=interval_sec,
                browser_path=browser_path,
                debt_threshold_c=debt_threshold_c,
            )
        )
    except Exception as exc:
        console.print(f"[red]WebGL experiment failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"WebGL experiment [bold]{result.run_id}[/bold] complete: "
        f"{result.gpu_sample_count} GPU samples across {result.workload_runs} workload runs."
    )
    if result.collection_error:
        console.print(f"[yellow]Telemetry collection warning:[/yellow] {result.collection_error}")
    console.print(f"Report: {result.report_dir}")


if __name__ == "__main__":
    app()
