from __future__ import annotations

import json
import zipfile
from pathlib import Path

import yaml
from typer.testing import CliRunner

from locality import cli as cli_module
from locality.cli import app
from locality.policy_pack import write_policy_pack_manifest


def test_public_cli_help_stays_on_policy_pack_loop() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0, result.output
    for command in (
        "demo",
        "scan",
        "report",
        "trace-check",
        "policy-pack",
        "policy-pack-check",
        "policy-pack-archive",
        "gateway",
        "agent-gateway",
        "connect",
        "connect-poll",
        "connect-poll-check",
        "connect-sidecar-plan",
        "connect-sidecar-plan-check",
        "connect-sidecar-run-check",
        "connect-sidecar-run-archive",
        "connect-sidecar-run-archive-check",
        "connect-sidecar",
        "connect-sidecar-check",
        "connect-sidecar-harness-check",
        "connect-check",
        "connect-validate",
        "connect-archive",
        "connect-archive-check",
        "policy-replay-lab",
        "pause-resume-lab",
        "policy-autotune",
        "autolocality-suite",
        "agent-locality-proof",
        "agent-locality-repeat-summary",
        "agent-locality-compare",
    ):
        assert command in result.output

    for archived_command in (
        "advisor",
        "workload",
        "experiment",
        "collect",
        "analyze",
        "calibrate-mpc",
        "replay-control",
        "compare-runs",
        "summarize-comparisons",
    ):
        assert archived_command not in result.output


def test_cli_version_option() -> None:
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "locality 0.1.0"


def test_doctor_reports_backend_readiness_without_endpoint_probe(monkeypatch) -> None:
    monkeypatch.setattr(cli_module, "_sqlite_write_test", lambda: (True, "pass"))
    monkeypatch.setattr(cli_module, "_nvidia_gpu_detected", lambda: False)
    monkeypatch.setattr(cli_module, "_dcgm_reachable", lambda: False)
    monkeypatch.setattr(
        cli_module,
        "_module_available",
        lambda name: name in {"torch", "vllm"},
    )
    monkeypatch.setattr(
        cli_module.shutil,
        "which",
        lambda name: "tool" if name in {"ollama", "modal"} else None,
    )

    result = CliRunner().invoke(app, ["doctor", "--skip-endpoints"])

    assert result.exit_code == 0, result.output
    assert "Torch installed" in result.output
    assert "vLLM installed" in result.output
    assert "SGLang installed" in result.output
    assert "Ollama executable" in result.output
    assert "AMD GPU detected" in result.output
    assert "rocm-smi detected" in result.output
    assert "amd-smi detected" in result.output
    assert "Ollama /v1/models" in result.output
    assert "OpenAI-compatible /v1/models" in result.output
    assert "Modal CLI installed" in result.output
    assert "skipped" in result.output


def test_doctor_probes_configured_openai_compatible_endpoints(monkeypatch) -> None:
    probed: list[str] = []

    def fake_endpoint_probe(*, base_url: str, enabled: bool) -> str:
        assert enabled
        probed.append(base_url)
        return f"yes ({base_url})"

    monkeypatch.setattr(cli_module, "_sqlite_write_test", lambda: (True, "pass"))
    monkeypatch.setattr(cli_module, "_nvidia_gpu_detected", lambda: False)
    monkeypatch.setattr(cli_module, "_dcgm_reachable", lambda: False)
    monkeypatch.setattr(cli_module, "_module_available", lambda name: False)
    monkeypatch.setattr(cli_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli_module, "_endpoint_probe_status", fake_endpoint_probe)

    result = CliRunner().invoke(
        app,
        [
            "doctor",
            "--ollama-base-url",
            "http://ollama.local/v1",
            "--openai-base-url",
            "http://vllm.local/v1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "yes (http://ollama.local/v1)" in result.output
    assert "yes (http://vllm.local/v1)" in result.output
    assert probed == ["http://ollama.local/v1", "http://vllm.local/v1"]


def test_doctor_can_emit_machine_readable_json(monkeypatch) -> None:
    monkeypatch.setattr(cli_module, "_sqlite_write_test", lambda: (True, "pass"))
    monkeypatch.setattr(cli_module, "_nvidia_gpu_detected", lambda: False)
    monkeypatch.setattr(cli_module, "_dcgm_reachable", lambda: False)
    monkeypatch.setattr(
        cli_module,
        "_module_available",
        lambda name: name in {"torch"},
    )
    monkeypatch.setattr(cli_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli_module.socket, "gethostname", lambda: "private-host")

    result = CliRunner().invoke(app, ["doctor", "--skip-endpoints", "--json"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["schema"] == "locality-doctor-v1"
    assert report["status"] == "pass"
    assert report["probe_endpoints"] is False
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["hostname"]["result"] == "<redacted-hostname>"
    assert checks["sqlite_write_test"]["result"] == "pass"
    assert checks["torch_installed"]["result"] == "yes"
    assert checks["amd_gpu_detected"]["result"] == "no"
    assert checks["rocm_smi_detected"]["result"] == "no"
    assert checks["amd_smi_detected"]["result"] == "no"
    assert checks["ollama_models_endpoint"]["result"] == "skipped"
    assert checks["openai_compatible_models_endpoint"]["result"] == "skipped"

    included = CliRunner().invoke(
        app,
        ["doctor", "--skip-endpoints", "--json", "--include-hostname"],
    )
    assert included.exit_code == 0, included.output
    included_checks = {check["name"]: check for check in json.loads(included.output)["checks"]}
    assert included_checks["hostname"]["result"] == "private-host"


def test_doctor_detects_amd_gpu_from_rocm_smi(monkeypatch) -> None:
    def fake_which(name: str) -> str | None:
        if name == "rocm-smi":
            return "rocm-smi"
        return None

    def fake_run(command: list[str], **kwargs: object) -> object:
        assert command == ["rocm-smi", "--showproductname"]

        class Result:
            returncode = 0
            stdout = "GPU[0]: Card series: AMD Instinct MI300X"

        return Result()

    monkeypatch.setattr(cli_module.shutil, "which", fake_which)
    monkeypatch.setattr(cli_module.subprocess, "run", fake_run)

    assert cli_module._amd_gpu_detected() is True


def test_demo_writes_policy_pack(tmp_path) -> None:
    out = tmp_path / "demo"

    result = CliRunner().invoke(app, ["demo", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "Locality No-GPU Demo" in result.output
    assert "Recommended policy" in result.output
    assert "Validation: pass" in result.output

    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    trace_check = json.loads((out / "agent_trace_check.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    replay_csv = (out / "replay_results.csv").read_text(encoding="utf-8")
    report = (out / "report.md").read_text(encoding="utf-8")

    assert profile["schema"] == "locality-agent-performance-profile-v1"
    assert trace_check["status"] == "pass"
    assert profile["workload"]["request_count"] > 0
    assert policy["schema"] == "locality-runtime-policy-pack-v1"
    assert policy["mode"] == "report-only"
    assert policy["routing"]["policy"] == "phase-locality-lease"
    assert manifest["schema"] == "locality-policy-pack-manifest-v1"
    assert manifest["pack_dir"] == "."
    assert "policy.yaml" in {artifact["path"] for artifact in manifest["artifacts"]}
    assert "prefix-aware-load-fallback" in replay_csv
    assert "agent-locality-lease" in replay_csv
    assert "# Locality Demo Report" in report
    assert "## Verify And Share" in report
    assert "python -m locality.cli policy-pack-check" in report
    assert "policy-pack-archive" in report
    assert "Checked-In Live Proof" in report
    assert "This pack is offline evidence" in report
    assert check["status"] == "pass"


def test_demo_uses_packaged_fixtures_outside_repo(tmp_path, monkeypatch) -> None:
    outside_repo = tmp_path / "outside-repo"
    outside_repo.mkdir()
    out = tmp_path / "demo-from-package-fixtures"
    monkeypatch.chdir(outside_repo)

    result = CliRunner().invoke(app, ["demo", "--out", str(out)])

    assert result.exit_code == 0, result.output
    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    assert profile["source"]["trace"] == "<bundled-demo-trace>"
    assert profile["source"]["proof_evidence"] == "<bundled-demo-proof-evidence>"
    assert check["status"] == "pass"


def test_policy_pack_writes_trace_policy_pack(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"

    result = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--lease-ms",
            "500",
            "--min-prefix-tokens",
            "1200",
            "--min-prefix-tokens",
            "1600",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Policy Pack" in result.output
    assert "Validation: pass" in result.output
    assert "Recommended policy: phase-locality-lease@250ms/min_prefix=1600" in result.output

    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    trace_check = json.loads((out / "agent_trace_check.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    replay_csv = (out / "replay_results.csv").read_text(encoding="utf-8")
    report = (out / "report.md").read_text(encoding="utf-8")

    assert profile["schema"] == "locality-agent-performance-profile-v1"
    assert trace_check["status"] == "pass"
    assert profile["workload"]["kind"] == "sanitized-trace"
    assert policy["schema"] == "locality-runtime-policy-pack-v1"
    assert policy["mode"] == "report-only"
    assert policy["routing"]["policy"] == "phase-locality-lease"
    assert policy["routing"]["lease_ms"] == 250
    assert policy["routing"]["min_prefix_tokens"] == 1600
    assert policy["routing"]["reason"] == "offline-autotune"
    assert policy["routing"]["offline_winner"] == "phase-locality-lease"
    assert policy["evidence"]["trace_check_json"] == "agent_trace_check.json"
    assert policy["evidence"]["trace_check_report"] == "agent_trace_check.md"
    assert policy["evidence"]["policy_autotune_results"] == "policy_autotune/results.tsv"
    assert policy["evidence"]["policy_autotune_progress"] == "policy_autotune/progress.json"
    assert policy["evidence"]["policy_autotune_best_policy"] == (
        "policy_autotune/best_policy.json"
    )
    assert manifest["pack_dir"] == "."
    assert manifest["artifact_count"] >= 7
    assert "policy_autotune/results.tsv" in {
        artifact["path"] for artifact in manifest["artifacts"]
    }
    assert "prefix-aware-load-fallback" in replay_csv
    assert "agent-locality-lease" in replay_csv
    assert "# Locality Policy Pack Report" in report
    assert "## Source Trace Evidence" in report
    assert "Context phase evidence" in report
    assert "cache_hot_prefix_tokens=9000" in report
    assert "## Verify And Share" in report
    assert "python -m locality.cli policy-pack-check" in report
    assert "policy-pack-archive" in report
    assert "This pack is offline evidence" in report
    assert check["schema"] == "locality-policy-pack-check-v1"
    assert check["status"] == "pass"
    passed_names = {item["name"] for item in check["checks"] if item["status"] == "pass"}
    assert "manifest_integrity" in passed_names
    assert "local_path_privacy" in passed_names
    assert "source_context_phase_evidence" in passed_names
    pack_checks_by_name = {item["name"]: item for item in check["checks"]}
    assert "phase_shifts=1" in pack_checks_by_name["source_context_phase_evidence"]["evidence"]


def test_policy_pack_carries_packet_probe_summary(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace = tmp_path / "packet-source"
    trace.mkdir()
    (trace / "agent_trace.jsonl").write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    (trace / "packet_summary.json").write_text(
        json.dumps(
            {
                "schema": "locality-agent-packet-summary-v1",
                "routing_signal": "multi-worker",
                "worker_count": 2,
                "privacy": {
                    "stored_prompt_text": False,
                    "stored_completion_text": False,
                    "stored_tool_outputs": False,
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    out = tmp_path / "policy-pack"
    archive = tmp_path / "policy-pack.zip"

    result = CliRunner().invoke(
        app,
        ["policy-pack", "--trace", str(trace), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert "Packet summary" in result.output
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    pack_check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    report = (out / "report.md").read_text(encoding="utf-8")
    assert policy["evidence"]["packet_summary"] == "packet_summary.json"
    assert (out / "packet_summary.json").exists()
    assert "packet_summary.json" in {artifact["path"] for artifact in manifest["artifacts"]}
    passed_names = {item["name"] for item in pack_check["checks"] if item["status"] == "pass"}
    assert "packet_summary_privacy" in passed_names
    assert "`packet_summary.json`" in report

    archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(archive)],
    )
    assert archived.exit_code == 0, archived.output
    checked = CliRunner().invoke(
        app,
        ["policy-pack-check", "--pack", str(archive), "--out", str(tmp_path / "zip-check")],
    )
    assert checked.exit_code == 0, checked.output


def test_policy_pack_check_fails_unsafe_packet_summary_with_fresh_manifest(
    tmp_path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace = tmp_path / "packet-source"
    trace.mkdir()
    (trace / "agent_trace.jsonl").write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    (trace / "packet_summary.json").write_text(
        json.dumps(
            {
                "schema": "locality-agent-packet-summary-v1",
                "privacy": {
                    "stored_prompt_text": False,
                    "stored_completion_text": False,
                    "stored_tool_outputs": False,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "policy-pack"
    generated = CliRunner().invoke(
        app,
        ["policy-pack", "--trace", str(trace), "--out", str(out)],
    )
    assert generated.exit_code == 0, generated.output
    summary = json.loads((out / "packet_summary.json").read_text(encoding="utf-8"))
    summary["privacy"]["stored_prompt_text"] = True
    (out / "packet_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_policy_pack_manifest(pack_dir=out)

    checked = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out)])

    assert checked.exit_code == 2, checked.output
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    failed_names = {item["name"] for item in check["checks"] if item["status"] == "fail"}
    assert "packet_summary_privacy" in failed_names
    assert "manifest_integrity" not in failed_names


def test_policy_pack_warns_for_single_worker_trace(tmp_path) -> None:
    trace = tmp_path / "single_worker_trace.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "workflow_id": "wf-single",
                    "session_id": "sess-single",
                    "span_kind": "llm",
                    "request_id": f"req-{index}",
                    "prompt_tokens": 200,
                    "output_tokens": 20,
                    "prefix_hash": "prefix-single",
                    "cacheable_prefix_tokens_estimated": 150,
                    "stored_prompt_text": False,
                    "stored_completion_text": False,
                    "stored_tool_output": False,
                }
            )
            for index in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "policy-pack"

    result = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "0",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Recommended policy: no-routing-change" in result.output
    assert "Validation: warn" in result.output
    trace_check = json.loads((out / "agent_trace_check.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((out / "policy.yaml").read_text(encoding="utf-8"))
    pack_check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    report = (out / "report.md").read_text(encoding="utf-8")
    assert trace_check["status"] == "warn"
    assert policy["routing"]["policy"] == "no-routing-change"
    assert policy["routing"]["reason"] == "insufficient-worker-routing-evidence"
    assert policy["routing"]["offline_winner"] in {
        "round-robin",
        "session-affinity",
        "prefix-aware-load-fallback",
        "phase-locality-lease",
    }
    assert pack_check["status"] == "warn"
    assert "not recommending a routing change" in report
    warned_names = {item["name"] for item in pack_check["checks"] if item["status"] == "warn"}
    passed_names = {item["name"] for item in pack_check["checks"] if item["status"] == "pass"}
    assert "source_trace_check" in warned_names
    assert "source_context_phase_evidence" in passed_names
    non_strict_check = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out)])
    assert non_strict_check.exit_code == 0, non_strict_check.output
    assert "Status: warn" in non_strict_check.output
    strict_check = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out), "--strict"])
    assert strict_check.exit_code == 2, strict_check.output
    assert "Status: warn" in strict_check.output
    archive = tmp_path / "warning-policy-pack.zip"
    archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(archive)],
    )
    assert archived.exit_code == 0, archived.output
    assert archive.exists()
    strict_archive = tmp_path / "warning-policy-pack-strict.zip"
    strict_archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(strict_archive), "--strict"],
    )
    assert strict_archived.exit_code == 2, strict_archived.output
    assert "strict validation" in strict_archived.output
    assert "source_trace_check" in strict_archived.output
    assert not strict_archive.exists()


def test_policy_pack_redacts_absolute_source_and_output_paths(tmp_path) -> None:
    trace = tmp_path / "private-user-home" / "customer-a" / "agent_trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "workflow_id": "wf-redacted",
                    "session_id": "sess-redacted",
                    "span_kind": "llm",
                    "request_id": f"req-{index}",
                    "prompt_tokens": 300,
                    "output_tokens": 30,
                    "prefix_hash": "prefix-redacted",
                    "cacheable_prefix_tokens_estimated": 250,
                    "stored_prompt_text": False,
                    "stored_completion_text": False,
                    "stored_tool_output": False,
                }
            )
            for index in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "absolute-output-policy-pack"

    result = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace.resolve()),
            "--out",
            str(out.resolve()),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "0",
        ],
    )

    assert result.exit_code == 0, result.output
    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    report = (out / "report.md").read_text(encoding="utf-8")
    assert profile["source"]["trace"] == "<redacted-trace-source>"
    assert manifest["pack_dir"] == "."
    assert str(tmp_path) not in report
    assert str(trace) not in report
    assert "<redacted-trace-source>" in report
    assert "<policy-pack-dir>" in report
    assert "<policy-pack.zip>" in report


def test_policy_pack_check_passes_generated_pack(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output

    checked = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out)])

    assert checked.exit_code == 0, checked.output
    assert "Locality Policy Pack Check" in checked.output
    assert "Status: pass" in checked.output


def test_policy_pack_check_fails_incomplete_pack(tmp_path) -> None:
    pack = tmp_path / "broken-pack"
    pack.mkdir()
    (pack / "profile.json").write_text(
        json.dumps(
            {
                "schema": "locality-agent-performance-profile-v1",
                "workload": {
                    "request_count": 3,
                    "routed_request_count": 3,
                    "session_count": 1,
                },
                "signals": {
                    "recommended_policy": "phase-locality-lease",
                    "lease_ms": 250,
                    "min_prefix_tokens": 1600,
                    "worker_count": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    (pack / "policy.yaml").write_text(
        yaml.safe_dump(
            {
                "schema": "locality-runtime-policy-pack-v1",
                "mode": "report-only",
                "routing": {
                    "policy": "phase-locality-lease",
                    "lease_ms": 250,
                    "min_prefix_tokens": 1600,
                },
                "safe_optimizations": {
                    "deterministic_response_dedup": "report-only",
                    "canonicalize_prompt_layout": "report-only",
                    "context_compaction": "report-only",
                },
                "evidence": {
                    "profile": "profile.json",
                    "replay_results": "replay_results.csv",
                    "report": "report.md",
                    "policy_replay_report": "policy_replay_lab/policy_replay_report.md",
                    "policy_autotune_report": "policy_autotune/policy_autotune_report.md",
                },
            }
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(pack)])

    assert result.exit_code == 2, result.output
    assert "Status: fail" in result.output
    check = json.loads((pack / "policy_pack_check.json").read_text(encoding="utf-8"))
    failed_names = {item["name"] for item in check["checks"] if item["status"] == "fail"}
    assert "evidence_artifacts_present" in failed_names
    assert "manifest_integrity" in failed_names
    assert "replay_csv_complete" in failed_names


def test_policy_pack_check_fails_tampered_manifest_artifact(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output
    (out / "report.md").write_text(
        (out / "report.md").read_text(encoding="utf-8") + "\nTampered after generation.\n",
        encoding="utf-8",
    )

    checked = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out)])

    assert checked.exit_code == 2, checked.output
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    failed_names = {item["name"] for item in check["checks"] if item["status"] == "fail"}
    assert "manifest_integrity" in failed_names


def test_policy_pack_check_fails_local_path_leak_with_fresh_manifest(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output
    profile_path = out / "profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["source"]["trace"] = r"C:\Users\Alice\private-customer\agent_trace.jsonl"
    profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True), encoding="utf-8")
    write_policy_pack_manifest(pack_dir=out)

    checked = CliRunner().invoke(app, ["policy-pack-check", "--pack", str(out)])

    assert checked.exit_code == 2, checked.output
    check = json.loads((out / "policy_pack_check.json").read_text(encoding="utf-8"))
    failed_names = {item["name"] for item in check["checks"] if item["status"] == "fail"}
    assert "local_path_privacy" in failed_names
    assert "manifest_integrity" not in failed_names


def test_policy_pack_archive_writes_validated_zip(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"
    archive = tmp_path / "policy-pack.zip"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output

    archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(archive)],
    )

    assert archived.exit_code == 0, archived.output
    assert "Locality Policy Pack Archive" in archived.output
    assert archive.exists()
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
    assert {
        "agent_trace_check.json",
        "agent_trace_check.md",
        "manifest.json",
        "policy.yaml",
        "profile.json",
        "replay_results.csv",
        "report.md",
        "policy_replay_lab/policy_replay_report.md",
        "policy_autotune/policy_autotune_report.md",
        "policy_autotune/results.tsv",
        "policy_autotune/progress.json",
        "policy_autotune/best_policy.json",
    }.issubset(names)
    assert "policy_pack_check.json" not in names
    assert "policy_pack_check.md" not in names


def test_policy_pack_archive_refuses_tampered_pack(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"
    archive = tmp_path / "policy-pack.zip"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output
    (out / "report.md").write_text(
        (out / "report.md").read_text(encoding="utf-8") + "\nTampered after generation.\n",
        encoding="utf-8",
    )

    archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(archive)],
    )

    assert archived.exit_code == 2, archived.output
    assert "Policy pack archive failed" in archived.output
    assert "manifest_integrity" in archived.output
    assert not archive.exists()


def test_policy_pack_check_accepts_shareable_archive(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "policy-pack"
    archive = tmp_path / "policy-pack.zip"
    check_out = tmp_path / "archive-check"

    generated = CliRunner().invoke(
        app,
        [
            "policy-pack",
            "--trace",
            str(trace),
            "--out",
            str(out),
            "--lease-ms",
            "250",
            "--min-prefix-tokens",
            "1600",
        ],
    )
    assert generated.exit_code == 0, generated.output
    archived = CliRunner().invoke(
        app,
        ["policy-pack-archive", "--pack", str(out), "--out", str(archive)],
    )
    assert archived.exit_code == 0, archived.output

    checked = CliRunner().invoke(
        app,
        ["policy-pack-check", "--pack", str(archive), "--out", str(check_out)],
    )

    assert checked.exit_code == 0, checked.output
    assert "Status: pass" in checked.output
    check = json.loads((check_out / "policy_pack_check.json").read_text(encoding="utf-8"))
    assert check["status"] == "pass"
    extracted_pack = Path(check["pack_dir"])
    assert extracted_pack.parent == check_out
    assert extracted_pack.name.startswith("extracted_policy_pack_")
    assert (extracted_pack / "manifest.json").exists()
    assert archive.exists()


def test_policy_pack_check_rejects_unsafe_archive_paths(tmp_path) -> None:
    archive = tmp_path / "unsafe-pack.zip"
    check_out = tmp_path / "archive-check"
    with zipfile.ZipFile(archive, mode="w") as zipped:
        zipped.writestr("../manifest.json", "{}")

    checked = CliRunner().invoke(
        app,
        ["policy-pack-check", "--pack", str(archive), "--out", str(check_out)],
    )

    assert checked.exit_code == 1, checked.output
    assert "Policy pack check failed" in checked.output
    assert "unsafe path" in checked.output
    assert not (tmp_path / "manifest.json").exists()


def test_trace_check_passes_sanitized_trace(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out = tmp_path / "trace-check"

    result = CliRunner().invoke(
        app,
        [
            "trace-check",
            "--trace",
            str(trace),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Agent Trace Check" in result.output
    assert "Status: pass" in result.output
    check = json.loads((out / "agent_trace_check.json").read_text(encoding="utf-8"))
    assert check["schema"] == "locality-agent-trace-check-v1"
    assert check["status"] == "pass"
    checks_by_name = {item["name"]: item for item in check["checks"]}
    phase_check = checks_by_name["context_phase_evidence"]
    assert phase_check["status"] == "pass"
    assert "phases=2" in phase_check["evidence"]
    assert "phase_shifts=1" in phase_check["evidence"]
    assert "cache_hot_prefix_tokens=9000" in phase_check["evidence"]
    assert "compaction_opportunity_tokens=420" in phase_check["evidence"]


def test_trace_check_accepts_utf8_bom_json(tmp_path) -> None:
    trace = tmp_path / "agent_trace.json"
    trace.write_text(
        json.dumps(
            {
                "spans": [
                    {
                        "workflow_id": "wf-bom",
                        "session_id": "sess-bom",
                        "span_kind": "llm",
                        "request_id": "req-a",
                        "upstream_id": "worker-a",
                        "upstream_count": 2,
                        "prompt_tokens": 42,
                        "output_tokens": 5,
                        "stored_prompt_text": False,
                        "stored_completion_text": False,
                        "stored_tool_output": False,
                    }
                ]
            }
        ),
        encoding="utf-8-sig",
    )

    result = CliRunner().invoke(app, ["trace-check", "--trace", str(trace)])

    assert result.exit_code == 0, result.output
    assert "Status:" in result.output
    check = json.loads((tmp_path / "agent_trace_check.json").read_text(encoding="utf-8"))
    assert check["schema"] == "locality-agent-trace-check-v1"


def test_trace_check_fails_raw_messages(tmp_path) -> None:
    trace = tmp_path / "raw_agent_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-raw",
                "session_id": "sess-raw",
                "span_kind": "llm",
                "request_id": "req-raw",
                "upstream_id": "worker-a",
                "upstream_count": 2,
                "prompt_tokens": 42,
                "output_tokens": 5,
                "messages": [{"role": "user", "content": "please debug this secret code"}],
                "stored_prompt_text": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["trace-check", "--trace", str(trace)])

    assert result.exit_code == 2, result.output
    assert "Status: fail" in result.output
    check = json.loads((tmp_path / "agent_trace_check.json").read_text(encoding="utf-8"))
    failed_names = {item["name"] for item in check["checks"] if item["status"] == "fail"}
    assert "raw_text_absent" in failed_names
    assert "raw_storage_flags_false" in failed_names


def test_trace_check_warns_for_weak_routing_signal(tmp_path) -> None:
    trace = tmp_path / "single_worker_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-thin",
                "session_id": "sess-thin",
                "span_kind": "llm",
                "request_id": "req-thin",
                "prompt_tokens": 42,
                "output_tokens": 5,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["trace-check", "--trace", str(trace)])

    assert result.exit_code == 0, result.output
    assert "Status: warn" in result.output
    check = json.loads((tmp_path / "agent_trace_check.json").read_text(encoding="utf-8"))
    warned_names = {item["name"] for item in check["checks"] if item["status"] == "warn"}
    assert "routing_context_present" in warned_names
    assert "context_phase_evidence" in warned_names
    strict_result = CliRunner().invoke(app, ["trace-check", "--trace", str(trace), "--strict"])
    assert strict_result.exit_code == 2, strict_result.output
    assert "Status: warn" in strict_result.output

