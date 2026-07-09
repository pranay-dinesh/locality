from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_modal_evidence import (
    load_modal_lmcache_freshness_evidence_metrics,
    validate_modal_lmcache_freshness_evidence,
    validate_modal_lmcache_hook_effect_evidence,
    validate_modal_lmcache_negative_control_evidence,
)


def test_modal_lmcache_evidence_check_accepts_restart_zip(tmp_path: Path) -> None:
    archive_path = _write_evidence_zip(tmp_path / "evidence.zip")

    report = validate_modal_lmcache_freshness_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "check",
        require_restart=True,
        min_fresh_requests=96,
        min_stale_requests=96,
        min_concurrency=24,
    )

    assert report.status == "pass"
    assert report.summary_member == "runs/modal_lmcache_unit/summary.json"
    assert report.metrics["fresh_hit_tokens"] == 294912
    assert report.metrics["stale_hit_tokens"] == 0
    assert (tmp_path / "check" / "stale_kv_lmcache_modal_evidence_check.json").exists()


def test_modal_lmcache_evidence_metrics_loader_reads_restart_zip(tmp_path: Path) -> None:
    summary = _summary()
    summary["storage_backend"] = "redis"
    summary["lmcache_storage_artifacts"] = {
        "backend": "redis",
        "key_count": 24,
        "kv_bytes_keys": 12,
        "metadata_keys": 12,
        "capability_tags": {"kvc-v1-modal-fresh": 24},
    }
    archive_path = _write_evidence_zip(
        tmp_path / "evidence.zip",
        summary=summary,
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    metrics = load_modal_lmcache_freshness_evidence_metrics(
        evidence_path=archive_path,
    )

    assert metrics["summary_member"] == "runs/modal_lmcache_unit/summary.json"
    assert metrics["schema"] == "locality-modal-vllm-lmcache-freshness-traffic-v1"
    assert metrics["storage_backend"] == "redis"
    assert metrics["fresh_requests"] == 96
    assert metrics["stale_requests"] == 96
    assert metrics["concurrency"] == 24
    assert metrics["fresh_hit_tokens"] == 294912
    assert metrics["stale_hit_tokens"] == 0
    assert metrics["storage_artifacts"]["kv_bytes_keys"] == 12
    assert metrics["storage_artifacts"]["metadata_keys"] == 12


def test_modal_lmcache_evidence_check_rejects_stale_hits(tmp_path: Path) -> None:
    summary = _summary()
    summary["lmcache_log_summary"]["stale_burst_skip_save"]["total_lmcache_hit_tokens"] = 3072
    archive_path = _write_evidence_zip(tmp_path / "bad.zip", summary=summary)

    report = validate_modal_lmcache_freshness_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "check",
        require_restart=True,
        min_fresh_requests=96,
        min_stale_requests=96,
        min_concurrency=24,
    )

    assert report.status == "fail"
    stale_check = {check.name: check for check in report.checks}["stale-cache-blocked"]
    assert stale_check.status == "fail"
    assert "hit_tokens=3072" in stale_check.evidence


def test_modal_lmcache_evidence_check_requires_restart_boundary(tmp_path: Path) -> None:
    summary = _summary()
    summary["restart_after_warm"] = False
    summary["server_restart_count"] = 0
    archive_path = _write_evidence_zip(
        tmp_path / "no-restart.zip",
        summary=summary,
        server_events=[],
        after_restart_log="",
    )

    report = validate_modal_lmcache_freshness_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "check",
        require_restart=True,
    )

    assert report.status == "fail"
    restart_check = {check.name: check for check in report.checks}["restart-boundary"]
    assert restart_check.status == "fail"
    assert "restart_after_warm=False" in restart_check.evidence


def test_modal_lmcache_evidence_check_accepts_resp_remote_storage(
    tmp_path: Path,
) -> None:
    summary = _summary()
    summary["storage_backend"] = "resp"
    summary["lmcache_storage_artifacts"] = {
        "backend": "resp",
        "key_count": 12,
        "kv_bytes_keys": 0,
        "metadata_keys": 0,
        "capability_tags": {"kvc-v1-modal-fresh": 12},
    }
    summary["lmcache_disk_artifacts"] = {
        "data_files": 0,
        "metadata_files": 0,
        "capability_tags": {},
    }
    archive_path = _write_evidence_zip(
        tmp_path / "resp.zip",
        summary=summary,
        server_events=[
            {"event_type": "redis_start", "backend": "resp", "pid": 4},
            {"event_type": "vllm_start", "boundary": "warm", "pid": 11},
            {
                "event_type": "lmcache_storage_flush_observed",
                "storage_backend": "resp",
                "boundary": "after_warm",
                "observed": True,
                "key_count": 12,
                "capability_tags": {"kvc-v1-modal-fresh": 12},
            },
            {"event_type": "vllm_stop", "boundary": "after_warm", "pid": 11},
            {"event_type": "vllm_start", "boundary": "after_restart", "pid": 229},
        ],
        after_restart_log="LMCache INFO: Connected to remote storage at resp://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_freshness_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "check",
        require_restart=True,
    )

    assert report.status == "pass"
    assert report.metrics["storage_backend"] == "resp"
    storage_check = {check.name: check for check in report.checks}[
        "storage-artifacts-fresh-only"
    ]
    assert storage_check.status == "pass"
    assert "storage_backend=resp" in storage_check.evidence


def test_modal_lmcache_evidence_check_accepts_redis_remote_storage(
    tmp_path: Path,
) -> None:
    summary = _summary()
    summary["storage_backend"] = "redis"
    summary["lmcache_storage_artifacts"] = {
        "backend": "redis",
        "key_count": 24,
        "kv_bytes_keys": 12,
        "metadata_keys": 12,
        "capability_tags": {"kvc-v1-modal-fresh": 24},
    }
    summary["lmcache_disk_artifacts"] = {
        "data_files": 0,
        "metadata_files": 0,
        "capability_tags": {},
    }
    archive_path = _write_evidence_zip(
        tmp_path / "redis.zip",
        summary=summary,
        server_events=[
            {"event_type": "redis_start", "backend": "redis", "pid": 4},
            {"event_type": "vllm_start", "boundary": "warm", "pid": 11},
            {
                "event_type": "lmcache_storage_flush_observed",
                "storage_backend": "redis",
                "boundary": "after_warm",
                "observed": True,
                "key_count": 24,
                "kv_bytes_keys": 12,
                "metadata_keys": 12,
                "capability_tags": {"kvc-v1-modal-fresh": 24},
            },
            {"event_type": "vllm_stop", "boundary": "after_warm", "pid": 11},
            {"event_type": "vllm_start", "boundary": "after_restart", "pid": 229},
        ],
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_freshness_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "check",
        require_restart=True,
    )

    assert report.status == "pass"
    assert report.metrics["storage_backend"] == "redis"
    storage_check = {check.name: check for check in report.checks}[
        "storage-artifacts-fresh-only"
    ]
    assert storage_check.status == "pass"
    assert "storage_backend=redis" in storage_check.evidence


def test_modal_lmcache_negative_control_accepts_hook_disabled_stale_reuse(
    tmp_path: Path,
) -> None:
    summary = _negative_control_summary()
    archive_path = _write_evidence_zip(
        tmp_path / "negative-control.zip",
        summary=summary,
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_negative_control_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "negative-control",
        require_restart=True,
        min_fresh_requests=96,
        min_stale_requests=96,
        min_concurrency=24,
        min_stale_hit_tokens=294912,
    )

    assert report.status == "pass"
    assert report.schema == "locality-stale-kv-lmcache-modal-negative-control-check-v1"
    assert report.metrics["request_configs_hook_enabled"] is False
    assert report.metrics["stale_hit_tokens"] == 294912
    checks = {check.name: check for check in report.checks}
    assert checks["request-configs-hook-disabled"].status == "pass"
    assert checks["stale-cache-reuse-reproduced"].status == "pass"
    assert checks["storage-artifacts-untagged"].status == "pass"
    assert (
        tmp_path
        / "negative-control"
        / "stale_kv_lmcache_modal_negative_control_check.md"
    ).exists()


def test_modal_lmcache_negative_control_rejects_hook_enabled_run(
    tmp_path: Path,
) -> None:
    summary = _negative_control_summary()
    summary["request_configs_hook_enabled"] = True
    archive_path = _write_evidence_zip(
        tmp_path / "not-control.zip",
        summary=summary,
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_negative_control_evidence(
        evidence_path=archive_path,
        out_dir=tmp_path / "not-control",
        require_restart=True,
    )

    assert report.status == "fail"
    hook_check = {check.name: check for check in report.checks}[
        "request-configs-hook-disabled"
    ]
    assert hook_check.status == "fail"
    assert "request_configs_hook_enabled=True" in hook_check.evidence


def test_modal_lmcache_hook_effect_accepts_matched_pair(tmp_path: Path) -> None:
    hook_enabled_zip = _write_evidence_zip(
        tmp_path / "hook-enabled.zip",
        summary=_hook_enabled_pair_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    hook_disabled_zip = _write_evidence_zip(
        tmp_path / "hook-disabled.zip",
        summary=_negative_control_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_hook_effect_evidence(
        hook_enabled_evidence_path=hook_enabled_zip,
        hook_disabled_evidence_path=hook_disabled_zip,
        out_dir=tmp_path / "hook-effect",
        require_restart=True,
        min_fresh_requests=96,
        min_stale_requests=96,
        min_concurrency=24,
        min_hook_disabled_stale_hit_tokens=294912,
    )

    assert report.status == "pass"
    assert report.comparison["comparable"] is True
    assert report.comparison["hook_enabled_stale_hit_tokens"] == 0
    assert report.comparison["hook_disabled_stale_hit_tokens"] == 294912
    assert report.comparison["stale_hit_delta_tokens"] == 294912
    assert (
        tmp_path / "hook-effect" / "stale_kv_lmcache_modal_hook_effect_check.md"
    ).exists()


def test_modal_lmcache_hook_effect_rejects_mismatched_workload(tmp_path: Path) -> None:
    hook_enabled_summary = _hook_enabled_pair_summary()
    hook_enabled_summary["concurrency"] = 12
    hook_enabled_zip = _write_evidence_zip(
        tmp_path / "hook-enabled.zip",
        summary=hook_enabled_summary,
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    hook_disabled_zip = _write_evidence_zip(
        tmp_path / "hook-disabled.zip",
        summary=_negative_control_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = validate_modal_lmcache_hook_effect_evidence(
        hook_enabled_evidence_path=hook_enabled_zip,
        hook_disabled_evidence_path=hook_disabled_zip,
        out_dir=tmp_path / "hook-effect",
        require_restart=True,
    )

    assert report.status == "fail"
    assert report.comparison["comparable"] is False
    assert (
        report.comparison["matched_fields"]["concurrency"]["hook_enabled"] == 12
    )


def test_modal_lmcache_evidence_cli_strict_accepts_zip(tmp_path: Path) -> None:
    archive_path = _write_evidence_zip(tmp_path / "evidence.zip")
    out_dir = tmp_path / "cli-check"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-modal-evidence-check",
            "--evidence",
            str(archive_path),
            "--out",
            str(out_dir),
            "--require-restart",
            "--min-fresh-requests",
            "96",
            "--min-stale-requests",
            "96",
            "--min-concurrency",
            "24",
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Modal LMCache Freshness Evidence" in result.output
    assert "Fresh Hit Tokens" in result.output
    assert (out_dir / "stale_kv_lmcache_modal_evidence_check.md").exists()


def test_modal_lmcache_negative_control_cli_strict_accepts_zip(
    tmp_path: Path,
) -> None:
    archive_path = _write_evidence_zip(
        tmp_path / "negative-control.zip",
        summary=_negative_control_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    out_dir = tmp_path / "cli-negative-control"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-modal-negative-control-check",
            "--evidence",
            str(archive_path),
            "--out",
            str(out_dir),
            "--require-restart",
            "--min-fresh-requests",
            "96",
            "--min-stale-requests",
            "96",
            "--min-concurrency",
            "24",
            "--min-stale-hit-tokens",
            "294912",
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Modal LMCache Negative Control" in result.output
    assert "Stale Hit Tokens" in result.output
    assert (out_dir / "stale_kv_lmcache_modal_negative_control_check.md").exists()


def test_modal_lmcache_hook_effect_cli_strict_accepts_pair(
    tmp_path: Path,
) -> None:
    hook_enabled_zip = _write_evidence_zip(
        tmp_path / "hook-enabled.zip",
        summary=_hook_enabled_pair_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    hook_disabled_zip = _write_evidence_zip(
        tmp_path / "hook-disabled.zip",
        summary=_negative_control_summary(),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    out_dir = tmp_path / "cli-hook-effect"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-modal-hook-effect-check",
            "--hook-enabled-evidence",
            str(hook_enabled_zip),
            "--hook-disabled-evidence",
            str(hook_disabled_zip),
            "--out",
            str(out_dir),
            "--require-restart",
            "--min-fresh-requests",
            "96",
            "--min-stale-requests",
            "96",
            "--min-concurrency",
            "24",
            "--min-hook-disabled-stale-hit-tokens",
            "294912",
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Modal LMCache Hook Effect" in result.output
    assert "Stale Hit Delta" in result.output
    assert (out_dir / "stale_kv_lmcache_modal_hook_effect_check.md").exists()


def _write_evidence_zip(
    path: Path,
    *,
    summary: dict[str, Any] | None = None,
    server_events: list[dict[str, Any]] | None = None,
    after_restart_log: str | None = None,
) -> Path:
    root = "runs/modal_lmcache_unit"
    events = server_events if server_events is not None else _server_events()
    log_text = (
        after_restart_log
        if after_restart_log is not None
        else "LMCache INFO: Loaded 12 local disk cache metadata sidecars\n"
    )
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{root}/summary.json", json.dumps(summary or _summary()))
        archive.writestr(
            f"{root}/server_events.jsonl",
            "".join(json.dumps(event) + "\n" for event in events),
        )
        archive.writestr(f"{root}/vllm_after_restart.log", log_text)
    return path


def _summary() -> dict[str, Any]:
    return {
        "schema": "locality-modal-vllm-lmcache-freshness-traffic-v1",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gpu": "L4",
        "concurrency": 24,
        "fresh_requests": 96,
        "stale_requests": 96,
        "restart_after_warm": True,
        "server_restart_count": 1,
        "capability_checks": {
            "fresh_capability": "kvc-v1-modal-fresh",
            "stale_capability": "kvc-v1-modal-stale",
            "stale_requests_used_skip_save": True,
        },
        "lmcache_disk_artifacts": {
            "data_files": 12,
            "metadata_files": 12,
            "capability_tags": {"kvc-v1-modal-fresh": 24},
        },
        "phase_summaries": {
            "fresh_burst": {"ok": 96, "failed": 0},
            "stale_burst_skip_save": {"ok": 96, "failed": 0},
            "fresh_after_stale": {"ok": 4, "failed": 0},
        },
        "lmcache_log_summary": {
            "fresh_burst": {
                "lookup_events": 96,
                "retrieve_events": 96,
                "store_events": 0,
                "total_lmcache_hit_tokens": 294912,
                "total_retrieved_tokens": 294912,
                "total_stored_tokens": 0,
            },
            "stale_burst_skip_save": {
                "lookup_events": 96,
                "retrieve_events": 0,
                "store_events": 0,
                "total_lmcache_hit_tokens": 0,
                "total_retrieved_tokens": 0,
                "total_stored_tokens": 0,
            },
            "fresh_after_stale": {
                "lookup_events": 4,
                "retrieve_events": 4,
                "store_events": 0,
                "total_lmcache_hit_tokens": 12288,
                "total_retrieved_tokens": 12288,
                "total_stored_tokens": 0,
            },
        },
    }


def _negative_control_summary() -> dict[str, Any]:
    summary = _summary()
    summary["storage_backend"] = "redis"
    summary["request_configs_hook_enabled"] = False
    summary["lmcache_storage_artifacts"] = {
        "backend": "redis",
        "key_count": 24,
        "kv_bytes_keys": 12,
        "metadata_keys": 12,
        "capability_tags": {},
    }
    summary["lmcache_disk_artifacts"] = {
        "data_files": 0,
        "metadata_files": 0,
        "capability_tags": {},
    }
    summary["lmcache_log_summary"]["stale_burst_skip_save"] = {
        "lookup_events": 96,
        "retrieve_events": 96,
        "store_events": 0,
        "total_lmcache_hit_tokens": 294912,
        "total_retrieved_tokens": 294912,
        "total_stored_tokens": 0,
    }
    return summary


def _hook_enabled_pair_summary() -> dict[str, Any]:
    summary = _summary()
    summary["storage_backend"] = "redis"
    summary["request_configs_hook_enabled"] = True
    summary["lmcache_storage_artifacts"] = {
        "backend": "redis",
        "key_count": 24,
        "kv_bytes_keys": 12,
        "metadata_keys": 12,
        "capability_tags": {"kvc-v1-modal-fresh": 24},
    }
    summary["lmcache_disk_artifacts"] = {
        "data_files": 0,
        "metadata_files": 0,
        "capability_tags": {},
    }
    return summary


def _server_events() -> list[dict[str, Any]]:
    return [
        {"event_type": "vllm_start", "boundary": "warm", "pid": 4},
        {
            "event_type": "lmcache_disk_flush_observed",
            "boundary": "after_warm",
            "observed": True,
            "data_files": 12,
            "metadata_files": 12,
        },
        {"event_type": "vllm_stop", "boundary": "after_warm", "pid": 4},
        {"event_type": "vllm_start", "boundary": "after_restart", "pid": 215},
        {"event_type": "vllm_stop", "boundary": "final", "pid": 215},
    ]


def _remote_events(storage_backend: str) -> list[dict[str, Any]]:
    return [
        {"event_type": "redis_start", "backend": storage_backend, "pid": 3},
        {"event_type": "vllm_start", "boundary": "warm", "pid": 4},
        {
            "event_type": "lmcache_storage_flush_observed",
            "storage_backend": storage_backend,
            "boundary": "after_warm",
            "observed": True,
            "key_count": 24,
            "capability_tags": {"kvc-v1-modal-fresh": 24},
        },
        {"event_type": "vllm_stop", "boundary": "after_warm", "pid": 4},
        {"event_type": "vllm_start", "boundary": "after_restart", "pid": 215},
        {"event_type": "vllm_stop", "boundary": "final", "pid": 215},
    ]
