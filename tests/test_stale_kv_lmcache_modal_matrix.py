from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_modal_evidence import (
    build_modal_lmcache_evidence_matrix,
)


def test_modal_lmcache_evidence_matrix_summarizes_backends(tmp_path: Path) -> None:
    disk_zip = _write_evidence_zip(tmp_path / "disk.zip", summary=_summary("disk"))
    redis_zip = _write_evidence_zip(
        tmp_path / "redis.zip",
        summary=_summary("redis"),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )

    report = build_modal_lmcache_evidence_matrix(
        evidence_paths=[disk_zip, redis_zip],
        out_dir=tmp_path / "matrix",
        require_restart=True,
        min_fresh_requests=24,
        min_stale_requests=24,
        min_concurrency=8,
    )

    assert report.status == "pass"
    assert {row["storage_backend"] for row in report.rows} == {"disk", "redis"}
    assert sum(int(row["fresh_hit_tokens"]) for row in report.rows) == 589824
    assert all(row["stale_hit_tokens"] == 0 for row in report.rows)
    assert (tmp_path / "matrix" / "stale_kv_lmcache_modal_evidence_matrix.json").exists()
    assert (tmp_path / "matrix" / "checks").exists()


def test_modal_lmcache_evidence_matrix_cli_accepts_repeated_evidence(
    tmp_path: Path,
) -> None:
    disk_zip = _write_evidence_zip(tmp_path / "disk.zip", summary=_summary("disk"))
    redis_zip = _write_evidence_zip(
        tmp_path / "redis.zip",
        summary=_summary("redis"),
        server_events=_remote_events("redis"),
        after_restart_log="LMCache INFO: Connected to remote storage at redis://127.0.0.1:6379\n",
    )
    out_dir = tmp_path / "cli-matrix"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-modal-evidence-matrix",
            "--evidence",
            str(disk_zip),
            "--evidence",
            str(redis_zip),
            "--out",
            str(out_dir),
            "--require-restart",
            "--min-fresh-requests",
            "24",
            "--min-stale-requests",
            "24",
            "--min-concurrency",
            "8",
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Modal LMCache Evidence Matrix" in result.output
    assert "redis" in result.output
    assert (out_dir / "stale_kv_lmcache_modal_evidence_matrix.md").exists()


def _write_evidence_zip(
    path: Path,
    *,
    summary: dict[str, Any],
    server_events: list[dict[str, Any]] | None = None,
    after_restart_log: str | None = None,
) -> Path:
    root = "runs/modal_lmcache_matrix_unit"
    events = server_events if server_events is not None else _disk_events()
    log_text = (
        after_restart_log
        if after_restart_log is not None
        else "LMCache INFO: Loaded 12 local disk cache metadata sidecars\n"
    )
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{root}/summary.json", json.dumps(summary))
        archive.writestr(
            f"{root}/server_events.jsonl",
            "".join(json.dumps(event) + "\n" for event in events),
        )
        archive.writestr(f"{root}/vllm_after_restart.log", log_text)
    return path


def _summary(storage_backend: str) -> dict[str, Any]:
    artifacts = (
        {
            "backend": "redis",
            "key_count": 24,
            "kv_bytes_keys": 12,
            "metadata_keys": 12,
            "capability_tags": {"kvc-v1-modal-fresh": 24},
        }
        if storage_backend == "redis"
        else {
            "data_files": 12,
            "metadata_files": 12,
            "capability_tags": {"kvc-v1-modal-fresh": 24},
        }
    )
    return {
        "schema": "locality-modal-vllm-lmcache-freshness-traffic-v1",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gpu": "L4",
        "storage_backend": storage_backend,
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
        "lmcache_storage_artifacts": artifacts,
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


def _disk_events() -> list[dict[str, Any]]:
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
    ]

