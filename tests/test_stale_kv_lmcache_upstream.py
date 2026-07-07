from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_upstream import run_stale_kv_lmcache_upstream_check

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"
DEFAULT_REQUESTS = (
    Path("data") / "stale_kv_lmcache_examples" / "fresh_then_stale_requests.jsonl"
)


def test_lmcache_upstream_key_tag_blocks_stale_reuse_after_reload(
    tmp_path: Path,
) -> None:
    lmcache_path = _lmcache_source_or_skip()

    report = run_stale_kv_lmcache_upstream_check(
        request_path=DEFAULT_REQUESTS,
        contract_path=DEFAULT_CONTRACT,
        lmcache_path=lmcache_path,
        out_dir=tmp_path / "upstream-out",
    )
    payload = json.loads(
        (tmp_path / "upstream-out" / "stale_kv_lmcache_upstream_report.json").read_text(
            encoding="utf-8"
        )
    )
    snapshot = json.loads(
        (tmp_path / "upstream-out" / "lmcache_upstream_key_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    native_events = _read_jsonl(tmp_path / "upstream-out" / "lmcache_upstream_native_events.jsonl")
    method_patch = json.loads(
        (tmp_path / "upstream-out" / "lmcache_upstream_method_patch_probe.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads((tmp_path / "upstream-out" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert report.acceptance_report.status == "pass"
    assert payload["summary"]["restart_count"] == 1
    assert payload["summary"]["lmcache_hit_count"] == 1
    assert payload["summary"]["stale_denied_after_restart_count"] == 1
    assert payload["summary"]["unsafe_restored_read_count"] == 0
    assert payload["summary"]["capability_tagged_key_count"] >= 2
    assert payload["summary"]["key_roundtrip_failure_count"] == 0
    assert payload["summary"]["method_patch_status"] == "pass"
    assert payload["summary"]["method_patch_installed_count"] >= 3
    assert payload["summary"]["engine_lookup_path_exercised_count"] >= 2
    assert payload["summary"]["baseline_untagged_stale_hit_tokens"] == 256
    assert payload["summary"]["patched_fresh_hit_tokens"] == 256
    assert payload["summary"]["patched_stale_hit_tokens"] == 0
    assert payload["source"]["lmcache"]["commit"]
    assert snapshot["schema"] == "locality-stale-kv-lmcache-upstream-key-snapshot-v1"
    assert snapshot["privacy"]["contains_raw_lmcache_key"] is False
    assert snapshot["blocks"][0]["lmcache_capability_tag_present"] is True
    assert {event["event_type"] for event in native_events} >= {
        "lmcache_store",
        "lmcache_hit",
        "lmcache_worker_restart",
        "llm_answer",
        "source_mutation",
        "lmcache_evict",
    }
    assert all("@" not in json.dumps(event) for event in native_events)
    stale_outcome = payload["outcomes"][1]
    assert stale_outcome["phase"] == "after_restart"
    assert stale_outcome["cache_read"] is False
    assert stale_outcome["stored_key_label"] != stale_outcome["expected_key_label"]
    assert method_patch["status"] == "pass"
    assert method_patch["results"]["patched_stale_denied"] is True
    assert method_patch["methods"]["LMCacheEngine.lookup"]["patched"] is True
    assert method_patch["methods"]["LMCacheEngine.lookup"]["called"] >= 2
    assert method_patch["methods"]["ChunkedTokenDatabase.process_tokens"]["called"] >= 2
    assert method_patch["methods"]["StorageManager.batched_contains"]["called"] >= 2
    assert method_patch["methods"]["StorageManager.batched_put"]["patched"] is False
    assert method_patch["constraints"]["uses_gpu"] is False
    assert (tmp_path / "upstream-out" / "acceptance" / "native_bridge" / "proof" / "claim.json").exists()
    for name, metadata in manifest["artifacts"].items():
        payload_bytes = (tmp_path / "upstream-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload_bytes).hexdigest()
        assert metadata["size_bytes"] == len(payload_bytes)


def test_lmcache_upstream_cli_writes_accepted_key_boundary_proof(
    tmp_path: Path,
) -> None:
    lmcache_path = _lmcache_source_or_skip()
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-upstream-check",
            "--lmcache-path",
            str(lmcache_path),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "LMCache Upstream Key Boundary" in result.output
    assert "Capability-Tagged Keys" in result.output
    assert "Method Patch" in result.output
    assert "Patched Stale Hit Tokens" in result.output
    assert (out / "lmcache_upstream_key_snapshot.json").exists()
    assert (out / "lmcache_upstream_native_events.jsonl").exists()
    assert (out / "lmcache_upstream_method_patch_probe.json").exists()
    assert (out / "acceptance" / "stale_kv_capability_patch_acceptance.json").exists()


def _lmcache_source_or_skip() -> Path:
    env_path = os.environ.get("LOCALITY_LMCACHE_UPSTREAM_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path.cwd().parent / "external" / "LMCache")
    candidates.append(Path.cwd().parent.parent / "external" / "LMCache")
    for candidate in candidates:
        if (candidate / "lmcache" / "utils.py").exists():
            return candidate
    pytest.skip("upstream LMCache checkout not available")
    raise AssertionError("unreachable after pytest.skip")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
