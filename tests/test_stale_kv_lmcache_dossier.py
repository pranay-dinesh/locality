from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_dossier import run_stale_kv_lmcache_proof_dossier

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"
DEFAULT_REQUESTS = (
    Path("data") / "stale_kv_lmcache_examples" / "fresh_then_stale_requests.jsonl"
)


def test_lmcache_proof_dossier_bundles_nested_evidence(tmp_path: Path) -> None:
    report = run_stale_kv_lmcache_proof_dossier(
        request_path=DEFAULT_REQUESTS,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "dossier-out",
    )
    packet = json.loads(
        (tmp_path / "dossier-out" / "stale_kv_lmcache_proof_dossier.json").read_text(
            encoding="utf-8"
        )
    )
    claim = json.loads((tmp_path / "dossier-out" / "claim.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "dossier-out" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert packet["schema"] == "locality-stale-kv-lmcache-proof-dossier-v1"
    assert packet["component_status"] == {
        "patch_kit": "pass",
        "lmcache_shim": "pass",
        "lmcache_shim_acceptance": "pass",
        "lmcache_persistence": "pass",
        "lmcache_persistence_acceptance": "pass",
        "lmcache_upstream_patch_candidate": "pass",
    }
    assert claim["schema"] == "locality-stale-kv-lmcache-proof-claim-v1"
    assert claim["scope"]["upstream_lmcache_patch"] is False
    assert claim["scope"]["upstream_lmcache_patch_candidate"] is True
    assert claim["scope"]["modal_gpu_runtime_evidence"] is True
    assert claim["scope"]["checked_trace_only"] is False
    assert claim["summary"]["stale_denied_after_restart_count"] == 1
    assert claim["summary"]["unsafe_restored_read_count"] == 0
    assert claim["summary"]["modal_redis_stress_fresh_hit_tokens"] == 786432
    assert claim["summary"]["modal_redis_stress_stale_hit_tokens"] == 0
    assert claim["summary"]["modal_redis_stress_concurrency"] == 32
    assert claim["summary"]["modal_redis_current_dev_fresh_hit_tokens"] == 786432
    assert claim["summary"]["modal_redis_current_dev_stale_hit_tokens"] == 0
    assert claim["summary"]["modal_redis_current_dev_lmcache_base_commit"] == "495cc9a8"
    assert (
        claim["summary"]["modal_redis_current_dev_patch_source_commit"]
        == "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585"
    )
    assert (
        claim["summary"]["modal_redis_current_dev_long_context_fresh_hit_tokens"]
        == 786432
    )
    assert claim["summary"]["modal_redis_current_dev_long_context_stale_hit_tokens"] == 0
    assert claim["summary"]["modal_redis_hook_disabled_control_fresh_hit_tokens"] == 49152
    assert claim["summary"]["modal_redis_hook_disabled_control_stale_hit_tokens"] == 49152
    assert claim["summary"]["modal_redis_hook_effect_stale_hit_delta_tokens"] == 49152
    assert claim["summary"]["modal_evidence_matrix_artifact_count"] == 10
    assert claim["summary"]["modal_evidence_matrix_backends"] == ["disk", "redis", "resp"]
    assert claim["summary"]["modal_evidence_matrix_total_fresh_hit_tokens"] == 3833856
    assert claim["summary"]["modal_evidence_matrix_total_stale_hit_tokens"] == 0
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "patch_candidate_present"
    ] is True
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_stress_stale_hit_tokens"
    ] == 0
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_stress_metrics_source"
    ] == "runs/modal_vllm_lmcache_freshness_1783553265.zip"
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_current_dev_metrics_source"
    ] == "runs/modal_vllm_lmcache_freshness_1783560519.zip"
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_current_dev_long_context_metrics_source"
    ] == "runs/modal_vllm_lmcache_freshness_1783561384.zip"
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_hook_disabled_control_metrics_source"
    ] == "runs/modal_vllm_lmcache_freshness_1783562493.zip"
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_hook_enabled_pair_metrics_source"
    ] == "runs/modal_vllm_lmcache_freshness_1783563713.zip"
    assert packet["component_summaries"]["lmcache_upstream_patch_candidate"][
        "modal_redis_hook_effect_stale_hit_delta_tokens"
    ] == 49152
    assert manifest["upstream_evidence"]["modal_redis_stress"][
        "summary_member"
    ] == "runs/modal_vllm_lmcache_freshness_20260708T232123Z/summary.json"
    assert manifest["upstream_evidence"]["modal_redis_stress"]["fresh_hit_tokens"] == 786432
    assert manifest["upstream_evidence"]["modal_redis_stress"]["stale_hit_tokens"] == 0
    assert manifest["upstream_evidence"]["modal_redis_stress"][
        "fresh_after_stale_hit_tokens"
    ] == 12288
    assert manifest["upstream_evidence"]["modal_redis_stress"]["fresh_requests"] == 256
    assert manifest["upstream_evidence"]["modal_redis_stress"]["stale_requests"] == 256
    assert manifest["upstream_evidence"]["modal_redis_stress"]["concurrency"] == 32
    assert manifest["upstream_evidence"]["modal_redis_current_dev"] == {
        "artifact": {
            "exists": True,
            "path": "runs/modal_vllm_lmcache_freshness_1783560519.zip",
            "sha256": manifest["upstream_evidence"]["modal_redis_current_dev"][
                "artifact"
            ]["sha256"],
            "size_bytes": manifest["upstream_evidence"]["modal_redis_current_dev"][
                "artifact"
            ]["size_bytes"],
        },
        "concurrency": 32,
        "fresh_after_stale_hit_tokens": 12288,
        "fresh_hit_tokens": 786432,
        "fresh_requests": 256,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "restart_after_warm": True,
        "run_url": "https://modal.com/apps/lootcopper/main/ap-ZDVX73VwIpbPobrSQIU8I4",
        "stale_hit_tokens": 0,
        "stale_requests": 256,
        "storage_backend": "redis",
        "summary_member": "runs/modal_vllm_lmcache_freshness_20260709T012132Z/summary.json",
    }
    assert (
        len(manifest["upstream_evidence"]["modal_redis_current_dev"]["artifact"]["sha256"])
        == 64
    )
    assert (
        manifest["upstream_evidence"]["modal_redis_current_dev"]["artifact"][
            "size_bytes"
        ]
        > 0
    )
    assert manifest["upstream_evidence"]["modal_redis_current_dev_long_context"] == {
        "artifact": {
            "exists": True,
            "path": "runs/modal_vllm_lmcache_freshness_1783561384.zip",
            "sha256": manifest["upstream_evidence"][
                "modal_redis_current_dev_long_context"
            ]["artifact"]["sha256"],
            "size_bytes": manifest["upstream_evidence"][
                "modal_redis_current_dev_long_context"
            ]["artifact"]["size_bytes"],
        },
        "concurrency": 16,
        "fresh_after_stale_hit_tokens": 24576,
        "fresh_hit_tokens": 786432,
        "fresh_requests": 128,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "max_model_len": 8192,
        "restart_after_warm": True,
        "run_url": "https://modal.com/apps/lootcopper/main/ap-mb8mo4mQRlbwuxX2Wlsp1q",
        "stale_hit_tokens": 0,
        "stale_requests": 128,
        "static_context_repetitions": 160,
        "storage_backend": "redis",
        "summary_member": "runs/modal_vllm_lmcache_freshness_20260709T013539Z/summary.json",
    }
    assert (
        len(
            manifest["upstream_evidence"]["modal_redis_current_dev_long_context"][
                "artifact"
            ]["sha256"]
        )
        == 64
    )
    assert (
        manifest["upstream_evidence"]["modal_redis_current_dev_long_context"][
            "artifact"
        ]["size_bytes"]
        > 0
    )
    assert manifest["upstream_evidence"]["modal_redis_hook_disabled_control"] == {
        "artifact": {
            "exists": True,
            "path": "runs/modal_vllm_lmcache_freshness_1783562493.zip",
            "sha256": manifest["upstream_evidence"][
                "modal_redis_hook_disabled_control"
            ]["artifact"]["sha256"],
            "size_bytes": manifest["upstream_evidence"][
                "modal_redis_hook_disabled_control"
            ]["artifact"]["size_bytes"],
        },
        "capability_tag": "",
        "concurrency": 8,
        "fresh_after_stale_hit_tokens": 12288,
        "fresh_hit_tokens": 49152,
        "fresh_requests": 16,
        "kv_bytes_keys": 12,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "metadata_keys": 12,
        "request_configs_hook_enabled": False,
        "restart_after_warm": True,
        "run_url": "https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB",
        "stale_hit_tokens": 49152,
        "stale_requests": 16,
        "storage_backend": "redis",
        "summary_member": "runs/modal_vllm_lmcache_freshness_20260709T015658Z/summary.json",
    }
    assert (
        len(
            manifest["upstream_evidence"]["modal_redis_hook_disabled_control"][
                "artifact"
            ]["sha256"]
        )
        == 64
    )
    assert (
        manifest["upstream_evidence"]["modal_redis_hook_disabled_control"][
            "artifact"
        ]["size_bytes"]
        > 0
    )
    assert manifest["upstream_evidence"]["modal_redis_hook_enabled_pair"] == {
        "artifact": {
            "exists": True,
            "path": "runs/modal_vllm_lmcache_freshness_1783563713.zip",
            "sha256": manifest["upstream_evidence"]["modal_redis_hook_enabled_pair"][
                "artifact"
            ]["sha256"],
            "size_bytes": manifest["upstream_evidence"][
                "modal_redis_hook_enabled_pair"
            ]["artifact"]["size_bytes"],
        },
        "capability_tag": "kvc-v1-modal-fresh",
        "concurrency": 8,
        "fresh_after_stale_hit_tokens": 12288,
        "fresh_hit_tokens": 49152,
        "fresh_requests": 16,
        "kv_bytes_keys": 12,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "metadata_keys": 12,
        "request_configs_hook_enabled": True,
        "restart_after_warm": True,
        "run_url": "https://modal.com/apps/lootcopper/main/ap-kRzGvqH7ZWkjb51DtH2gi7",
        "stale_hit_tokens": 0,
        "stale_requests": 16,
        "storage_backend": "redis",
        "summary_member": "runs/modal_vllm_lmcache_freshness_20260709T021712Z/summary.json",
    }
    assert manifest["upstream_evidence"]["modal_redis_hook_effect"][
        "comparable"
    ] is True
    assert manifest["upstream_evidence"]["modal_redis_hook_effect"][
        "hook_enabled_stale_hit_tokens"
    ] == 0
    assert manifest["upstream_evidence"]["modal_redis_hook_effect"][
        "hook_disabled_stale_hit_tokens"
    ] == 49152
    assert manifest["upstream_evidence"]["modal_redis_hook_effect"][
        "stale_hit_delta_tokens"
    ] == 49152
    assert manifest["upstream_evidence"]["modal_evidence_matrix"]["artifact_count"] == 10
    long_context_rows = [
        row
        for row in manifest["upstream_evidence"]["modal_evidence_matrix"]["rows"]
        if row.get("static_context_repetitions") == 160
    ]
    assert long_context_rows == [
        {
            "concurrency": 16,
            "fresh_hit_tokens": 393216,
            "fresh_requests": 64,
            "max_model_len": 8192,
            "stale_hit_tokens": 0,
            "stale_requests": 64,
            "static_context_repetitions": 160,
            "storage_backend": "redis",
        },
        {
            "concurrency": 16,
            "fresh_hit_tokens": 786432,
            "fresh_requests": 128,
            "lmcache_base_commit": "495cc9a8",
            "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
            "max_model_len": 8192,
            "stale_hit_tokens": 0,
            "stale_requests": 128,
            "static_context_repetitions": 160,
            "storage_backend": "redis",
        },
    ]
    current_dev_rows = [
        row
        for row in manifest["upstream_evidence"]["modal_evidence_matrix"]["rows"]
        if row.get("lmcache_base_commit") == "495cc9a8"
    ]
    assert current_dev_rows == [
        {
            "concurrency": 16,
            "fresh_hit_tokens": 196608,
            "fresh_requests": 64,
            "lmcache_base_commit": "495cc9a8",
            "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
            "max_model_len": 4096,
            "stale_hit_tokens": 0,
            "stale_requests": 64,
            "static_context_repetitions": 80,
            "storage_backend": "redis",
        },
        {
            "concurrency": 32,
            "fresh_hit_tokens": 786432,
            "fresh_requests": 256,
            "lmcache_base_commit": "495cc9a8",
            "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
            "max_model_len": 4096,
            "stale_hit_tokens": 0,
            "stale_requests": 256,
            "static_context_repetitions": 80,
            "storage_backend": "redis",
        },
        {
            "concurrency": 16,
            "fresh_hit_tokens": 786432,
            "fresh_requests": 128,
            "lmcache_base_commit": "495cc9a8",
            "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
            "max_model_len": 8192,
            "stale_hit_tokens": 0,
            "stale_requests": 128,
            "static_context_repetitions": 160,
            "storage_backend": "redis",
        },
    ]
    assert (tmp_path / "dossier-out" / "patch_kit" / "runtime_hook_interface.py").exists()
    assert (tmp_path / "dossier-out" / "lmcache_shim" / "acceptance" / "native_bridge").exists()
    assert (tmp_path / "dossier-out" / "lmcache_persistence" / "lmcache_persistent_store_snapshot.json").exists()
    for name, metadata in manifest["artifacts"].items():
        payload = (tmp_path / "dossier-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()
        assert metadata["size_bytes"] == len(payload)


def test_lmcache_proof_dossier_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-proof-dossier",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "LMCache Proof Dossier" in result.output
    assert "Persistence Acceptance" in result.output
    assert (out / "stale_kv_lmcache_proof_dossier.json").exists()
    assert (out / "claim.json").exists()
    assert (out / "manifest.json").exists()


def test_lmcache_proof_dossier_artifacts_do_not_leak_private_fields(
    tmp_path: Path,
) -> None:
    request = tmp_path / "private.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    rows = [
        _request("req-fresh", source_id=private_source, stored_version="v1", expected_version="v1"),
        _request("req-stale", source_id=private_source, stored_version="v1", expected_version="v2"),
    ]
    rows[0]["prompt_text"] = "raw prompt should stay private"
    rows[1]["tool_output"] = "delete everything"
    rows[1]["authorization"] = "Bearer sk-1234567890abcdef"
    _write_jsonl(request, rows)

    report = run_stale_kv_lmcache_proof_dossier(
        request_path=request,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _all_outputs(report)
        if path.is_file()
    )

    for text in (
        "C:\\Users\\Alice",
        "private-repo",
        "secret.py",
        "raw prompt should stay private",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "messages",
    ):
        assert text not in serialized


def _request(
    request_id: str,
    *,
    source_id: str = "doc-live",
    stored_version: str,
    expected_version: str,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kv_block_id": "kv-doc",
        "tokens": 256,
        "stored_namespace": _namespace(source_id=source_id, version=stored_version),
        "expected_namespace": _namespace(source_id=source_id, version=expected_version),
        "stored_source_refs": [
            {"source_id": source_id, "source_kind": "repo_file", "version": stored_version}
        ],
        "expected_source_refs": [
            {"source_id": source_id, "source_kind": "repo_file", "version": expected_version}
        ],
    }


def _namespace(*, source_id: str, version: str) -> dict[str, str]:
    return {
        "model_id": "qwen-coder",
        "engine_version": "lmcache-dossier",
        "tokenizer_id": "qwen-tokenizer",
        "chat_template_id": "chatml",
        "adapter_id": "none",
        "tenant_scope": "local",
        "cache_generation": version,
        "source_id": source_id,
        "source_version": version,
        "prompt_role": "user",
        "token_position": "prefix",
        "attention_mask": "causal",
        "kv_layout": "paged",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _all_outputs(report: Any) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.patch_kit_report.outputs.values(),
        *report.shim_report.outputs.values(),
        *report.shim_report.acceptance_report.outputs.values(),
        *report.shim_report.acceptance_report.native_bridge_report.outputs.values(),
        *report.persistence_report.outputs.values(),
        *report.persistence_report.acceptance_report.outputs.values(),
        *report.persistence_report.acceptance_report.native_bridge_report.outputs.values(),
    )
