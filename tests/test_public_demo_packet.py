from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from matplotlib import image as mpimg


def _load_script_module(script_name: str) -> Any:
    script = Path(__file__).resolve().parents[1] / "scripts" / script_name
    module_name = script.stem
    spec = importlib.util.spec_from_file_location(module_name, script)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_generate_public_demo_packet_writes_shareable_tables(tmp_path: Path) -> None:
    packet_module = _load_script_module("generate_public_demo_packet.py")
    asset_module = _load_script_module("render_public_demo_assets.py")
    readiness_module = _load_script_module("check_public_readiness.py")
    bundle = {
        "artifact_paths": {"evidence_bundle_json": "reports/demo/evidence_bundle.json"},
        "advisor": {
            "candidate_count": 3,
            "risk_mode": "balanced",
            "agent_trace_import_diagnostics": [
                {
                    "source": "agent_trace.jsonl",
                    "input_format": "jsonl",
                    "event_count": 2,
                    "parsed_span_count": 2,
                    "recognized_fields": ["workflow_id", "span_kind", "prefix_key"],
                    "inferred_fields": ["duration_ms"],
                    "missing_recommended_fields": ["cache_hits"],
                }
            ],
            "top_candidates": [
                {
                    "source_type": "agent_trace",
                    "workload_label": "coding-agent",
                    "engine_label": "vllm / unit-coder / pool-a",
                    "config_metadata": {"workflow_family": "coding-agent"},
                    "metrics": {
                        "workflow_count": 2.0,
                        "llm_calls_per_workflow": 1.5,
                        "tool_wait_ratio": 0.25,
                        "repeated_prefix_ratio": 0.5,
                        "cache_reuse_score": 1.0,
                        "task_p95_ms": 9000.0,
                        "joules_per_task": 42.0,
                        "thermal_debt_per_task": 3.0,
                        "serving_context_count": 1.0,
                        "serving_p95_ttft_ms": 80.0,
                        "serving_p95_tpot_ms": 20.0,
                        "serving_cache_hit_ratio": 0.75,
                        "telemetry_window_max_temp_c": 67.0,
                        "telemetry_window_avg_power_w": 220.0,
                    },
                }
            ],
        },
        "validation_checks": [
            {
                "name": "agent_trace_rows_present",
                "status": "pass",
                "value": 1,
                "rationale": "agent rows",
            },
            {
                "name": "agent_trace_import_diagnostics_present",
                "status": "pass",
                "value": 1,
                "rationale": "diagnostics",
            },
            {
                "name": "serving_context_rows_present",
                "status": "pass",
                "value": 1,
                "rationale": "serving rows",
            },
            {
                "name": "agent_serving_join_present",
                "status": "pass",
                "value": 1,
                "rationale": "joined rows",
            },
            {
                "name": "serving_time_overlap_present",
                "status": "pass",
                "value": 1,
                "rationale": "overlap",
            },
            {
                "name": "serving_cache_evidence_present",
                "status": "pass",
                "value": 1,
                "rationale": "cache evidence",
            },
        ],
    }

    bundle_path = tmp_path / "evidence_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    result = packet_module.build_public_demo_packet(
        bundle,
        out_dir=tmp_path / "packet",
        bundle_path=bundle_path,
    )
    asset_result = asset_module.render_public_demo_assets(packet_dir=tmp_path / "packet")
    readiness_report = readiness_module.check_public_readiness(
        packet_dir=tmp_path / "packet",
        repo_root=Path(__file__).resolve().parents[1],
    )

    packet = Path(result["packet_markdown"])
    draft = Path(result["linkedin_draft"])
    manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))

    assert packet.exists()
    assert draft.exists()
    assert (tmp_path / "packet" / "tables" / "import_readiness.csv").exists()
    assert (tmp_path / "packet" / "tables" / "agent_trace_import_diagnostics.csv").exists()
    assert (tmp_path / "packet" / "tables" / "workflow_signals.csv").exists()
    packet_text = packet.read_text(encoding="utf-8")
    draft_text = draft.read_text(encoding="utf-8")
    assert "Screenshot 1: Import Readiness" in packet_text
    assert "Screenshot 2: Agent Trace Import Diagnostics" in packet_text
    assert "Screenshot 3: Workflow Signals" in packet_text
    assert "context profiler" in packet_text
    assert "wasted context" in packet_text
    assert "Production autopilot" in packet_text
    assert "coding-agent" in draft_text
    assert "cache, compact, clear, keep sticky, or prewarm" in draft_text
    assert manifest["readiness_status_counts"] == {"pass": 6}
    assert manifest["outputs"]["visual_assets_md"].endswith("visual_assets.md")
    assert manifest["outputs"]["01_import_readiness"].endswith("01_import_readiness.png")
    assert readiness_report["status"] == "pass"
    assert (tmp_path / "packet" / "public_readiness_check.md").exists()
    manifest_after_readiness = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
    assert manifest_after_readiness["outputs"]["public_readiness_md"].endswith(
        "public_readiness_check.md"
    )
    readiness_checks = {check["name"]: check["status"] for check in readiness_report["checks"]}
    assert readiness_checks["linkedin_draft_claim_safe"] == "pass"
    assert readiness_checks["visual_assets_postable"] == "pass"
    assert readiness_checks["open_source_hygiene_present"] == "pass"
    assert readiness_checks["public_cli_surface_focused"] == "pass"
    assets = [Path(path) for path in asset_result["assets"]]
    assert {asset.name for asset in assets} == {
        "01_import_readiness.png",
        "02_trace_import_diagnostics.png",
        "03_workflow_signals.png",
    }
    for asset in assets:
        image = mpimg.imread(asset)
        assert image.shape[0] > 500
        assert image.shape[1] > 700
        assert image.max() > image.min()
