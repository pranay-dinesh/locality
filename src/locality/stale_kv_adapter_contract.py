from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle_faults import generate_stale_kv_oracle_fault_cases

STALE_KV_ADAPTER_CONTRACT_PACKET_SCHEMA = "locality-stale-kv-adapter-contract-packet-v1"
STALE_KV_ADAPTER_CONTRACT_SCHEMA = "locality-stale-kv-adapter-contract-v1"
STALE_KV_ADAPTER_CONTRACT_MANIFEST_SCHEMA = "locality-stale-kv-adapter-contract-manifest-v1"

AdapterContractPacketStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvAdapterContractPacketReport:
    generated_at_utc: str
    status: AdapterContractPacketStatus
    contract_path: Path
    required_namespace_fields: tuple[str, ...]
    example_count: int
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_adapter_contract_packet(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvAdapterContractPacketReport:
    """Write a shareable adapter integration contract packet."""

    report = profile_stale_kv_adapter_contract_packet(
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_adapter_contract_packet(report)
    _assert_adapter_contract_artifacts_safe(report)
    return report


def profile_stale_kv_adapter_contract_packet(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvAdapterContractPacketReport:
    required_fields = _load_required_namespace_fields(contract_path)
    examples = tuple(generate_stale_kv_oracle_fault_cases(required_fields))
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "json": out_dir / "stale_kv_adapter_contract_packet.json",
        "markdown": out_dir / "stale_kv_adapter_contract_packet.md",
        "contract_json": out_dir / "adapter_contract.json",
        "openapi_json": out_dir / "adapter_openapi.json",
        "examples_jsonl": out_dir / "adapter_conformance_examples.jsonl",
        "manifest_json": out_dir / "manifest.json",
    }
    return StaleKvAdapterContractPacketReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status="pass",
        contract_path=contract_path,
        required_namespace_fields=required_fields,
        example_count=len(examples),
        recommendations=_contract_packet_recommendations(),
        evidence={
            "adapter_boundary": (
                "This packet defines the stale-KV adapter HTTP contract and generated "
                "conformance examples. It does not patch or mutate any serving runtime."
            ),
            "required_endpoint": "POST /v1/stale-kv/adapt",
            "required_conformance_gate": (
                "Run locality stale-kv-adapter-conformance against the live adapter "
                "endpoint before using the adapter for runtime freshness claims."
            ),
            "privacy_boundary": (
                "Packet artifacts contain schema fields, deterministic synthetic examples, "
                "hashes, and integration guidance only. They do not include private source "
                "text, tool results, local paths, or credential-shaped values."
            ),
        },
        outputs=outputs,
    )


def write_stale_kv_adapter_contract_packet(
    report: StaleKvAdapterContractPacketReport,
) -> None:
    examples = tuple(generate_stale_kv_oracle_fault_cases(report.required_namespace_fields))
    contract_payload = _adapter_contract_payload(report)
    openapi_payload = _adapter_openapi_payload(report.required_namespace_fields)
    report.outputs["contract_json"].write_text(
        json.dumps(contract_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["openapi_json"].write_text(
        json.dumps(openapi_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["examples_jsonl"].write_text(
        "\n".join(
            json.dumps(_example_to_dict(example), sort_keys=True)
            for example in examples
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_adapter_contract_packet_markdown(report),
        encoding="utf-8",
    )
    manifest_payload = _manifest_payload(report)
    report.outputs["manifest_json"].write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(stale_kv_adapter_contract_packet_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_adapter_contract_packet_to_dict(
    report: StaleKvAdapterContractPacketReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ADAPTER_CONTRACT_PACKET_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "required_namespace_field_count": len(report.required_namespace_fields),
            "example_count": report.example_count,
            "endpoint": "/v1/stale-kv/adapt",
            "health_endpoint": "/health",
            "conformance_command": (
                "locality stale-kv-adapter-conformance --target-url <adapter_url> --strict"
            ),
        },
        "required_namespace_fields": list(report.required_namespace_fields),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_adapter_contract_packet_markdown(
    report: StaleKvAdapterContractPacketReport,
) -> str:
    lines = [
        "# Locality Stale KV Adapter Contract Packet",
        "",
        f"Status: `{report.status}`",
        "",
        "## Endpoint",
        "",
        "- Health: `GET /health`",
        "- Action: `POST /v1/stale-kv/adapt`",
        "- Required response field: `runtime_action`",
        "- Valid runtime actions: `reuse`, `observe_reuse`, `recompute`, `reject`, `invalidate`",
        "",
        "## Required Namespace Fields",
        "",
    ]
    for field in report.required_namespace_fields:
        lines.append(f"- `{field}`")
    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "| Artifact | Purpose |",
            "|---|---|",
            "| `adapter_contract.json` | Machine-readable adapter contract summary. |",
            "| `adapter_openapi.json` | OpenAPI-style endpoint schema. |",
            "| `adapter_conformance_examples.jsonl` | Deterministic fresh/stale/missing-evidence probes. |",
            "| `manifest.json` | SHA-256 and size metadata for generated artifacts. |",
            "",
            "## Conformance Gate",
            "",
            "```powershell",
            ".venv\\Scripts\\locality.exe stale-kv-adapter-conformance --target-url <adapter_url> --mode enforce --deny-policy recompute --strict",
            "```",
            "",
            "## Boundary",
            "",
            str(report.evidence["adapter_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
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
    lines.append("")
    return "\n".join(lines)


def _adapter_contract_payload(report: StaleKvAdapterContractPacketReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ADAPTER_CONTRACT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "endpoint": {
            "method": "POST",
            "path": "/v1/stale-kv/adapt",
            "health_path": "/health",
            "content_type": "application/json",
        },
        "modes": ["observe", "enforce"],
        "deny_policies": ["recompute", "reject", "invalidate"],
        "runtime_actions": ["observe_reuse", "reuse", "recompute", "reject", "invalidate"],
        "required_namespace_fields": list(report.required_namespace_fields),
        "request_required_fields": [
            "request_id",
            "kv_block_id",
            "tokens",
            "stored_namespace",
            "expected_namespace",
            "stored_source_refs",
            "expected_source_refs",
        ],
        "response_required_fields": [
            "schema",
            "request_id",
            "kv_block_id",
            "mode",
            "oracle_action",
            "oracle_enforce",
            "runtime_action",
            "fail_closed",
            "would_recompute",
            "tokens",
            "mismatch_fields",
            "missing_fields",
        ],
        "semantics": {
            "allow_reuse": "runtime_action must be reuse in enforce mode",
            "deny_reuse": "runtime_action must match deny_policy in enforce mode",
            "deny_missing_namespace": "runtime_action must match deny_policy in enforce mode",
            "observe_mode": "runtime_action must be observe_reuse; would_recompute marks denied cache hits",
        },
        "conformance": {
            "command": "locality stale-kv-adapter-conformance --target-url <adapter_url> --strict",
            "generated_example_count": report.example_count,
        },
        "claim_boundary": (
            "This contract proves only the HTTP adapter boundary. Runtime correctness "
            "requires the serving engine to call the adapter before every KV reuse."
        ),
    }


def _adapter_openapi_payload(required_fields: tuple[str, ...]) -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Locality Stale KV Adapter Contract",
            "version": "1.0.0",
        },
        "paths": {
            "/health": {
                "get": {
                    "responses": {
                        "200": {
                            "description": "Adapter health response.",
                        }
                    }
                }
            },
            "/v1/stale-kv/adapt": {
                "post": {
                    "description": "Return the runtime action for one KV cache-hit reuse candidate.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AdapterRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Sanitized adapter action event.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/AdapterEvent"}
                                }
                            },
                        },
                        "400": {
                            "description": "Malformed JSON request body.",
                        },
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "SourceRef": {
                    "type": "object",
                    "required": ["source_id", "source_kind", "version"],
                    "properties": {
                        "source_id": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "version": {"type": "string"},
                    },
                },
                "Namespace": {
                    "type": "object",
                    "required": list(required_fields),
                    "additionalProperties": True,
                },
                "AdapterRequest": {
                    "type": "object",
                    "required": [
                        "request_id",
                        "kv_block_id",
                        "tokens",
                        "stored_namespace",
                        "expected_namespace",
                        "stored_source_refs",
                        "expected_source_refs",
                    ],
                    "properties": {
                        "request_id": {"type": "string"},
                        "kv_block_id": {"type": "string"},
                        "tokens": {"type": "integer", "minimum": 0},
                        "stored_namespace": {"$ref": "#/components/schemas/Namespace"},
                        "expected_namespace": {"$ref": "#/components/schemas/Namespace"},
                        "stored_source_refs": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/SourceRef"},
                        },
                        "expected_source_refs": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/SourceRef"},
                        },
                    },
                },
                "AdapterEvent": {
                    "type": "object",
                    "required": [
                        "schema",
                        "request_id",
                        "kv_block_id",
                        "mode",
                        "oracle_action",
                        "oracle_enforce",
                        "runtime_action",
                        "fail_closed",
                        "would_recompute",
                        "tokens",
                        "mismatch_fields",
                        "missing_fields",
                    ],
                    "properties": {
                        "schema": {"const": "locality-stale-kv-adapter-event-v1"},
                        "request_id": {"type": "string"},
                        "kv_block_id": {"type": "string"},
                        "mode": {"enum": ["observe", "enforce"]},
                        "oracle_action": {
                            "enum": ["allow_reuse", "deny_reuse", "deny_missing_namespace"]
                        },
                        "oracle_enforce": {"type": "boolean"},
                        "runtime_action": {
                            "enum": [
                                "observe_reuse",
                                "reuse",
                                "recompute",
                                "reject",
                                "invalidate",
                            ]
                        },
                        "fail_closed": {"type": "boolean"},
                        "would_recompute": {"type": "boolean"},
                        "tokens": {"type": "integer", "minimum": 0},
                        "mismatch_fields": {"type": "array", "items": {"type": "string"}},
                        "missing_fields": {"type": "array", "items": {"type": "string"}},
                    },
                },
            }
        },
    }


def _example_to_dict(example: Any) -> dict[str, Any]:
    return {
        "name": example.name,
        "kind": example.kind,
        "expected_oracle_action": example.expected_action,
        "expected_enforce": example.expected_enforce,
        "expected_diagnostic_field": example.expected_diagnostic_field,
        "payload": example.payload,
    }


def _manifest_payload(report: StaleKvAdapterContractPacketReport) -> dict[str, Any]:
    artifact_keys = ("contract_json", "openapi_json", "examples_jsonl", "markdown")
    artifacts = {
        report.outputs[key].name: _artifact_metadata(report.outputs[key])
        for key in artifact_keys
    }
    return {
        "schema": STALE_KV_ADAPTER_CONTRACT_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "artifacts": artifacts,
        "privacy": {
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
    }


def _artifact_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _contract_packet_recommendations() -> tuple[dict[str, str], ...]:
    return (
        {
            "priority": "high",
            "title": "Run conformance against every adapter build",
            "rationale": (
                "The packet defines the HTTP contract, but live runtime claims require "
                "passing the conformance probes against the actual adapter endpoint."
            ),
        },
    )


def _assert_adapter_contract_artifacts_safe(
    report: StaleKvAdapterContractPacketReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV adapter contract packet contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV adapter contract packet contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV adapter contract packet leaked raw text field name: {forbidden}"
            )
