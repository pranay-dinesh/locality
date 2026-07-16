from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_capability import KvCapabilityDecision, evaluate_stale_kv_capability
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields

STALE_KV_CAPABILITY_CONTRACT_PACKET_SCHEMA = (
    "locality-stale-kv-capability-contract-packet-v1"
)
STALE_KV_CAPABILITY_CONTRACT_SCHEMA = "locality-stale-kv-capability-runtime-contract-v1"
STALE_KV_CAPABILITY_CONTRACT_MANIFEST_SCHEMA = (
    "locality-stale-kv-capability-contract-manifest-v1"
)

CapabilityContractPacketStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvCapabilityContractPacketReport:
    generated_at_utc: str
    status: CapabilityContractPacketStatus
    contract_path: Path
    required_namespace_fields: tuple[str, ...]
    example_count: int
    runtime_obligation_count: int
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_contract_packet(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityContractPacketReport:
    """Write a shareable proof-carrying KV capability runtime contract packet."""

    report = profile_stale_kv_capability_contract_packet(
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_contract_packet(report)
    _assert_capability_contract_artifacts_safe(report)
    return report


def profile_stale_kv_capability_contract_packet(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityContractPacketReport:
    required_fields = _load_required_namespace_fields(contract_path)
    examples = _capability_contract_examples(required_fields)
    obligations = _runtime_obligations()
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "json": out_dir / "stale_kv_capability_contract_packet.json",
        "markdown": out_dir / "stale_kv_capability_contract_packet.md",
        "contract_json": out_dir / "capability_contract.json",
        "openapi_json": out_dir / "capability_openapi.json",
        "examples_jsonl": out_dir / "capability_examples.jsonl",
        "manifest_json": out_dir / "manifest.json",
    }
    return StaleKvCapabilityContractPacketReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status="pass",
        contract_path=contract_path,
        required_namespace_fields=required_fields,
        example_count=len(examples),
        runtime_obligation_count=len(obligations),
        recommendations=_capability_contract_recommendations(),
        evidence={
            "contract_boundary": (
                "This packet defines the runtime contract for proof-carrying KV "
                "capabilities. It is a handoff artifact for vLLM, SGLang, LMCache, "
                "or OpenAI-compatible serving patches; it does not mutate a runtime."
            ),
            "enforcement_boundary": (
                "The mechanism is only enforceable if the serving runtime stores a "
                "capability on KV write, checks the current expected capability before "
                "every KV read, and obeys the fail-closed action before materializing KV."
            ),
            "evidence_boundary": (
                "Direct evidence requires pre-read capability-check events plus native "
                "KV read/evict/recompute/reject events. Missing direct events should be "
                "reported as inferred or unavailable, never as proof."
            ),
            "privacy_boundary": (
                "Packet artifacts contain schema fields, deterministic synthetic examples, "
                "hash-like capability tags, and integration guidance only. They do not "
                "include raw prompt text, tool output, source text, local paths, or secrets."
            ),
        },
        outputs=outputs,
    )


def write_stale_kv_capability_contract_packet(
    report: StaleKvCapabilityContractPacketReport,
) -> None:
    examples = _capability_contract_examples(report.required_namespace_fields)
    contract_payload = _capability_contract_payload(report)
    openapi_payload = _capability_openapi_payload(report.required_namespace_fields)
    report.outputs["contract_json"].write_text(
        json.dumps(contract_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["openapi_json"].write_text(
        json.dumps(openapi_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["examples_jsonl"].write_text(
        "\n".join(json.dumps(example, sort_keys=True) for example in examples) + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_contract_packet_markdown(report),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_capability_contract_packet_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def stale_kv_capability_contract_packet_to_dict(
    report: StaleKvCapabilityContractPacketReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_CAPABILITY_CONTRACT_PACKET_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "required_namespace_field_count": len(report.required_namespace_fields),
            "runtime_obligation_count": report.runtime_obligation_count,
            "example_count": report.example_count,
            "capability_check_endpoint": "/v1/stale-kv/capability/check",
            "source_mutation_endpoint": "/v1/stale-kv/capability/revoke",
            "verification_commands": [
                "locality stale-kv-capability-check --request <requests.jsonl> --strict",
                "locality stale-kv-capability-cache-check --request <requests.jsonl> --strict",
                "locality stale-kv-capability-revocation-check --trace <trace.jsonl> --strict",
                "locality stale-kv-runtime-proof --trace <runtime_trace.jsonl> --strict",
            ],
        },
        "required_namespace_fields": list(report.required_namespace_fields),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_contract_packet_markdown(
    report: StaleKvCapabilityContractPacketReport,
) -> str:
    lines = [
        "# Locality Stale KV Capability Runtime Contract Packet",
        "",
        f"Status: `{report.status}`",
        "",
        "## Runtime Contract",
        "",
        "- Check endpoint: `POST /v1/stale-kv/capability/check`",
        "- Mutation endpoint: `POST /v1/stale-kv/capability/revoke`",
        "- Capability token format: `kvc-v1-<24 lowercase hex chars>`",
        "- Fail-closed actions: `recompute`, `reject`, `invalidate`",
        "",
        "## Runtime Obligations",
        "",
        "| Obligation | Hook Point | Required Behavior |",
        "|---|---|---|",
    ]
    for obligation in _runtime_obligations():
        lines.append(
            "| {obligation} | {hook} | {behavior} |".format(
                obligation=_escape_table(obligation["id"]),
                hook=_escape_table(obligation["hook_point"]),
                behavior=_escape_table(obligation["required_behavior"]),
            )
        )
    lines.extend(
        [
            "",
            "## Required Namespace Fields",
            "",
        ]
    )
    for field in report.required_namespace_fields:
        lines.append(f"- `{field}`")
    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "| Artifact | Purpose |",
            "|---|---|",
            "| `capability_contract.json` | Machine-readable runtime patch obligations. |",
            "| `capability_openapi.json` | OpenAPI-style schemas for check and revocation calls. |",
            "| `capability_examples.jsonl` | Deterministic fresh/stale/tamper/missing/revoke examples. |",
            "| `manifest.json` | SHA-256 and size metadata for generated artifacts. |",
            "",
            "## Verification Gates",
            "",
            "```powershell",
            ".venv\\Scripts\\locality.exe stale-kv-capability-cache-check --request <requests.jsonl> --strict",
            ".venv\\Scripts\\locality.exe stale-kv-capability-revocation-check --trace <trace.jsonl> --strict",
            ".venv\\Scripts\\locality.exe stale-kv-runtime-proof --trace <runtime_trace.jsonl> --strict",
            "```",
            "",
            "## Boundary",
            "",
            str(report.evidence["contract_boundary"]),
            "",
            str(report.evidence["enforcement_boundary"]),
            "",
            str(report.evidence["evidence_boundary"]),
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


def _capability_contract_payload(
    report: StaleKvCapabilityContractPacketReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_CAPABILITY_CONTRACT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "capability_token": {
            "format": "kvc-v1-<24 lowercase hex chars>",
            "inputs": [
                "stored_or_expected_namespace_key",
                "source_refs",
                "tokens",
                "freshness_contract_required_fields",
            ],
            "comparison_rule": (
                "allow KV read only when stored_capability equals the current "
                "expected_capability and all capability evidence is valid"
            ),
        },
        "runtime_obligations": _runtime_obligations(),
        "runtime_actions": {
            "allow": ["reuse"],
            "deny": ["recompute", "reject", "invalidate"],
            "default_deny_policy": "recompute",
        },
        "event_requirements": _event_requirements(),
        "evidence_classes": {
            "direct": [
                "capability_check event emitted before a native kv_hit/cache_read",
                "runtime_outcome event showing reuse, recompute, reject, or invalidate",
                "kv_evict or request_rejected event after invalidate/reject actions",
            ],
            "inferred": [
                "absence of kv_hit after recompute only when paired with runtime_outcome",
                "token savings or waste estimates derived from timing counters",
            ],
            "unavailable": [
                "cache correctness claims without pre-read hook and native runtime events",
            ],
        },
        "required_namespace_fields": list(report.required_namespace_fields),
        "privacy_requirements": [
            "do not send raw prompt text",
            "do not send raw source text",
            "do not send raw tool output",
            "do not send local absolute paths",
            "do not send secrets or headers",
            "hash or basename identifiers before writing shareable artifacts",
        ],
        "verification": {
            "capability_check": (
                "locality stale-kv-capability-check --request <requests.jsonl> --strict"
            ),
            "cache_guard": (
                "locality stale-kv-capability-cache-check --request <requests.jsonl> --strict"
            ),
            "revocation_index": (
                "locality stale-kv-capability-revocation-check --trace <trace.jsonl> --strict"
            ),
            "runtime_proof": (
                "locality stale-kv-runtime-proof --trace <runtime_trace.jsonl> --strict"
            ),
        },
        "claim_boundary": (
            "Passing this contract packet proves that the integration surface is well "
            "specified. Runtime correctness still requires traces proving the patched "
            "serving engine called the capability guard before every KV read."
        ),
    }


def _capability_openapi_payload(required_fields: tuple[str, ...]) -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Locality Stale KV Capability Runtime Contract",
            "version": "1.0.0",
        },
        "paths": {
            "/v1/stale-kv/capability/check": {
                "post": {
                    "description": (
                        "Return the proof-carrying KV capability decision for one "
                        "candidate cache read."
                    ),
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/CapabilityCheckRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Sanitized capability check event.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/CapabilityCheckEvent"}
                                }
                            },
                        }
                    },
                }
            },
            "/v1/stale-kv/capability/revoke": {
                "post": {
                    "description": (
                        "Notify the runtime that source evidence changed and dependent "
                        "KV blocks must be revoked or invalidated before later reads."
                    ),
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SourceMutationRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Sanitized source-to-KV revocation event.",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/SourceMutationEvent"}
                                }
                            },
                        }
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "Namespace": {
                    "type": "object",
                    "required": list(required_fields),
                    "additionalProperties": True,
                },
                "SourceRef": {
                    "type": "object",
                    "required": ["source_id", "source_kind", "version"],
                    "properties": {
                        "source_id": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "version": {"type": "string"},
                    },
                },
                "CapabilityCheckRequest": {
                    "type": "object",
                    "required": [
                        "request_id",
                        "kv_block_id",
                        "tokens",
                        "stored_namespace",
                        "expected_namespace",
                        "stored_source_refs",
                        "expected_source_refs",
                        "stored_capability",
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
                        "stored_capability": {
                            "type": "string",
                            "pattern": "^kvc-v1-[0-9a-f]{24}$",
                        },
                    },
                },
                "CapabilityCheckEvent": {
                    "type": "object",
                    "required": [
                        "schema",
                        "request_id",
                        "kv_block_id",
                        "capability_action",
                        "runtime_action",
                        "stored_capability",
                        "expected_capability",
                        "capability_match",
                        "fail_closed",
                        "cache_read_allowed",
                        "missing_fields",
                        "mismatch_fields",
                    ],
                    "properties": {
                        "schema": {"const": "locality-stale-kv-capability-event-v1"},
                        "request_id": {"type": "string"},
                        "kv_block_id": {"type": "string"},
                        "capability_action": {
                            "enum": ["allow_reuse", "deny_reuse", "deny_missing_namespace"]
                        },
                        "runtime_action": {
                            "enum": ["reuse", "recompute", "reject", "invalidate"]
                        },
                        "stored_capability": {"type": "string"},
                        "expected_capability": {"type": "string"},
                        "capability_match": {"type": "boolean"},
                        "fail_closed": {"type": "boolean"},
                        "cache_read_allowed": {"type": "boolean"},
                        "tokens": {"type": "integer", "minimum": 0},
                        "missing_fields": {"type": "array", "items": {"type": "string"}},
                        "mismatch_fields": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "SourceMutationRequest": {
                    "type": "object",
                    "required": ["source_id", "source_kind", "version"],
                    "properties": {
                        "source_id": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "version": {"type": "string"},
                    },
                },
                "SourceMutationEvent": {
                    "type": "object",
                    "required": [
                        "schema",
                        "source_id",
                        "source_kind",
                        "version",
                        "revoked_kv_blocks",
                        "runtime_action",
                    ],
                    "properties": {
                        "schema": {"const": "locality-stale-kv-capability-revocation-event-v1"},
                        "source_id": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "version": {"type": "string"},
                        "revoked_kv_blocks": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "runtime_action": {"enum": ["invalidate"]},
                    },
                },
            }
        },
    }


def _runtime_obligations() -> list[dict[str, str]]:
    return [
        {
            "id": "store_capability_on_kv_write",
            "hook_point": "KV block write after prefill",
            "required_behavior": (
                "Compute and persist stored_capability from namespace evidence, "
                "source refs, and token count beside the KV block metadata."
            ),
        },
        {
            "id": "check_capability_before_kv_read",
            "hook_point": "KV cache hit before materializing cached keys/values",
            "required_behavior": (
                "Recompute expected_capability from current source evidence and deny "
                "the read unless it exactly matches the stored capability."
            ),
        },
        {
            "id": "fail_closed_on_missing_or_invalid_evidence",
            "hook_point": "Capability guard error path",
            "required_behavior": (
                "Treat missing namespace fields, missing source refs, malformed "
                "capabilities, and tampered capability tags as denied reuse."
            ),
        },
        {
            "id": "revoke_on_source_mutation",
            "hook_point": "Repo/file/tool source update or rerun",
            "required_behavior": (
                "Maintain a reverse index from source ids to KV blocks and invalidate "
                "dependent blocks when the source version changes."
            ),
        },
        {
            "id": "emit_proof_events",
            "hook_point": "Runtime trace/log emission",
            "required_behavior": (
                "Emit sanitized capability_check, kv_hit/cache_read, kv_evict, "
                "request_rejected, and runtime_outcome events so Locality can verify "
                "that denied capabilities did not read cache."
            ),
        },
    ]


def _event_requirements() -> list[dict[str, Any]]:
    return [
        {
            "event_type": "capability_check",
            "required_fields": [
                "request_id",
                "kv_block_id",
                "tokens",
                "capability_action",
                "runtime_action",
                "stored_capability",
                "expected_capability",
                "capability_match",
                "missing_fields",
                "mismatch_fields",
            ],
        },
        {
            "event_type": "kv_write",
            "required_fields": [
                "kv_block_id",
                "tokens",
                "namespace",
                "source_refs",
                "stored_capability",
            ],
        },
        {
            "event_type": "kv_hit",
            "required_fields": ["request_id", "kv_block_id", "tokens"],
        },
        {
            "event_type": "runtime_outcome",
            "required_fields": ["request_id", "kv_block_id", "runtime_action", "tokens"],
        },
        {
            "event_type": "source_mutation",
            "required_fields": ["source_id", "source_kind", "version"],
        },
    ]


def _capability_contract_examples(required_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    examples.append(
        _decision_example(
            name="fresh_capability_allow",
            payload=_capability_request(
                request_id="req-capability-contract-fresh",
                kv_block_id="kv-capability-contract-fresh",
                tokens=256,
            ),
            required_fields=required_fields,
            runtime_action="reuse",
            notes="Stored capability matches current expected capability.",
        )
    )
    examples.append(
        _decision_example(
            name="stale_capability_mismatch",
            payload=_capability_request(
                request_id="req-capability-contract-stale",
                kv_block_id="kv-capability-contract-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=640,
            ),
            required_fields=required_fields,
            runtime_action="recompute",
            notes="Stored capability differs from the current expected capability.",
        )
    )
    tampered_payload = _capability_request(
        request_id="req-capability-contract-tampered",
        kv_block_id="kv-capability-contract-tampered",
        tokens=384,
    )
    tampered_payload["stored_capability"] = "kvc-v1-000000000000000000000000"
    examples.append(
        _decision_example(
            name="tampered_stored_capability",
            payload=tampered_payload,
            required_fields=required_fields,
            runtime_action="reject",
            notes="Provided stored capability does not match the computed evidence.",
        )
    )
    missing_payload = _capability_request(
        request_id="req-capability-contract-missing",
        kv_block_id="kv-capability-contract-missing",
        tokens=128,
    )
    missing_payload.pop("expected_source_refs")
    examples.append(
        _decision_example(
            name="missing_source_evidence",
            payload=missing_payload,
            required_fields=required_fields,
            runtime_action="recompute",
            notes="Missing current source evidence fails closed before cache read.",
        )
    )
    examples.append(_revocation_example(required_fields))
    return examples


def _decision_example(
    *,
    name: str,
    payload: dict[str, Any],
    required_fields: tuple[str, ...],
    runtime_action: str,
    notes: str,
) -> dict[str, Any]:
    decision = evaluate_stale_kv_capability(payload, required_fields=required_fields)
    payload_with_capability = dict(payload)
    if "stored_capability" not in payload_with_capability and decision.evidence_complete:
        payload_with_capability["stored_capability"] = decision.stored_capability
    if "expected_capability" not in payload_with_capability and decision.evidence_complete:
        payload_with_capability["expected_capability"] = decision.expected_capability
    final_decision = evaluate_stale_kv_capability(
        payload_with_capability,
        required_fields=required_fields,
    )
    return {
        "schema": "locality-stale-kv-capability-contract-example-v1",
        "name": name,
        "kind": _example_kind(final_decision),
        "evidence_level": "direct",
        "payload": payload_with_capability,
        "expected_decision": _decision_to_dict(final_decision, runtime_action=runtime_action),
        "notes": notes,
    }


def _revocation_example(required_fields: tuple[str, ...]) -> dict[str, Any]:
    initial = _capability_request(
        request_id="req-capability-contract-revocation-write",
        kv_block_id="kv-capability-contract-revoked-v1",
        tokens=512,
    )
    initial_decision = evaluate_stale_kv_capability(initial, required_fields=required_fields)
    current = _capability_request(
        request_id="req-capability-contract-revocation-current",
        kv_block_id="kv-capability-contract-current-v2",
        stored_version="v2",
        expected_version="v2",
        generation="gen-002",
        tokens=640,
    )
    current_decision = evaluate_stale_kv_capability(current, required_fields=required_fields)
    source_ref_v1 = initial["stored_source_refs"][0]
    source_ref_v2 = current["expected_source_refs"][0]
    return {
        "schema": "locality-stale-kv-capability-contract-example-v1",
        "name": "source_mutation_revocation",
        "kind": "source_mutation_revocation",
        "evidence_level": "direct",
        "events": [
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-capability-contract-revoked-v1",
                "tokens": 512,
                "namespace": initial["stored_namespace"],
                "source_refs": [source_ref_v1],
                "stored_capability": initial_decision.stored_capability,
            },
            {
                "event_type": "source_mutation",
                "source_id": source_ref_v2["source_id"],
                "source_kind": source_ref_v2["source_kind"],
                "version": source_ref_v2["version"],
            },
            {
                "event_type": "kv_evict",
                "kv_block_id": "kv-capability-contract-revoked-v1",
                "runtime_action": "invalidate",
                "reason": "source_mutation_revoked_capability",
            },
            {
                "event_type": "kv_write",
                "kv_block_id": "kv-capability-contract-current-v2",
                "tokens": 640,
                "namespace": current["stored_namespace"],
                "source_refs": [source_ref_v2],
                "stored_capability": current_decision.stored_capability,
            },
        ],
        "expected_decision": {
            "runtime_action": "invalidate",
            "revoked_kv_blocks": ["kv-capability-contract-revoked-v1"],
            "post_revocation_cache_reads_allowed": 0,
            "current_capability": current_decision.expected_capability,
        },
        "notes": "A source version change invalidates older dependent KV blocks before reads.",
    }


def _capability_request(
    *,
    request_id: str,
    kv_block_id: str,
    stored_version: str = "v1",
    expected_version: str = "v1",
    generation: str = "gen-001",
    tokens: int,
) -> dict[str, Any]:
    source_id = "source-capability-contract-demo"
    return {
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "stored_namespace": _namespace(generation=generation),
        "expected_namespace": _namespace(generation=generation),
        "stored_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": stored_version,
            }
        ],
        "expected_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": expected_version,
            }
        ],
    }


def _namespace(*, generation: str) -> dict[str, str]:
    return {
        "model_id": "qwen-coder-7b",
        "engine_version": "vllm-demo",
        "tokenizer_id": "qwen-tokenizer-demo",
        "chat_template_id": "chatml-demo",
        "adapter_id": "none",
        "tenant_scope": "tenant-demo",
        "cache_generation": generation,
        "prompt_role": "user",
        "token_position": "0:640",
        "attention_mask": "causal",
        "kv_layout": "paged-v1",
    }


def _example_kind(decision: KvCapabilityDecision) -> str:
    if not decision.evidence_complete:
        return "missing_evidence_deny"
    if not decision.stored_capability_valid or not decision.expected_capability_valid:
        return "tampered_capability_deny"
    if decision.capability_match:
        return "fresh_capability_allow"
    return "stale_capability_deny"


def _decision_to_dict(
    decision: KvCapabilityDecision,
    *,
    runtime_action: str,
) -> dict[str, Any]:
    return {
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "oracle_action": decision.oracle_action,
        "capability_action": decision.capability_action,
        "runtime_action": runtime_action,
        "stored_capability": decision.stored_capability,
        "expected_capability": decision.expected_capability,
        "capability_match": decision.capability_match,
        "evidence_complete": decision.evidence_complete,
        "stored_capability_valid": decision.stored_capability_valid,
        "expected_capability_valid": decision.expected_capability_valid,
        "fail_closed": decision.capability_action != "allow_reuse",
        "cache_read_allowed": decision.capability_action == "allow_reuse",
        "missing_fields": list(decision.missing_fields),
        "mismatch_fields": list(decision.mismatch_fields),
        "tokens": decision.tokens,
        "reason": decision.reason,
    }


def _manifest_payload(report: StaleKvCapabilityContractPacketReport) -> dict[str, Any]:
    artifact_keys = ("contract_json", "openapi_json", "examples_jsonl", "markdown")
    artifacts = {
        report.outputs[key].name: _artifact_metadata(report.outputs[key])
        for key in artifact_keys
    }
    return {
        "schema": STALE_KV_CAPABILITY_CONTRACT_MANIFEST_SCHEMA,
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


def _capability_contract_recommendations() -> tuple[dict[str, str], ...]:
    return (
        {
            "priority": "high",
            "title": "Patch the pre-read path, not only the observer path",
            "rationale": (
                "Capability correctness requires the guard to run before cached KV is "
                "materialized; after-the-fact trace analysis can only diagnose misses."
            ),
        },
        {
            "priority": "high",
            "title": "Wire source mutation revocation before live reuse",
            "rationale": (
                "A capability tag prevents stale reads at lookup time, but a reverse "
                "source-to-KV index removes dead blocks earlier and lowers retry waste."
            ),
        },
        {
            "priority": "medium",
            "title": "Keep proof events sanitized and complete",
            "rationale": (
                "Locality can only label evidence as direct when capability checks and "
                "runtime outcomes are present without raw prompt, tool, or path payloads."
            ),
        },
    )


def _assert_capability_contract_artifacts_safe(
    report: StaleKvCapabilityContractPacketReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability contract packet contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability contract packet contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability contract packet leaked raw text field name: {forbidden}"
            )
