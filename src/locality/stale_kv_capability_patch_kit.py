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

STALE_KV_CAPABILITY_PATCH_KIT_SCHEMA = "locality-stale-kv-capability-patch-kit-v1"
STALE_KV_CAPABILITY_PATCH_KIT_MANIFEST_SCHEMA = (
    "locality-stale-kv-capability-patch-kit-manifest-v1"
)

PatchKitStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvCapabilityPatchKitReport:
    generated_at_utc: str
    status: PatchKitStatus
    contract_path: Path
    required_namespace_fields: tuple[str, ...]
    runtime_target_count: int
    hook_count: int
    required_event_count: int
    verification_command_count: int
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_patch_kit(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityPatchKitReport:
    """Write a provider-neutral patch kit for proof-carrying KV capabilities."""

    report = profile_stale_kv_capability_patch_kit(
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_patch_kit(report)
    _assert_capability_patch_kit_artifacts_safe(report)
    return report


def profile_stale_kv_capability_patch_kit(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityPatchKitReport:
    required_fields = _load_required_namespace_fields(contract_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    hooks = _runtime_hooks()
    event_contracts = _runtime_event_contracts()
    verification_commands = _verification_commands()
    return StaleKvCapabilityPatchKitReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status="pass",
        contract_path=contract_path,
        required_namespace_fields=required_fields,
        runtime_target_count=len(_provider_targets()),
        hook_count=len(hooks),
        required_event_count=len(event_contracts),
        verification_command_count=len(verification_commands),
        recommendations=_recommendations(),
        evidence={
            "patch_boundary": (
                "This kit is an implementer handoff for vLLM, SGLang, LMCache, or "
                "similar OpenAI-compatible serving runtimes. It defines hook points, "
                "event schemas, and verification gates; it is not a provider patch."
            ),
            "enforcement_boundary": (
                "Correctness depends on the serving runtime calling the capability "
                "guard before every KV read and obeying the returned action before "
                "cached KV is materialized."
            ),
            "evidence_boundary": (
                "Passing the kit export only proves the packet is complete. Direct "
                "runtime evidence still requires native KV events plus capability "
                "hook events checked by the native bridge and proof packet."
            ),
            "privacy_boundary": (
                "Artifacts use schemas, synthetic labels, hook names, action names, "
                "and verification commands only. They do not contain raw input text, "
                "tool results, local absolute paths, credentials, or provider secrets."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_patch_kit.json",
            "markdown": out_dir / "stale_kv_capability_patch_kit.md",
            "runtime_hook_interface_py": out_dir / "runtime_hook_interface.py",
            "runtime_event_schema_json": out_dir / "runtime_event_schema.json",
            "vllm_patch_outline_md": out_dir / "vllm_patch_outline.md",
            "sglang_patch_outline_md": out_dir / "sglang_patch_outline.md",
            "lmcache_patch_outline_md": out_dir / "lmcache_patch_outline.md",
            "manifest_json": out_dir / "manifest.json",
        },
    )


def write_stale_kv_capability_patch_kit(
    report: StaleKvCapabilityPatchKitReport,
) -> None:
    report.outputs["runtime_hook_interface_py"].write_text(
        render_runtime_hook_interface_py(report),
        encoding="utf-8",
    )
    report.outputs["runtime_event_schema_json"].write_text(
        json.dumps(_runtime_event_schema_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    outlines = _provider_outlines()
    report.outputs["vllm_patch_outline_md"].write_text(
        outlines["vllm"],
        encoding="utf-8",
    )
    report.outputs["sglang_patch_outline_md"].write_text(
        outlines["sglang"],
        encoding="utf-8",
    )
    report.outputs["lmcache_patch_outline_md"].write_text(
        outlines["lmcache"],
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_patch_kit_markdown(report),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_capability_patch_kit_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_capability_patch_kit_to_dict(
    report: StaleKvCapabilityPatchKitReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_CAPABILITY_PATCH_KIT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "runtime_targets": list(_provider_targets()),
            "runtime_target_count": report.runtime_target_count,
            "hook_count": report.hook_count,
            "required_event_count": report.required_event_count,
            "verification_command_count": report.verification_command_count,
            "required_actions": ["reuse", "recompute", "reject", "invalidate"],
            "required_event_types": [event["event_type"] for event in _runtime_event_contracts()],
            "verification_commands": list(_verification_commands()),
        },
        "required_namespace_fields": list(report.required_namespace_fields),
        "runtime_hooks": list(_runtime_hooks()),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_patch_kit_markdown(
    report: StaleKvCapabilityPatchKitReport,
) -> str:
    lines = [
        "# Locality Stale KV Capability Patch Kit",
        "",
        f"Status: `{report.status}`",
        "",
        "## Scope",
        "",
        str(report.evidence["patch_boundary"]),
        "",
        str(report.evidence["enforcement_boundary"]),
        "",
        str(report.evidence["evidence_boundary"]),
        "",
        "## Runtime Targets",
        "",
        "| Runtime | Patch Surface | Required Proof |",
        "|---|---|---|",
    ]
    for target in _provider_targets():
        surface = _target_surface(target)
        proof = "native KV events plus capability hook events"
        lines.append(f"| `{target}` | {_escape_table(surface)} | {_escape_table(proof)} |")
    lines.extend(
        [
            "",
            "## Required Hooks",
            "",
            "| Hook | Runtime Point | Required Behavior |",
            "|---|---|---|",
        ]
    )
    for hook in _runtime_hooks():
        lines.append(
            "| {name} | {point} | {behavior} |".format(
                name=_escape_table(hook["name"]),
                point=_escape_table(hook["runtime_point"]),
                behavior=_escape_table(hook["required_behavior"]),
            )
        )
    lines.extend(
        [
            "",
            "## Required Event Types",
            "",
            "| Event | Required Fields | Evidence Class |",
            "|---|---|---|",
        ]
    )
    for event in _runtime_event_contracts():
        fields = ", ".join(f"`{field}`" for field in event["required_fields"])
        lines.append(
            "| {event_type} | {fields} | {evidence} |".format(
                event_type=_escape_table(event["event_type"]),
                fields=_escape_table(fields),
                evidence=_escape_table(event["evidence_class"]),
            )
        )
    lines.extend(
        [
            "",
            "## Generated Files",
            "",
            "| File | Purpose |",
            "|---|---|",
            "| `runtime_hook_interface.py` | Provider-neutral Python protocol for the runtime patch. |",
            "| `runtime_event_schema.json` | Machine-readable event contract for proof traces. |",
            "| `vllm_patch_outline.md` | vLLM hook placement checklist. |",
            "| `sglang_patch_outline.md` | SGLang hook placement checklist. |",
            "| `lmcache_patch_outline.md` | LMCache hook placement checklist. |",
            "| `manifest.json` | SHA-256 and size metadata for the generated kit. |",
            "",
            "## Verification Gates",
            "",
            "```powershell",
        ]
    )
    lines.extend(f".venv\\Scripts\\locality.exe {command}" for command in _verification_commands())
    lines.extend(
        [
            "```",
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


def render_runtime_hook_interface_py(report: StaleKvCapabilityPatchKitReport) -> str:
    required_fields = ", ".join(repr(field) for field in report.required_namespace_fields)
    return f'''from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol

RuntimeAction = Literal["reuse", "recompute", "reject", "invalidate"]

ALLOW_REUSE: RuntimeAction = "reuse"
RECOMPUTE: RuntimeAction = "recompute"
REJECT: RuntimeAction = "reject"
INVALIDATE: RuntimeAction = "invalidate"

REQUIRED_NAMESPACE_FIELDS: tuple[str, ...] = ({required_fields},)
REQUIRED_EVENT_TYPES: tuple[str, ...] = (
    "kv_write",
    "capability_check",
    "kv_hit",
    "runtime_outcome",
    "llm_answer",
    "source_mutation",
    "kv_evict",
)


@dataclass(frozen=True)
class SourceRef:
    source_id: str
    source_kind: str
    version: str


@dataclass(frozen=True)
class RuntimeDecision:
    request_id: str
    kv_block_id: str
    runtime_action: RuntimeAction
    cache_read_allowed: bool
    stored_capability: str
    expected_capability: str
    reason: str
    missing_fields: tuple[str, ...] = ()
    mismatch_fields: tuple[str, ...] = ()
    event: Mapping[str, Any] = field(default_factory=dict)


class LocalityKvCapabilityHook(Protocol):
    def on_kv_write(
        self,
        *,
        kv_block_id: str,
        tokens: int,
        namespace: Mapping[str, str],
        source_refs: tuple[SourceRef, ...],
        stored_capability: str,
    ) -> None:
        """Persist capability metadata beside a KV block after prefill."""

    def before_kv_read(
        self,
        *,
        request_id: str,
        kv_block_id: str,
        tokens: int,
        stored_capability: str,
        expected_capability: str,
        namespace: Mapping[str, str],
        source_refs: tuple[SourceRef, ...],
    ) -> RuntimeDecision:
        """Return a fail-closed action before cached KV is materialized."""

    def on_source_mutation(
        self,
        *,
        source_id: str,
        source_kind: str,
        version: str,
    ) -> tuple[str, ...]:
        """Return KV block ids that must be invalidated for this source version."""

    def emit_event(self, event: Mapping[str, Any]) -> None:
        """Emit one sanitized proof event with no raw text, local path, or secret."""
'''


def _runtime_event_schema_payload(report: StaleKvCapabilityPatchKitReport) -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "schema": "locality-stale-kv-capability-runtime-event-schema-v1",
        "generated_at_utc": report.generated_at_utc,
        "title": "Locality proof-carrying KV capability runtime events",
        "type": "object",
        "oneOf": [
            {"$ref": f"#/$defs/{event['event_type']}"}
            for event in _runtime_event_contracts()
        ],
        "$defs": {
            event["event_type"]: _event_schema(event)
            for event in _runtime_event_contracts()
        },
        "privacy_requirements": [
            "hash or otherwise sanitize request, KV, and source identifiers",
            "do not include raw input text",
            "do not include raw tool results",
            "do not include local absolute paths",
            "do not include credentials or request headers",
        ],
        "required_namespace_fields": list(report.required_namespace_fields),
    }


def _event_schema(event: dict[str, Any]) -> dict[str, Any]:
    required_fields = ["event_type", *event["required_fields"]]
    properties = {
        "event_type": {"const": event["event_type"]},
        "request_id": {"type": "string"},
        "kv_block_id": {"type": "string"},
        "tokens": {"type": "integer", "minimum": 0},
        "namespace": {"type": "object", "additionalProperties": {"type": "string"}},
        "source_refs": {"type": "array", "items": {"type": "object"}},
        "stored_capability": {"type": "string", "pattern": "^kvc-v1-[0-9a-f]{24}$"},
        "expected_capability": {"type": "string", "pattern": "^kvc-v1-[0-9a-f]{24}$"},
        "capability_action": {
            "enum": ["allow_reuse", "deny_reuse", "deny_missing_namespace"]
        },
        "runtime_action": {"enum": ["reuse", "recompute", "reject", "invalidate"]},
        "cache_read_allowed": {"type": "boolean"},
        "capability_match": {"type": "boolean"},
        "source_id": {"type": "string"},
        "source_kind": {"type": "string"},
        "version": {"type": "string"},
        "revoked_kv_blocks": {"type": "array", "items": {"type": "string"}},
        "runtime_outcome": {"enum": ["reused", "recomputed", "rejected", "invalidated"]},
    }
    return {
        "type": "object",
        "required": required_fields,
        "properties": {
            key: properties.get(key, {"type": ["string", "number", "boolean", "object", "array"]})
            for key in required_fields
        },
        "additionalProperties": False,
        "evidence_class": event["evidence_class"],
    }


def _provider_outlines() -> dict[str, str]:
    return {
        "vllm": _provider_outline_markdown(
            title="vLLM Proof-Carrying KV Capability Patch Outline",
            runtime="vLLM",
            cache_surface="prefix/KV cache block allocation, lookup, hit materialization, and eviction",
            source_surface="repo/file/tool freshness metadata passed from the agent gateway",
        ),
        "sglang": _provider_outline_markdown(
            title="SGLang Proof-Carrying KV Capability Patch Outline",
            runtime="SGLang",
            cache_surface="radix or prefix cache insert, lookup, hit materialization, and eviction",
            source_surface="session and tool-source freshness metadata carried beside cache entries",
        ),
        "lmcache": _provider_outline_markdown(
            title="LMCache Proof-Carrying KV Capability Patch Outline",
            runtime="LMCache",
            cache_surface="external KV storage, retrieval, load admission, and invalidation",
            source_surface="source-version metadata stored with externally persisted KV blocks",
        ),
    }


def _provider_outline_markdown(
    *,
    title: str,
    runtime: str,
    cache_surface: str,
    source_surface: str,
) -> str:
    verification = "\n".join(f"- `{command}`" for command in _verification_commands())
    return f"""# {title}

## Patch Surface

- Runtime target: `{runtime}`
- Cache surface: {cache_surface}
- Source surface: {source_surface}
- Mutation mode: no provider/runtime state changes unless the runtime explicitly obeys a
  `recompute`, `reject`, or `invalidate` decision before KV reuse.

## Hook Checklist

1. Store `stored_capability` beside each KV block when the runtime writes cache.
2. Run `before_kv_read` after a candidate cache hit is found and before cached KV is used.
3. Deny reads fail-closed when capability evidence is missing, stale, or malformed.
4. Maintain a source-to-KV reverse index for file edits, tool reruns, and source updates.
5. Emit sanitized `kv_write`, `capability_check`, `kv_hit`, `runtime_outcome`,
   `source_mutation`, and `kv_evict` events.

## Verification

{verification}

## Evidence Boundary

This outline is provider-neutral. It names runtime surfaces and proof obligations, not
version-specific internal files. The claim becomes direct only after a patched `{runtime}`
emits native cache events and capability hook events that pass Locality's proof packet.
"""


def _runtime_hooks() -> tuple[dict[str, str], ...]:
    return (
        {
            "name": "on_kv_write",
            "runtime_point": "after prefill stores a KV or prefix-cache block",
            "required_behavior": (
                "persist stored_capability, namespace fields, source refs, token count, "
                "and sanitized block id beside the runtime cache metadata"
            ),
        },
        {
            "name": "before_kv_read",
            "runtime_point": "after a cache candidate is found and before cached KV is used",
            "required_behavior": (
                "compare stored and expected capabilities, then return reuse, recompute, "
                "reject, or invalidate before cache materialization"
            ),
        },
        {
            "name": "on_source_mutation",
            "runtime_point": "when repo files, tool outputs, or indexed sources change",
            "required_behavior": (
                "use a source-to-KV reverse index to find dependent KV blocks and mark "
                "them invalid before later reads"
            ),
        },
        {
            "name": "emit_event",
            "runtime_point": "every cache write, guard decision, cache read, outcome, and eviction",
            "required_behavior": (
                "write sanitized proof events so Locality can distinguish direct from "
                "inferred evidence"
            ),
        },
    )


def _runtime_event_contracts() -> tuple[dict[str, Any], ...]:
    return (
        {
            "event_type": "kv_write",
            "required_fields": [
                "kv_block_id",
                "tokens",
                "namespace",
                "source_refs",
                "stored_capability",
            ],
            "evidence_class": "direct",
        },
        {
            "event_type": "capability_check",
            "required_fields": [
                "request_id",
                "kv_block_id",
                "tokens",
                "stored_capability",
                "expected_capability",
                "capability_action",
                "runtime_action",
                "cache_read_allowed",
                "capability_match",
            ],
            "evidence_class": "direct",
        },
        {
            "event_type": "kv_hit",
            "required_fields": ["request_id", "kv_block_id", "tokens"],
            "evidence_class": "direct",
        },
        {
            "event_type": "runtime_outcome",
            "required_fields": ["request_id", "kv_block_id", "runtime_action", "tokens"],
            "evidence_class": "direct",
        },
        {
            "event_type": "llm_answer",
            "required_fields": ["request_id", "kv_block_id", "runtime_outcome", "tokens"],
            "evidence_class": "direct",
        },
        {
            "event_type": "source_mutation",
            "required_fields": ["source_id", "source_kind", "version"],
            "evidence_class": "direct",
        },
        {
            "event_type": "kv_evict",
            "required_fields": ["kv_block_id", "runtime_action"],
            "evidence_class": "direct",
        },
    )


def _verification_commands() -> tuple[str, ...]:
    return (
        "stale-kv-capability-contract --strict",
        (
            "stale-kv-capability-native-bridge --native-events <runtime_cache.jsonl> "
            "--capability-events <capability_hooks.jsonl> --strict"
        ),
        "stale-kv-capability-proof --trace <normalized_trace.jsonl> --strict",
        "stale-kv-capability-adversary-suite --strict",
    )


def _provider_targets() -> tuple[str, ...]:
    return ("vLLM", "SGLang", "LMCache")


def _target_surface(target: str) -> str:
    surfaces = {
        "vLLM": "prefix/KV block write, lookup, hit materialization, eviction",
        "SGLang": "radix/prefix cache insert, lookup, hit materialization, eviction",
        "LMCache": "external KV store, retrieve, load admission, invalidation",
    }
    return surfaces[target]


def _recommendations() -> tuple[dict[str, str], ...]:
    return (
        {
            "priority": "high",
            "title": "Patch the pre-read path first",
            "rationale": (
                "A trace-only integration can detect stale reuse after the fact; the "
                "breakthrough requires a guard that runs before cached KV is used."
            ),
        },
        {
            "priority": "high",
            "title": "Emit native cache events and capability events together",
            "rationale": (
                "Locality can only call evidence direct when the runtime proves both "
                "the guard decision and the later cache outcome."
            ),
        },
        {
            "priority": "medium",
            "title": "Keep provider outlines version-neutral until patch time",
            "rationale": (
                "Serving runtimes move quickly; stable hook obligations are more useful "
                "than stale file-name advice in a public packet."
            ),
        },
    )


def _manifest_payload(report: StaleKvCapabilityPatchKitReport) -> dict[str, Any]:
    artifact_keys = (
        "json",
        "markdown",
        "runtime_hook_interface_py",
        "runtime_event_schema_json",
        "vllm_patch_outline_md",
        "sglang_patch_outline_md",
        "lmcache_patch_outline_md",
    )
    return {
        "schema": STALE_KV_CAPABILITY_PATCH_KIT_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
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


def _assert_capability_patch_kit_artifacts_safe(
    report: StaleKvCapabilityPatchKitReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability patch kit contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability patch kit contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability patch kit leaked raw text field name: {forbidden}"
            )
