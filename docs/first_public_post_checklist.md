# GPUalpha First Public Post Checklist

Status: practical posting checklist
Audience: project owner before posting on LinkedIn

## Regenerate The Packet

From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/create_public_demo_packet.ps1
```

This refreshes the joined-context telemetry fixture, strict design-partner
evidence bundle, public packet, CSV tables, PNG cards, LinkedIn draft, and
public-readiness report.

## Green-Light Checks

Open:

- `reports/public_demo_packet/public_readiness_check.md`
- `reports/public_demo_packet/linkedin_post_draft.md`
- `reports/public_demo_packet/assets/01_import_readiness.png`
- `reports/public_demo_packet/assets/02_trace_import_diagnostics.png`
- `reports/public_demo_packet/assets/03_workflow_signals.png`

Post only when the readiness report says `pass`.

The readiness gate also checks the open-source basics: `LICENSE`, `NOTICE`,
`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, CI, and the
architecture overview.

## Attach These Cards

Use the PNG cards in this order:

1. `01_import_readiness.png`
2. `02_trace_import_diagnostics.png`
3. `03_workflow_signals.png`

The cards are meant to show that GPUalpha has a reproducible read-only evidence
packet. They are not benchmark proof.

## Keep The Caption Honest

Safe wording:

- read-only advisor,
- agent workflow traces,
- serving context,
- GPU telemetry overlap,
- import diagnostics,
- manual recommendations before autopilot.

Avoid:

- production autopilot,
- new inference engine,
- beats vLLM/SGLang,
- proven production cost or latency wins,
- automatic routing or power-cap changes.

## Good First Ask

End with a design-partner ask:

```text
If you run agentic workloads on vLLM, SGLang, or a similar stack, I would love
sanitized traces to test the read-only advisor path. I do not need prompts,
outputs, customer text, or secrets: just workflow/session/span shape, model and
engine labels, token counts, timestamps, prefix/cache hashes, serving metrics,
and optional GPU telemetry.
```
