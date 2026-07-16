# Locality Connect

`locality connect` is the live advisory loop for Locality. It sits in front of
an OpenAI-compatible endpoint, writes the same sanitized packet traces as the
gateway, and periodically turns the current request window into a dry-run
AutoLocality recommendation.

It is not a production autopilot, a GPU provider control plane, or a replacement
for vLLM, SGLang, LMCache, Dynamo, Ray Serve, or a gateway such as LiteLLM. It
is a local evidence loop for agent-serving policy discovery.

## Quickstart

Start a local vLLM server:

```powershell
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 --port 8000 --generation-config vllm --enable-prefix-caching
```

Start Locality Connect in front of it:

```powershell
.venv\Scripts\locality.exe connect --target http://127.0.0.1:8000/v1 --metrics http://127.0.0.1:8000/metrics --port 8088
```

Point the agent or SDK at:

```text
http://127.0.0.1:8088/v1
```

Locality writes:

```text
runs/locality_connect_<timestamp>/
  packet/
    agent_trace.jsonl
    request_dump.jsonl
  current_window/
    agent_trace.jsonl
  live_window_report.json
  live_window_report.md
  current_recommendation.json
  experiment_plan.json
  experiment_plan.md
  runtime_control_state.json
  runtime_control_state.md
  connector_contract.json
  connector_contract.md
  validation_handoff.json
  validation_handoff.md
  window_history.jsonl
  window_history.tsv
  window_history_summary.json
  window_history_summary.md
  validation_history.jsonl
  validation_history.tsv
  validation_history_summary.json
  validation_history_summary.md
  autolocality/
    policy_autotune_report.json
    policy_autotune_report.md
    results.tsv
    progress.json
    best_policy.json
  windows/
    <timestamp>/
      live_window_report.json
      current_recommendation.json
      experiment_plan.json
      runtime_control_state.json
      connector_contract.json
      validation_handoff.json
```

`current_recommendation.json` is the machine-readable handoff. It is always
dry-run advisory in v1. When AutoLocality has enough live-window evidence, it
also includes `optimization_hypothesis`: the compact phase/prefix/decode waste
signals, policy opportunities, and predicted deltas against the best baseline.
`connector_control` is explicit about the boundary: runtime mutation is not
allowed from this artifact; the strongest next action is controlled validation.

`experiment_plan.json` and `experiment_plan.md` are the connector-facing action
plan. They name the candidate policy, the required round-robin and
session-affinity baselines, success metrics such as prefix-hit, warm TTFT, p95
TTFT, token rate, switches, and worker imbalance, plus guardrails for dry-run
control, privacy, provider-context consistency, and history stability. A plan is
`ready` only when the live window can support a controlled validation run; thin
or unsupported windows carry blockers instead.

`runtime_control_state.json` and `runtime_control_state.md` are the external
wrapper polling contract. They collapse the latest recommendation, experiment
plan, validation handoff, and validation history into one conservative state
such as `observing`, `stabilizing`, `validation-ready`, `hold`, `validated`, or
`rollback-required`. The allowed next action tells a sandbox whether to keep
observing, collect a controlled comparison, hold for follow-up validation, or
revert an externally applied candidate. Locality still does not mutate provider
state from this artifact.

`connector_contract.json` and `.md` are the provider-sandbox integration
contract. They name the local endpoints to poll, the wrapper action for each
control state, the required evidence artifacts, and the command templates for
checking, validating, and archiving a run. This is the narrow connector surface
for cloud or local GPU wrappers: consume the contract and control state, keep
traffic observe-only by default, and treat any candidate as unpromoted until the
evidence packet passes review.

`live_window_report.json` also includes a `validation_readiness` block. It
separates smoke-test windows from windows that have enough sanitized,
proxy-visible evidence to justify a controlled live validation comparison.
`current_recommendation.json` carries the same readiness summary so downstream
tools do not have to infer claim strength from the recommendation status alone.

`validation_handoff.json` and `validation_handoff.md` are the next-step bridge.
When a window is validation-ready, they name the predicted policy, the live
probe policy set, the comparison summary to collect, and the
`policy-validation-ledger` command template. The handoff's `commands.collect`
entries are concrete per-policy probe commands for `round-robin`,
`session-affinity`, and `agent-locality-lease`; replace only `<base-urls>`,
`<model>`, and `<connect-run>` before running them. If AutoLocality's
`pause_resume_validation` block finds real-pause sensitivity, the handoff adds
`resume-aware-locality-lease` as a fourth validation arm. When the window is
still thin, the handoff lists blockers instead of pretending a policy claim is
ready.
It also includes `history_stability`, which requires repeated validation-ready
windows before labeling the evidence stable enough for stronger claims. The
handoff repeats `optimization_hypothesis` and `connector_control` from the
current recommendation, plus the exact `experiment_plan`, so external connector
shells can render the rationale, trial arms, success metrics, and non-mutating
boundary from one artifact.

`window_history.jsonl` and `window_history.tsv` record one compact row per
analysis refresh. Use them to see whether the recommendation is stable across
windows, whether p95 latency is moving, and whether repeated-prefix or
cold-prefix proxy signals are changing. Each history row also records
`claim_readiness`, so long-running connector output can show when the evidence
crossed from smoke-only to validation-ready.

`window_history_summary.json` and `window_history_summary.md` summarize that
trail with recommendation stability, policy flip count, latest policy streak,
claim-readiness counts, readiness streaks, and first-to-latest latency/cache
proxy trends.

After `connect-validate` runs, `validation_history.jsonl` and
`validation_history.tsv` append one compact row per validation verdict. The
matching `validation_history_summary.json/.md` exposes the latest verdict,
plan-evaluation status, original plan candidate, any planned refinement,
selected policy, observed winner, and primary metric pass/tie/fail counts
without storing raw prompts or raw metrics bodies.

Validate a completed run before sharing it or treating its handoff as evidence:

```powershell
.venv\Scripts\locality.exe connect-check --run runs\locality_connect_<timestamp> --strict
```

The check writes `live_connect_check.json` and `live_connect_check.md`. A single
ready window can still warn under `--strict`; repeat the window until
`history_stability.stable_enough_for_claim` is true before making stronger
claims. The check also scans the shareable JSON artifacts for raw-text field
names, local paths, and common secret patterns instead of trusting privacy flags
alone. It also verifies that `current_recommendation.json` keeps
`connector_control.runtime_mutation_allowed=false` and carries the compact
optimization hypothesis expected for its recommendation status. The validator
checks that `experiment_plan.json` is dry-run, controlled-validation scoped, and
matches the copies embedded in the recommendation and handoff. The validator
also checks that `provider_context` labels match between the live-window report
and validation handoff, so a packet cannot silently mix provider/GPU context.
It also verifies that `connector_contract.json` agrees with
`runtime_control_state.json` on the original plan candidate, selected
candidate, and validation-history fields that an external wrapper would poll.

After collecting the comparison summary named in `validation_handoff.json`, join
it back to the live connector prediction:

```powershell
.venv\Scripts\locality.exe connect-validate --run runs\locality_connect_<timestamp> --validation reports\agent_locality_compare\agent_locality_lease_comparison_summary.json --out reports\locality_live_validation_ledger
```

`connect-validate` runs the connector check first, then feeds
`autolocality/best_policy.json` into `policy-validation-ledger`. By default it
requires the history-stability gate to pass. Its output directory contains a
self-contained `connect_check/`, `policy_validation_ledger.json/.md`, and
`live_connect_validation_summary.json/.md`. The summary includes the compact
`experiment_plan` that was validated, including its plan ID, candidate, trial
arms, primary success metrics, promotion gate, and guardrails, plus
validation deltas for prefix-hit ratio, warm TTFT, p95 TTFT, token rate,
resume warm-prefix tokens, resume cold-prefix recompute, switches, and worker
imbalance. For ordinary confirmations these are prediction-minus-baseline
deltas. For a planned `resume-aware-locality-lease` refinement selected by live
evidence, they become selected-minus-baseline deltas and the summary records
both the original plan candidate and the selected refinement. When the
prediction artifact carries AutoLocality `context_phase_signals`, the
validation summary keeps those sanitized phase counters alongside the predicted
winner.
The summary also writes `plan_evaluation`, which checks each primary planned
metric against every baseline in the planned direction. Ties and missing metrics
are not counted as wins, so a ledger can be `confirmed` while the plan
evaluation is still `mixed`. A `confirmed_refinement` ledger can evaluate as
`pass` only when the selected planned refinement beats the baselines on the
primary metrics present in the comparison summary.

Create a single review packet after the validation ledger is written:

```powershell
.venv\Scripts\locality.exe connect-archive --run runs\locality_connect_<timestamp> --validation-dir reports\locality_live_validation_ledger --out reports\locality_live_validation_packet.zip
```

`connect-archive` reruns the connector and current-window trace checks, verifies
that the live validation summary, ledger, and current `autolocality/best_policy.json`
agree, then zips only allowlisted artifacts. The packet includes the sanitized
current-window trace, AutoLocality winner, connector check, trace check,
validation ledger, and validation summary. Its `manifest.json` repeats the
plan evaluation, planned refinement, observed winner, and selected validation
subject so reviewers can see whether a planned live arm replaced the original
offline candidate without opening every artifact. It deliberately excludes raw
request dumps and unrelated sandbox files.

Verify a received packet before trusting it:

```powershell
.venv\Scripts\locality.exe connect-archive-check --archive reports\locality_live_validation_packet.zip --out reports\locality_live_validation_packet_check --strict
```

The archive check reads the zip safely, validates manifest hashes, checks
required evidence members, scans for raw-text keys, local paths, and common
secret patterns, and confirms that the summary, ledger, best policy, connector
check, and trace check agree. It also reconstructs the archived connector
artifacts in a temporary replay workspace, reruns the connector and trace
validators, and compares those results with the embedded check reports so stale
reports cannot hide edited evidence. It also compares the prediction phase
evidence across `best_policy.json`, `policy_validation_ledger.json`, and
`live_connect_validation_summary.json` so stale packets cannot mix one policy
winner with another phase/waste rationale. The packet check also verifies that
`connect/current_recommendation.json` still matches the copy embedded in
`live_window_report.json` and has not been edited into a mutating control
artifact. It also checks that the archive manifest and validation handoff keep
the same `provider_context` as the live-window report, and that
`connect/experiment_plan.json` still matches the copies embedded in the
recommendation, validation handoff, validation summary, and archive manifest.
The packet check recomputes `plan_evaluation` from the archived validation
deltas, so edited summaries cannot overstate a mixed result as a pass.
It preserves the same selected-minus-baseline boundary for planned refinements,
so a review packet cannot silently promote the original offline candidate when
live evidence selected a different planned arm. It also checks that the live
summary's planned refinement, observed winner, and validation metrics match the
policy-validation ledger exactly.

## Runtime Inspection

While `connect` is running, Locality exposes read-only inspection endpoints on
the same local server:

```text
GET /health
GET /locality/status
GET /locality/recommendation
GET /locality/experiment-plan
GET /locality/control-state
GET /locality/connector-contract
GET /locality/live-window
GET /locality/history-summary
GET /locality/validation-history
GET /locality/validation-handoff
```

`/locality/status` returns a compact artifact-backed status object:

```json
{
  "schema": "locality-live-connector-status-v1",
  "status": "ready",
  "mode": "live-advisory",
  "dry_run_only": true,
  "recommendation_status": "ready",
  "live_window_status": "ready",
  "validation_readiness_status": "pass",
  "claim_readiness": "validation-ready",
  "experiment_plan_status": "ready",
  "experiment_plan": {
    "plan_type": "controlled_live_policy_comparison",
    "trial_arm_count": 3
  },
  "runtime_control_state_status": "hold",
  "runtime_control_state": {
    "state": "hold",
    "allowed_next_action": "collect_followup_validation"
  },
  "connector_contract_status": "hold",
  "connector_contract": {
    "primary_action": "collect_followup_validation",
    "promotion_allowed": false
  },
  "validation_history_status": "mixed",
  "latest_validation": {
    "verdict": "confirmed",
    "plan_evaluation_status": "mixed",
    "validation_count": 1
  },
  "connector_control": {
    "runtime_mutation_allowed": false,
    "allowed_next_action": "collect_controlled_validation"
  }
}
```

`/locality/recommendation` serves `current_recommendation.json`.
`/locality/experiment-plan` serves `experiment_plan.json`.
`/locality/control-state` serves `runtime_control_state.json`.
`/locality/connector-contract` serves `connector_contract.json`.
`/locality/live-window` serves `live_window_report.json`.
`/locality/history-summary` serves `window_history_summary.json`.
`/locality/validation-history` serves `validation_history_summary.json` once
`connect-validate` has recorded at least one validation.
`/locality/validation-handoff` serves `validation_handoff.json`.

These endpoints are local inspection surfaces. They do not expose raw prompts,
raw completions, raw metrics bodies, or raw KV tensors.

For wrappers that want a single one-shot artifact instead of manually fetching
the endpoints, poll the connector:

```powershell
.venv\Scripts\locality.exe connect-poll --connector http://127.0.0.1:8088 --out reports\locality_connector_poll
```

The command writes `connector_poll_snapshot.json/.md` with the current state,
allowed next action, wrapper behavior, provider context, risk flags, and the
artifact/endpoint names it polled. It is still observe/report/validate only.
With `--watch`, it also appends `connector_poll_history.jsonl/.tsv` and refreshes
`connector_poll_summary.json/.md`, giving provider wrappers a compact continuous
trail of state/action changes while the GPU is running. Each poll includes a
deterministic `decision_fingerprint`; repeated samples with the same action keep
the same fingerprint, while changed wrapper guidance is marked as a
`decision_changed` event in the history. Snapshots and history rows also include
an `automation_hint`/`automation_trigger` for deduped sidecar actions such as
notifying an operator, launching controlled validation, preparing review, or
reverting an externally applied sandbox candidate. The hint includes a
`locality-connector-action-plan-v1` payload with symbolic required artifacts and
Locality command templates for the next evidence step. These plans are
machine-readable wrapper guidance only: they keep `runtime_mutation_allowed=false`,
avoid provider mutation commands, and still require validation/archive
checks before a claim is trusted.

Validate a poll directory before trusting those sidecar automation hints:

```powershell
.venv\Scripts\locality.exe connect-poll-check --poll-dir reports\locality_connector_poll --strict
```

The check verifies required poll artifacts, schemas, dry-run control boundaries,
action-plan boundaries, decision fingerprints, history rollups,
automation-event dedupe state, and raw-text/secret absence. Action-plan command
templates must stay inside the approved Locality connector/check/archive
surface, keep provider/runtime mutation disabled, and use a boolean
operator-review flag, with no credential-bearing URLs. The check also verifies
that the latest poll summary matches the history row for candidate,
selected-policy, and action-plan fields.

Before running the loop against a local or provider sandbox, you can emit a
portable dry-run harness plan:

```powershell
.venv\Scripts\locality.exe connect-sidecar-plan --target http://127.0.0.1:8000/v1 --provider-label local --out reports\locality_connector_sidecar_harness_plan
```

The plan writes `connector_sidecar_harness_plan.json/.md` with relative command
steps for starting `locality connect`, sending a sanitized packet probe through
the advisory proxy, checking connect artifacts, polling, checking poll
artifacts, running `connect-sidecar --dry-run`, checking sidecar artifacts,
running `connect-sidecar-run-check`, and creating/checking the run archive. It
rejects target URLs with embedded credentials and remains an operator runbook,
not an executed claim or provider mutation request. `connect-sidecar-plan-check`
requires valid workload/polling shape metadata and the exact expected command
step set, and rejects duplicate, unknown, shell-chained, or credential-like
command manifests before an operator runs the harness.

Check the generated plan before running it:

```powershell
.venv\Scripts\locality.exe connect-sidecar-plan-check --plan reports\locality_connector_sidecar_harness_plan --strict
```

After following the plan, verify the resulting connect/poll/sidecar artifacts:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-check --plan reports\locality_connector_sidecar_harness_plan --strict
```

The run check requires plan artifact labels to be relative paths inside the
declared workspace, then reruns the sidecar validator against the JSONL/TSV
event log and summary artifacts. It also checks poll and sidecar event counts
against the declared polling plan, so stale sidecar-check reports cannot hide
changed or incomplete sidecar evidence.

Create a compact review packet for the checked dry-run evidence:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-archive --plan reports\locality_connector_sidecar_harness_plan --out reports\locality_connector_sidecar_harness_run.zip
```

Verify the packet itself before sharing it:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-archive-check --archive reports\locality_connector_sidecar_harness_run.zip --strict
```

The packet includes only the harness plan, run check, connect/poll checks,
poll summary, and sidecar check/summary/event artifacts. Its manifest records
workload/polling context plus content hashes, and keeps
`runtime_mutation_allowed=false` and `provider_mutation_allowed=false`; the
packet validator checks manifest privacy flags, hashes, required members, the
manifest run-shape fields and embedded-plan context agreement, exact allowed
member set, dry-run sidecar status, raw-text/secret/local-path absence, and
fresh replays of the embedded sidecar and sidecar-run validation.

Run the sidecar loop over a validated poll directory:

```powershell
.venv\Scripts\locality.exe connect-sidecar --poll-dir reports\locality_connector_poll --out reports\locality_connector_sidecar
```

Or let the sidecar invoke one poll first:

```powershell
.venv\Scripts\locality.exe connect-sidecar --connector http://127.0.0.1:8088 --out reports\locality_connector_sidecar
```

The sidecar records `sidecar_events.jsonl/.tsv` and
`sidecar_summary.json/.md`. Each event includes the redacted poll source,
`decision_fingerprint`, poll-check status, automation trigger, action-plan
action, command count, and a reason such as `dry_run_planned`,
`skipped_duplicate`, `placeholder_required`, or `blocked_runtime_mutation`.
Repeated fingerprints are skipped after the first planned/executed/blocking
event, so wrappers can run the loop continuously without repeating the same
operator notification or evidence job.

`connect-sidecar` is dry-run by default. `--execute` is intentionally narrow: it
only considers approved `locality` evidence commands from the connector/check
archive surface, requires concrete commands with no `<placeholder>` values, and
does not run long-lived `--watch` templates. Executed command artifacts retain
return codes and output byte counts, but redact stdout/stderr text before
persistence. It never mutates provider runtime state, KV cache state, production
routing, or GPU allocation.

Validate the sidecar artifacts:

```powershell
.venv\Scripts\locality.exe connect-sidecar-check --sidecar-dir reports\locality_connector_sidecar --strict
```

The sidecar check verifies required artifacts, schemas, summary rollups,
latest-event fields, processed dedupe fingerprints, event timestamp/fingerprint
shape, event provenance schemas, the summary artifact index, TSV review rows,
sidecar event status and action allowlists, trigger/action alignment,
Locality-only command boundaries, command counts,
per-command status and mutation flags, redacted execute-output tails, disabled
provider/runtime mutation and privacy flags, executed-command return metadata,
and raw-text/secret/local-path absence.

The status response also links the history artifacts:

```json
{
  "artifacts": {
    "window_history_jsonl": "window_history.jsonl",
    "window_history_tsv": "window_history.tsv",
    "window_history_summary_json": "window_history_summary.json",
    "runtime_control_state_json": "runtime_control_state.json",
    "connector_contract_json": "connector_contract.json",
    "validation_history_jsonl": "validation_history.jsonl",
    "validation_history_summary_json": "validation_history_summary.json"
  }
}
```

## What It Observes

From the proxy path, Locality can observe:

- request timing and latency,
- TTFT/prefill proxy timing when available,
- prompt and output token counts when the upstream returns usage,
- stable-prefix hashes,
- repeated-prefix rows,
- session and workflow labels supplied in `metadata.locality`,
- worker labels for Locality-routed upstreams,
- deterministic duplicate subcalls,
- response-cache opportunities,
- context-compaction counters when callers supply them.

`live_window_report.json` also includes `context_phase_signals`. This section
infers phase boundaries from sanitized prefix hashes and token/timing counters,
then summarizes phase shifts, phase-entry prefix tokens, cache-hot follow-up
tokens, prefill-bound proxy rows, decode-bound proxy rows, response-cache saved
token proxies, missed duplicate-response token proxies, and compaction
opportunity tokens. These are reviewable waste hypotheses for policy discovery,
not exact engine scheduler or KV-cache events.

`autolocality/pause_resume_lab/` adds the real-pause vs compressed-pause
counterfactual. If that sidecar finds real-pause sensitivity, the connector adds
`resume-aware-locality-lease` to the validation handoff as an extra arm without
promoting it.

With `--metrics`, it can also record a sanitized inventory of relevant aggregate
Prometheus metric names from a local vLLM/SGLang/NIM/provider sidecar endpoint.
The connector intentionally does not store the raw metrics body.

You can also add coarse, operator-supplied provider labels to group evidence
across local and cloud sandboxes:

```powershell
.venv\Scripts\locality.exe connect --provider-label modal --accelerator-label h100 --deployment-label staging-proxy
```

These labels are copied into `provider_context` on the status, live-window,
experiment plan, validation handoff, validation summary, and archive manifest
artifacts. They are for evidence grouping only; they are not provider API
evidence, tenancy metadata, billing data, or permission to mutate a provider
deployment.

## What It Cannot Know Alone

Without engine instrumentation, Locality cannot prove:

- exact per-request KV-cache hit or miss attribution,
- block-level eviction causes,
- true per-request GPU busy or idle time,
- internal scheduler decisions,
- invoice-grade cloud cost.

The live report labels cold-prefix recompute as a proxy signal unless a future
engine integration joins request-level KV events.

## Policy Surface

The first advisory loop searches the same bounded policy space as
`policy-autotune`:

- `round-robin`
- `session-affinity`
- `prefix-aware-load-fallback`
- `agent-locality-lease` with candidate `lease_ms`
- `agent-locality-lease` with candidate `min_prefix_tokens`

By default, `connect` uses `observe-only` routing and disables the connector
response cache. That keeps v1 read-only unless the operator deliberately chooses
a routing policy or enables the deterministic cache.

For two local workers:

```powershell
.venv\Scripts\locality.exe connect `
  --upstream worker-a=http://127.0.0.1:8000/v1 `
  --upstream worker-b=http://127.0.0.1:8001/v1 `
  --affinity-policy round-robin `
  --metrics http://127.0.0.1:8000/metrics `
  --port 8088
```

That is still an experiment harness. Validate any recommendation against a
controlled live comparison before adopting it.

## Recommendation Boundary

A ready recommendation means:

```text
The current live window has enough sanitized evidence for AutoLocality to
produce a policy hypothesis and baseline deltas.
```

It does not mean:

```text
The connector has proven production savings or should automatically mutate
routing in a real fleet.
```

Use `policy-validation-ledger` to join a `best_policy.json` prediction to live
or recorded validation evidence before making stronger claims.

## Validation Readiness

The readiness block is a per-window claim-strength gate, not a score. Required
checks cover trace parsing, minimum request count, multi-worker context,
locality signal, AutoLocality recommendation status, and the privacy boundary.
Optional checks currently add aggregate metrics context when `--metrics` is
configured.

`claim_readiness` has three values:

- `validation-ready`: required checks passed; run a controlled live comparison.
- `smoke-only`: useful for connector health, but too thin for policy claims.
- `not-ready`: parsing or AutoLocality failed; fix the reported error first.

`history_stability.stable_enough_for_claim` is stricter: it requires repeated
validation-ready windows and a stable policy streak before treating the handoff
as evidence worth packaging into a stronger claim.
