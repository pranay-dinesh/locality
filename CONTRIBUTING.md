# Contributing To Locality

Thanks for taking a look. Locality is an early local-first routing lab for
agent-aware LLM serving policies. The most useful contributions improve
sanitized trace ingestion, evidence quality, reproducible replay/validation
probes, and careful documentation.

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional extras:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\python.exe -m pip install -e ".[dev,torch]"
```

## Before Opening A Pull Request

Work on a topic branch or fork. `main` is protected: changes should land
through pull requests after CI has had a chance to run. Keep branches narrow
enough that they could plausibly be reviewed and merged as one unit.
Maintainers should configure the GitHub-side protection described in
[Repository Settings](docs/repository_settings.md).

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy src
```

For public-demo changes, also run:

```powershell
.venv\Scripts\python.exe scripts\check_public_readiness.py
```

For policy-pack changes, generate and validate the bundled trace pack:

```powershell
.venv\Scripts\locality.exe trace-check --trace data\agent_trace_examples\policy_replay_lab
.venv\Scripts\locality.exe policy-pack --trace data\agent_trace_examples\policy_replay_lab --out reports\my_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack
.venv\Scripts\locality.exe policy-pack-archive --pack reports\my_policy_pack --out reports\my_policy_pack.zip
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack.zip --out reports\my_policy_pack_zip_check
```

## Contribution Priorities

Good first areas:

- safer import adapters for agent traces, OpenTelemetry/OpenInference spans,
  and vLLM/SGLang request/cache evidence,
- small deterministic probes that do not require live GPUs for unit tests,
- routing/evidence metrics that are traceable to sanitized evidence,
- documentation that helps operators reproduce or falsify a claim.

Please keep Locality local-first and evidence-first unless a change explicitly
says otherwise. Avoid adding Kubernetes control loops, cloud orchestration,
custom CUDA kernels, or backend inference-engine behavior here.

## Evidence And Privacy Rules

Do not commit prompts, completions, customer text, secrets, raw tool outputs,
raw logs, raw code, or raw KV tensors. Examples and tests should use synthetic
or sanitized identifiers, hashes, timestamps, token counts, cache counters,
latency fields, and telemetry summaries.

When filing a bug or design-partner note, include:

```powershell
.venv\Scripts\locality.exe --version
.venv\Scripts\locality.exe doctor --skip-endpoints
```

## Claim Boundaries

It is fine to say Locality replays sanitized traces, autotunes bounded locality
leases, creates evidence packets, and suggests manual routing experiments.
Avoid claiming that it is a production autopilot, beats vLLM/SGLang/Dynamo, or
proves production cost/latency wins without a reproducible validation packet.
