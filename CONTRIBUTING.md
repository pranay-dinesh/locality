# Contributing To Locality

Thanks for taking a look. Locality is an early read-only advisor and benchmark
lab for agent-aware LLM serving policies. The most useful contributions improve
trace ingestion, evidence quality, reproducible probes, and careful
documentation.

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

## Contribution Priorities

Good first areas:

- safer import adapters for vLLM, SGLang, OpenTelemetry, OpenInference,
  Langfuse, Phoenix, DCGM, and Prometheus exports,
- small deterministic probes that do not require live GPUs for unit tests,
- advisor metrics that are traceable to sanitized evidence,
- documentation that helps operators reproduce or falsify a claim.

Please keep Locality local-first and read-only unless a change explicitly says
otherwise. Avoid adding Kubernetes control loops, cloud orchestration, custom
CUDA kernels, or backend inference-engine behavior here.

## Evidence And Privacy Rules

Do not commit prompts, completions, customer text, secrets, raw tool outputs,
raw logs, raw code, or raw KV tensors. Examples and tests should use synthetic
or sanitized identifiers, hashes, timestamps, token counts, cache counters,
latency fields, and telemetry summaries.

## Claim Boundaries

It is fine to say Locality parses traces, creates evidence packets, and suggests
manual recommendations. Avoid claiming that it is a production autopilot, beats
vLLM/SGLang/Dynamo, or proves production cost/latency wins without a
reproducible benchmark packet.
