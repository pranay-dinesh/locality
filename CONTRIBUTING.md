# Contributing

Keep changes narrow enough to review as an LMCache contribution. The active
surface is the progressive key-boundary reference module, upstream patch,
tests, claim matrix, preregistration, and machine-readable evidence.

## Local checks

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest tests/test_lmcache_key_boundaries.py -q
.venv\Scripts\python.exe -m ruff check `
  src/locality/lmcache_key_boundaries.py `
  tests/test_lmcache_key_boundaries.py `
  scripts/run_lmcache_key_boundaries_experiment.py
```

For patch changes, validate against the LMCache commit recorded in
`patches/lmcache/README.md` and run `tests/v1/test_token_database.py` there.

## Evidence rules

- Preregister new metrics and kill thresholds before running an experiment.
- Preserve negative runs and protocol deviations.
- Compare against unsalted and whole-request manual/native salt controls.
- Do not claim novelty for cache-key versioning, salting, provenance, or
  multi-barrier isolation.
- Do not commit prompts, completions, customer data, secrets, salts, raw logs,
  or KV tensors.
- Do not add cloud/GPU runs without explicit approval.

## Upstream shape

Avoid generic code-loading hooks, backend fixes unrelated to key identity,
proof-framework commands, and archived run bundles. Prefer a small patch with
fail-closed semantics and tests that can live in LMCache itself.
