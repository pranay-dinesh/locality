## Summary

- 

## Validation

- [ ] `python -m ruff check .`
- [ ] `python -m mypy src`
- [ ] `python -m pytest -q`
- [ ] If this changes policy packs: `locality trace-check`, `locality policy-pack`, `locality policy-pack-check`, `locality policy-pack-archive`, and zip `policy-pack-check`
- [ ] If this changes public-demo material: `python scripts/check_public_readiness.py`

## Evidence And Privacy

- [ ] No prompts, completions, tool outputs, customer text, secrets, raw logs, raw KV tensors, or private identifiers are committed.
- [ ] New examples use sanitized IDs, hashes, token counts, timing, routing labels, cache counters, or telemetry summaries.
- [ ] Claims stay report-only unless backed by a reproducible live validation packet.

## Scope Check

- [ ] This keeps Locality focused on agent-aware, local-first inference routing evidence.
- [ ] This does not add Kubernetes scheduling, custom CUDA kernels, production autopilot behavior, or a new inference engine.
