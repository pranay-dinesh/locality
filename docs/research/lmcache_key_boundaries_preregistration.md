# Preregistration: LMCache progressive key boundaries

Frozen before running the new experiment on 2026-07-15.

## Question

Can one request safely reuse a public prefix across isolation domains while
preventing reuse at and after one or more private boundaries, with a smaller
utility loss than LMCache/vLLM's strongest whole-request salt baseline?

## Mechanisms compared

1. Unsalted native behavior: maximum reuse, intentionally unsafe negative
   control for identical protected tokens.
2. Whole-request manual/native salt: one tag from token offset zero; expected
   to be safe and to reuse none of a cross-domain request.
3. Progressive boundaries: no tag before the first aligned boundary, then a
   cumulative digest tag on every later chunk.

## Workload and controls

- CPU-only deterministic cache simulator using rolling token-prefix identity
  plus LMCache tag identity.
- Eight 64-token chunks: four public chunks, two organization-private chunks,
  and two user-private chunks.
- Warm domain `(org-a, user-a)`, then probe same domain, same-org/different-user,
  and different-org requests with identical token IDs.
- Changed salt, reordered/duplicated/misaligned boundaries, reserved-tag
  injection, empty/oversized salt, restart/subprocess determinism, and
  multi-threaded construction are adversarial controls.
- Benchmark includes schedule validation plus all eight key-config resolutions,
  not SHA-256 alone. Compare progressive boundaries against one manual tag.

## Correctness properties

- Different organization: exactly four public chunks may hit; no chunk at or
  after the organization boundary may hit.
- Same organization, different user: exactly six chunks may hit; no chunk at or
  after the user boundary may hit.
- Same organization and user: all eight chunks hit.
- Every malformed/ambiguous schedule raises before yielding any key config.
- Input request configs are never mutated.
- Digests are identical across Python hash seeds, process restart, and threads.

## Metrics

- `hit_chunks` and `protected_cross_hits` per scenario.
- `public_prefix_reuse_gain_chunks` versus whole-request salt.
- `same_domain_hit_rate`.
- median and p95 microseconds per eight-chunk request for manual whole-request
  salt and progressive boundaries; absolute and relative delta.
- adversarial cases passed/total, thread tasks passed/total, subprocess seeds
  matched/total.

## Kill thresholds

Kill the mechanism if any of these occurs:

- any protected cross-domain hit;
- public prefix reuse is not exactly four chunks for a different organization;
- same-domain hit rate is below 100%;
- any malformed schedule fails open;
- any restart/concurrency digest mismatch;
- median progressive overhead is more than 25 microseconds per eight-chunk
  request **or** more than 5 microseconds per chunk above the manual baseline.

The relative percentage is reported but is not a kill criterion because the
baseline is a very small Python key-construction path.

## Runtime and uncertainty

- Maximum experiment runtime: 120 seconds on local CPU.
- No cloud, paid resource, GPU, model download, or network service.
- At least 5 timing repeats after warmup; report median and p95 across repeats.
- This does not establish production throughput, resistance to compromised
  trusted frontends, secrecy of low-entropy salts, or token-level privacy for a
  boundary inside a chunk.

## Post-run protocol note (2026-07-15)

The first harness run (`evidence.json`) incorrectly included the CPU
simulator's repeated token serialization and rolling token hashes in the
absolute 25-us boundary-resolution threshold. The manual baseline alone was
59.72 us/request, making that absolute gate impossible to interpret, although
the progressive delta was only 0.82 us/chunk. That run remains a killed result.

The corrected run changes no mechanism, workload, correctness property, or
threshold. Its timing loop measures exactly the object described above:
schedule validation plus all eight key-config resolutions for both the manual
whole-request tag and progressive schedule. Cache-utility scenarios continue
to use full rolling token-key simulation. The corrected artifact is
`evidence_corrected.json`; both artifacts must be reported.

`evidence_final.json` repeats the corrected protocol after the source-only lint
fix and release-surface cleanup. It is a reproduction, not a new threshold or
candidate-selection run.
