# LMCache progressive key boundaries: technical report

## Verdict

**Useful upstream contribution; not a breakthrough.**

The original request-config hook was killed because current LMCache directly
supports `lmcache.tag.*`, LMCache MP/vLLM/TensorRT-LLM support whole-request
salt identity, and SGLang has whole-key namespaces. The old exported patch also
mixed the hook with disk persistence and Redis changes and no longer applies to
current LMCache dev.

The surviving contribution is progressive, chunk-aligned isolation. It fills a
current LMCache API gap: preserving an earlier public prefix while cumulatively
isolating later organization/user scopes in the same request. vLLM RFC #16016
and CachePrune are strong prior art, so no novelty claim is supportable.

## Mechanism

The request supplies ordered `{offset, salt}` boundaries. Validation occurs
before any key is yielded. For each boundary, the implementation derives:

`SHA256(schema || previous_digest || offset || salt_length || salt)`

The current digest becomes an `lmcache.tag.*` field for every chunk starting at
or after that boundary. Including the prior digest composes nested scopes;
including the aligned offset prevents the same salt at a different boundary
from aliasing. The control field is removed before key construction, and the
derived tag name is reserved against caller override.

## Bounded result

The eight-chunk workload contains four public, two organization-private, and
two user-private chunks. After warming `(org-a, user-a)`:

| Probe | Hit chunks | Protected cross-hits |
|---|---:|---:|
| Unsalted negative control | 8/8 | 4 |
| Whole-request other domain | 0/8 | 0 |
| Progressive other organization | 4/8 | 0 |
| Progressive same organization, other user | 6/8 | 0 |
| Progressive same user | 8/8 | 0 |

Additional gates: malformed schedules `12/12` rejected; process/hash-seed
determinism `4/4`; threaded determinism `1024/1024`; same-domain hit rate
`100%`.

The final schedule-plus-eight-resolution reproduction measured `8.39`
us/request median for one manual tag and `15.61` us/request for progressive
boundaries. The absolute delta was `7.22` us/request or `0.90` us/chunk.
Relative overhead was `86.0%`, which looks large because the Python baseline is
only 8.39 us; no serving-throughput claim is made.

## Protocol deviation

The first run applied the 25-us absolute boundary threshold to a larger
simulator path that repeatedly serialized token IDs and recomputed rolling
token hashes. The manual baseline itself measured 59.72 us/request, and the run
was correctly recorded as killed even though its incremental delta was 0.82
us/chunk. The artifact is `evidence.json`.

Before rerunning, the protocol note was appended to the preregistration. The
thresholds, mechanism, correctness cases, and workload did not change. The
corrected timing loop measures the declared boundary path—schedule validation
plus eight config resolutions. Its artifact is `evidence_corrected.json`.
After the source-only lint fix and release-surface cleanup, the same bounded
protocol was reproduced in `evidence_final.json`; this is the primary timing
artifact quoted above.

## What is and is not supported

Supported by evidence: deterministic cumulative identity, fail-closed parsing,
exact prefix utility in the synthetic cache model, and compatibility with the
current LMCache `ChunkedTokenDatabase` tests.

Not supported: production GPU overhead, token-level boundaries, authentication,
low-entropy salt secrecy, automatic model/source fingerprinting, or broader
engine support. A trusted frontend remains responsible for deciding which
prefix is public and deriving high-entropy salts.

Release scans found no verified secrets and no worktree or tracked file above
1 MiB. Entropy findings were reviewed as source/evidence hashes or synthetic
privacy-test fixtures. Machine-readable details are in `release_scan.json`.

## Release recommendation

Upstream the two-file patch separately from the Locality research harness. Ask
LMCache maintainers first whether the lower-level offset API should live in
LMCache or whether vLLM should expose message-indexed barriers and pass already
resolved identities. Do not publish the old hook/dossier or archived Modal
bundles. Retain Apache-2.0 headers for upstream files.
