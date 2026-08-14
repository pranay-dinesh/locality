# Locality: progressive isolation boundaries for LMCache

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

![Locality progressively isolates shared, organization, and user KV-cache chunks](docs/assets/social/locality-lmcache-x-solid.gif)

Locality is an open-source, upstream-shaped experiment in policy-aware KV
reuse for LMCache. It keeps genuinely public prompt prefixes reusable, then
cumulatively isolates every LMCache chunk at and after an organization or user
boundary.

The verdict is **useful upstream contribution, not a breakthrough**. Cache-key
salting, provenance/version tags, and multi-barrier privacy are known. The
specific contribution is a small LMCache request-config primitive that current
LMCache cannot express with its whole-request `lmcache.tag.*` or `cache_salt`
interfaces.

## Why this exists

Whole-request salting has a binary tradeoff:

- no salt: all eight example chunks reuse, including four private chunks;
- one salt from offset zero: cross-domain reuse is safe, but the four public
  chunks cannot reuse;
- progressive boundaries: four public chunks reuse across organizations, six
  chunks reuse within an organization, and all eight reuse for the same user.

The mechanism accepts chunk-aligned request configs such as:

```json
{
  "lmcache.key_salt_boundaries": [
    {"offset": 256, "salt": "<high-entropy organization salt>"},
    {"offset": 384, "salt": "<high-entropy user salt>"}
  ]
}
```

It validates the full schedule before yielding a key, derives a cumulative
domain-separated SHA-256 tag, and applies the active tag to every later chunk.
The original config is not mutated. Non-aligned, duplicated, reordered,
oversized, or directly overridden schedules fail closed.

## Repository map

- [`src/locality/lmcache_key_boundaries.py`](src/locality/lmcache_key_boundaries.py): dependency-free reference semantics.
- [`patches/lmcache/0001-add-progressive-key-salt-boundaries.patch`](patches/lmcache/0001-add-progressive-key-salt-boundaries.patch): patch validated against LMCache dev `668a1fd6`.
- [`tests/test_lmcache_key_boundaries.py`](tests/test_lmcache_key_boundaries.py): adversarial, randomized, mutation, and concurrency tests.
- [`docs/research/lmcache_key_boundaries_claim_matrix.md`](docs/research/lmcache_key_boundaries_claim_matrix.md): primary-source prior art and falsifiers.
- [`docs/research/lmcache_key_boundaries_preregistration.md`](docs/research/lmcache_key_boundaries_preregistration.md): metrics and frozen kill thresholds.
- [`reports/lmcache_key_boundaries/REPORT.md`](reports/lmcache_key_boundaries/REPORT.md): concise result and limitations.
- `reports/lmcache_key_boundaries/*.json`: machine-readable evidence, including the retained killed first attempt.
- [`docs/assets/social/`](docs/assets/social/): solid-color launch animation, compressed alternate, and static previews.
- [`docs/legacy_session_affinity_replay.md`](docs/legacy_session_affinity_replay.md): bounded historical scheduler evidence and its non-claims.

The repository retains earlier Locality experiments in Git history and legacy
modules, but they are not part of this LMCache contribution. The previous
generic hook dossier and bundled Modal archives were removed from the current
surface; history is unchanged.

## Prior session-affinity scheduler experiment

Locality also retains a small historical session-aware routing replay. It used
21 synthetic requests across five sessions on two vLLM worker processes sharing
one NVIDIA L4; session switches fell from 16 to 1 and estimated cold-prefix
recomputation fell 40% versus round-robin. This was not a multi-GPU or
production study. The [full method, code path, and non-claims](docs/legacy_session_affinity_replay.md)
are surfaced here so the statement is easy to audit.

## Quickstart

Run the local reference tests and reproduce the bounded CPU evidence:

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests/test_lmcache_key_boundaries.py -q
python scripts/run_lmcache_key_boundaries_experiment.py `
  --out reports/lmcache_key_boundaries/evidence_reproduction.json `
  --iterations 3000 `
  --repeats 7
```

Validate and apply the upstream patch to an LMCache checkout at the recorded
base (or test it against a newer dev head):

```powershell
git -C C:\path\to\LMCache apply --check `
  C:\path\to\locality\patches\lmcache\0001-add-progressive-key-salt-boundaries.patch
git -C C:\path\to\LMCache apply `
  C:\path\to\locality\patches\lmcache\0001-add-progressive-key-salt-boundaries.patch
python -m pytest C:\path\to\LMCache\tests\v1\test_token_database.py -q
```

## Result

On the recorded Windows/Python 3.14 CPU environment:

- protected cross-domain suffix hits: `0`;
- progressive hit chunks: `4/8` other organization, `6/8` same organization,
  `8/8` same user;
- malformed schedules rejected: `12/12`;
- restart/hash-seed matches: `4/4`;
- concurrent deterministic constructions: `1024/1024`;
- final boundary-path medians: `8.39` us/request manual salt and `15.61`
  us/request progressive, a `0.90` us/chunk delta;
- current LMCache token-database validation: `20 passed`, `8` credential-gated
  skips.

The first timing harness accidentally included simulator token serialization
and rolling hashes in an absolute boundary-resolution threshold. It is retained
as a killed artifact; the correction is documented before the second result.

## Security and privacy

This primitive is not authentication. A trusted serving layer must derive
unguessable salts from authenticated policy; accepting low-entropy, attacker-
chosen tenant IDs does not prevent timing probes. Mark a prefix public only if
it is safe to share across every caller. A boundary inside a chunk is rejected,
not approximated. Never log salts, prompts, KV tensors, or raw customer data.

## Limitations

- CPU key-path evidence is not a GPU throughput or production-scale study.
- Boundary offsets must already be tokenized and aligned to LMCache chunk size.
- `SegmentTokenDatabase` fails closed because variable segments cannot honor
  the alignment contract.
- This does not automatically fingerprint model weights, LoRA contents, prompt
  adapters, or mutable data sources.
- Fine-grained and multi-barrier cache isolation has strong prior art; no
  algorithmic novelty is claimed.

## Licensing recommendation

This repository remains MIT licensed. For an upstream LMCache contribution,
retain LMCache's Apache-2.0 headers and contributor terms. If this mechanism is
extracted into a standalone package intended primarily for LMCache, Apache-2.0
would minimize license friction; do not relicense existing history without
explicit maintainer approval.

Repository governance: [architecture](docs/architecture.md),
[contributing](CONTRIBUTING.md), [security](SECURITY.md), and [license](LICENSE).

## Maintainer

Developed and maintained by [Pranay Dinesh](https://github.com/pranay-dinesh).
Contributions and technically grounded counterexamples are welcome.

## Evidence-backed impact statements

- Implemented a fail-closed, chunk-aligned LMCache isolation primitive that
  preserved `4/8` public-prefix chunks across tenants while producing zero
  protected-suffix hits in the bounded adversarial workload.
- Reduced the safety/utility loss versus a whole-request salt by four reusable
  chunks at a measured `0.90` us/chunk boundary-path cost on the recorded CPU.
- Validated deterministic key identity across four process hash seeds and 1,024
  concurrent constructions, plus the current LMCache token-database test suite.
