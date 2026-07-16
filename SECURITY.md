# Security policy

This branch is a research prototype for KV-cache isolation. Do not treat it as
an authentication or authorization layer.

## Reporting

Use GitHub private vulnerability reporting if enabled. Otherwise contact the
maintainer through the GitHub profile. Do not open a public issue containing
prompts, completions, salts, raw cache keys, KV tensors, customer identifiers,
credentials, or infrastructure details.

## Threat boundary

Progressive key boundaries assume a trusted serving layer has already:

- authenticated the caller;
- decided which prefix is safe to share globally;
- derived high-entropy organization/user salts;
- supplied token offsets aligned to LMCache's configured chunk size.

The patch rejects malformed schedules and direct override of its derived tag,
but it cannot tell whether a caller-provided salt or public/private policy is
truthful. Exposing raw low-entropy tenant IDs to untrusted clients can preserve
the timing side channel the mechanism is intended to limit.

## Data handling

The included evidence is synthetic and contains counts, timings, hashes, and
environment metadata only. Reproductions should not record raw prompts,
completions, KV tensors, customer text, authentication tokens, or salts. Treat
cache keys and fine-grained hit timing as potentially sensitive metadata.

## Supported versions

No production version is supported. Security fixes target the active research
branch until an upstream LMCache review establishes a maintained API.
