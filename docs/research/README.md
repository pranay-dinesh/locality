# Locality Research

This directory holds source-backed research notes that gate Locality's public
claims.

Start with:

- [Prior Art Ledger](prior_art_ledger.md): verified source claims, Locality
  hypotheses, required evidence artifacts, negative controls, and failure modes.
- [Evidence Directory](evidence/README.md): the required shape for promoted
  research evidence packets.

The rule is simple: a Locality research claim should cite prior art, point to a
checked-in or archived experiment artifact, include baselines, include a
negative control, and describe when the policy fails.

Current narrow lab threads:

- LOC-H001 pause/resume locality: use `locality pause-resume-lab` to compare
  real agent pauses with compressed-pause replay and test whether a
  resume-aware locality candidate avoids post-pause prefix recompute.
