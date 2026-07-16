# Research Evidence Packets

Use this directory for claim-specific evidence once a Locality hypothesis has
been tested.

Recommended path:

```text
docs/research/evidence/<claim_id>/<YYYY-MM-DD>_<backend>_<workload>_<policy_pack>/README.md
```

Each evidence README should include:

- claim ID and prior-art ledger references;
- backend, model, version, and configuration;
- Locality commit and command lines;
- trace or trace-manifest source, with privacy checks;
- baseline policies and candidate policies;
- repeated-run summary or validation ledger output;
- negative-control result;
- failure modes and non-supported cases;
- public wording that is allowed and wording that is not allowed.

Do not promote a result from this directory unless the packet includes both
positive evidence and a control that could have falsified the claim.
