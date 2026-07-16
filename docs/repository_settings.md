# Repository Settings

Use this checklist before inviting outside contributors or design partners to
open pull requests. These settings live in GitHub repository settings; they
cannot be enforced by files in this repository alone.

## Protect `main`

Create a branch protection rule or repository ruleset for `main`:

- require pull requests before merging;
- require at least one approval before merging;
- dismiss stale approvals when new commits are pushed;
- require conversation resolution before merging;
- require status checks to pass before merging;
- require the `CI / test` status check;
- block force pushes;
- block branch deletion;
- restrict who can push directly to `main`.

If GitHub asks whether administrators should bypass the rule, prefer no bypass
for normal work. Use a temporary administrator bypass only for repository
recovery.

## Keep Branches Mergeable

Contributor branches should be narrow and reviewable:

- one policy, validator, documentation, or probe improvement per branch;
- no generated run artifacts committed unless they are small checked-in fixtures;
- no prompts, completions, raw logs, secrets, private IDs, or raw KV/cache
  tensors;
- branch pushes under `codex/**` run CI before the branch becomes a PR;
- `ruff`, `mypy`, `pytest`, and public readiness checks should pass before a
  review request;
- policy-pack changes should generate, check, archive, and verify the bundled
  trace pack.

## Required Checks

Keep `.github/workflows/ci.yml` as the required check. It runs:

- package install and environment diagnostics;
- `ruff check .`;
- `mypy src`;
- `pytest -q`;
- no-GPU public demo smoke;
- public readiness gate;
- policy-pack archive smoke;
- wheel build and `py.typed` verification.

## Merge Policy

Merge only when the PR keeps Locality on the public wedge:

```text
sanitized traces
-> offline replay / sweep / autotune
-> report-only runtime policy pack
-> live OpenAI-compatible validation packet when needed
```

Do not merge broad platform work such as Kubernetes scheduling, generic GPU
orchestration, custom CUDA kernels, model-serving rewrites, or production
autopilot behavior unless the project explicitly changes scope.
