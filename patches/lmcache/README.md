# Upstream patch

`0001-add-progressive-key-salt-boundaries.patch` is the only active LMCache
patch in this branch. It was generated from and validated against:

- repository: https://github.com/LMCache/LMCache
- branch: `dev`
- commit: `668a1fd6ae4988a60fd7ea1a7cbd9f06db054b52`
- validation: `20 passed`, `8 skipped` in `tests/v1/test_token_database.py`

The patch changes two upstream files, adds 189 lines, and deletes 2. It does
not add an environment-loaded hook, backend changes, persistence formats, or
new dependencies. See the root README and technical report for semantics,
claims, and reproduction.
