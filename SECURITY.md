# Security Policy

GPUalpha is an early research/prototype project. Please treat all trace and
benchmark artifacts as potentially sensitive.

## Supported Versions

Security fixes target the `main` branch until the project starts publishing
versioned releases.

## Reporting A Vulnerability

Please do not open a public issue for a vulnerability that exposes secrets,
private trace data, prompt/completion contents, customer information, or an
unsafe file-handling path.

Use GitHub private vulnerability reporting if it is enabled for the repository.
If that is not available, contact the maintainer through the GitHub profile and
share only the minimum information needed to reproduce the issue.

## Data Handling Expectations

GPUalpha should not require raw prompts, completions, customer text, secrets,
raw tool outputs, raw logs, raw code, or raw KV tensors. Reports and examples
should use sanitized IDs, hashes, counters, timestamps, latency fields, and
telemetry summaries.

If you find a place where the gateway, advisor, or a probe writes raw sensitive
payload data into packet metadata, treat it as a security bug.
