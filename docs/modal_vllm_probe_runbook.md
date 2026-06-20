# Modal vLLM Packet Probe Runbook

Use this when you want a true Linux GPU/vLLM packet without installing WSL or a
new OS on your laptop.

The Modal runner starts vLLM on a remote Modal L4 GPU, runs GPUalpha's packet
probe inside the same container, captures `nvidia-smi`, validates the packet,
and downloads a zip into local `runs/`.

## 1. Install And Authenticate Modal

From PowerShell in the GPUalpha repo:

```powershell
cd "C:\Users\Pranay Dinesh\Documents\GPUalpha"
.venv\Scripts\python.exe -m pip install ".[cloud]"
.venv\Scripts\python.exe -m modal setup
```

`modal setup` opens a browser for authentication. Finish that flow, then come
back to PowerShell.

## 2. Run The Cloud vLLM Probe

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py
```

The first run builds a container image and downloads
`Qwen/Qwen2.5-1.5B-Instruct`, so expect it to take several minutes.

The script writes a local zip like:

```text
runs/modal_vllm_packet_<timestamp>.zip
```

That zip contains:

```text
runs/modal_vllm_packet_probe_<timestamp>/
  agent_trace.jsonl
  vllm_request_dump.json
  nvidia_smi.csv
  vllm_server.log
reports/modal_vllm_packet_probe_<timestamp>_import/
  evidence_bundle.md
  advisor_report/
```

## Optional Tuning

For a shorter smoke run:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --calls 8 --max-tokens 128
```

For lower memory pressure:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --max-model-len 2048 --gpu-memory-utilization 0.70
```

## What Success Looks Like

The remote logs should show:

- vLLM health check passed,
- `run_agent_packet_probe.py` writing a packet directory,
- `advisor import-check` passing strict readiness,
- a local zip written under `runs/`.

## Cleanup

Modal functions scale down automatically after the run. Check your Modal
dashboard afterward and stop/delete anything unexpected if it remains running.
