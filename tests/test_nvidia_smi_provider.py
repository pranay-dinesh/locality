from __future__ import annotations

import subprocess
from collections.abc import Sequence

from locality.telemetry.nvidia_smi_provider import FIELD_CANDIDATES, NvidiaSmiProvider


def test_nvidia_smi_provider_parses_supported_csv_fields() -> None:
    commands: list[list[str]] = []

    def runner(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        if "--help-query-gpu" in args:
            return subprocess.CompletedProcess(args, 0, stdout="\n".join(FIELD_CANDIDATES), stderr="")
        query_arg = next(arg for arg in args if arg.startswith("--query-gpu="))
        fields = query_arg.removeprefix("--query-gpu=").split(",")
        values = {
            "index": "0",
            "uuid": "GPU-abc",
            "name": "NVIDIA Test GPU",
            "temperature.gpu": "61",
            "temperature.memory": "N/A",
            "utilization.gpu": "77",
            "utilization.memory": "33",
            "power.draw": "201.5",
            "power.limit": "250",
            "clocks.current.graphics": "1500",
            "clocks.current.sm": "1495",
            "clocks.current.memory": "5001",
            "clocks.current.video": "N/A",
            "memory.used": "1024",
            "memory.total": "24576",
            "pstate": "P2",
            "clocks_throttle_reasons.active": "0x0000000000000001",
            "clocks_throttle_reasons.gpu_idle": "Not Active",
            "clocks_throttle_reasons.applications_clocks_setting": "Not Active",
            "clocks_throttle_reasons.sw_power_cap": "Active",
            "clocks_throttle_reasons.hw_slowdown": "Not Active",
            "clocks_throttle_reasons.hw_thermal_slowdown": "Not Active",
            "clocks_throttle_reasons.sw_thermal_slowdown": "Not Active",
            "clocks_throttle_reasons.sync_boost": "Not Active",
            "clocks_throttle_reasons.hw_power_brake_slowdown": "Not Active",
        }
        stdout = ",".join(values[field] for field in fields)
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    provider = NvidiaSmiProvider(
        nvidia_smi_path="nvidia-smi",
        runner=runner,
        hostname="test-host",
    )

    assert provider.is_available() is True
    samples = list(provider.sample())

    assert len(samples) == 1
    sample = samples[0]
    assert sample.provider == "nvidia-smi"
    assert sample.hostname == "test-host"
    assert sample.gpu_index == 0
    assert sample.gpu_uuid == "GPU-abc"
    assert sample.temperature_gpu_c == 61.0
    assert sample.temperature_memory_c is None
    assert sample.power_draw_w == 201.5
    assert sample.throttle_active is True
    assert sample.throttle_reason_sw_power_cap is True
    assert sample.throttle_reason_gpu_idle is False
    assert commands[0] == ["nvidia-smi", "--help-query-gpu"]


def test_nvidia_smi_provider_omits_unsupported_fields() -> None:
    supported_fields = {"index", "uuid", "name", "temperature.gpu"}

    def runner(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        query_arg = next(arg for arg in args if arg.startswith("--query-gpu="))
        assert query_arg == "--query-gpu=index,uuid,name,temperature.gpu"
        return subprocess.CompletedProcess(
            args,
            0,
            stdout="0,GPU-abc,NVIDIA Test GPU,55\n",
            stderr="",
        )

    provider = NvidiaSmiProvider(
        nvidia_smi_path="nvidia-smi",
        runner=runner,
        hostname="test-host",
        supported_fields=supported_fields,
    )

    samples = list(provider.sample())

    assert len(samples) == 1
    assert samples[0].temperature_gpu_c == 55.0
    assert samples[0].power_draw_w is None
    assert samples[0].throttle_active is None
