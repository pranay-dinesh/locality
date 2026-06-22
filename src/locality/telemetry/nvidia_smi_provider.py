from __future__ import annotations

import csv
import io
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import Any

from locality.telemetry.schema import GpuSample


CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


FIELD_CANDIDATES = [
    "index",
    "uuid",
    "name",
    "temperature.gpu",
    "temperature.memory",
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "power.limit",
    "clocks.current.graphics",
    "clocks.current.sm",
    "clocks.current.memory",
    "clocks.current.video",
    "memory.used",
    "memory.total",
    "pstate",
    "clocks_throttle_reasons.active",
    "clocks_throttle_reasons.gpu_idle",
    "clocks_throttle_reasons.applications_clocks_setting",
    "clocks_throttle_reasons.sw_power_cap",
    "clocks_throttle_reasons.hw_slowdown",
    "clocks_throttle_reasons.hw_thermal_slowdown",
    "clocks_throttle_reasons.sw_thermal_slowdown",
    "clocks_throttle_reasons.sync_boost",
    "clocks_throttle_reasons.hw_power_brake_slowdown",
]

TRUE_VALUES = {"1", "true", "yes", "y", "active", "enabled", "on"}
FALSE_VALUES = {"0", "false", "no", "n", "not active", "disabled", "off"}
NULL_VALUES = {"", "n/a", "na", "none", "null", "[not supported]", "not supported"}


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def _normalize(value: str | None) -> str:
    return "" if value is None else value.strip()


def _parse_float(value: str | None) -> float | None:
    normalized = _normalize(value)
    if normalized.lower() in NULL_VALUES:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    parsed = _parse_float(value)
    if parsed is None:
        return None
    return int(parsed)


def _parse_str(value: str | None) -> str | None:
    normalized = _normalize(value)
    if normalized.lower() in NULL_VALUES:
        return None
    return normalized


def _parse_bool(value: str | None) -> bool | None:
    normalized = _normalize(value).lower()
    if normalized in NULL_VALUES:
        return None
    if normalized.startswith("0x"):
        try:
            return int(normalized, 16) != 0
        except ValueError:
            return None
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    return None


class NvidiaSmiProvider:
    """Telemetry provider backed by `nvidia-smi --query-gpu`.

    The provider detects supported query fields before sampling. Unsupported
    fields are left as `None`, which preserves the database contract across
    consumer and datacenter NVIDIA GPUs.
    """

    name = "nvidia-smi"

    def __init__(
        self,
        *,
        nvidia_smi_path: str | None = None,
        runner: CommandRunner | None = None,
        hostname: str | None = None,
        supported_fields: set[str] | None = None,
    ) -> None:
        self._nvidia_smi_path = nvidia_smi_path or shutil.which("nvidia-smi")
        self._runner = runner or _default_runner
        self._hostname = hostname or socket.gethostname()
        self._supported_fields = supported_fields
        self._query_fields: list[str] | None = None

    def is_available(self) -> bool:
        if self._nvidia_smi_path is None:
            return False
        try:
            return bool(self._get_query_fields())
        except (OSError, subprocess.SubprocessError):
            return False

    def sample(self) -> Sequence[GpuSample]:
        if self._nvidia_smi_path is None:
            return []

        fields = self._get_query_fields()
        if not fields:
            return []

        result = self._runner(
            [
                self._nvidia_smi_path,
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ]
        )
        if result.returncode != 0:
            return []

        ts_ns = time.time_ns()
        samples: list[GpuSample] = []
        for values in csv.reader(io.StringIO(result.stdout)):
            if not values:
                continue
            row = dict(zip(fields, values, strict=False))
            samples.append(self._sample_from_row(ts_ns, row, fields))
        return samples

    def _get_query_fields(self) -> list[str]:
        if self._query_fields is not None:
            return self._query_fields

        supported = self._detect_supported_fields()
        self._query_fields = [field for field in FIELD_CANDIDATES if field in supported]
        return self._query_fields

    def _detect_supported_fields(self) -> set[str]:
        if self._supported_fields is not None:
            return self._supported_fields
        if self._nvidia_smi_path is None:
            return set()

        result = self._runner([self._nvidia_smi_path, "--help-query-gpu"])
        if result.returncode != 0:
            return set()

        help_text = result.stdout
        return {field for field in FIELD_CANDIDATES if field in help_text}

    def _sample_from_row(
        self,
        ts_ns: int,
        row: dict[str, str],
        fields: Sequence[str],
    ) -> GpuSample:
        raw: dict[str, Any] = {
            "nvidia_smi": {field: _parse_str(row.get(field)) for field in fields},
            "query_fields": list(fields),
        }

        return GpuSample(
            ts_ns=ts_ns,
            hostname=self._hostname,
            provider=self.name,
            gpu_index=_parse_int(row.get("index")),
            gpu_uuid=_parse_str(row.get("uuid")),
            gpu_name=_parse_str(row.get("name")),
            temperature_gpu_c=_parse_float(row.get("temperature.gpu")),
            temperature_memory_c=_parse_float(row.get("temperature.memory")),
            temperature_hotspot_c=None,
            power_draw_w=_parse_float(row.get("power.draw")),
            power_limit_w=_parse_float(row.get("power.limit")),
            energy_j=None,
            utilization_gpu_pct=_parse_float(row.get("utilization.gpu")),
            utilization_memory_pct=_parse_float(row.get("utilization.memory")),
            memory_used_mb=_parse_float(row.get("memory.used")),
            memory_total_mb=_parse_float(row.get("memory.total")),
            graphics_clock_mhz=_parse_float(row.get("clocks.current.graphics")),
            sm_clock_mhz=_parse_float(row.get("clocks.current.sm")),
            memory_clock_mhz=_parse_float(row.get("clocks.current.memory")),
            video_clock_mhz=_parse_float(row.get("clocks.current.video")),
            pstate=_parse_str(row.get("pstate")),
            throttle_active=_parse_bool(row.get("clocks_throttle_reasons.active")),
            throttle_reason_gpu_idle=_parse_bool(row.get("clocks_throttle_reasons.gpu_idle")),
            throttle_reason_app_clocks=_parse_bool(
                row.get("clocks_throttle_reasons.applications_clocks_setting")
            ),
            throttle_reason_sw_power_cap=_parse_bool(
                row.get("clocks_throttle_reasons.sw_power_cap")
            ),
            throttle_reason_hw_slowdown=_parse_bool(
                row.get("clocks_throttle_reasons.hw_slowdown")
            ),
            throttle_reason_hw_thermal=_parse_bool(
                row.get("clocks_throttle_reasons.hw_thermal_slowdown")
            ),
            throttle_reason_sw_thermal=_parse_bool(
                row.get("clocks_throttle_reasons.sw_thermal_slowdown")
            ),
            throttle_reason_sync_boost=_parse_bool(
                row.get("clocks_throttle_reasons.sync_boost")
            ),
            throttle_reason_hw_power_brake=_parse_bool(
                row.get("clocks_throttle_reasons.hw_power_brake_slowdown")
            ),
            raw=raw,
        )
