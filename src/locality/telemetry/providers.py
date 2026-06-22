from __future__ import annotations

from dataclasses import dataclass

from locality.telemetry.base import TelemetryProvider
from locality.telemetry.mock_provider import MockTelemetryProvider
from locality.telemetry.nvidia_smi_provider import NvidiaSmiProvider


class ProviderSelectionError(ValueError):
    """Raised when a requested telemetry provider cannot be selected."""


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    provider: TelemetryProvider
    notice: str | None = None


def select_provider(provider_name: str) -> ProviderSelection:
    normalized = provider_name.lower().strip().replace("_", "-")

    if normalized == "mock":
        return ProviderSelection(provider=MockTelemetryProvider())

    if normalized in {"nvidia", "nvidia-smi"}:
        provider = NvidiaSmiProvider()
        if not provider.is_available():
            raise ProviderSelectionError("nvidia-smi provider is not available on this host")
        return ProviderSelection(provider=provider)

    if normalized == "auto":
        nvidia_smi = NvidiaSmiProvider()
        if nvidia_smi.is_available():
            return ProviderSelection(provider=nvidia_smi, notice="Selected nvidia-smi telemetry provider.")
        return ProviderSelection(
            provider=MockTelemetryProvider(),
            notice="No NVIDIA telemetry provider available; falling back to mock telemetry.",
        )

    raise ProviderSelectionError(
        "Unsupported provider. Use one of: auto, mock, nvidia-smi."
    )
