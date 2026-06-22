from __future__ import annotations

from typing import Protocol, Sequence

from locality.telemetry.schema import GpuSample


class TelemetryProvider(Protocol):
    name: str

    def is_available(self) -> bool:
        """Return whether the provider can sample on this host."""

    def sample(self) -> Sequence[GpuSample]:
        """Return zero or more GPU telemetry samples."""
