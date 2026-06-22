from __future__ import annotations

from locality.telemetry.mock_provider import MockTelemetryProvider
from locality.telemetry.providers import select_provider


def test_select_provider_mock() -> None:
    selection = select_provider("mock")

    assert isinstance(selection.provider, MockTelemetryProvider)
    assert selection.notice is None
