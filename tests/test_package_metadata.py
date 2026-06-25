from __future__ import annotations

from importlib import resources

import locality


def test_package_declares_pep561_typed_marker() -> None:
    marker = resources.files(locality).joinpath("py.typed")

    assert marker.is_file()
