from __future__ import annotations

from locality.workloads.webgl_stress import WEBGL_STRESS_HTML, write_webgl_stress_html


def test_write_webgl_stress_html(tmp_path) -> None:
    path = tmp_path / "stress.html"

    write_webgl_stress_html(path)

    html = path.read_text(encoding="utf-8")
    assert "WebGL2" in html
    assert "powerPreference" in html
    assert WEBGL_STRESS_HTML == html
