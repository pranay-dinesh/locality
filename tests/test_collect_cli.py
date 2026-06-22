from __future__ import annotations

from typer.testing import CliRunner

from locality.cli import app
from locality.telemetry.storage import connect, fetch_gpu_samples, get_latest_run_id


def test_collect_mock_cli_writes_run(tmp_path) -> None:
    db_path = tmp_path / "mock.sqlite"
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "collect",
            "--provider",
            "mock",
            "--duration-sec",
            "0.05",
            "--interval-sec",
            "0.01",
            "--db",
            str(db_path),
            "--run-name",
            "test-run",
        ],
    )

    assert result.exit_code == 0, result.output
    with connect(db_path) as conn:
        run_id = get_latest_run_id(conn)
        samples = fetch_gpu_samples(conn, run_id)

    assert len(samples) >= 1
    assert samples[0]["provider"] == "mock"
