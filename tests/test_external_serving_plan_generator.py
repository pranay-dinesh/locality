from __future__ import annotations

import json

import yaml
from typer.testing import CliRunner

from locality.cli import app
from locality.workloads.external_serving_plan import (
    ExternalServingPlanGeneratorConfig,
    generate_external_serving_plan_payload,
)


def _template() -> dict[str, object]:
    return {
        "workload_name": "unit-serving-template",
        "workload_class": "external-llm-serving",
        "scheduler": "phase-aware",
        "requests": [
            {
                "request_id": "req0",
                "arrival_sec": 0.0,
                "prompt_tokens": 128,
                "output_tokens": 16,
                "prefill": [
                    {
                        "label": "req0-prefill",
                        "workload_class": "prefill",
                        "prompt_tokens": 128,
                        "command": "python -c pass",
                    }
                ],
                "decode": [
                    {
                        "label": "req0-decode",
                        "workload_class": "decode",
                        "output_tokens": 16,
                        "command": "python -c pass",
                    }
                ],
            },
            {
                "request_id": "req1",
                "arrival_sec": 0.0,
                "prompt_tokens": 64,
                "output_tokens": 8,
                "prefill": [
                    {
                        "label": "req1-prefill-a",
                        "workload_class": "prefill",
                        "prompt_tokens": 32,
                        "command": "python -c pass",
                    },
                    {
                        "label": "req1-prefill-b",
                        "workload_class": "prefill",
                        "prompt_tokens": 32,
                        "command": "python -c pass",
                    },
                ],
                "decode": [],
            },
        ],
    }


def test_generate_external_serving_plan_fixed_round_robin_rewrites_ids() -> None:
    payload = generate_external_serving_plan_payload(
        _template(),
        ExternalServingPlanGeneratorConfig(
            request_count=4,
            arrival_mode="fixed",
            interarrival_sec=0.25,
            request_id_prefix="gen",
        ),
    )

    requests = payload["requests"]
    assert isinstance(requests, list)
    assert [request["request_id"] for request in requests] == [
        "gen0000",
        "gen0001",
        "gen0002",
        "gen0003",
    ]
    assert [request["arrival_sec"] for request in requests] == [0.0, 0.25, 0.5, 0.75]
    assert requests[0]["prefill"][0]["label"] == "gen0000-prefill"
    assert requests[1]["prefill"][0]["label"] == "gen0001-prefill-a"
    assert requests[1]["template_source"]["request_id"] == "req1"
    assert payload["generated_from"]["template_request_count"] == 2


def test_generate_external_serving_plan_poisson_is_deterministic() -> None:
    config = ExternalServingPlanGeneratorConfig(
        request_count=5,
        arrival_mode="poisson",
        arrival_rate_rps=2.0,
        seed=7,
        template_mode="random",
    )

    first = generate_external_serving_plan_payload(_template(), config)
    second = generate_external_serving_plan_payload(_template(), config)

    first_arrivals = [request["arrival_sec"] for request in first["requests"]]
    second_arrivals = [request["arrival_sec"] for request in second["requests"]]
    assert first_arrivals == second_arrivals
    assert first_arrivals == sorted(first_arrivals)
    assert len(set(first_arrivals)) > 1


def test_generate_external_serving_plan_cli_writes_yaml_and_summary(tmp_path) -> None:
    template_path = tmp_path / "template.yaml"
    out_path = tmp_path / "generated.yaml"
    template_path.write_text(yaml.safe_dump(_template(), sort_keys=False), encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "generate-external-serving-plan",
            "--template",
            str(template_path),
            "--out",
            str(out_path),
            "--request-count",
            "3",
            "--arrival-mode",
            "fixed",
            "--interarrival-sec",
            "0.4",
            "--request-id-prefix",
            "load",
        ],
    )

    assert result.exit_code == 0, result.output
    generated = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert [request["arrival_sec"] for request in generated["requests"]] == [
        0.0,
        0.4,
        0.8,
    ]
    assert generated["requests"][2]["request_id"] == "load0002"
    summary = json.loads(out_path.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["summary"]["request_count"] == 3
    assert summary["summary"]["prefill_phase_count"] == 4
    assert "Generated External Serving Plan" in result.output
