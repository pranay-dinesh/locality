from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Literal, Mapping

ExternalServingArrivalMode = Literal["burst", "fixed", "poisson"]
ExternalServingTemplateMode = Literal["round-robin", "random"]


@dataclass(frozen=True, slots=True)
class ExternalServingPlanGeneratorConfig:
    request_count: int
    arrival_mode: ExternalServingArrivalMode = "fixed"
    interarrival_sec: float = 0.5
    arrival_rate_rps: float | None = None
    arrival_start_sec: float = 0.0
    jitter_sec: float = 0.0
    seed: int = 0
    template_mode: ExternalServingTemplateMode = "round-robin"
    request_id_prefix: str = "req"


def generate_external_serving_plan_payload(
    template: Mapping[str, Any],
    config: ExternalServingPlanGeneratorConfig,
) -> dict[str, Any]:
    _validate_generator_config(config)
    template_requests = _template_requests(template)
    rng = random.Random(config.seed)
    arrivals = _request_arrivals(config, rng)
    generated_requests: list[dict[str, Any]] = []

    for index, arrival_sec in enumerate(arrivals):
        source_index = _template_index(
            index=index,
            template_count=len(template_requests),
            mode=config.template_mode,
            rng=rng,
        )
        source_request = template_requests[source_index]
        request_id = f"{config.request_id_prefix}{index:04d}"
        generated_requests.append(
            _generated_request(
                source_request,
                request_id=request_id,
                arrival_sec=arrival_sec,
                source_index=source_index,
            )
        )

    payload = {
        key: value
        for key, value in template.items()
        if key not in {"requests", "generated_from"}
    }
    payload["requests"] = generated_requests
    payload["generated_from"] = {
        "template_request_count": len(template_requests),
        "request_count": config.request_count,
        "arrival_mode": config.arrival_mode,
        "interarrival_sec": config.interarrival_sec,
        "arrival_rate_rps": config.arrival_rate_rps,
        "arrival_start_sec": config.arrival_start_sec,
        "jitter_sec": config.jitter_sec,
        "seed": config.seed,
        "template_mode": config.template_mode,
        "request_id_prefix": config.request_id_prefix,
    }
    return payload


def external_serving_plan_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    requests = _template_requests(payload)
    arrivals = [float(request.get("arrival_sec", 0.0)) for request in requests]
    prefill_count = sum(len(request.get("prefill") or []) for request in requests)
    decode_count = sum(len(request.get("decode") or []) for request in requests)
    prompt_tokens = sum(int(request.get("prompt_tokens") or 0) for request in requests)
    output_tokens = sum(int(request.get("output_tokens") or 0) for request in requests)
    return {
        "request_count": len(requests),
        "prefill_phase_count": prefill_count,
        "decode_phase_count": decode_count,
        "arrival_min_sec": min(arrivals) if arrivals else None,
        "arrival_max_sec": max(arrivals) if arrivals else None,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
    }


def _validate_generator_config(config: ExternalServingPlanGeneratorConfig) -> None:
    if config.request_count <= 0:
        raise ValueError("request_count must be positive")
    if config.arrival_mode not in {"burst", "fixed", "poisson"}:
        raise ValueError("arrival_mode must be burst, fixed, or poisson")
    if config.template_mode not in {"round-robin", "random"}:
        raise ValueError("template_mode must be round-robin or random")
    if config.interarrival_sec < 0:
        raise ValueError("interarrival_sec must be non-negative")
    if config.arrival_start_sec < 0:
        raise ValueError("arrival_start_sec must be non-negative")
    if config.jitter_sec < 0:
        raise ValueError("jitter_sec must be non-negative")
    if config.arrival_mode == "poisson" and (
        config.arrival_rate_rps is None or config.arrival_rate_rps <= 0
    ):
        raise ValueError("poisson arrival mode requires positive arrival_rate_rps")
    if not config.request_id_prefix:
        raise ValueError("request_id_prefix must not be empty")


def _template_requests(template: Mapping[str, Any]) -> list[dict[str, Any]]:
    requests = template.get("requests")
    if not isinstance(requests, list) or not requests:
        raise ValueError("external serving template must contain non-empty requests")
    normalized: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError(f"template request {index} must be a mapping")
        if not request.get("request_id"):
            raise ValueError(f"template request {index} must have request_id")
        normalized.append(dict(request))
    return normalized


def _request_arrivals(
    config: ExternalServingPlanGeneratorConfig,
    rng: random.Random,
) -> list[float]:
    arrivals: list[float] = []
    current_sec = config.arrival_start_sec
    for index in range(config.request_count):
        if config.arrival_mode == "burst":
            current_sec = config.arrival_start_sec
        elif config.arrival_mode == "fixed":
            current_sec = config.arrival_start_sec + (index * config.interarrival_sec)
        elif index > 0:
            assert config.arrival_rate_rps is not None
            current_sec += rng.expovariate(config.arrival_rate_rps)

        jitter = rng.uniform(-config.jitter_sec, config.jitter_sec)
        arrival_sec = max(config.arrival_start_sec, current_sec + jitter)
        arrivals.append(round(arrival_sec, 6))
    return sorted(arrivals)


def _template_index(
    *,
    index: int,
    template_count: int,
    mode: ExternalServingTemplateMode,
    rng: random.Random,
) -> int:
    if mode == "random":
        return rng.randrange(template_count)
    return index % template_count


def _generated_request(
    source_request: Mapping[str, Any],
    *,
    request_id: str,
    arrival_sec: float,
    source_index: int,
) -> dict[str, Any]:
    original_request_id = str(source_request["request_id"])
    generated = {
        key: value
        for key, value in source_request.items()
        if key not in {"request_id", "arrival_sec", "prefill", "decode", "template_source"}
    }
    generated["request_id"] = request_id
    generated["arrival_sec"] = arrival_sec
    generated["template_source"] = {
        "request_id": original_request_id,
        "request_index": source_index,
    }
    generated["prefill"] = [
        _generated_phase(phase, original_request_id, request_id)
        for phase in source_request.get("prefill") or []
    ]
    generated["decode"] = [
        _generated_phase(phase, original_request_id, request_id)
        for phase in source_request.get("decode") or []
    ]
    return generated


def _generated_phase(
    source_phase: Mapping[str, Any],
    original_request_id: str,
    request_id: str,
) -> dict[str, Any]:
    phase = dict(source_phase)
    label = phase.get("label")
    if isinstance(label, str):
        phase["label"] = _rewrite_label(label, original_request_id, request_id)
    return phase


def _rewrite_label(label: str, original_request_id: str, request_id: str) -> str:
    if label == original_request_id:
        return request_id
    prefix = f"{original_request_id}-"
    if label.startswith(prefix):
        return f"{request_id}-{label[len(prefix):]}"
    return f"{request_id}-{label}"
