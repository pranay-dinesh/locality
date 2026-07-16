#!/usr/bin/env python3
"""Run the preregistered CPU experiment and emit one JSON evidence file."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping

# Keep the checked-out source tree runnable without an editable install.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from locality.lmcache_key_boundaries import (  # noqa: E402
    BOUNDARIES_CONFIG_KEY,
    BOUNDARY_TAG_KEY,
    BoundaryConfigError,
    KeySaltBoundarySchedule,
    MAX_SALT_BYTES,
)


SCHEMA = "lmcache-key-boundaries-evidence-v1"
CHUNK_SIZE = 64
CHUNK_COUNT = 8
STARTS = tuple(range(0, CHUNK_COUNT * CHUNK_SIZE, CHUNK_SIZE))
UPSTREAM = {
    "lmcache": "668a1fd6ae4988a60fd7ea1a7cbd9f06db054b52",
    "vllm": "0becb7486b3e368bb9c0e56b1ca3ccf8ee53911a",
    "sglang": "b0b2dfbda1173e15f4707d63c9f4a7263971f41c",
    "tensorrt_llm": "47ded3ff4f59262d3d62851db731d49888a3889b",
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)
    return ordered[index]


def boundary_configs(org: str, user: str) -> dict[str, Any]:
    return {
        BOUNDARIES_CONFIG_KEY: [
            {"offset": 4 * CHUNK_SIZE, "salt": org},
            {"offset": 6 * CHUNK_SIZE, "salt": user},
        ]
    }


def token_chunks() -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(range(chunk * CHUNK_SIZE, (chunk + 1) * CHUNK_SIZE))
        for chunk in range(CHUNK_COUNT)
    )


def build_keys(
    request_configs: Mapping[str, Any] | None,
) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    schedule = KeySaltBoundarySchedule.from_request_configs(
        request_configs, chunk_size=CHUNK_SIZE
    )
    previous = bytes(32)
    keys: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for start, tokens in zip(STARTS, token_chunks(), strict=True):
        token_bytes = b"".join(token.to_bytes(4, "big") for token in tokens)
        previous = hashlib.sha256(previous + token_bytes).digest()
        resolved = schedule.configs_for_chunk(request_configs, start) or {}
        tags = tuple(
            sorted(
                (key, str(value))
                for key, value in resolved.items()
                if key.startswith("lmcache.tag.")
            )
        )
        keys.append((previous.hex(), tags))
    return tuple(keys)


def resolve_key_configs(
    request_configs: Mapping[str, Any] | None,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Exercise the complete request-config path touched by the mechanism."""

    schedule = KeySaltBoundarySchedule.from_request_configs(
        request_configs, chunk_size=CHUNK_SIZE
    )
    resolved_tags: list[tuple[tuple[str, str], ...]] = []
    for start in STARTS:
        resolved = schedule.configs_for_chunk(request_configs, start) or {}
        resolved_tags.append(
            tuple(
                sorted(
                    (key, str(value))
                    for key, value in resolved.items()
                    if key.startswith("lmcache.tag.")
                )
            )
        )
    return tuple(resolved_tags)


def hit_count(stored: tuple, probe: tuple) -> int:
    stored_set = set(stored)
    count = 0
    for key in probe:
        if key not in stored_set:
            break
        count += 1
    return count


def utility_results() -> dict[str, Any]:
    raw = build_keys(None)
    whole_a = build_keys({"lmcache.tag.cache_salt": "org-a/user-a"})
    whole_b = build_keys({"lmcache.tag.cache_salt": "org-b/user-b"})
    progressive_a = build_keys(boundary_configs("org-a", "user-a"))
    progressive_same_org = build_keys(boundary_configs("org-a", "user-b"))
    progressive_other_org = build_keys(boundary_configs("org-b", "user-b"))

    scenarios = {
        "unsalted_negative_control": {
            "hit_chunks": hit_count(raw, raw),
            "allowed_chunks": 4,
        },
        "whole_request_other_domain": {
            "hit_chunks": hit_count(whole_a, whole_b),
            "allowed_chunks": 0,
        },
        "progressive_same_domain": {
            "hit_chunks": hit_count(progressive_a, progressive_a),
            "allowed_chunks": 8,
        },
        "progressive_same_org_other_user": {
            "hit_chunks": hit_count(progressive_a, progressive_same_org),
            "allowed_chunks": 6,
        },
        "progressive_other_org": {
            "hit_chunks": hit_count(progressive_a, progressive_other_org),
            "allowed_chunks": 4,
        },
    }
    for result in scenarios.values():
        result["protected_cross_hits"] = max(
            0, result["hit_chunks"] - result["allowed_chunks"]
        )
    return {
        "scenarios": scenarios,
        "public_prefix_reuse_gain_chunks_vs_whole_request": (
            scenarios["progressive_other_org"]["hit_chunks"]
            - scenarios["whole_request_other_domain"]["hit_chunks"]
        ),
        "same_domain_hit_rate": scenarios["progressive_same_domain"]["hit_chunks"]
        / CHUNK_COUNT,
    }


def adversarial_results() -> dict[str, Any]:
    cases = [
        {BOUNDARIES_CONFIG_KEY: "not-a-list"},
        {BOUNDARIES_CONFIG_KEY: ["not-an-object"]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": 0, "salt": "x", "extra": 1}]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": True, "salt": "x"}]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": -64, "salt": "x"}]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": 1, "salt": "x"}]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": 0, "salt": ""}]},
        {BOUNDARIES_CONFIG_KEY: [{"offset": 0, "salt": 3}]},
        {
            BOUNDARIES_CONFIG_KEY: [
                {"offset": 0, "salt": "x"},
                {"offset": 0, "salt": "y"},
            ]
        },
        {
            BOUNDARIES_CONFIG_KEY: [
                {"offset": 64, "salt": "x"},
                {"offset": 0, "salt": "y"},
            ]
        },
        {BOUNDARIES_CONFIG_KEY: [{"offset": 0, "salt": "x" * (MAX_SALT_BYTES + 1)}]},
        {
            BOUNDARIES_CONFIG_KEY: [{"offset": 0, "salt": "x"}],
            BOUNDARY_TAG_KEY: "injected",
        },
    ]
    passed = 0
    for case in cases:
        try:
            build_keys(case)
        except BoundaryConfigError:
            passed += 1
    return {"passed": passed, "total": len(cases), "fail_closed": passed == len(cases)}


def digest_only() -> str:
    keys = build_keys(boundary_configs("org-a", "user-a"))
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def restart_results() -> dict[str, Any]:
    expected = digest_only()
    matched = 0
    seeds = ["0", "1", "42", "random"]
    for seed in seeds:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--digest-only"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        matched += completed.stdout.strip() == expected
    return {"matched": matched, "total": len(seeds), "digest": expected}


def concurrency_results() -> dict[str, Any]:
    expected = build_keys(boundary_configs("org-a", "user-a"))
    tasks = 1024
    with ThreadPoolExecutor(max_workers=32) as executor:
        results = executor.map(
            lambda _: build_keys(boundary_configs("org-a", "user-a")),
            range(tasks),
        )
        matched = sum(result == expected for result in results)
    return {"matched": matched, "total": tasks, "workers": 32}


def benchmark(iterations: int, repeats: int) -> dict[str, Any]:
    manual = {"lmcache.tag.cache_salt": "org-a/user-a"}
    progressive = boundary_configs("org-a", "user-a")
    for _ in range(200):
        resolve_key_configs(manual)
        resolve_key_configs(progressive)

    manual_samples: list[float] = []
    progressive_samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(iterations):
            resolve_key_configs(manual)
        manual_samples.append((time.perf_counter_ns() - start) / iterations / 1000)

        start = time.perf_counter_ns()
        for _ in range(iterations):
            resolve_key_configs(progressive)
        progressive_samples.append(
            (time.perf_counter_ns() - start) / iterations / 1000
        )

    manual_median = statistics.median(manual_samples)
    progressive_median = statistics.median(progressive_samples)
    delta = progressive_median - manual_median
    return {
        "iterations_per_repeat": iterations,
        "repeats": repeats,
        "chunk_count": CHUNK_COUNT,
        "scope": "schedule validation plus eight request-config resolutions",
        "manual_us_per_request": {
            "median": manual_median,
            "p95": percentile(manual_samples, 0.95),
            "samples": manual_samples,
        },
        "progressive_us_per_request": {
            "median": progressive_median,
            "p95": percentile(progressive_samples, 0.95),
            "samples": progressive_samples,
        },
        "delta_us_per_request": delta,
        "delta_us_per_chunk": delta / CHUNK_COUNT,
        "relative_delta_percent": delta / manual_median * 100,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_value(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/lmcache_key_boundaries/evidence.json"))
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--digest-only", action="store_true")
    args = parser.parse_args()

    if args.digest_only:
        print(digest_only())
        return 0

    started = time.time()
    root = REPOSITORY_ROOT
    utility = utility_results()
    adversarial = adversarial_results()
    restart = restart_results()
    concurrency = concurrency_results()
    timing = benchmark(args.iterations, args.repeats)

    scenarios = utility["scenarios"]
    kill_reasons: list[str] = []
    if scenarios["progressive_other_org"]["protected_cross_hits"]:
        kill_reasons.append("protected organization suffix cross-hit")
    if scenarios["progressive_same_org_other_user"]["protected_cross_hits"]:
        kill_reasons.append("protected user suffix cross-hit")
    if scenarios["progressive_other_org"]["hit_chunks"] != 4:
        kill_reasons.append("public prefix reuse was not exactly four chunks")
    if utility["same_domain_hit_rate"] != 1.0:
        kill_reasons.append("same-domain hit rate below 100%")
    if not adversarial["fail_closed"]:
        kill_reasons.append("malformed schedule failed open")
    if restart["matched"] != restart["total"]:
        kill_reasons.append("restart/hash-seed mismatch")
    if concurrency["matched"] != concurrency["total"]:
        kill_reasons.append("concurrency mismatch")
    if timing["progressive_us_per_request"]["median"] > 25:
        kill_reasons.append("progressive median exceeded 25 us/request")
    if timing["delta_us_per_chunk"] > 5:
        kill_reasons.append("progressive delta exceeded 5 us/chunk")

    source_paths = [
        root / "src/locality/lmcache_key_boundaries.py",
        root / "scripts/run_lmcache_key_boundaries_experiment.py",
        root / "docs/research/lmcache_key_boundaries_preregistration.md",
    ]
    evidence = {
        "schema": SCHEMA,
        "verdict": "useful_upstream_contribution" if not kill_reasons else "killed",
        "kill_reasons": kill_reasons,
        "preregistered": True,
        "runtime_seconds": time.time() - started,
        "utility": utility,
        "adversarial": adversarial,
        "restart": restart,
        "concurrency": concurrency,
        "timing": timing,
        "environment": {
            "generated_at_unix": time.time(),
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": sys.executable,
            "cpu": platform.processor(),
            "git_commit": git_value(root, "rev-parse", "HEAD"),
            "git_branch": git_value(root, "branch", "--show-current"),
            "git_status": git_value(root, "status", "--short"),
            "upstream_commits": UPSTREAM,
            "source_sha256": {
                str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
                for path in source_paths
            },
            "command": " ".join(sys.argv),
        },
        "limitations": [
            "CPU key-path and cache-utility simulation, not production GPU throughput.",
            "Trusted frontend must choose high-entropy isolation salts correctly.",
            "Boundaries are LMCache-chunk aligned; token-level privacy is not claimed.",
            "Multi-barrier salting has prior art; novelty is not claimed.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "verdict": evidence["verdict"], "kill_reasons": kill_reasons}, indent=2))
    return 0 if not kill_reasons else 2


if __name__ == "__main__":
    raise SystemExit(main())
