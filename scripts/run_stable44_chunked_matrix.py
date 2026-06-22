from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class MatrixLeg:
    label: str
    policy: str
    scheduler: str
    policy_config: str | None = None
    work_conserving_admission: bool = False
    work_conserving_admission_mode: str = "any-delay"


@dataclass(frozen=True, slots=True)
class MatrixRunOptions:
    tag: str
    python: str
    plan: Path
    run_root: Path
    report_root: Path
    start_temp_target_c: float
    start_temp_tolerance_c: float
    start_temp_stable_samples: int
    start_temp_max_cycles: int
    outer_timeout_sec: float
    per_phase_timeout_sec: float
    max_temp_abort_c: float
    debt_threshold_c: float
    interval_sec: float
    decode_window_prefill_wait_sec: float


LEGS: tuple[MatrixLeg, ...] = (
    MatrixLeg(
        label="chunked_fifo_noop",
        policy="noop",
        scheduler="fifo",
    ),
    MatrixLeg(
        label="chunked_reactive54_fifo",
        policy="reactive-threshold",
        scheduler="fifo",
        policy_config="configs/controller.thermal_credit_54_llm_phase_nowarm.yaml",
    ),
    MatrixLeg(
        label="chunked_decodewindow_tc54",
        policy="thermal-credit",
        scheduler="decode-window",
        policy_config="configs/controller.thermal_credit_54_llm_phase_nowarm.yaml",
    ),
    MatrixLeg(
        label="chunked_decodewindow_mpc_recent",
        policy="thermal-headroom-mpc",
        scheduler="decode-window",
        policy_config="configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp.yaml",
    ),
)

LATENCY_GUARD_LEG = MatrixLeg(
    label="chunked_decodewindow_mpc_latency_guard",
    policy="thermal-headroom-mpc",
    scheduler="decode-window",
    policy_config=(
        "configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    ),
)

BALANCED_GUARD_LEG = MatrixLeg(
    label="chunked_decodewindow_mpc_balanced_guard",
    policy="thermal-headroom-mpc",
    scheduler="decode-window",
    policy_config=(
        "configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp_balanced_guard.yaml"
    ),
)

SOFT_GUARD_LEG = MatrixLeg(
    label="chunked_decodewindow_mpc_soft_guard",
    policy="thermal-headroom-mpc",
    scheduler="decode-window",
    policy_config=(
        "configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp_soft_guard.yaml"
    ),
)

WORK_CONSERVING_GUARD_LEG = MatrixLeg(
    label="chunked_decodewindow_mpc_work_conserving_guard",
    policy="thermal-headroom-mpc",
    scheduler="decode-window",
    policy_config=(
        "configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    ),
    work_conserving_admission=True,
)

SAFE_WORK_CONSERVING_GUARD_LEG = MatrixLeg(
    label="chunked_decodewindow_mpc_soft_work_conserving_guard",
    policy="thermal-headroom-mpc",
    scheduler="decode-window",
    policy_config=(
        "configs/controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    ),
    work_conserving_admission=True,
    work_conserving_admission_mode="soft-delay",
)


def default_python() -> str:
    candidate = Path(".venv") / "Scripts" / "python.exe"
    return str(candidate) if candidate.exists() else sys.executable


def warmup_command(python_exe: str) -> str:
    return subprocess.list2cmdline(
        [
            python_exe,
            r".\scripts\external_torch_model_job.py",
            "--mode",
            "mlp",
            "--duration-sec",
            "{duration_sec}",
            "--batch-size",
            "4",
            "--seq-len",
            "512",
            "--hidden-size",
            "1024",
            "--intermediate-size",
            "4096",
            "--precision",
            "fp16",
        ]
    )


def report_dir(options: MatrixRunOptions, leg: MatrixLeg) -> Path:
    return options.report_root / f"{options.tag}_{leg.label}"


def db_path(options: MatrixRunOptions, leg: MatrixLeg) -> Path:
    return options.run_root / f"{options.tag}_{leg.label}.sqlite"


def run_name(options: MatrixRunOptions, leg: MatrixLeg) -> str:
    return f"{options.tag}_{leg.label}"


def build_serving_command(options: MatrixRunOptions, leg: MatrixLeg) -> list[str]:
    warmup = warmup_command(options.python)
    command = [
        options.python,
        "-m",
        "locality.cli",
        "experiment",
        "controlled-external-serving",
        "--plan",
        str(options.plan),
        "--policy",
        leg.policy,
        "--scheduler",
        leg.scheduler,
        "--decode-window-prefill-wait-sec",
        str(options.decode_window_prefill_wait_sec),
        "--db",
        str(db_path(options, leg)),
        "--run-name",
        run_name(options, leg),
        "--provider",
        "auto",
        "--interval-sec",
        str(options.interval_sec),
        "--timeout-sec",
        str(options.per_phase_timeout_sec),
        "--out",
        str(report_dir(options, leg)),
        "--debt-threshold-c",
        str(options.debt_threshold_c),
        "--max-temp-abort-c",
        str(options.max_temp_abort_c),
        "--start-temp-target-c",
        str(options.start_temp_target_c),
        "--start-temp-tolerance-c",
        str(options.start_temp_tolerance_c),
        "--start-temp-warmup-command",
        warmup,
        "--start-temp-adaptive-warmup-sec-per-c",
        "0.05",
        "--start-temp-adaptive-warmup-min-sec",
        "0.08",
        "--start-temp-adaptive-warmup-max-sec",
        "0.50",
        "--start-temp-hold-warmup-command",
        warmup,
        "--start-temp-hold-warmup-sec-per-c",
        "0.04",
        "--start-temp-hold-warmup-min-sec",
        "0.04",
        "--start-temp-hold-warmup-max-sec",
        "0.12",
        "--start-temp-poll-sec",
        "0.1",
        "--start-temp-overshoot-poll-sec",
        "0.05",
        "--start-temp-stable-samples",
        str(options.start_temp_stable_samples),
        "--start-temp-max-cycles",
        str(options.start_temp_max_cycles),
        "--start-temp-warmup-timeout-sec",
        "10",
    ]
    if leg.policy_config is not None:
        command[9:9] = ["--policy-config", leg.policy_config]
    if leg.work_conserving_admission:
        command.append("--work-conserving-admission")
        if leg.work_conserving_admission_mode != "any-delay":
            command.extend(
                [
                    "--work-conserving-admission-mode",
                    leg.work_conserving_admission_mode,
                ]
            )
    return command


def matrix_legs(
    *,
    include_latency_guard: bool = False,
    include_balanced_guard: bool = False,
    include_soft_guard: bool = False,
    include_work_conserving_guard: bool = False,
    include_safe_work_conserving_guard: bool = False,
    only_labels: list[str] | None = None,
) -> list[MatrixLeg]:
    legs = list(LEGS)
    if include_latency_guard:
        legs.append(LATENCY_GUARD_LEG)
    if include_balanced_guard:
        legs.append(BALANCED_GUARD_LEG)
    if include_soft_guard:
        legs.append(SOFT_GUARD_LEG)
    if include_work_conserving_guard:
        legs.append(WORK_CONSERVING_GUARD_LEG)
    if include_safe_work_conserving_guard:
        legs.append(SAFE_WORK_CONSERVING_GUARD_LEG)
    if only_labels:
        legs = _filter_legs(legs, only_labels)
    return legs


def _filter_legs(legs: list[MatrixLeg], labels: list[str]) -> list[MatrixLeg]:
    by_label = {leg.label: leg for leg in legs}
    unknown = [label for label in labels if label not in by_label]
    if unknown:
        available = ", ".join(sorted(by_label))
        requested = ", ".join(unknown)
        raise ValueError(f"unknown --only-leg value(s): {requested}; available: {available}")

    selected: list[MatrixLeg] = []
    seen: set[str] = set()
    for label in labels:
        if label in seen:
            continue
        selected.append(by_label[label])
        seen.add(label)
    return selected


def build_compare_command(options: MatrixRunOptions, legs: list[MatrixLeg]) -> list[str]:
    reference_label = "chunked_fifo_noop" if LEGS[0] in legs else legs[0].label
    command = [
        options.python,
        "-m",
        "locality.cli",
        "compare-runs",
    ]
    for leg in _stable_leg_order(legs):
        if leg not in legs:
            continue
        command.extend(
            [
                "--run",
                f"{leg.label}={report_dir(options, leg) / 'summary.json'}",
            ]
        )
    command.extend(
        [
            "--out",
            str(options.report_root / f"{options.tag}_comparison"),
            "--reference-label",
            reference_label,
        ]
    )
    return command


def _stable_leg_order(legs: list[MatrixLeg]) -> list[MatrixLeg]:
    canonical = [
        *LEGS,
        LATENCY_GUARD_LEG,
        BALANCED_GUARD_LEG,
        SOFT_GUARD_LEG,
        WORK_CONSERVING_GUARD_LEG,
        SAFE_WORK_CONSERVING_GUARD_LEG,
    ]
    ordered = [leg for leg in canonical if leg in legs]
    ordered.extend(leg for leg in legs if leg not in ordered)
    return ordered


def run_command(command: list[str], *, timeout_sec: float) -> None:
    print(f"\n$ {command_text(command)}", flush=True)
    process = subprocess.Popen(command)
    try:
        returncode = process.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        terminate_process_tree(process)
        raise RuntimeError(f"command timed out after {timeout_sec:.0f}s")
    if returncode != 0:
        raise RuntimeError(f"command failed with exit code {returncode}")


def terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def command_text(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def print_gpu_status() -> None:
    query = [
        "nvidia-smi",
        "--query-gpu=timestamp,name,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(query, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"GPU status unavailable: {exc}", flush=True)
        return
    if completed.returncode != 0:
        print("GPU status unavailable", flush=True)


def write_matrix_plan(
    *,
    options: MatrixRunOptions,
    legs: list[MatrixLeg],
    shuffled: bool,
    seed: int,
) -> None:
    out_dir = options.report_root / f"{options.tag}_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": options.tag,
        "created_unix_sec": time.time(),
        "shuffled": shuffled,
        "seed": seed,
        "options": {
            **asdict(options),
            "plan": str(options.plan),
            "run_root": str(options.run_root),
            "report_root": str(options.report_root),
        },
        "run_order": [asdict(leg) for leg in legs],
    }
    (out_dir / "matrix_plan.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_failures(
    *,
    options: MatrixRunOptions,
    failures: list[dict[str, str]],
) -> None:
    out_dir = options.report_root / f"{options.tag}_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "matrix_failures.json").write_text(
        json.dumps({"failures": failures}, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_interpretation(
    options: MatrixRunOptions,
    legs: list[MatrixLeg],
    failures: list[dict[str, str]],
) -> None:
    comparison_dir = options.report_root / f"{options.tag}_comparison"
    comparison_path = comparison_dir / "comparison.json"
    if not comparison_path.exists():
        return
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    rows = {row["label"]: row for row in comparison.get("runs", [])}
    baseline = rows.get("chunked_fifo_noop")
    candidate = (
        rows.get("chunked_decodewindow_mpc_soft_work_conserving_guard")
        or rows.get("chunked_decodewindow_mpc_work_conserving_guard")
        or rows.get("chunked_decodewindow_mpc_soft_guard")
        or rows.get("chunked_decodewindow_mpc_balanced_guard")
        or rows.get("chunked_decodewindow_mpc_latency_guard")
        or rows.get("chunked_decodewindow_mpc_recent")
    )

    lines = [
        f"# Stable44 Chunked Matrix: {options.tag}",
        "",
        "This matrix is a bounded replication protocol for the chunked LLM-style serving",
        "experiment. It is designed to test whether recent-window MPC preserves useful",
        "throughput while reducing thermal debt, energy/request, and throttle risk.",
        "",
        "## Run Order",
        "",
    ]
    for index, leg in enumerate(legs, start=1):
        lines.append(f"{index}. `{leg.label}` ({leg.scheduler}/{leg.policy})")
    if failures:
        lines.extend(["", "## Failed Legs", ""])
        for failure in failures:
            lines.append(f"- `{failure['label']}`: {failure['error']}")
    lines.extend(
        [
            "",
            "## Start Gate",
            "",
            f"- Target: {options.start_temp_target_c:g} C",
            f"- Tolerance: +/- {options.start_temp_tolerance_c:g} C",
            f"- Stable samples: {options.start_temp_stable_samples}",
            f"- Max cycles: {options.start_temp_max_cycles}",
            "",
            "## Candidate Readout",
            "",
        ]
    )
    if baseline and candidate:
        lines.extend(candidate_readout_lines(baseline, candidate))
    else:
        lines.append("Candidate or baseline missing; inspect `comparison.md`.")
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "A single matrix is not breakthrough evidence. Treat a positive result as a",
            "directional signal until repeated with shuffled run order and matched starts.",
        ]
    )
    (comparison_dir / "interpretation.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def candidate_readout_lines(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    return [
        (
            f"- LLM req/s: {_fmt(candidate.get('llm_requests_per_sec'))} "
            f"vs {_fmt(baseline.get('llm_requests_per_sec'))} "
            f"({_pct_delta(candidate, baseline, 'llm_requests_per_sec')})"
        ),
        (
            f"- p95 request latency ms: {_fmt(candidate.get('llm_request_p95_latency_ms'))} "
            f"vs {_fmt(baseline.get('llm_request_p95_latency_ms'))} "
            f"({_pct_delta(candidate, baseline, 'llm_request_p95_latency_ms')})"
        ),
        (
            f"- Max temp C: {_fmt(candidate.get('max_temp_c'))} "
            f"vs {_fmt(baseline.get('max_temp_c'))} "
            f"({_signed_delta(candidate, baseline, 'max_temp_c')} C)"
        ),
        (
            f"- Thermal debt C*s: {_fmt(candidate.get('thermal_debt_c_s'))} "
            f"vs {_fmt(baseline.get('thermal_debt_c_s'))} "
            f"({_pct_delta(candidate, baseline, 'thermal_debt_c_s')})"
        ),
        (
            f"- J/request estimate: {_fmt(candidate.get('joules_per_llm_request_estimate'))} "
            f"vs {_fmt(baseline.get('joules_per_llm_request_estimate'))} "
            f"({_pct_delta(candidate, baseline, 'joules_per_llm_request_estimate')})"
        ),
    ]


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return "n/a"


def _pct_delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> str:
    candidate_value = candidate.get(key)
    baseline_value = baseline.get(key)
    if not isinstance(candidate_value, (int, float)) or not isinstance(
        baseline_value,
        (int, float),
    ):
        return "n/a"
    if baseline_value == 0:
        return "n/a"
    return f"{((candidate_value - baseline_value) / baseline_value) * 100:+.1f}%"


def _signed_delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> str:
    candidate_value = candidate.get(key)
    baseline_value = baseline.get(key)
    if not isinstance(candidate_value, (int, float)) or not isinstance(
        baseline_value,
        (int, float),
    ):
        return "n/a"
    return f"{candidate_value - baseline_value:+.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the stable44 chunked four-leg serving matrix.",
    )
    parser.add_argument("--tag", required=True, help="Unique run/report prefix.")
    parser.add_argument("--python", default=default_python(), help="Python executable.")
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path(
            "configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm_chunked_mlp.yaml"
        ),
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--report-root", type=Path, default=Path("reports"))
    parser.add_argument("--start-temp-target-c", type=float, default=44.0)
    parser.add_argument("--start-temp-tolerance-c", type=float, default=1.0)
    parser.add_argument("--start-temp-stable-samples", type=int, default=2)
    parser.add_argument("--start-temp-max-cycles", type=int, default=240)
    parser.add_argument("--outer-timeout-sec", type=float, default=300.0)
    parser.add_argument("--per-phase-timeout-sec", type=float, default=20.0)
    parser.add_argument("--max-temp-abort-c", type=float, default=62.0)
    parser.add_argument("--debt-threshold-c", type=float, default=54.0)
    parser.add_argument("--interval-sec", type=float, default=0.1)
    parser.add_argument("--decode-window-prefill-wait-sec", type=float, default=1.0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-runs", action="store_true")
    parser.add_argument(
        "--include-latency-guard",
        action="store_true",
        help="Append the request-age SLO urgency MPC leg to the default four-leg matrix.",
    )
    parser.add_argument(
        "--include-balanced-guard",
        action="store_true",
        help="Append the debt-aware request-age SLO urgency MPC leg.",
    )
    parser.add_argument(
        "--include-soft-guard",
        action="store_true",
        help="Append the tapered request-age SLO urgency MPC leg.",
    )
    parser.add_argument(
        "--include-work-conserving-guard",
        action="store_true",
        help="Append the latency guard with work-conserving all-delayed fallback.",
    )
    parser.add_argument(
        "--include-safe-work-conserving-guard",
        action="store_true",
        help="Append the latency guard with soft-delay-only work-conserving fallback.",
    )
    parser.add_argument(
        "--only-leg",
        action="append",
        default=[],
        help=(
            "Run only the named leg label after optional guard legs are registered. "
            "Repeat to select FIFO plus one candidate for focused replication."
        ),
    )
    parser.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Abort immediately on a failed leg instead of comparing completed legs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = MatrixRunOptions(
        tag=args.tag,
        python=args.python,
        plan=args.plan,
        run_root=args.run_root,
        report_root=args.report_root,
        start_temp_target_c=args.start_temp_target_c,
        start_temp_tolerance_c=args.start_temp_tolerance_c,
        start_temp_stable_samples=args.start_temp_stable_samples,
        start_temp_max_cycles=args.start_temp_max_cycles,
        outer_timeout_sec=args.outer_timeout_sec,
        per_phase_timeout_sec=args.per_phase_timeout_sec,
        max_temp_abort_c=args.max_temp_abort_c,
        debt_threshold_c=args.debt_threshold_c,
        interval_sec=args.interval_sec,
        decode_window_prefill_wait_sec=args.decode_window_prefill_wait_sec,
    )
    legs = matrix_legs(
        include_latency_guard=args.include_latency_guard,
        include_balanced_guard=args.include_balanced_guard,
        include_soft_guard=args.include_soft_guard,
        include_work_conserving_guard=args.include_work_conserving_guard,
        include_safe_work_conserving_guard=args.include_safe_work_conserving_guard,
        only_labels=args.only_leg,
    )
    if args.shuffle:
        random.Random(args.seed).shuffle(legs)

    commands = [build_serving_command(options, leg) for leg in legs]
    if args.dry_run:
        for command in [*commands, build_compare_command(options, legs)]:
            print(command_text(command))
        return

    write_matrix_plan(options=options, legs=legs, shuffled=args.shuffle, seed=args.seed)
    options.run_root.mkdir(parents=True, exist_ok=True)
    options.report_root.mkdir(parents=True, exist_ok=True)
    print("Initial GPU status:", flush=True)
    print_gpu_status()
    completed_legs: list[MatrixLeg] = []
    failures: list[dict[str, str]] = []
    if not args.skip_runs:
        for leg, command in zip(legs, commands, strict=True):
            try:
                run_command(command, timeout_sec=options.outer_timeout_sec)
            except RuntimeError as exc:
                failures.append({"label": leg.label, "error": str(exc)})
                print(f"Leg failed: {leg.label}: {exc}", flush=True)
                print("GPU status after failed leg:", flush=True)
                print_gpu_status()
                if args.stop_on_failure:
                    write_failures(options=options, failures=failures)
                    raise
                continue
            completed_legs.append(leg)
            print("GPU status after leg:", flush=True)
            print_gpu_status()
    else:
        completed_legs = list(legs)
    write_failures(options=options, failures=failures)
    if not completed_legs:
        raise RuntimeError("no matrix legs completed")
    compare_command = build_compare_command(options, completed_legs)
    run_command(compare_command, timeout_sec=120.0)
    write_interpretation(options, completed_legs, failures)
    print("Final GPU status:", flush=True)
    print_gpu_status()


if __name__ == "__main__":
    main()
