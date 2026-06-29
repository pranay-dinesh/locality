from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


CARD_SIZE = (13.333, 10.0)
CARD_DPI = 120
BG = "#f6faf7"
INK = "#15231e"
MUTED = "#60706a"
LINE = "#d7e2dc"
TEAL = "#0f766e"
GREEN = "#2f8f5b"
AMBER = "#c47f17"
BLUE = "#3563d8"
ROSE = "#bf5062"
WHITE = "#ffffff"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render LinkedIn-ready PNG cards from a Locality public demo packet.",
    )
    parser.add_argument(
        "--packet-dir",
        type=Path,
        default=Path("reports/public_demo_packet"),
        help="Directory containing public_demo_packet.md and tables/*.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for PNG assets. Defaults to <packet-dir>/assets.",
    )
    args = parser.parse_args()

    result = render_public_demo_assets(
        packet_dir=args.packet_dir,
        out_dir=args.out,
    )
    print(f"Rendered assets: {result['asset_dir']}")
    for path in result["assets"]:
        print(path)


def render_public_demo_assets(
    *,
    packet_dir: Path,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    tables_dir = packet_dir / "tables"
    if not tables_dir.exists():
        raise FileNotFoundError(f"Packet tables directory not found: {tables_dir}")

    asset_dir = out_dir or (packet_dir / "assets")
    asset_dir.mkdir(parents=True, exist_ok=True)

    readiness = _read_csv(tables_dir / "import_readiness.csv")
    diagnostics = _read_csv(tables_dir / "agent_trace_import_diagnostics.csv")
    workflow = _read_csv(tables_dir / "workflow_signals.csv")

    assets = [
        asset_dir / "01_import_readiness.png",
        asset_dir / "02_trace_import_diagnostics.png",
        asset_dir / "03_workflow_signals.png",
    ]
    _render_readiness_card(readiness, assets[0])
    _render_diagnostics_card(diagnostics, assets[1])
    _render_workflow_card(workflow, assets[2])
    index = asset_dir / "visual_assets.md"
    index.write_text(_asset_index(assets), encoding="utf-8")
    _update_manifest(packet_dir, assets, index)
    return {
        "asset_dir": str(asset_dir),
        "assets": [str(path) for path in assets],
        "index": str(index),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required packet table not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _render_readiness_card(rows: list[dict[str, str]], path: Path) -> None:
    fig, ax = _new_card()
    pass_count = sum(1 for row in rows if row.get("status") == "pass")
    _header(
        ax,
        "Import readiness",
        (
            f"{pass_count}/{len(rows)} evidence checks passed for the "
            "agent-locality evidence packet."
        ),
    )
    y = 0.78
    row_height = 0.105
    for index, row in enumerate(rows[:6]):
        status = row.get("status", "unknown")
        color = GREEN if status == "pass" else AMBER if status == "warn" else ROSE
        _rounded_box(ax, 0.075, y - row_height + 0.01, 0.85, row_height - 0.018, WHITE)
        _rounded_box(ax, 0.095, y - 0.066, 0.105, 0.041, color, radius=0.015)
        ax.text(
            0.147,
            y - 0.046,
            status.upper(),
            ha="center",
            va="center",
            fontsize=13,
            color=WHITE,
            fontweight="bold",
        )
        ax.text(
            0.225,
            y - 0.034,
            _humanize(row.get("check", "")),
            ha="left",
            va="center",
            fontsize=17,
            color=INK,
            fontweight="bold",
        )
        ax.text(
            0.225,
            y - 0.067,
            _wrap(row.get("rationale", ""), width=92),
            ha="left",
            va="center",
            fontsize=10.5,
            color=MUTED,
        )
        ax.text(
            0.89,
            y - 0.049,
            row.get("value", ""),
            ha="right",
            va="center",
            fontsize=17,
            color=INK,
            fontweight="bold",
        )
        y -= row_height
        if index == 2:
            ax.plot([0.09, 0.91], [y + 0.015, y + 0.015], color=LINE, lw=1.0)

    _footer(ax, "Locality | context profiler for self-hosted coding agents")
    _save(fig, path)


def _render_diagnostics_card(rows: list[dict[str, str]], path: Path) -> None:
    fig, ax = _new_card()
    row = rows[0] if rows else {}
    recognized = _split_list(row.get("recognized_fields", ""))
    inferred = _split_list(row.get("inferred_fields", ""))
    missing = _split_list(row.get("missing_recommended_fields", ""))
    missing_count = 0 if missing == ["none"] else len(missing)
    _header(
        ax,
        "Trace import diagnostics",
        "Locality reports what it recognized, inferred, and still needs.",
    )
    metrics = [
        ("events", row.get("event_count", "")),
        ("parsed spans", row.get("parsed_span_count", "")),
        ("recognized fields", str(len(recognized))),
        ("inferred fields", str(len(inferred))),
        ("missing recommended", str(missing_count)),
    ]
    x = 0.075
    for label, value in metrics:
        _metric_tile(ax, x, 0.66, 0.16, label, value)
        x += 0.175

    sections = [
        ("Recognized examples", recognized, TEAL),
        ("Inferred by Locality", inferred, AMBER),
        ("Missing recommended", missing, ROSE if missing_count else GREEN),
    ]
    x = 0.075
    for title, values, color in sections:
        _rounded_box(ax, x, 0.18, 0.265, 0.39, WHITE)
        ax.text(
            x + 0.018,
            0.535,
            title,
            ha="left",
                va="center",
                fontsize=15,
                color=color,
                fontweight="bold",
        )
        text = _bullet_lines(values, limit=10)
        ax.text(
            x + 0.018,
            0.49,
            text,
            ha="left",
            va="top",
            fontsize=11.5,
            color=INK,
            linespacing=1.35,
        )
        x += 0.292

    source = row.get("source", "")
    ax.text(
        0.075,
        0.12,
        _wrap(f"Source: {source}", width=120),
        ha="left",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )
    _footer(ax, "Import transparency before infrastructure recommendations")
    _save(fig, path)


def _render_workflow_card(rows: list[dict[str, str]], path: Path) -> None:
    fig, ax = _new_card()
    _header(
        ax,
        "Workflow signals",
        "Agent workflow shape joined with serving context and cache evidence.",
    )
    y = 0.72
    colors = [TEAL, BLUE, AMBER]
    for index, row in enumerate(rows[:3]):
        color = colors[index % len(colors)]
        _rounded_box(ax, 0.075, y - 0.245, 0.85, 0.21, WHITE)
        ax.text(
            0.105,
            y - 0.065,
            row.get("workflow_family", ""),
            ha="left",
            va="center",
            fontsize=21,
            color=INK,
            fontweight="bold",
        )
        ax.text(
            0.105,
            y - 0.102,
            row.get("engine_pool", ""),
            ha="left",
            va="center",
            fontsize=11,
            color=MUTED,
        )
        metrics = [
            ("tool wait", row.get("tool_wait_ratio", "")),
            ("prefix reuse", row.get("repeated_prefix_ratio", "")),
            ("serving cache", row.get("serving_cache_hit_ratio", "")),
            ("task p95", f"{row.get('task_p95_ms', '')} ms"),
            ("J/task", row.get("joules_per_task", "")),
            ("thermal debt/task", row.get("thermal_debt_per_task", "")),
        ]
        x = 0.105
        for label, value in metrics:
            ax.text(
                x,
                y - 0.155,
                value,
                ha="left",
                va="center",
                fontsize=18,
                color=color,
                fontweight="bold",
            )
            ax.text(
                x,
                y - 0.188,
                label,
                ha="left",
                va="center",
                fontsize=9.5,
                color=MUTED,
            )
            x += 0.135
        y -= 0.255

    ax.text(
        0.075,
        0.105,
        (
            "Use this card as evidence of joined workflow/serving/telemetry context, "
            "not as a production performance claim."
        ),
        ha="left",
        va="center",
        fontsize=12,
        color=MUTED,
    )
    _footer(ax, "No autopilot, no new inference engine, no production win claim")
    _save(fig, path)


def _new_card() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=CARD_SIZE, dpi=CARD_DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _header(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.text(0.075, 0.925, "Locality", ha="left", va="center", fontsize=15, color=TEAL)
    ax.text(
        0.075,
        0.865,
        title,
        ha="left",
        va="center",
        fontsize=34,
        color=INK,
        fontweight="bold",
    )
    ax.text(
        0.075,
        0.815,
        subtitle,
        ha="left",
        va="center",
        fontsize=14,
        color=MUTED,
    )
    ax.plot([0.075, 0.925], [0.785, 0.785], color=LINE, lw=1.2)


def _footer(ax: plt.Axes, text: str) -> None:
    ax.plot([0.075, 0.925], [0.065, 0.065], color=LINE, lw=1.0)
    ax.text(0.075, 0.038, text, ha="left", va="center", fontsize=10.5, color=MUTED)


def _metric_tile(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    label: str,
    value: str,
) -> None:
    _rounded_box(ax, x, y, width, 0.12, WHITE)
    ax.text(
        x + 0.018,
        y + 0.074,
        value,
        ha="left",
        va="center",
        fontsize=23,
        color=INK,
        fontweight="bold",
    )
    ax.text(
        x + 0.018,
        y + 0.035,
        label,
        ha="left",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )


def _rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
    *,
    radius: float = 0.025,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0.008,rounding_size={radius}",
            linewidth=1.0,
            edgecolor=LINE,
            facecolor=color,
        )
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _asset_index(assets: list[Path]) -> str:
    lines = ["# Locality Public Demo Visual Assets", ""]
    for asset in assets:
        lines.append(f"![{asset.stem}]({asset.name})")
        lines.append("")
    return "\n".join(lines)


def _update_manifest(packet_dir: Path, assets: list[Path], index: Path) -> None:
    manifest_path = packet_dir / "public_demo_packet.json"
    if not manifest_path.exists():
        return
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return
    outputs = payload.setdefault("outputs", {})
    if not isinstance(outputs, dict):
        outputs = {}
        payload["outputs"] = outputs
    outputs["visual_assets_md"] = str(index)
    for asset in assets:
        outputs[asset.stem] = str(asset)
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _humanize(value: str) -> str:
    return value.replace("_", " ").strip().capitalize()


def _wrap(value: str, *, width: int) -> str:
    return textwrap.fill(value, width=width)


def _split_list(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _bullet_lines(values: list[str], *, limit: int) -> str:
    if not values:
        return "- none"
    shown = values[:limit]
    lines = [f"- {value}" for value in shown]
    if len(values) > limit:
        lines.append(f"- +{len(values) - limit} more")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
