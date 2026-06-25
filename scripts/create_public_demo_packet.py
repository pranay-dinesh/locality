from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_SOURCE = Path("data/agent_trace_examples/joined_context")
DEFAULT_TELEMETRY_DB = Path("runs/agent_trace_joined_context_telemetry.sqlite")
DEFAULT_TELEMETRY_RUN_ID = "agent-trace-joined-context-telemetry"
DEFAULT_BUNDLE_OUT_DIR = Path("reports/design_partner_import")
DEFAULT_PACKET_OUT_DIR = Path("reports/public_demo_packet")


def main() -> None:
    args = parse_args()
    create_public_demo_packet(
        source=args.source,
        telemetry_db=args.telemetry_db,
        telemetry_run_id=args.telemetry_run_id,
        bundle_out_dir=args.bundle_out_dir,
        packet_out_dir=args.packet_out_dir,
        repo_root=args.repo_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the Locality public demo packet from checked-in fixtures.",
    )
    parser.add_argument(
        "--source",
        action="append",
        type=Path,
        default=None,
        help=(
            "Sanitized source directory or file. Repeatable. "
            f"Default: {DEFAULT_SOURCE}"
        ),
    )
    parser.add_argument(
        "--telemetry-db",
        type=Path,
        default=DEFAULT_TELEMETRY_DB,
        help=f"SQLite telemetry DB to create. Default: {DEFAULT_TELEMETRY_DB}",
    )
    parser.add_argument(
        "--telemetry-run-id",
        default=DEFAULT_TELEMETRY_RUN_ID,
        help=f"Telemetry run id. Default: {DEFAULT_TELEMETRY_RUN_ID}",
    )
    parser.add_argument(
        "--bundle-out-dir",
        type=Path,
        default=DEFAULT_BUNDLE_OUT_DIR,
        help=f"Evidence bundle output directory. Default: {DEFAULT_BUNDLE_OUT_DIR}",
    )
    parser.add_argument(
        "--packet-out-dir",
        type=Path,
        default=DEFAULT_PACKET_OUT_DIR,
        help=f"Public packet output directory. Default: {DEFAULT_PACKET_OUT_DIR}",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root for public-readiness checks. Default: current directory.",
    )
    return parser.parse_args()


def create_public_demo_packet(
    *,
    source: list[Path] | None,
    telemetry_db: Path,
    telemetry_run_id: str,
    bundle_out_dir: Path,
    packet_out_dir: Path,
    repo_root: Path,
) -> None:
    sources = source or [DEFAULT_SOURCE]
    run(
        [
            sys.executable,
            "scripts/create_joined_context_telemetry_db.py",
            "--out-db",
            str(telemetry_db),
            "--run-id",
            telemetry_run_id,
        ]
    )
    import_check = [
        sys.executable,
        "-m",
        "locality.cli",
        "advisor",
        "import-check",
    ]
    for source_path in sources:
        import_check.extend(["--source", str(source_path)])
    import_check.extend(
        [
            "--telemetry-db",
            str(telemetry_db),
            "--telemetry-run-id",
            telemetry_run_id,
            "--out",
            str(bundle_out_dir),
            "--strict-readiness",
        ]
    )
    run(import_check)
    bundle_path = bundle_out_dir / "evidence_bundle.json"
    run(
        [
            sys.executable,
            "scripts/generate_public_demo_packet.py",
            "--bundle",
            str(bundle_path),
            "--out",
            str(packet_out_dir),
        ]
    )
    run(
        [
            sys.executable,
            "scripts/render_public_demo_assets.py",
            "--packet-dir",
            str(packet_out_dir),
        ]
    )
    run(
        [
            sys.executable,
            "scripts/check_public_readiness.py",
            "--packet-dir",
            str(packet_out_dir),
            "--repo-root",
            str(repo_root),
        ]
    )
    print("")
    print("Public demo packet complete.")
    print(f"Packet: {packet_out_dir / 'public_demo_packet.md'}")
    print(f"LinkedIn draft: {packet_out_dir / 'linkedin_post_draft.md'}")
    print(f"Readiness: {packet_out_dir / 'public_readiness_check.md'}")


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
