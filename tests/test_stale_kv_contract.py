from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_bench import STALE_KV_EVIDENCE_SCHEMA
from locality.stale_kv_contract import validate_stale_kv_freshness_contract

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_default_stale_kv_contract_validates(tmp_path: Path) -> None:
    report = validate_stale_kv_freshness_contract(
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "contract-out",
    )
    payload = json.loads(
        (tmp_path / "contract-out" / "stale_kv_freshness_contract_check.json").read_text(
            encoding="utf-8"
        )
    )
    checks = _checks_by_name(payload)

    assert report.status == "pass"
    assert checks["contract_schema"]["status"] == "pass"
    assert checks["namespace_required_fields"]["status"] == "pass"
    assert checks["fail_closed_outcomes"]["status"] == "pass"
    assert checks["thresholds_are_falsifiable"]["status"] == "pass"
    assert payload["evidence"]["contract_schema"] == "locality-stale-kv-freshness-contract-v1"


def test_stale_kv_contract_joins_evidence_status(tmp_path: Path) -> None:
    evidence_check = tmp_path / "stale_kv_evidence_check.json"
    evidence_check.write_text(
        json.dumps(
            {
                "schema": STALE_KV_EVIDENCE_SCHEMA,
                "status": "warn",
                "checks": [],
                "metrics": [],
            }
        ),
        encoding="utf-8",
    )

    report = validate_stale_kv_freshness_contract(
        contract_path=DEFAULT_CONTRACT,
        evidence_check_path=evidence_check,
        out_dir=tmp_path / "joined-out",
    )
    payload = json.loads(
        (tmp_path / "joined-out" / "stale_kv_freshness_contract_check.json").read_text(
            encoding="utf-8"
        )
    )
    checks = _checks_by_name(payload)

    assert report.status == "warn"
    assert checks["evidence_check_schema"]["status"] == "pass"
    assert checks["evidence_supports_contract"]["status"] == "warn"
    assert payload["evidence"]["evidence_check_status"] == "warn"


def test_stale_kv_contract_rejects_weak_contract(tmp_path: Path) -> None:
    weak_contract = tmp_path / "weak_contract.json"
    weak_contract.write_text(
        json.dumps(
            {
                "schema": "locality-stale-kv-freshness-contract-v1",
                "namespace": {"required_fields": ["model_id"]},
                "events": {"required_event_types": ["llm_answer"]},
                "fail_closed": {
                    "default_action": "reuse",
                    "allowed_outcomes": ["recomputed"],
                },
                "thresholds": {
                    "kill_runtime_if_below_percent": 5.0,
                    "prototype_runtime_if_at_or_above_percent": 6.0,
                    "required_answer_provenance_coverage_percent": 20.0,
                    "required_kv_provenance_coverage_percent": 20.0,
                },
                "privacy": {"forbidden_payload_fields": []},
                "scope": {"non_mutating_by_default": False},
            }
        ),
        encoding="utf-8",
    )

    report = validate_stale_kv_freshness_contract(
        contract_path=weak_contract,
        out_dir=tmp_path / "weak-out",
    )
    payload = json.loads(
        (tmp_path / "weak-out" / "stale_kv_freshness_contract_check.json").read_text(
            encoding="utf-8"
        )
    )
    checks = _checks_by_name(payload)

    assert report.status == "fail"
    assert checks["namespace_required_fields"]["status"] == "fail"
    assert checks["default_action_fail_closed"]["status"] == "fail"
    assert checks["thresholds_are_falsifiable"]["status"] == "fail"
    assert checks["privacy_forbids_raw_payloads"]["status"] == "fail"
    assert checks["non_mutating_by_default"]["status"] == "fail"


def test_stale_kv_contract_report_does_not_leak_contract_payload(tmp_path: Path) -> None:
    contract = tmp_path / "private_contract.yaml"
    contract.write_text(
        """
schema: locality-stale-kv-freshness-contract-v1
name: C:\\Users\\Alice\\secret-repo
namespace:
  required_fields: [model_id]
events:
  required_event_types: [llm_answer]
fail_closed:
  default_action: reuse
  allowed_outcomes: [recomputed]
thresholds:
  kill_runtime_if_below_percent: 5
  prototype_runtime_if_at_or_above_percent: 6
  required_answer_provenance_coverage_percent: 20
  required_kv_provenance_coverage_percent: 20
privacy:
  forbidden_payload_fields: []
scope:
  non_mutating_by_default: false
api_key: sk-1234567890abcdef
""".strip(),
        encoding="utf-8",
    )

    out_dir = tmp_path / "privacy-out"
    validate_stale_kv_freshness_contract(contract_path=contract, out_dir=out_dir)
    serialized = "\n".join(
        [
            (out_dir / "stale_kv_freshness_contract_check.json").read_text(encoding="utf-8"),
            (out_dir / "stale_kv_freshness_contract_check.md").read_text(encoding="utf-8"),
        ]
    )

    assert "C:\\Users\\Alice" not in serialized
    assert "secret-repo" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert "<redacted-trace-source>" in serialized


def test_stale_kv_contract_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        ["stale-kv-contract", "--contract", str(DEFAULT_CONTRACT), "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Freshness Contract" in result.output
    assert "thresholds_are_falsifiable" in result.output
    assert (out / "stale_kv_freshness_contract_check.json").exists()
    assert (out / "stale_kv_freshness_contract_check.md").exists()


def _checks_by_name(payload: dict[str, object]) -> dict[str, dict[str, str]]:
    checks = payload["checks"]
    assert isinstance(checks, list)
    return {
        str(check["name"]): {
            "status": str(check["status"]),
            "evidence": str(check["evidence"]),
            "remediation": str(check["remediation"]),
        }
        for check in checks
        if isinstance(check, dict)
    }
