from __future__ import annotations

from production_gate import evaluate_release


def _args(**overrides):
    values = {
        "target": "streamlit_cloud",
        "test_suite_passed": True,
        "profitability_status": "proven",
        "auth_configured": True,
        "external_monitoring_configured": True,
        "audit_valid": True,
        "external_audit_anchor_configured": True,
        "source_status_failed": [],
        "db_quick_check": True,
        "required_files_present": True,
        "responsible_gambling_enforced": True,
    }
    values.update(overrides)
    return values


def test_release_gate_production_ready():
    result = evaluate_release(**_args())
    assert result["status"] == "production_ready"
    assert result["claim"] == "PRODUCTION READY"


def test_release_gate_blocks_missing_profit_proof():
    result = evaluate_release(**_args(profitability_status="blocked"))
    assert result["status"] == "blocked"
    assert "profitability_proven" in result["failed_checks"]


def test_release_gate_blocks_missing_auth():
    result = evaluate_release(**_args(auth_configured=False))
    assert result["status"] == "blocked"
    assert "auth_configured" in result["failed_checks"]
