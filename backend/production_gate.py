"""Production release gate. A release is blocked unless every release control passes."""
from __future__ import annotations

from typing import Any


def evaluate_release(
    target: str,
    *,
    test_suite_passed: bool,
    profitability_status: str,
    auth_configured: bool,
    external_monitoring_configured: bool,
    audit_valid: bool,
    external_audit_anchor_configured: bool,
    source_status_failed: list[str],
    db_quick_check: bool,
    required_files_present: bool,
    responsible_gambling_enforced: bool,
) -> dict[str, Any]:
    checks = {
        "test_suite_passed": test_suite_passed,
        "profitability_proven": profitability_status == "proven",
        "auth_configured": auth_configured,
        "external_monitoring_configured": external_monitoring_configured,
        "audit_valid": audit_valid,
        "external_audit_anchor_configured": external_audit_anchor_configured,
        "source_status_clean": not source_status_failed,
        "db_quick_check": db_quick_check,
        "required_files_present": required_files_present,
        "responsible_gambling_enforced": responsible_gambling_enforced,
    }
    if target == "streamlit_cloud":
        checks["streamlit_cloud_target"] = True
    else:
        checks["target_supported"] = target in {"docker_vm", "render_railway", "kubernetes"}
    ready = all(checks.values())
    return {
        "status": "production_ready" if ready else "blocked",
        "claim": "PRODUCTION READY" if ready else "NOT PRODUCTION READY",
        "target": target,
        "checks": checks,
        "failed_checks": [key for key, value in checks.items() if not value],
        "failed_sources": source_status_failed,
        "release_note": (
            "A production-ready claim requires every control to pass. "
            "A blocked release is intentional."
        ),
    }
