"""Production readiness and deployment health checks."""
from __future__ import annotations

import os
import sqlite3
from typing import Any, Dict


def deployment_health(source_report: Dict[str, Any]) -> Dict[str, Any]:
    checks = {}
    for path in ("eqfbis_ledger.sqlite3", "eqfbis_source_status.sqlite3", "eqfbis_audit.sqlite3"):
        checks[path] = {"exists": os.path.exists(path), "writable": False}
        if os.path.exists(path):
            try:
                with sqlite3.connect(path, timeout=3.0) as conn:
                    conn.execute("PRAGMA quick_check").fetchone()
                checks[path]["writable"] = os.access(path, os.W_OK)
            except Exception as exc:
                checks[path]["error"] = str(exc)
    failed_sources = [k for k, v in source_report.items() if v.get("status") == "failed"]
    ready = all(c["exists"] and c["writable"] for c in checks.values()) and not failed_sources
    return {
        "status": "ready" if ready else "degraded",
        "ready": ready,
        "checks": checks,
        "failed_sources": failed_sources,
        "api_key_configured": bool(os.environ.get("PREDICTBET_API_KEY")),
        "cors_origins": os.environ.get("CORS_ORIGINS", ""),
        "error_monitoring": "application logger + structured alert log",
    }
