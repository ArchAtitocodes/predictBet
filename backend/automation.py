"""Automated infrastructure orchestration with a hard real-bet execution gate."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional


STAGE_ORDER = (
    "ingest",
    "model",
    "odds",
    "decision",
    "execution",
    "settlement",
    "calibration",
    "profitability",
    "release",
    "monitoring",
    "backup",
    "recovery",
)


@dataclass
class AutomationResult:
    status: str
    run_id: str
    started_at: str
    finished_at: str
    stages: dict[str, Any]
    execution: dict[str, Any]
    claim: str


class LiveBetPlacementBlocked(RuntimeError):
    pass


class LiveBetPlacementAdapter:
    """Interface for a separately approved bookmaker placement contract."""

    def place_bet(self, order: dict[str, Any]) -> dict[str, Any]:
        raise LiveBetPlacementBlocked(
            "Live placement blocked: current public Betika client has no "
            "authenticated placement contract. Supply a separate approved "
            "provider endpoint/request schema before enabling execution."
        )


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()


def validate_execution_policy(
    policy: dict[str, Any],
    signing_key: Optional[str] = None,
    max_stake_pct: float = 0.5,
    now: Optional[float] = None,
) -> dict[str, Any]:
    """Validate signed external approval. No policy means no live placement."""
    key = signing_key or os.environ.get("PREDICTBET_EXECUTION_SIGNING_KEY", "")
    signature = str(policy.get("signature", ""))
    payload = {k: v for k, v in policy.items() if k != "signature"}
    expected = hmac.new(key.encode(), _canonical(payload), hashlib.sha256).hexdigest() if key else ""
    reasons = []
    if not key:
        reasons.append("execution_signing_key_missing")
    if not signature or not hmac.compare_digest(signature, expected):
        reasons.append("invalid_external_signature")
    if payload.get("externally_approved") is not True:
        reasons.append("external_approval_missing")
    if payload.get("execution_allowed") is not True:
        reasons.append("execution_not_allowed")
    if payload.get("provider") != "Betika":
        reasons.append("provider_not_betika")
    if payload.get("placement_contract_verified") is not True:
        reasons.append("placement_contract_unverified")
    stake = float(payload.get("max_stake_pct", 100.0))
    if stake <= 0 or stake > max_stake_pct:
        reasons.append("stake_cap_invalid")
    timestamp = float(payload.get("approved_at_unix", 0))
    current = time.time() if now is None else now
    if timestamp <= 0 or current - timestamp > 86400:
        reasons.append("approval_expired")
    nonce = str(payload.get("nonce", ""))
    if len(nonce) < 16:
        reasons.append("nonce_missing")
    return {
        "allowed": not reasons,
        "reasons": reasons,
        "provider": payload.get("provider"),
        "max_stake_pct": stake,
        "externally_approved": payload.get("externally_approved"),
    }


class AutomationOrchestrator:
    """Run every automation stage in deterministic order."""

    def __init__(
        self,
        stages: Optional[dict[str, Callable[[dict[str, Any]], Any]]] = None,
        placement_adapter: Optional[LiveBetPlacementAdapter] = None,
    ) -> None:
        self.stages = stages if stages is not None else default_stage_adapters()
        self.placement_adapter = placement_adapter or LiveBetPlacementAdapter()

    def run(
        self,
        context: dict[str, Any],
        execution_policy: Optional[dict[str, Any]] = None,
        dry_run: bool = True,
    ) -> AutomationResult:
        started = datetime.now(timezone.utc)
        run_id = hashlib.sha256(
            f"{started.isoformat()}|{json.dumps(context, sort_keys=True, default=str)}".encode()
        ).hexdigest()[:20]
        stage_results: dict[str, Any] = {}
        execution = {
            "status": "blocked",
            "reason": "live placement is disabled",
            "dry_run": dry_run,
        }
        for stage in STAGE_ORDER:
            if stage == "execution":
                policy = validate_execution_policy(execution_policy or {})
                if dry_run:
                    execution = {
                        "status": "dry_run",
                        "reason": "dry-run execution selected",
                        "policy": policy,
                    }
                elif not policy["allowed"]:
                    execution = {
                        "status": "blocked",
                        "reason": "signed external execution policy rejected",
                        "policy": policy,
                    }
                else:
                    try:
                        execution = self.placement_adapter.place_bet(
                            context.get("execution_order", {})
                        )
                    except LiveBetPlacementBlocked as exc:
                        execution = {"status": "blocked", "reason": str(exc)}
                stage_results[stage] = execution
                continue
            fn = self.stages.get(stage)
            if fn is None:
                stage_results[stage] = {
                    "status": "skipped",
                    "reason": "stage adapter not configured",
                }
                continue
            try:
                stage_results[stage] = {
                    "status": "ok",
                    "result": fn(context),
                }
            except Exception as exc:
                stage_results[stage] = {
                    "status": "failed",
                    "error": str(exc),
                }
        finished = datetime.now(timezone.utc)
        failed = [name for name, value in stage_results.items() if value.get("status") == "failed"]
        status = "completed" if not failed else "degraded"
        return AutomationResult(
            status=status,
            run_id=run_id,
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            stages=stage_results,
            execution=execution,
            claim="AUTOMATION COMPLETED" if status == "completed" else "AUTOMATION DEGRADED",
        )


def backup_sqlite_databases(
    paths: list[str],
    destination_dir: str,
) -> dict[str, Any]:
    os.makedirs(destination_dir, exist_ok=True)
    copied = []
    for path in paths:
        if not os.path.exists(path):
            continue
        dest = os.path.join(destination_dir, os.path.basename(path) + f".{int(time.time())}.bak")
        with sqlite3.connect(path) as source, sqlite3.connect(dest) as target:
            source.backup(target)
        copied.append(dest)
    return {"status": "ok", "backups": copied}


def recovery_quick_check(paths: list[str]) -> dict[str, Any]:
    checks = {}
    for path in paths:
        try:
            with sqlite3.connect(path) as conn:
                row = conn.execute("PRAGMA quick_check").fetchone()
            checks[path] = row[0] if row else "failed"
        except Exception as exc:
            checks[path] = f"failed: {exc}"
    return {
        "status": "ok" if all(value == "ok" for value in checks.values()) else "failed",
        "checks": checks,
    }


def default_stage_adapters() -> dict[str, Callable[[dict[str, Any]], Any]]:
    """Adapters for real local automation; external data is supplied by context."""

    def ingest(context):
        from aggressive_scraper import AggressiveMatchIntelCollector
        home = str(context.get("home", ""))
        away = str(context.get("away", ""))
        league = str(context.get("league", "eng.1"))
        if not home or not away:
            return {"status": "skipped", "reason": "home/away context missing"}
        bundle = AggressiveMatchIntelCollector().collect(home, away, league_slug=league)
        return {"status": "ok", "league_slug": bundle.league_slug}

    def model(context):
        home_form = context.get("home_form")
        away_form = context.get("away_form")
        if home_form is None or away_form is None:
            return {"status": "skipped", "reason": "verified forms missing"}
        from deep_scraper import build_model
        result = build_model(
            home_form,
            away_form,
            float(context.get("league_home", 1.45)),
            float(context.get("league_away", 1.15)),
        )
        return {"status": "ok", "home_win_prob": result.home_win_prob}

    def odds(context):
        home = str(context.get("home", ""))
        away = str(context.get("away", ""))
        if not home or not away:
            return {"status": "skipped", "reason": "home/away context missing"}
        from market_pipeline import MultiBookmakerOddsAggregator
        return {"status": "ok", "best_prices": MultiBookmakerOddsAggregator().best_prices(home, away)}

    def decision(context):
        if "decision" not in context:
            return {"status": "skipped", "reason": "decision context missing"}
        return {"status": "ok", "decision": context["decision"]}

    def settlement(context):
        if "settlement" not in context:
            return {"status": "skipped", "reason": "settlement context missing"}
        return {"status": "ok", "settlement": context["settlement"]}

    def calibration(context):
        from calibration import CalibrationManager
        model = str(context.get("calibration_model", "ensemble"))
        outcome = str(context.get("calibration_outcome", "H"))
        method = str(context.get("calibration_method", "isotonic"))
        return {"status": "ok", "calibration": CalibrationManager().fit(model, outcome, method=method)}

    def profitability(context):
        from profitability_gate import evaluate_profitability
        evidence = context.get("profitability_evidence", [])
        return evaluate_profitability(evidence)

    def release(context):
        from production_gate import evaluate_release
        return evaluate_release(
            str(context.get("target", "streamlit_cloud")),
            test_suite_passed=bool(context.get("test_suite_passed", False)),
            profitability_status=str(context.get("profitability_status", "blocked")),
            auth_configured=bool(context.get("auth_configured", False)),
            external_monitoring_configured=bool(context.get("external_monitoring_configured", False)),
            audit_valid=bool(context.get("audit_valid", False)),
            external_audit_anchor_configured=bool(context.get("external_audit_anchor_configured", False)),
            source_status_failed=list(context.get("source_status_failed", [])),
            db_quick_check=bool(context.get("db_quick_check", False)),
            required_files_present=bool(context.get("required_files_present", False)),
            responsible_gambling_enforced=bool(context.get("responsible_gambling_enforced", False)),
        )

    def monitoring(context):
        from deployment_health import deployment_health
        from source_status import SOURCE_STATUS
        return deployment_health(SOURCE_STATUS.report())

    def backup(context):
        paths = list(context.get("backup_paths", []))
        destination = str(context.get("backup_destination", ".automation_backups"))
        return backup_sqlite_databases(paths, destination)

    def recovery(context):
        paths = list(context.get("recovery_paths", []))
        return recovery_quick_check(paths)

    return {
        "ingest": ingest,
        "model": model,
        "odds": odds,
        "decision": decision,
        "settlement": settlement,
        "calibration": calibration,
        "profitability": profitability,
        "release": release,
        "monitoring": monitoring,
        "backup": backup,
        "recovery": recovery,
    }
