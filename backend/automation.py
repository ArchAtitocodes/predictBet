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
        self.stages = stages or {}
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
