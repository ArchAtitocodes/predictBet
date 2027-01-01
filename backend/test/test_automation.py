from __future__ import annotations

import hashlib
import hmac
import json
import time

from automation import (
    AutomationOrchestrator,
    LiveBetPlacementAdapter,
    LiveBetPlacementBlocked,
    validate_execution_policy,
)


def _policy(key="test-key"):
    payload = {
        "externally_approved": True,
        "execution_allowed": True,
        "provider": "Betika",
        "placement_contract_verified": True,
        "max_stake_pct": 0.5,
        "approved_at_unix": time.time(),
        "nonce": "0123456789abcdef",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    payload["signature"] = hmac.new(
        key.encode(), canonical.encode(), hashlib.sha256
    ).hexdigest()
    return payload


def test_execution_policy_requires_external_signature():
    result = validate_execution_policy({}, signing_key="test-key")
    assert result["allowed"] is False
    assert "invalid_external_signature" in result["reasons"]


def test_execution_policy_accepts_signed_external_approval():
    result = validate_execution_policy(_policy(), signing_key="test-key")
    assert result["allowed"] is True


def test_dry_run_automation_completes():
    orchestrator = AutomationOrchestrator(
        stages={"ingest": lambda ctx: {"fixtures": 1}},
        placement_adapter=LiveBetPlacementAdapter(),
    )
    result = orchestrator.run({}, dry_run=True)
    assert result.status == "completed"
    assert result.execution["status"] == "dry_run"


def test_default_automation_adapters_are_configured():
    from automation import default_stage_adapters
    adapters = default_stage_adapters()
    assert "ingest" in adapters
    assert "model" in adapters
    assert "odds" in adapters
    assert "calibration" in adapters
    assert "profitability" in adapters
    assert "release" in adapters
    assert "monitoring" in adapters
    assert "backup" in adapters
    assert "recovery" in adapters


def test_live_execution_blocked_without_placement_contract(monkeypatch):
    monkeypatch.setenv("PREDICTBET_EXECUTION_SIGNING_KEY", "test-key")
    orchestrator = AutomationOrchestrator(placement_adapter=LiveBetPlacementAdapter())
    result = orchestrator.run({}, execution_policy=_policy(), dry_run=False)
    assert result.execution["status"] == "blocked"
    assert "placement contract" in result.execution["reason"]
