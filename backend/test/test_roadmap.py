from __future__ import annotations

import json

import pytest


def test_canonical_prediction_contract():
    from contracts import canonical_prediction_dict
    result = canonical_prediction_dict(
        raw_probabilities={"H": 0.55, "D": 0.25, "A": 0.20},
        odds={"H": 2.10, "D": 3.40, "A": 3.60},
        apply_calibration=False,
    )
    assert result["best_outcome"] == "H"
    assert result["tier"] in ("LOCK", "STRONG", "VALUE", "LEAN", "NO_BET")
    assert result["stake_pct"] <= 2.0
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_source_status_failure_and_recovery(tmp_path):
    from source_status import SourceStatusStore
    store = SourceStatusStore(str(tmp_path / "source.sqlite3"))
    store.record_failure("betika", "offline", 100)
    assert store.report()["betika"]["status"] == "failed"
    store.record_success("betika", 50)
    assert store.report()["betika"]["status"] == "healthy"
    assert store.report()["betika"]["failure_count"] == 0


def test_live_metrics_settle(tmp_path):
    from live_metrics import LiveMetricsStore
    store = LiveMetricsStore(str(tmp_path / "live.sqlite3"))
    pid = store.record("test", {"H": 0.7, "D": 0.2, "A": 0.1})
    store.settle(pid, "H")
    metrics = store.metrics("test")
    assert metrics["n"] == 1
    assert metrics["brier_score"] == pytest.approx(0.0467, abs=0.001)


def test_walk_forward_chronological(tmp_path):
    from walk_forward import walk_forward_validation
    records = []
    for i in range(30):
        records.append({
            "date": f"2026-01-{i + 1:02d}",
            "actual": "H" if i % 2 == 0 else "A",
            "probabilities": {"H": 0.55, "D": 0.20, "A": 0.25},
        })
    result = walk_forward_validation(records, folds=3)
    assert result["status"] == "ok"
    assert len(result["folds"]) == 3


def test_responsible_limits_and_cool_off(tmp_path):
    from responsible_gambling import ResponsibleGamblingStore
    store = ResponsibleGamblingStore(str(tmp_path / "rg.sqlite3"))
    store.set_limits("user", 30, 100)
    store.record_loss("user", 120)
    assert "loss_limit_reached" in store.check("user")["reasons"]
    store.cool_off("user", 1)
    assert "cool_off_active" in store.check("user")["reasons"]


def test_audit_hash_chain(tmp_path):
    from audit_trail import AuditTrail
    trail = AuditTrail(str(tmp_path / "audit.sqlite3"))
    trail.record("prediction", {"model": "v1"})
    trail.record("prediction", {"model": "v2"})
    assert trail.verify()["status"] == "valid"
    assert trail.verify()["events"] == 2


def test_public_url_private_network_block():
    from public_force import validate_public_url
    with pytest.raises(ValueError):
        validate_public_url("http://127.0.0.1/admin")


def test_force_gather_endpoint_uses_public_force(monkeypatch):
    from server import app
    from fastapi.testclient import TestClient
    try:
        import backend.public_force as public_force
    except ImportError:
        import public_force

    monkeypatch.setattr(
        public_force,
        "force_gather",
        lambda home, away, league, urls=None, include_catalog=True: {
            "status": "success",
            "mode": "api-key-free-public-force",
            "url_count": 0,
        },
    )
    response = TestClient(app).post(
        "/api/force-gather?home=Arsenal&away=Chelsea&league=eng.1",
        json=[],
    )
    assert response.status_code == 200
    assert response.json()["mode"] == "api-key-free-public-force"
    assert response.json()["api_key_used"] is False
    assert response.json()["api_key_env_read"] is False
    assert response.json()["auth_paywall_bypass"] is False
