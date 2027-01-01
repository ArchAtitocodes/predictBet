from __future__ import annotations

from profitability_gate import ALL_MARKETS, evaluate_profitability


def _record(market, day, win=True):
    return {
        "date": f"2027-01-{day:02d}",
        "market": market,
        "odds_taken": 2.1,
        "closing_odds": 2.0,
        "model_prob": 0.55,
        "actual_win": win,
        "source": "verified_external",
        "source_verified": True,
        "out_of_sample": True,
        "synthetic": False,
    }


def test_profitability_gate_blocks_missing_evidence():
    result = evaluate_profitability([], target_markets=("1X2",), min_bets_per_market=20)
    assert result["status"] == "blocked"
    assert result["claim"] == "NOT PROVEN PROFITABLE"


def test_profitability_gate_proves_real_evidence():
    evidence = [_record("1X2", i % 28 + 1, win=i < 70) for i in range(100)]
    result = evaluate_profitability(
        evidence,
        target_markets=("1X2",),
        min_bets_per_market=20,
        min_roi_pct=-100,
        min_clv_pct=-100,
        max_drawdown_pct=100,
        bootstrap_samples=100,
    )
    assert result["status"] == "proven"
    assert result["claim"] == "PROVEN PROFITABLE"


def test_profitability_gate_rejects_synthetic():
    evidence = [_record("1X2", i % 28 + 1) for i in range(100)]
    evidence[0]["synthetic"] = True
    result = evaluate_profitability(
        evidence,
        target_markets=("1X2",),
        min_bets_per_market=20,
        min_roi_pct=-100,
        min_clv_pct=-100,
        max_drawdown_pct=100,
        bootstrap_samples=100,
    )
    assert result["status"] == "blocked"
    assert any("synthetic" in error for error in result["errors"])


def test_all_market_names_exist():
    assert set(ALL_MARKETS) == {
        "1X2", "Over/Under", "BTTS", "Asian handicap", "Correct score", "Parlays"
    }
