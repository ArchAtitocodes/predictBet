"""
Verification tests for core analytical fixes, Shin de-vigging,
Monte Carlo portfolio simulation, and no-fabrication guards.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest


def test_shin_devig_removes_overround_and_bias():
    from aiBetModel.market import devig_proportional, devig_shin
    from scraper import devig_shin_1x2

    odds = [1.40, 4.80, 8.50]
    shin = devig_shin(odds)
    prop = devig_proportional(odds)
    assert abs(sum(shin) - 1.0) < 1e-9
    assert all(0.0 < p < 1.0 for p in shin)
    # Shin assigns slightly higher fair prob to heavy favorite and lower to longshot vs proportional
    assert shin[0] > prop[0]
    assert shin[2] < prop[2]

    s1, s2, s3 = devig_shin_1x2(*odds)
    assert s1 == pytest.approx(shin[0], abs=1e-9)
    assert s2 == pytest.approx(shin[1], abs=1e-9)
    assert s3 == pytest.approx(shin[2], abs=1e-9)


def test_american_and_fractional_odds_cleaning():
    from scraper import JSONSiteDataCleaner

    assert JSONSiteDataCleaner.clean_odds_val("+150") == 2.50
    assert JSONSiteDataCleaner.clean_odds_val("-200") == 1.50
    assert JSONSiteDataCleaner.clean_odds_val("3/2") == 2.50
    assert JSONSiteDataCleaner.clean_odds_val("2.25") == 2.25
    assert JSONSiteDataCleaner.clean_odds_val("0.90") is None


def test_poisson_pmf_and_compare_to_market_guards():
    from scraper import TeamForm, build_model, compare_to_market, poisson_pmf

    assert poisson_pmf(-1, 1.5) == 0.0
    home = TeamForm("Arsenal", 5, [2, 3, 1, 2, 1], [0, 1, 0, 1, 1])
    away = TeamForm("Chelsea", 5, [1, 2, 0, 1, 2], [2, 1, 1, 0, 2])
    model = build_model(home, away, 1.45, 1.15, use_elo=False)
    assert compare_to_market(model, 0, 0, 0) is None
    comp = compare_to_market(model, 2.10, 3.40, 3.60)
    assert "shin_edge_pct_points" in comp["home"]
    assert "shin_implied_pct" in comp["home"]


def test_blend_and_update_model_probabilities(sample_team_form_home, sample_team_form_away):
    from analytics import (
        _blend_estimator_goals,
        fit_poisson_glm_ratings,
        fit_sklearn_poisson_ratings,
        update_model_probabilities,
    )
    from scraper import build_model

    glm = fit_poisson_glm_ratings(sample_team_form_home, sample_team_form_away, 1.45, 1.15)
    sk = fit_sklearn_poisson_ratings(sample_team_form_home, sample_team_form_away, 1.45, 1.15)
    assert glm is not None and glm[0] > 0 and glm[1] > 0
    assert sk is not None and sk[0] > 0 and sk[1] > 0

    blended = _blend_estimator_goals([None, glm, sk])
    assert blended is not None
    model = build_model(sample_team_form_home, sample_team_form_away, 1.45, 1.15, use_elo=False)
    update_model_probabilities(model, blended[0], blended[1])
    assert abs(model.home_win_prob + model.draw_prob + model.away_win_prob - 1.0) < 1e-6


def test_monte_carlo_portfolio_and_simultaneous_kelly():
    from analytics import kelly_simultaneous_scale, simulate_bankroll_paths

    scaled = kelly_simultaneous_scale([0.10, 0.10, 0.10, 0.10], max_total_exposure=0.25)
    assert sum(scaled) == pytest.approx(0.25, abs=1e-6)

    bets = [{"prob": 0.55, "odds": 2.10, "stake_fraction": 0.03} for _ in range(15)]
    sim = simulate_bankroll_paths(bets, starting_bankroll=1000.0, n_sims=2000, seed=7)
    assert sim["n_bets"] == 15
    assert sim["mean_ending_bankroll"] > 1000.0
    assert sim["prob_profit_pct"] > 50.0
    assert len(sim["percentile_bands"]["p50"]) == 16


def test_streamlit_no_fabrication_when_espn_empty():
    import streamlit_app

    with patch.object(streamlit_app.ESPNScraperClient, "search_team", return_value=[]), \
         patch.object(streamlit_app.ESPNScraperClient, "fetch_league_averages", return_value=(1.45, 1.15)), \
         patch.object(streamlit_app, "_fetch_team_intel", return_value={"elo": None, "squad_value": None, "manager": None, "stadium": None}):
        rec = streamlit_app._build_match_model("Unknown FC", "Mystery United", 2.10, 3.40, 3.60)
        assert rec["confidence_tier"] == "NO_BET"
        assert rec["data_available"] is False
        assert rec["xg_available"] is False
        assert rec["stake_suggestion_pct"] == 0.0
        assert rec["data_grade"] == "F"


def test_outcome_odds_and_prob_match_backed_side():
    import streamlit_app

    row = {
        "best_outcome": "away",
        "home_odd": 1.80,
        "draw_odd": 3.50,
        "away_odd": 4.40,
        "home_win_prob": 48.0,
        "draw_prob": 24.0,
        "away_win_prob": 28.0,
    }
    assert streamlit_app._outcome_odds(row) == pytest.approx(4.40)
    assert streamlit_app._outcome_prob(row) == pytest.approx(28.0)


def test_prediction_ledger_list_and_settle(tmp_db_path):
    from intelligence import PredictionLedger
    from scraper import MatchModelResult

    ledger = PredictionLedger(db_path=tmp_db_path)
    m = MatchModelResult(
        home_team="Arsenal", away_team="Chelsea",
        home_win_prob=0.55, draw_prob=0.25, away_win_prob=0.20,
        over_2_5_prob=0.52, under_2_5_prob=0.48,
        btts_yes_prob=0.50, btts_no_prob=0.50,
        expected_home_goals=1.7, expected_away_goals=1.0,
        sample_size_home=10, sample_size_away=10,
    )
    pid = ledger.log(m, agreement_score=0.85)
    pending = ledger.list_predictions(pending_only=True)
    assert len(pending) == 1 and pending[0]["id"] == pid
    ledger.record_result(pid, "H")
    assert ledger.list_predictions(pending_only=True) == []


def test_settled_bets_from_df_parses_match_label_and_columns():
    import pandas as pd
    import streamlit_app
    from backend.backtest import full_accuracy_report

    df = pd.DataFrame([
        {
            "match_label": "Arsenal vs Chelsea",
            "match_date": "2026-10-01",
            "outcome_backed": "h",
            "model_prob": 0.58,
            "odds_taken": 2.05,
            "actual_result": "H",
        },
        {
            "date": "2026-10-02",
            "home_team": "Liverpool",
            "away_team": "Everton",
            "outcome_backed": "A",
            "model_prob": 0.25,
            "odds_taken": 4.20,
            "actual_result": "H",
        },
    ])
    bets = streamlit_app._settled_bets_from_df(df)
    assert len(bets) == 2
    assert bets[0].home_team == "Arsenal"
    assert bets[0].away_team == "Chelsea"
    assert bets[0].outcome_backed == "H"
    report = full_accuracy_report(bets)
    assert report["n_bets"] == 2
