"""
Comprehensive tests for PredictBet's Aggressive Multi-Source Scraper,
Multi-Market Quantitative Engine, Arbitrage Detector, Parlay Optimizer,
Historical Walk-Forward Backtester, and FastAPI endpoints.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestBetikaAllMarketsExtraction:
    def test_extracts_all_markets_from_betika_payload(self):
        from aggressive_scraper import extract_betika_all_markets

        raw = {
            "home_odd": "2.10",
            "draw_odd": "3.40",
            "away_odd": "3.60",
            "odds": [
                {
                    "name": "Double Chance",
                    "odds": [
                        {"display": "1X", "odd_value": "1.30"},
                        {"display": "12", "odd_value": "1.32"},
                        {"display": "X2", "odd_value": "1.75"},
                    ],
                },
                {
                    "name": "Both Teams To Score",
                    "odds": [
                        {"display": "Yes", "odd_value": "1.82"},
                        {"display": "No", "odd_value": "1.98"},
                    ],
                },
                {
                    "name": "Total Goals Over/Under",
                    "odds": [
                        {"display": "Over 2.5", "odd_value": "1.90"},
                        {"display": "Under 2.5", "odd_value": "1.92"},
                        {"display": "Over 1.5", "odd_value": "1.28"},
                        {"display": "Under 3.5", "odd_value": "1.35"},
                    ],
                },
                {
                    "name": "Draw No Bet",
                    "odds": [
                        {"display": "1", "odd_value": "1.52"},
                        {"display": "2", "odd_value": "2.55"},
                    ],
                },
            ],
        }
        mkts = extract_betika_all_markets(raw)
        assert mkts["1x2"] == {"home": 2.1, "draw": 3.4, "away": 3.6}
        assert mkts["double_chance"]["1x"] == 1.3
        assert mkts["btts"] == {"yes": 1.82, "no": 1.98}
        assert mkts["ou_2_5"] == {"over": 1.9, "under": 1.92}
        assert mkts["ou_1_5"]["over"] == 1.28
        assert mkts["ou_3_5"]["under"] == 1.35
        assert mkts["dnb"] == {"home": 1.52, "away": 2.55}


class TestStructuredOddsAndArbitrage:
    def test_extract_structured_odds_from_next_data_and_reject_garbage(self):
        from aggressive_scraper import extract_structured_odds_from_html

        garbage_html = "<html><body>Copyright 2025 Version 1.2 3.0 4.5 2.0</body></html>"
        assert extract_structured_odds_from_html(garbage_html) == {}

        json_html = (
            '<html><script id="__NEXT_DATA__" type="application/json">'
            '{"match":{"odds":{"home":2.15,"draw":3.35,"away":3.55}}}'
            "</script></html>"
        )
        parsed = extract_structured_odds_from_html(json_html)
        assert parsed == {"home": 2.15, "draw": 3.35, "away": 3.55}

    def test_detect_arbitrage_1x2(self):
        from aggressive_scraper import detect_arbitrage_1x2

        # Guaranteed arb: 1/2.50 + 1/3.60 + 1/3.50 = 0.4 + 0.2778 + 0.2857 = 0.9635 < 1.0
        quotes = [
            {"site": "BookA", "home": 2.50, "draw": 3.10, "away": 2.90},
            {"site": "BookB", "home": 2.10, "draw": 3.60, "away": 3.20},
            {"site": "BookC", "home": 2.05, "draw": 3.20, "away": 3.50},
        ]
        arb = detect_arbitrage_1x2(quotes)
        assert arb["available"] is True
        assert arb["is_arbitrage"] is True
        assert arb["arbitrage_roi_pct"] > 3.0
        assert arb["best_home"]["site"] == "BookA"
        assert arb["best_draw"]["site"] == "BookB"
        assert arb["best_away"]["site"] == "BookC"
        assert sum(arb["stake_split_pct"].values()) == pytest.approx(100.0, abs=0.1)


class TestFootballDataUKAndRollingBacktest:
    def test_fduk_csv_parse_shots_and_backtest(self):
        from aggressive_scraper import FootballDataUKScraper
        from quant_engine import run_fduk_rolling_backtest

        # Build 12 synthetic realistic CSV rows for TeamA vs TeamB/TeamC
        header = "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HC,AC,HY,AY,Referee,PSH,PSD,PSA,B365H,B365D,B365A\n"
        lines = []
        teams = [("Arsenal", "Chelsea"), ("Arsenal", "Everton"), ("Chelsea", "Arsenal"),
                 ("Everton", "Chelsea"), ("Arsenal", "Fulham"), ("Fulham", "Arsenal"),
                 ("Chelsea", "Fulham"), ("Everton", "Fulham"), ("Arsenal", "Chelsea"),
                 ("Arsenal", "Everton"), ("Chelsea", "Everton"), ("Arsenal", "Fulham"),
                 ("Arsenal", "Chelsea"), ("Chelsea", "Arsenal"), ("Arsenal", "Everton"),
                 ("Everton", "Arsenal"), ("Arsenal", "Fulham"), ("Fulham", "Arsenal"),
                 ("Arsenal", "Chelsea"), ("Chelsea", "Arsenal")]
        for i, (ht, at) in enumerate(teams):
            hg, ag = (2, 0) if ht == "Arsenal" else (1, 1)
            ftr = "H" if hg > ag else "D"
            lines.append(f"0{i%9+1}/09/2026,{ht},{at},{hg},{ag},{ftr},16,8,7,2,6,3,1,2,M Oliver,1.85,3.60,4.50,1.80,3.50,4.40")
        csv_text = header + "\n".join(lines)

        mock_resp = MagicMock(status_code=200, text=csv_text)
        mock_resp.raise_for_status = lambda: None
        mock_sess = MagicMock()
        mock_sess.get.return_value = mock_resp

        with patch("aggressive_scraper.get_pooled_session", return_value=mock_sess), \
             patch("aggressive_scraper._cache.get", return_value=None), \
             patch("aggressive_scraper._cache.set"):
            scraper = FootballDataUKScraper()
            rows = scraper.fetch_division_csv("E0", "2526")
            assert len(rows) == 20
            assert rows[0]["home_sot"] == 7
            assert rows[0]["pinnacle_home"] == 1.85

            shots = scraper.get_team_shot_metrics("Arsenal", "E0")
            assert shots["available"] is True
            assert shots["xg_proxy"] > 0

        bt = run_fduk_rolling_backtest(rows, window=5, min_edge_pct=1.0)
        assert bt["status"] == "ok"
        assert bt["n_evaluated"] >= 1
        assert 0.0 <= bt["brier_score"] <= 1.0


class TestContextWeatherNewsAndUnderstat:
    def test_understat_slug_and_context_adjustments(self):
        from aggressive_scraper import AggressiveMatchBundle, UnderstatDeepScraper, VenueSplitForm
        from deep_scraper import TeamForm
        from quant_engine import compute_context_adjustments

        assert UnderstatDeepScraper.resolve_slug("Man Utd") == "Manchester_United"
        assert UnderstatDeepScraper.resolve_slug("PSG") == "Paris_Saint_Germain"

        h_form = TeamForm("Arsenal", 6, [2, 2, 1, 2, 3, 2], [0, 1, 0, 1, 0, 1])
        a_form = TeamForm("Chelsea", 6, [1, 0, 1, 1, 0, 1], [2, 1, 2, 1, 2, 1])
        bundle = AggressiveMatchBundle(
            home_team="Arsenal",
            away_team="Chelsea",
            league_slug="eng.1",
            venue_split_home=VenueSplitForm("Arsenal", h_form, h_form, h_form, rest_days_since_last=7),
            venue_split_away=VenueSplitForm("Chelsea", a_form, a_form, a_form, rest_days_since_last=2),
            xg_home={"available": True, "avg_xg_for": 2.4, "avg_xg_against": 0.4, "regression_flag": "ALIGNED WITH xG"},
            xg_away={"available": True, "avg_xg_for": 0.5, "avg_xg_against": 2.2, "regression_flag": "ALIGNED WITH xG"},
            weather={"available": True, "scoring_factor": 0.94, "pitch_impact": "Heavy rain"},
            news_home={"risk_level": "LOW", "severity_points": 0},
            news_away={"risk_level": "HIGH", "severity_points": 4},
        )
        ctx = compute_context_adjustments(bundle)
        assert 0.75 <= ctx["home_multiplier"] <= 1.30
        assert 0.75 <= ctx["away_multiplier"] <= 1.30
        assert ctx["home_multiplier"] > ctx["away_multiplier"]
        assert len(ctx["notes"]) >= 3

    def test_news_analyzer_flags_injuries(self):
        from aggressive_scraper import AggressiveNewsScraper

        headlines = [
            {"title": "Arsenal star striker ruled out with knee surgery", "link": "http://bbc", "published": "", "source": "bbc"},
            {"title": "Chelsea prepare for weekend fixture", "link": "http://sky", "published": "", "source": "sky"},
        ]
        news = AggressiveNewsScraper()
        res_h = news.analyze_team("Arsenal", headlines=headlines)
        res_a = news.analyze_team("Chelsea", headlines=headlines)
        assert res_h["risk_level"] in ("MODERATE", "HIGH")
        assert len(res_h["injury_alerts"]) == 1
        assert res_a["risk_level"] == "LOW"


class TestMultiMarketEVAndParlay:
    def test_evaluate_all_markets_finds_best_value_and_respects_grade_f(self):
        from quant_engine import build_optimal_parlay, evaluate_all_markets

        markets_odds = {
            "1x2": {"home": 2.40, "draw": 3.40, "away": 3.10},
            "ou_2_5": {"over": 2.25, "under": 1.72},
            "btts": {"yes": 2.15, "no": 1.75},
            "double_chance": {"1x": 1.45, "12": 1.32, "x2": 1.60},
        }
        picks = evaluate_all_markets(2.1, 1.3, markets_odds, confidence_score=65, data_grade="A")
        assert len(picks) >= 5
        # Should find strong +EV opportunities
        assert any(p["ev_pct"] > 0 and p["tier"] != "NO_BET" for p in picks)

        # Grade F must force NO_BET with 0 stake everywhere
        picks_f = evaluate_all_markets(2.1, 1.3, markets_odds, confidence_score=65, data_grade="F")
        assert all(p["tier"] == "NO_BET" and p["kelly_stake_pct"] == 0.0 for p in picks_f)

        # Parlay optimizer deduplicates same match and computes combined odds
        legs = [
            {"match_label": "Arsenal vs Chelsea", "selection": "Over 2.5", "model_prob": 0.62, "offered_odds": 2.10, "ev_pct": 30.2},
            {"match_label": "Arsenal vs Chelsea", "selection": "Home Win", "model_prob": 0.55, "offered_odds": 2.20, "ev_pct": 21.0},
            {"match_label": "Liverpool vs Everton", "selection": "Home Win", "model_prob": 0.65, "offered_odds": 1.80, "ev_pct": 17.0},
        ]
        parlay = build_optimal_parlay(legs, max_legs=4)
        assert parlay["available"] is True
        assert parlay["n_legs"] == 2
        assert parlay["combined_odds"] == pytest.approx(2.10 * 1.80, abs=0.01)
        assert parlay["parlay_ev_pct"] > 0


class TestNewServerEndpoints:
    def test_espn_fixtures_and_aggressive_intel_endpoints(self):
        from fastapi.testclient import TestClient
        from server import app

        client = TestClient(app)
        with patch("aggressive_scraper.ESPNGlobalScanner.scan_all_leagues", return_value=[
            {"match_id": "espn_eng.1_1", "home_team": "Arsenal", "away_team": "Chelsea", "league_slug": "eng.1"}
        ]):
            resp = client.get("/api/espn/fixtures?leagues=eng.1")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 1

        from aggressive_scraper import AggressiveMatchBundle, VenueSplitForm
        from deep_scraper import TeamForm
        h_form = TeamForm("Arsenal", 5, [2, 2, 1, 2, 1], [0, 1, 0, 1, 1])
        a_form = TeamForm("Chelsea", 5, [1, 1, 0, 1, 2], [1, 2, 1, 0, 2])
        mock_bundle = AggressiveMatchBundle(
            home_team="Arsenal", away_team="Chelsea", league_slug="eng.1",
            venue_split_home=VenueSplitForm("Arsenal", h_form, h_form, h_form),
            venue_split_away=VenueSplitForm("Chelsea", a_form, a_form, a_form),
        )
        with patch("aggressive_scraper.AggressiveMatchIntelCollector.collect", return_value=mock_bundle):
            resp2 = client.get("/api/aggressive-intel?home=Arsenal&away=Chelsea&odds_home=2.1&odds_draw=3.4&odds_away=3.6")
            assert resp2.status_code == 200
            payload = resp2.json()
            assert payload["status"] == "success"
            assert payload["model"] is not None
            assert len(payload["multi_market_ev"]) == 3
            assert payload["monte_carlo"]["available"] is True
            assert "-0.5" in payload["asian_handicap"]


class TestAsianHandicapMonteCarloSharpAndEndpoints:
    def test_asian_handicap_monte_carlo_and_sharp_line(self):
        from quant_engine import (
            analyze_sharp_line_discrepancy,
            compute_asian_handicap_probs,
            evaluate_all_markets,
            run_match_monte_carlo,
        )

        ah = compute_asian_handicap_probs(2.1, 0.9)
        assert "-0.5" in ah and "-1.0" in ah and "+1.5" in ah
        assert ah["-1.0"]["push"] > 0.05
        assert ah["-0.5"]["home_win"] > 0.55

        picks = evaluate_all_markets(
            2.1, 0.9,
            {"ah": {"-0.5": {"home": 1.85, "away": 2.05}}},
            confidence_score=65, data_grade="A",
        )
        assert any(p["market"] == "AH -0.5" and p["ev_pct"] > 0 for p in picks)

        mc = run_match_monte_carlo(1.8, 1.1, n_trials=2000, seed=7)
        assert mc["available"] is True
        assert mc["home_win_ci"]["p5"] <= mc["home_win_ci"]["p50"] <= mc["home_win_ci"]["p95"]

        sharp = analyze_sharp_line_discrepancy(
            {"home": 2.25, "draw": 3.40, "away": 3.50},
            {"home": 1.95, "draw": 3.50, "away": 4.20},
        )
        assert sharp["available"] is True
        assert sharp["best_sharp_side"] == "home"
        assert sharp["is_sharp_value"] is True

    def test_betika_ah_and_arbitrage_scanner(self):
        from aggressive_scraper import extract_betika_all_markets, scan_arbitrage_opportunities

        raw = {
            "home_odd": "2.10", "draw_odd": "3.40", "away_odd": "3.60",
            "odds": [{
                "name": "Asian Handicap",
                "odds": [
                    {"display": "1 (-0.5)", "odd_value": "1.95"},
                    {"display": "2 (+0.5)", "odd_value": "1.90"},
                ],
            }],
        }
        mkts = extract_betika_all_markets(raw)
        assert mkts["ah"]["-0.5"]["home"] == 1.95
        assert mkts["ah"]["+0.5"]["away"] == 1.90

        opps = scan_arbitrage_opportunities([
            {
                "match_label": "Arsenal vs Chelsea",
                "league": "Premier League",
                "quotes": [
                    {"site": "Betika", "home": 2.50, "draw": 3.10, "away": 3.00},
                    {"site": "DraftKings", "home": 2.10, "draw": 3.60, "away": 3.50},
                ],
            }
        ])
        assert len(opps) == 1
        assert opps[0]["is_arbitrage"] is True

    def test_scan_parlay_and_arbitrage_endpoints(self):
        from fastapi.testclient import TestClient
        from server import app
        from aggressive_scraper import AggressiveMatchBundle, VenueSplitForm
        from deep_scraper import TeamForm

        client = TestClient(app)

        # /api/parlay/optimize
        resp_p = client.post("/api/parlay/optimize", json={
            "max_legs": 3,
            "legs": [
                {"match_label": "A vs B", "selection": "Home Win", "model_prob": 0.62, "offered_odds": 2.00, "ev_pct": 24.0},
                {"match_label": "C vs D", "selection": "Over 2.5", "model_prob": 0.60, "offered_odds": 2.05, "ev_pct": 23.0},
            ],
        })
        assert resp_p.status_code == 200
        assert resp_p.json()["parlay"]["available"] is True

        # /api/aggressive-scan
        h_form = TeamForm("Arsenal", 5, [2, 2, 1, 2, 1], [0, 1, 0, 1, 1])
        a_form = TeamForm("Chelsea", 5, [1, 1, 0, 1, 2], [1, 2, 1, 0, 2])
        mock_bundle = AggressiveMatchBundle(
            home_team="Arsenal", away_team="Chelsea", league_slug="eng.1",
            venue_split_home=VenueSplitForm("Arsenal", h_form, h_form, h_form),
            venue_split_away=VenueSplitForm("Chelsea", a_form, a_form, a_form),
        )
        with patch("aggressive_scraper.ESPNGlobalScanner.scan_all_leagues", return_value=[
            {"home_team": "Arsenal", "away_team": "Chelsea", "league_slug": "eng.1", "odds_home": 2.2, "odds_draw": 3.4, "odds_away": 3.5}
        ]), patch("aggressive_scraper.AggressiveMatchIntelCollector.batch_collect", return_value=[mock_bundle]):
            resp_s = client.get("/api/aggressive-scan?source=espn&limit=4")
            assert resp_s.status_code == 200
            assert resp_s.json()["analyzed_count"] == 1

        # /api/arbitrage/scan
        with patch("aggressive_scraper.ESPNGlobalScanner.scan_all_leagues", return_value=[
            {"home_team": "Arsenal", "away_team": "Chelsea", "league_name": "EPL", "odds_home": 2.50, "odds_draw": 3.10, "odds_away": 3.00}
        ]), patch("server.BetikaClient.get_upcoming_fixtures", return_value=[
            {"home_team": "Arsenal", "away_team": "Chelsea", "competition_name": "EPL", "home_odd": "2.10", "draw_odd": "3.60", "away_odd": "3.50"}
        ]):
            resp_a = client.get("/api/arbitrage/scan")
            assert resp_a.status_code == 200
            assert resp_a.json()["total_compared"] == 1
            assert resp_a.json()["opportunities"][0]["is_arbitrage"] is True


class TestLineMovementCorrectScorePortfolioAndML:
    def test_odds_line_movement_and_clv(self, tmp_path):
        from aggressive_scraper import OddsLineMovementEngine

        db_file = str(tmp_path / "test_mov.sqlite3")
        eng = OddsLineMovementEngine(db_path=db_file)
        eng.record_snapshot("Arsenal", "Chelsea", 2.20, 3.40, 3.30, bookmaker="Betika", timestamp=1000.0)
        # Sharp steam on Home: 2.20 -> 1.80 (~+9% implied prob shift)
        eng.record_snapshot("Arsenal", "Chelsea", 1.80, 3.50, 4.40, bookmaker="Betika", timestamp=2000.0)

        mov = eng.get_movement("Arsenal", "Chelsea")
        assert mov["available"] is True
        assert mov["n_snapshots"] == 2
        assert mov["has_steam"] is True
        assert mov["steam_moves"][0]["side"] == "HOME"

        clv = eng.compute_clv(taken_odds=2.20, closing_home=1.80, closing_draw=3.50, closing_away=4.40, side="H")
        assert clv["available"] is True
        assert clv["beat_closing_line"] is True
        assert clv["clv_pct"] > 5.0

    def test_sofascore_and_fotmob_scrapers_mocked(self):
        from aggressive_scraper import FotMobScraper, SofascoreScraper

        sofa = SofascoreScraper()
        events_json = {
            "events": [
                {"id": 999, "homeTeam": {"name": "Arsenal"}, "awayTeam": {"name": "Chelsea"}, "tournament": {"name": "Premier League"}}
            ]
        }
        odds_json = {
            "markets": [
                {"marketName": "Full time", "choices": [
                    {"name": "1", "fractionalValue": "1/1"},
                    {"name": "X", "fractionalValue": "5/2"},
                    {"name": "2", "fractionalValue": "11/4"},
                ]}
            ]
        }
        with patch.object(sofa, "_get_json", side_effect=[events_json, odds_json]):
            res = sofa.get_match_odds_and_intel("Arsenal", "Chelsea")
            assert res["available"] is True
            assert res["1x2"]["home"] == 2.0
            assert res["1x2"]["draw"] == 3.5

        fm = FotMobScraper()
        fm_json = {
            "leagues": [
                {"name": "Premier League", "matches": [
                    {"id": 123, "home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}, "status": {"reason": {"short": "NS"}}}
                ]}
            ]
        }
        with patch.object(fm, "_get_json", return_value=fm_json):
            res_fm = fm.get_match_intel("Arsenal", "Chelsea")
            assert res_fm["available"] is True
            assert res_fm["match_id"] == 123

    def test_correct_score_matrix_and_portfolio_kelly(self):
        from quant_engine import compute_correct_score_matrix, optimize_kelly_portfolio

        cs = compute_correct_score_matrix(1.8, 1.1)
        assert len(cs["top_scorelines"]) == 5
        assert cs["top_scorelines"][0]["prob_pct"] >= cs["top_scorelines"][1]["prob_pct"]
        assert 0 < cs["home_clean_sheet_pct"] < 100

        picks = [
            {"match_label": "A vs B", "market": "1X2", "selection": "Home", "model_prob": 0.65, "offered_odds": 2.10, "ev_pct": 36.5},
            {"match_label": "A vs B", "market": "O/U", "selection": "Over 2.5", "model_prob": 0.60, "offered_odds": 1.90, "ev_pct": 14.0},
            {"match_label": "C vs D", "market": "1X2", "selection": "Away", "model_prob": 0.55, "offered_odds": 2.40, "ev_pct": 32.0},
            {"match_label": "E vs F", "market": "BTTS", "selection": "Yes", "model_prob": 0.62, "offered_odds": 2.00, "ev_pct": 24.0},
            {"match_label": "G vs H", "market": "1X2", "selection": "Home", "model_prob": 0.70, "offered_odds": 1.80, "ev_pct": 26.0},
        ]
        port = optimize_kelly_portfolio(picks, bankroll=1000.0, max_total_exposure_pct=12.0, max_single_stake_pct=5.0)
        assert port["available"] is True
        assert port["n_bets"] == 4  # A vs B deduplicated to highest EV
        assert port["total_exposure_pct"] <= 12.05
        assert port["expected_profit"] > 0

    def test_fduk_ml_train_predict_and_endpoints(self, tmp_path):
        from fastapi.testclient import TestClient
        from quant_engine import predict_with_fduk_ml, train_fduk_ml_ensemble
        from server import app

        # Build 90 synthetic historical matches
        teams = ["Arsenal", "Chelsea", "Liverpool", "Everton", "Fulham", "Wolves"]
        rows = []
        for i in range(90):
            ht = teams[i % len(teams)]
            at = teams[(i + 1 + (i // 6)) % len(teams)]
            if ht == at:
                at = teams[(i + 2) % len(teams)]
            hg = 2 if ht in ("Arsenal", "Liverpool") else 1
            ag = 0 if at in ("Wolves", "Fulham") else 1
            ftr = "H" if hg > ag else ("A" if ag > hg else "D")
            rows.append({
                "home_team": ht, "away_team": at,
                "home_goals": hg, "away_goals": ag, "ftr": ftr,
                "home_sot": 6 if hg == 2 else 4, "away_sot": 3,
            })

        metrics = train_fduk_ml_ensemble(rows, window=5, model_dir=str(tmp_path))
        assert metrics["status"] == "ok"
        assert metrics["n_val"] > 0
        assert 0.0 <= metrics["val_brier_score"] <= 1.0

        pred = predict_with_fduk_ml(1.8, 0.9, 1.1, 1.4, 5.5, 3.2)
        assert pred["available"] is True
        assert abs(pred["home_win_prob"] + pred["draw_prob"] + pred["away_win_prob"] - 1.0) < 0.01

        client = TestClient(app)
        resp_ml = client.get("/api/ml/status")
        assert resp_ml.status_code == 200
        assert resp_ml.json()["status"] == "ready"

        resp_port = client.post("/api/portfolio/optimize", json={
            "bankroll": 2000.0,
            "picks": [
                {"match_label": "X vs Y", "selection": "Home", "model_prob": 0.60, "offered_odds": 2.0, "ev_pct": 20.0}
            ],
        })
        assert resp_port.status_code == 200
        assert resp_port.json()["portfolio"]["available"] is True


class TestRefereeCornersCardsConsensusAndTwoWayArb:
    def test_detect_arbitrage_2way(self):
        from aggressive_scraper import detect_arbitrage_2way

        quotes = [
            {"site": "BookA", "over": 2.15, "under": 1.75},
            {"site": "BookB", "over": 1.85, "under": 2.10},
        ]
        arb = detect_arbitrage_2way(quotes, "over", "under")
        assert arb["available"] is True
        assert arb["is_arbitrage"] is True
        assert arb["arbitrage_roi_pct"] > 5.0
        assert arb["best_over"]["site"] == "BookA"
        assert arb["best_under"]["site"] == "BookB"

    def test_corners_cards_and_consensus(self):
        from aggressive_scraper import AggressiveMatchBundle
        from quant_engine import compute_consensus_probabilities, predict_corners_and_cards

        bundle = AggressiveMatchBundle(
            home_team="Arsenal",
            away_team="Chelsea",
            league_slug="eng.1",
            shots_home={"available": True, "avg_corners_for": 6.5, "avg_corners_against": 3.5, "avg_yellows_for": 1.8},
            shots_away={"available": True, "avg_corners_for": 5.0, "avg_corners_against": 5.5, "avg_yellows_for": 2.4},
            referee_profile={"available": True, "referee": "M Oliver", "avg_yellows_per_match": 4.8, "strictness_tier": "STRICT"},
        )
        cc = predict_corners_and_cards(bundle)
        assert cc["available"] is True
        assert cc["corners"]["available"] is True
        assert cc["corners"]["expected_total_corners"] == pytest.approx(10.25, abs=0.05)
        assert 0 < cc["corners"]["over_9_5_pct"] < 100
        assert cc["cards"]["available"] is True
        assert cc["cards"]["strictness_tier"] == "STRICT"

        cons = compute_consensus_probabilities(
            (0.55, 0.25, 0.20),
            ml_pred={"available": True, "home_win_prob": 0.50, "draw_prob": 0.26, "away_win_prob": 0.24},
            market_consensus={"home": 0.52, "draw": 0.25, "away": 0.23},
        )
        assert cons["n_sources"] == 3
        assert abs(cons["home_win_prob"] + cons["draw_prob"] + cons["away_win_prob"] - 1.0) < 0.005
        assert 0.0 <= cons["agreement_score"] <= 1.0

