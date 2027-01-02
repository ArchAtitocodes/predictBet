"""
Tests for PredictBet FastAPI server.
"""
from __future__ import annotations

import os
import hmac
import json
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

os.environ["POLARS_SKIP_CPU_CHECK"] = "1"

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


class TestHealthEndpoint:
    def test_health_returns_json(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "service" in data


class TestManualPredictionEndpoint:
    def test_manual_prediction_returns_canonical_bet_contract(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).post("/api/manual/predict", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_scored": [2, 1, 3],
            "home_conceded": [1, 1, 0],
            "away_scored": [1, 0, 1],
            "away_conceded": [1, 2, 1],
            "odds_home": 2.10,
            "odds_draw": 3.40,
            "odds_away": 3.60,
        })
        assert response.status_code == 200
        contract = response.json()["canonical_contract"]
        assert contract["best_outcome"] in {"H", "D", "A", "NONE"}
        assert contract["tier"] in {"LOCK", "STRONG", "VALUE", "LEAN", "NO_BET"}
        assert contract["stake_pct"] >= 0
        assert set(contract["probabilities"]) == {"H", "D", "A"}
        assert response.json()["odds"] == {"home": 2.10, "draw": 3.40, "away": 3.60}
        assert contract["calibration"]["status"] in {"calibrated", "partial", "not_calibrated", "error"}


class TestCompleteMarketEndpoints:
    def test_market_catalog_contains_all_major_categories(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).get("/api/markets/catalog")
        assert response.status_code == 200
        categories = {item["category"] for item in response.json()["markets"]}
        assert {"1X2", "Double chance", "Over/Under", "BTTS", "Asian handicap",
                "European handicap", "HT/FT", "Correct score", "Corners", "Cards"} <= categories

    def test_market_probabilities_source_gated(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).post("/api/markets/probabilities", json={
            "expected_home_goals": 1.45,
            "expected_away_goals": 1.15,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "partial"
        assert "exact_half_data" in data["unavailable"]
        assert "exact_corners" in data["unavailable"]
        assert data["probabilities"]["1"] > 0
        assert data["probabilities"]["O2_5"] > 0
        assert data["probabilities"]["CS_2_1"] > 0

    def test_market_recommend_requires_exact_source_provenance(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).post("/api/markets/recommend", json={
            "market_id": "CORNERS_O8_5",
            "probability": 0.60,
            "odds": 2.10,
            "exact_source_data": {"exact_corners": {"probabilities": {"CORNERS_O8_5": 0.60}}},
        })
        assert response.status_code == 422
        assert "provenance" in response.json()["detail"]

    def test_exact_ingestion_missing_key_returns_service_unavailable(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
        response = TestClient(app).post("/api/markets/ingest-exact", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "season": 2026,
            "last": 10,
        })
        assert response.status_code == 503
        assert "API_FOOTBALL_KEY" in response.json()["detail"]

    def test_exact_ingestion_endpoint_mocked(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import exact_source_ingestion
        monkeypatch.setattr(
            exact_source_ingestion,
            "ingest_exact_sources",
            lambda home, away, season, last: {
                "status": "success",
                "source": "api-football-v3",
                "source_provenance": "test",
                "fixtures_ingested": 20,
                "exact_source_data": {},
            },
        )
        response = TestClient(app).post("/api/markets/ingest-exact", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "season": 2026,
            "last": 10,
        })
        assert response.status_code == 200
        assert response.json()["source"] == "api-football-v3"

    def test_public_exact_ingestion_endpoint_mocked(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import public_exact_source_ingestion
        monkeypatch.setattr(
            public_exact_source_ingestion,
            "ingest_public_exact_sources",
            lambda home, away, season, last_pages=10, match_ids=None, urls=None,
                   include_json_urls=True: {
                "status": "success",
                "source": "sofascore-public-json",
                "source_provenance": "test",
                "fixtures_ingested": 20,
                "exact_source_data": {},
            },
        )
        response = TestClient(app).post("/api/markets/ingest-public-exact", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "season": 2026,
            "last_pages": 10,
        })
        assert response.status_code == 200
        assert response.json()["source"] == "sofascore-public-json"

    def test_public_exact_ingestion_unavailable_returns_reason(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import public_exact_source_ingestion
        monkeypatch.setattr(
            public_exact_source_ingestion,
            "ingest_public_exact_sources",
            lambda home, away, season, last_pages=10, match_ids=None, urls=None: {
                "status": "unavailable",
                "reason": "No exact no-key source produced exact event/statistics data.",
            },
        )
        response = TestClient(app).post("/api/markets/ingest-public-exact", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "season": 2026,
        })
        assert response.status_code == 200
        assert response.json()["status"] == "unavailable"

    def test_force_public_exact_ingestion_endpoint_mocked(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import public_exact_source_ingestion
        monkeypatch.setattr(
            public_exact_source_ingestion,
            "force_public_exact_sources",
            lambda home, away, season, last_pages=10, match_ids=None, urls=None,
                   include_json_urls=True: {
                "status": "success",
                "source": "forced-no-key-public-chain",
                "sources_succeeded": ["sofascore-public-json"],
                "sources_failed": [],
                "exact_source_data": {},
            },
        )
        response = TestClient(app).post("/api/markets/force-public-exact", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "season": 2026,
            "urls": [],
        })
        assert response.status_code == 200
        assert response.json()["source"] == "forced-no-key-public-chain"

    def test_force_json_team_info_endpoint_mocked(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import json_url_team_ingestion
        monkeypatch.setattr(
            json_url_team_ingestion,
            "collect_json_team_info",
            lambda home, away: {
                "status": "success",
                "json_files_scanned": 1,
                "json_urls_discovered": 112,
                "candidate_urls_attempted": 560,
                "team_match_count": 3,
            },
        )
        response = TestClient(app).post("/api/markets/force-json-team-info", json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
        })
        assert response.status_code == 200
        assert response.json()["report"]["json_urls_discovered"] == 112


class TestCalibrationEndpoints:
    def test_calibration_status_returns_state(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).get("/api/calibration/status?model=predictbet-canonical")
        assert response.status_code == 200
        assert response.json()["calibration"]["status"] in {
            "calibrated", "partial", "not_calibrated", "error"
        }

    def test_calibration_record_rejects_invalid_actual(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).post("/api/calibration/record", json={
            "model_name": "test",
            "actual_result": "X",
            "probabilities": {"H": 0.5, "D": 0.2, "A": 0.3},
        })
        assert response.status_code == 422


class TestGoogleSearchEndpoint:
    def test_google_search_requires_query(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).get("/api/google/search?q=")
        assert response.status_code == 422

    def test_google_search_returns_report(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        import google_scraper
        monkeypatch.setattr(
            google_scraper,
            "google_html_search",
            lambda query, limit=20: {
                "status": "ok",
                "query": query,
                "results": [{"title": "Result", "url": "https://example.com", "snippet": ""}],
                "result_count": 1,
            },
        )
        response = TestClient(app).get("/api/google/search?q=Arsenal&limit=5")
        assert response.status_code == 200
        assert response.json()["result_count"] == 1


class TestReleaseGateEndpoint:
    def test_unsigned_release_evidence_is_blocked(self):
        from server import app
        from fastapi.testclient import TestClient
        response = TestClient(app).post("/api/release-gate", json={"target": "streamlit_cloud"})
        assert response.status_code == 200
        assert response.json()["status"] == "blocked"
        assert "signed_release_evidence" in response.json()["failed_checks"]

    def test_signed_release_evidence_is_evaluated(self, monkeypatch):
        from server import app
        from fastapi.testclient import TestClient
        monkeypatch.setenv("PREDICTBET_RELEASE_SIGNING_KEY", "test-release-key")
        payload = {
            "target": "streamlit_cloud",
            "test_suite_passed": True,
            "profitability_evidence": [],
            "auth_configured": True,
            "external_monitoring_configured": True,
            "external_audit_anchor_configured": True,
            "responsible_gambling_enforced": True,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        payload["signature"] = hmac.new(
            b"test-release-key", canonical.encode("utf-8"), digestmod="sha256"
        ).hexdigest()
        response = TestClient(app).post("/api/release-gate", json=payload)
        assert response.status_code == 200
        assert response.json()["status"] == "blocked"
        assert "profitability_proven" in response.json()["failed_checks"]


class TestBetikaFixturesEndpoint:
    def test_fixtures_structure(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.BetikaClient") as MockClient:
            mock_instance = MagicMock()
            mock_instance.get_upcoming_fixtures.return_value = [
                {"match_id": "1", "home_team": "A", "away_team": "B",
                 "start_time": "2026-08-01", "competition_name": "PL",
                 "home_odd": 2.0, "draw_odd": 3.0, "away_odd": 3.5}
            ]
            MockClient.return_value = mock_instance
            response = client.get("/api/betika/fixtures?page=1&limit=10")
            assert response.status_code == 200
            data = response.json()
            assert "data" in data
            assert "meta" in data


class TestBetikaLiveEndpoint:
    def test_live_returns_json(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.BetikaClient") as MockClient:
            mock_instance = MagicMock()
            mock_instance.get_live_matches.return_value = []
            MockClient.return_value = mock_instance
            response = client.get("/api/betika/live")
            assert response.status_code == 200


class TestSearchTeamsEndpoint:
    def test_search_returns_list(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.ESPNScraperClient") as MockESPN:
            with patch("server.BetikaClient") as MockBetika:
                mock_espn = MagicMock()
                mock_espn.search_team.return_value = [
                    {"name": "Arsenal", "id": "123", "league": "eng.1", "source": "espn"}
                ]
                MockESPN.return_value = mock_espn
                mock_betika = MagicMock()
                mock_betika.search_teams.return_value = []
                MockBetika.return_value = mock_betika
                response = client.get("/api/search?query=Arsenal")
                assert response.status_code == 200
                assert isinstance(response.json(), list)


class TestTeamInfoEndpoint:
    def test_team_info(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.WikipediaTeamScraper") as MockWiki:
            mock_wiki = MagicMock()
            mock_wiki.get_team_info.return_value = {"name": "Arsenal", "manager": "Mikel Arteta"}
            MockWiki.return_value = mock_wiki
            response = client.get("/api/team/info?name=Arsenal")
            assert response.status_code == 200


class TestTeamSearchEndpoint:
    def test_team_search(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.WikipediaTeamScraper") as MockWiki:
            mock_wiki = MagicMock()
            mock_wiki.search_teams.return_value = [{"name": "Arsenal"}]
            MockWiki.return_value = mock_wiki
            response = client.get("/api/team/search?query=Ars")
            assert response.status_code == 200
            assert isinstance(response.json(), list)


class TestScrapeEndpoint:
    def test_scrape_with_ids(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.ESPNScraperClient") as MockESPN:
            mock_espn = MagicMock()
            mock_espn.search_team.return_value = [
                {"id": "123", "name": "Arsenal", "league": "eng.1"}
            ]
            from deep_scraper import TeamForm
            mock_espn.fetch_recent_matches.return_value = TeamForm(
                "Arsenal", 5, [1, 2, 1, 2, 1], [1, 1, 0, 1, 1]
            )
            mock_espn.fetch_league_averages.return_value = (1.45, 1.15)
            mock_espn.fetch_market_odds.return_value = (2.10, 3.40, 3.60)
            MockESPN.return_value = mock_espn
            response = client.get("/api/scrape?home_id=123&away_id=456&league_slug=eng.1")
            assert response.status_code == 200

    def test_scrape_missing_history_returns_422(self):
        from server import app
        from deep_scraper import TeamForm
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.ESPNScraperClient") as MockESPN:
            mock_espn = MagicMock()
            mock_espn.fetch_recent_matches.return_value = TeamForm("Arsenal", 0, [], [])
            MockESPN.return_value = mock_espn
            response = client.get("/api/scrape?home_id=123&away_id=456&league_slug=eng.1")
            assert response.status_code == 422
            assert "No verified match history" in response.json()["detail"]

    def test_scrape_missing_params(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/scrape?home_id=123")
        assert response.status_code == 422


class TestBetikaScrapeEndpoint:
    def test_betika_scrape(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.ESPNScraperClient") as MockESPN:
            with patch("server.BetikaClient") as MockBetika:
                mock_espn = MagicMock()
                mock_espn.search_team.return_value = [
                    {"id": "123", "name": "Arsenal", "league": "eng.1"}
                ]
                from deep_scraper import TeamForm
                mock_espn.fetch_recent_matches.return_value = TeamForm(
                    "Arsenal", 5, [1, 2, 1, 2, 1], [1, 1, 0, 1, 1]
                )
                mock_espn.fetch_league_averages.return_value = (1.45, 1.15)
                MockESPN.return_value = mock_espn
                mock_betika = MagicMock()
                mock_betika.get_match_odds.return_value = {
                    "home_odd": 2.10, "draw_odd": 3.40, "away_odd": 3.60
                }
                MockBetika.return_value = mock_betika
                response = client.get("/api/betika/scrape?home_id=Arsenal&away_id=Chelsea")
                assert response.status_code == 200

    def test_betika_scrape_missing_params(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/betika/scrape?home_id=Arsenal")
        assert response.status_code == 422


class TestMonitoringEndpoint:
    def test_monitoring_returns_json(self):
        from server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        with patch("server.SystemMonitor") as MockMonitor:
            mock_monitor = MagicMock()
            mock_monitor.report.return_value = {}
            mock_monitor.evaluate.return_value = []
            MockMonitor.return_value = mock_monitor
            response = client.get("/api/monitoring")
            assert response.status_code == 200
