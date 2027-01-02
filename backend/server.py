"""
EQFBIS FastAPI Server
=====================

Proper FastAPI/Flask-style app exposing the existing analytics endpoints.
The original `analytics.py` HTTP handler logic is preserved; this module
adds a modern ASGI server with automatic docs and structured routing.
"""
from __future__ import annotations

import os
import hmac
import json
import time
import urllib.parse
from dataclasses import asdict
from typing import Any, Dict, List, Optional
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

if __package__:
    from .config import CORS_ORIGINS, PREDICTBET_API_KEY, resolve_league_slug
    from .monitoring import SystemMonitor
    from .core_model import (
        build_model,
        compare_to_market,
        poisson_pmf,
        weighted_shrunk_rate,
        fit_poisson_glm_ratings,
        fit_statsmodels_glm_ratings,
        fit_sklearn_poisson_ratings,
        _blend_estimator_goals,
        update_model_probabilities,
        generate_scoreline_heatmap,
    )
    from .analytics import (
        _FRONTEND_DIR,
        BetikaClient,
        ESPNScraperClient,
        FootballDataClient,
        WikipediaTeamScraper,
        HeadToHeadFetcher,
        FormMomentumCalculator,
        fetch_team_stock_data,
        validate_form_with_pandas,
    )
    from .market_pipeline import ResultsSyncer, VersionedPredictionLedger
    from .migrations import MigrationRunner
    from .deep_scraper import (
        DeepMatchAnalyzer,
        DeepHistorySearcher,
        CrossSourceDataComparator,
        RigorousSiteScraper,
        FaultTolerantScrapingOrchestrator,
        TeamForm,
    )
    from .contracts import canonical_prediction_dict
    from .source_status import SOURCE_STATUS
    from .live_metrics import LiveMetricsStore
    from .walk_forward import walk_forward_validation
    from .responsible_gambling import ResponsibleGamblingStore
    from .audit_trail import AuditTrail
    from .deployment_health import deployment_health
    from .profitability_gate import evaluate_profitability
    from .production_gate import evaluate_release
    from .automation import AutomationOrchestrator, validate_execution_policy
else:
    from config import CORS_ORIGINS, PREDICTBET_API_KEY, resolve_league_slug
    from monitoring import SystemMonitor
    from core_model import (
        build_model,
        compare_to_market,
        poisson_pmf,
        weighted_shrunk_rate,
        fit_poisson_glm_ratings,
        fit_statsmodels_glm_ratings,
        fit_sklearn_poisson_ratings,
        _blend_estimator_goals,
        update_model_probabilities,
        generate_scoreline_heatmap,
    )
    from analytics import (
        _FRONTEND_DIR,
        BetikaClient,
        ESPNScraperClient,
        FootballDataClient,
        WikipediaTeamScraper,
        HeadToHeadFetcher,
        FormMomentumCalculator,
        fetch_team_stock_data,
        validate_form_with_pandas,
    )
    from market_pipeline import ResultsSyncer, VersionedPredictionLedger
    from migrations import MigrationRunner
    from deep_scraper import (
        DeepMatchAnalyzer,
        DeepHistorySearcher,
        CrossSourceDataComparator,
        RigorousSiteScraper,
        FaultTolerantScrapingOrchestrator,
        TeamForm,
    )
    from contracts import canonical_prediction_dict
    from source_status import SOURCE_STATUS
    from live_metrics import LiveMetricsStore
    from walk_forward import walk_forward_validation
    from responsible_gambling import ResponsibleGamblingStore
    from audit_trail import AuditTrail
    from deployment_health import deployment_health
    from profitability_gate import evaluate_profitability
    from production_gate import evaluate_release
    from automation import AutomationOrchestrator, validate_execution_policy

app = FastAPI(title="PredictBet Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials="*" not in CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PUBLIC_PATHS = {"/", "/api/health", "/docs", "/openapi.json", "/redoc"}


def _require_verified_form(form: Any, team_label: str) -> TeamForm:
    """Reject malformed or empty forms instead of manufacturing evidence."""
    if (
        not isinstance(form, TeamForm)
        or form.matches_played <= 0
        or not form.goals_scored
        or not form.goals_conceded
    ):
        raise HTTPException(
            status_code=422,
            detail=f"No verified match history available for {team_label}",
        )
    return form


def _canonical_contract(model: Any, odds_home: float, odds_draw: float, odds_away: float) -> Dict[str, Any]:
    """Build the canonical market recommendation for a model and decimal odds."""
    return canonical_prediction_dict(
        raw_probabilities={
            "H": model.home_win_prob,
            "D": model.draw_prob,
            "A": model.away_win_prob,
        },
        odds={"H": odds_home, "D": odds_draw, "A": odds_away},
        confidence=model.confidence_score(),
        data_grade="B",
    )


@app.get("/api/markets/catalog")
def markets_catalog():
    if __package__:
        from .market_catalog import catalog, source_requirements
    else:
        from market_catalog import catalog, source_requirements
    return {"status": "success", "markets": catalog(), "source_requirements": source_requirements()}


@app.post("/api/markets/probabilities")
def markets_probabilities(payload: Dict[str, Any] = Body(...)):
    if __package__:
        from .market_probability import market_probabilities
    else:
        from market_probability import market_probabilities
    expected_home = float(payload.get("expected_home_goals", 0))
    expected_away = float(payload.get("expected_away_goals", 0))
    if expected_home <= 0 or expected_away <= 0:
        raise HTTPException(status_code=422, detail="expected_home_goals and expected_away_goals must be positive")
    return {"status": "success", **market_probabilities(
        expected_home,
        expected_away,
        payload.get("exact_source_data", {}),
        int(payload.get("max_goals", 10)),
    )}


@app.post("/api/markets/recommend")
def markets_recommend(payload: Dict[str, Any] = Body(...)):
    if __package__:
        from .market_probability import recommend_market
    else:
        from market_probability import recommend_market
    probability = float(payload.get("probability", 0))
    odds = float(payload.get("odds", 0))
    market_id = str(payload.get("market_id", ""))
    if __package__:
        from .market_catalog import catalog
    else:
        from market_catalog import catalog
    market = next((item for item in catalog() if item["id"] == market_id), None)
    if market is None:
        raise HTTPException(status_code=422, detail="Unknown market_id")
    exact_source_data = payload.get("exact_source_data", {})
    source = market["source"]
    if source != "score_matrix":
        source_record = exact_source_data.get(source) if isinstance(exact_source_data, dict) else None
        if not isinstance(source_record, dict) or not source_record.get("source_provenance"):
            raise HTTPException(
                status_code=422,
                detail=f"Exact source provenance required for {source}",
            )
    return {"status": "success", "market_id": market_id, "source": source, "recommendation": recommend_market(
        probability,
        odds,
        int(payload.get("confidence", 50)),
        str(payload.get("data_grade", "B")),
    )}


@app.post("/api/markets/ingest-exact")
def markets_ingest_exact(payload: Dict[str, Any] = Body(...)):
    """Automatically ingest exact half-time, goal sequence, corners, and cards."""
    if __package__:
        from .exact_source_ingestion import ingest_exact_sources, ExactSourceIngestionError
    else:
        from exact_source_ingestion import ingest_exact_sources, ExactSourceIngestionError
    try:
        return ingest_exact_sources(
            str(payload.get("home_team", "")),
            str(payload.get("away_team", "")),
            int(payload.get("season", 0)),
            int(payload.get("last", 10)),
        )
    except ExactSourceIngestionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        SOURCE_STATUS.record_failure("exact_source_ingestion", exc)
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/markets/ingest-public-exact")
def markets_ingest_public_exact(payload: Dict[str, Any] = Body(...)):
    """No-key exact ingestion chain: Sofascore, FotMob, public HTML."""
    if __package__:
        from .public_exact_source_ingestion import ingest_public_exact_sources, PublicExactSourceError
    else:
        from public_exact_source_ingestion import ingest_public_exact_sources, PublicExactSourceError
    try:
        return ingest_public_exact_sources(
            str(payload.get("home_team", "")),
            str(payload.get("away_team", "")),
            int(payload.get("season", 0)),
            int(payload.get("last_pages", 10)),
            payload.get("match_ids", []),
            payload.get("urls", []),
        )
    except PublicExactSourceError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/markets/force-public-exact")
def markets_force_public_exact(payload: Dict[str, Any] = Body(...)):
    """Force all authorized no-key public sources with retries and merge."""
    if __package__:
        from .public_exact_source_ingestion import force_public_exact_sources
    else:
        from public_exact_source_ingestion import force_public_exact_sources
    try:
        return force_public_exact_sources(
            str(payload.get("home_team", "")),
            str(payload.get("away_team", "")),
            int(payload.get("season", 0)),
            int(payload.get("last_pages", 10)),
            payload.get("match_ids", []),
            payload.get("urls", []),
            include_json_urls=bool(payload.get("include_json_urls", True)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/markets/force-json-team-info")
def markets_force_json_team_info(payload: Dict[str, Any] = Body(...)):
    """Attempt every URL in every JSON file for a specific home/away pair."""
    if __package__:
        from .json_url_team_ingestion import collect_json_team_info
    else:
        from json_url_team_ingestion import collect_json_team_info
    home_team = str(payload.get("home_team", "")).strip()
    away_team = str(payload.get("away_team", "")).strip()
    if not home_team or not away_team:
        raise HTTPException(status_code=422, detail="home_team and away_team are required")
    return {"status": "success", "report": collect_json_team_info(home_team, away_team)}


@app.middleware("http")
async def _api_key_guard(request: Request, call_next):
    """Enforce optional API-key auth when PREDICTBET_API_KEY is configured."""
    if PREDICTBET_API_KEY and request.url.path.startswith("/api/") and request.url.path not in _PUBLIC_PATHS:
        provided = request.headers.get("X-API-Key") or ""
        if not hmac.compare_digest(provided, PREDICTBET_API_KEY):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


@app.post("/api/manual/predict")
def manual_predict(payload: Dict[str, Any] = Body(...)):
    """Canonical server-side model for manual form lists; no client-side formulas."""
    t0 = time.perf_counter()
    try:
        home_scored = [int(x) for x in payload.get("home_scored", [])]
        home_conceded = [int(x) for x in payload.get("home_conceded", [])]
        away_scored = [int(x) for x in payload.get("away_scored", [])]
        away_conceded = [int(x) for x in payload.get("away_conceded", [])]
        if not home_scored or not away_scored or len(home_scored) != len(home_conceded) or len(away_scored) != len(away_conceded):
            raise HTTPException(status_code=422, detail="Scored/conceded lists must be non-empty and matched by length")
        home = TeamForm(str(payload.get("home_team", "Home")), len(home_scored), home_scored, home_conceded)
        away = TeamForm(str(payload.get("away_team", "Away")), len(away_scored), away_scored, away_conceded)
        league_home = float(payload.get("league_home", 1.45))
        league_away = float(payload.get("league_away", 1.15))
        home_advantage = float(payload.get("home_advantage", 1.0))
        model = build_model(home, away, league_home, league_away, home_advantage=home_advantage)
        canonical = _canonical_contract(
            model,
            float(payload.get("odds_home", 0) or 0),
            float(payload.get("odds_draw", 0) or 0),
            float(payload.get("odds_away", 0) or 0),
        )
        SOURCE_STATUS.record_success("manual_predict", (time.perf_counter() - t0) * 1000)
        return {
            "match_label": payload.get("label") or f"{home.team_name} vs {away.team_name}",
            "match_date": payload.get("match_date", ""),
            "model": model.__dict__,
            "confidence_score": model.confidence_score(),
            "data_quality_note": model.data_quality_note(),
            "canonical_contract": canonical,
            "odds": {
                "home": float(payload.get("odds_home", 0) or 0),
                "draw": float(payload.get("odds_draw", 0) or 0),
                "away": float(payload.get("odds_away", 0) or 0),
            },
            "market_comparison": compare_to_market(
                model,
                float(payload.get("odds_home", 0) or 0),
                float(payload.get("odds_draw", 0) or 0),
                float(payload.get("odds_away", 0) or 0),
            ) if all(float(payload.get(k, 0) or 0) > 1 for k in ("odds_home", "odds_draw", "odds_away")) else None,
        }
    except HTTPException:
        raise
    except Exception as e:
        SOURCE_STATUS.record_failure("manual_predict", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "PredictBet Engine",
        "frontend_ready": os.path.exists(os.path.join(_FRONTEND_DIR, "index.html")),
        "readiness": deployment_health(SOURCE_STATUS.report()),
        "disclaimer": "Statistical estimates are not guarantees. Never stake money you cannot afford to lose.",
    }


@app.get("/api/betika/fixtures")
def betika_fixtures(page: int = 1, limit: int = 50):
    client = BetikaClient()
    t0 = time.perf_counter()
    try:
        if page == 0:
            fixtures = client.get_all_fixtures()
        else:
            fixtures = client.get_upcoming_fixtures(page=page, limit=limit)
        SOURCE_STATUS.record_success("betika", (time.perf_counter() - t0) * 1000)
        return {"data": fixtures, "meta": {"total": len(fixtures), "page": page, "limit": limit}}
    except Exception as e:
        SOURCE_STATUS.record_failure("betika", e, (time.perf_counter() - t0) * 1000)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/betika/live")
def betika_live():
    client = BetikaClient()
    try:
        live = client.get_live_matches()
        SOURCE_STATUS.record_success("betika")
        return {"data": live, "meta": {"total": len(live)}}
    except Exception as e:
        SOURCE_STATUS.record_failure("betika", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/betika/search")
def betika_search(q: str = ""):
    if not q:
        return []
    client = BetikaClient()
    try:
        return client.search_teams(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/betika/competitions")
def betika_competitions():
    client = BetikaClient()
    try:
        comps = client.get_competitions()
        return {"data": comps, "meta": {"total": len(comps)}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/search")
def search_teams(query: str = ""):
    if not query or len(query) < 2:
        return []
    espn = ESPNScraperClient()
    t0 = time.perf_counter()
    try:
        results = espn.search_team(query)
        SOURCE_STATUS.record_success("espn", (time.perf_counter() - t0) * 1000)
        try:
            betika = BetikaClient()
            results.extend(betika.search_teams(query))
        except Exception:
            SOURCE_STATUS.record_failure("betika", "Betika search unavailable")
        seen = set()
        unique = []
        for r in results:
            key = (r.get("name", ""), r.get("source", ""))
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique
    except Exception as e:
        SOURCE_STATUS.record_failure("espn", e, (time.perf_counter() - t0) * 1000)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/team/info")
def team_info(name: str = ""):
    if not name:
        raise HTTPException(status_code=400, detail="Missing team name")
    wiki = WikipediaTeamScraper()
    info = wiki.get_team_info(name)
    if info:
        return info
    raise HTTPException(status_code=404, detail="No info found")


@app.get("/api/team/search")
def team_search(query: str = ""):
    if not query or len(query) < 2:
        return []
    wiki = WikipediaTeamScraper()
    return wiki.search_teams(query)


@app.get("/api/scrape")
def scrape(
    home_id: str = Query(..., min_length=1),
    away_id: str = Query(..., min_length=1),
    league_slug: str = Query(..., min_length=1),
    decay: float = 0.92,
    shrinkage_k: float = 6.0,
    home_advantage: float = 1.0,
    match_date: Optional[str] = None,
):
    espn = ESPNScraperClient()
    try:
        home_form = espn.fetch_recent_matches(home_id, league_slug)
        away_form = espn.fetch_recent_matches(away_id, league_slug)
        home_form = _require_verified_form(home_form, home_id)
        away_form = _require_verified_form(away_form, away_id)
        league_avg_home, league_avg_away = espn.fetch_league_averages(league_slug)
        odds_home, odds_draw, odds_away = espn.fetch_market_odds(home_id, away_id, league_slug)

        model = build_model(
            home_form, away_form,
            league_avg_home, league_avg_away,
            home_advantage=home_advantage,
            decay=decay, shrinkage_k=shrinkage_k,
        )

        glm_res = fit_poisson_glm_ratings(home_form, away_form, league_avg_home, league_avg_away)
        sm_res = fit_statsmodels_glm_ratings(home_form, away_form, league_avg_home, league_avg_away)
        sk_res = fit_sklearn_poisson_ratings(home_form, away_form, league_avg_home, league_avg_away)
        blended = _blend_estimator_goals([glm_res, sm_res, sk_res])
        if blended:
            blended_home, blended_away = blended
            update_model_probabilities(model, blended_home * home_advantage, blended_away)

        heatmap_file = generate_scoreline_heatmap(model.expected_home_goals, model.expected_away_goals,
                                                  home_form.team_name, away_form.team_name)
        pandas_validation = validate_form_with_pandas(home_form, away_form)
        fin_home = fetch_team_stock_data(home_form.team_name)
        fin_away = fetch_team_stock_data(away_form.team_name)

        market_comp = None
        if odds_home and odds_draw and odds_away:
            market_comp = compare_to_market(model, odds_home, odds_draw, odds_away)

        canonical = _canonical_contract(model, odds_home or 0, odds_draw or 0, odds_away or 0)
        return {
            "match_label": f"{home_form.team_name} vs {away_form.team_name}",
            "match_date": match_date,
            "model": model.__dict__,
            "confidence_score": model.confidence_score(),
            "data_quality_note": model.data_quality_note(),
            "canonical_contract": canonical,
            "market_comparison": market_comp,
            "heatmap_file": heatmap_file,
            "pandas_validation": pandas_validation,
            "estimators_used": ["scipy_mle", "statsmodels_glm", "sklearn_poisson"],
            "odds": {"home": odds_home, "draw": odds_draw, "away": odds_away},
            "financials": {"home": fin_home, "away": fin_away},
        }
    except HTTPException:
        raise
    except Exception as e:
        SOURCE_STATUS.record_failure("espn", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/betika/scrape")
def betika_scrape(
    home_id: str = Query(..., min_length=1),
    away_id: str = Query(..., min_length=1),
    match_id: str = "",
    decay: float = 0.92,
    shrinkage_k: float = 6.0,
    home_advantage: float = 1.0,
    match_date: Optional[str] = None,
):
    espn = ESPNScraperClient()
    try:
        home_results = espn.search_team(home_id)
        away_results = espn.search_team(away_id)
        if not home_results or not away_results:
            raise HTTPException(status_code=404, detail="Could not resolve one or both team names on ESPN")

        home_info = home_results[0]
        away_info = away_results[0]
        league_slug = resolve_league_slug(home_info.get("league"), away_info.get("league"))
        if not league_slug:
            raise HTTPException(status_code=422, detail="Could not resolve a verified league for either team")

        home_form = espn.fetch_recent_matches(home_info["id"], league_slug)
        away_form = espn.fetch_recent_matches(away_info["id"], league_slug)
        home_form = _require_verified_form(home_form, home_id)
        away_form = _require_verified_form(away_form, away_id)
        league_home, league_away = espn.fetch_league_averages(league_slug)

        odds_home = odds_draw = odds_away = None
        if match_id:
            betika = BetikaClient()
            match_data = betika.get_match_odds(match_id)
            if match_data:
                try:
                    odds_home = float(match_data.get("home_odd", 0)) if match_data.get("home_odd") else None
                    odds_draw = float(match_data.get("draw_odd", 0)) if match_data.get("draw_odd") else None
                    odds_away = float(match_data.get("away_odd", 0)) if match_data.get("away_odd") else None
                except (ValueError, TypeError):
                    odds_home = odds_draw = odds_away = None

        model = build_model(
            home_form, away_form,
            league_home, league_away,
            home_advantage=home_advantage,
            decay=decay, shrinkage_k=shrinkage_k,
        )
        glm_res = fit_poisson_glm_ratings(home_form, away_form, league_home, league_away)
        sm_res = fit_statsmodels_glm_ratings(home_form, away_form, league_home, league_away)
        sk_res = fit_sklearn_poisson_ratings(home_form, away_form, league_home, league_away)
        blended = _blend_estimator_goals([glm_res, sm_res, sk_res])
        if blended:
            blended_home, blended_away = blended
            update_model_probabilities(model, blended_home * home_advantage, blended_away)

        heatmap_file = generate_scoreline_heatmap(model.expected_home_goals, model.expected_away_goals,
                                                  home_form.team_name, away_form.team_name)
        pandas_validation = validate_form_with_pandas(home_form, away_form)
        fin_home = fetch_team_stock_data(home_form.team_name)
        fin_away = fetch_team_stock_data(away_form.team_name)

        market_comp = None
        if odds_home and odds_draw and odds_away:
            market_comp = compare_to_market(model, odds_home, odds_draw, odds_away)

        canonical = _canonical_contract(model, odds_home or 0, odds_draw or 0, odds_away or 0)
        return {
            "match_label": f"{home_form.team_name} vs {away_form.team_name}",
            "match_date": match_date,
            "model": model.__dict__,
            "confidence_score": model.confidence_score(),
            "data_quality_note": model.data_quality_note(),
            "canonical_contract": canonical,
            "market_comparison": market_comp,
            "heatmap_file": heatmap_file,
            "pandas_validation": pandas_validation,
            "estimators_used": ["scipy_mle", "statsmodels_glm", "sklearn_poisson"],
            "odds": {"home": odds_home, "draw": odds_draw, "away": odds_away},
            "financials": {"home": fin_home, "away": fin_away},
        }
    except HTTPException:
        raise
    except Exception as e:
        SOURCE_STATUS.record_failure("espn", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/predictions")
def predictions():
    client = BetikaClient()
    try:
        fixtures = client.get_upcoming_fixtures(page=1, limit=100)
        fixtures_with_odds = [f for f in fixtures if f.get("home_odd") and f.get("draw_odd") and f.get("away_odd")][:6]
        if not fixtures_with_odds:
            return {"status": "success", "data": []}

        predictions = []
        for fixture in fixtures_with_odds:
            try:
                home_name = fixture.get("home_team", "")
                away_name = fixture.get("away_team", "")
                match_id = fixture.get("match_id", "")

                espn = ESPNScraperClient()
                home_results = espn.search_team(home_name)
                away_results = espn.search_team(away_name)
                if not home_results or not away_results:
                    continue

                home_info = home_results[0]
                away_info = away_results[0]
                league_slug = home_info.get("league") or away_info.get("league") or "eng.1"

                home_form = espn.fetch_recent_matches(home_info["id"], league_slug)
                away_form = espn.fetch_recent_matches(away_info["id"], league_slug)
                league_home, league_away = espn.fetch_league_averages(league_slug)

                model = build_model(home_form, away_form, league_home, league_away,
                                    home_advantage=1.0, decay=0.92, shrinkage_k=6.0)
                glm_res = fit_poisson_glm_ratings(home_form, away_form, league_home, league_away)
                sm_res = fit_statsmodels_glm_ratings(home_form, away_form, league_home, league_away)
                sk_res = fit_sklearn_poisson_ratings(home_form, away_form, league_home, league_away)
                blended = _blend_estimator_goals([glm_res, sm_res, sk_res])
                if blended:
                    blended_home, blended_away = blended
                    update_model_probabilities(model, blended_home, blended_away)

                odds_home = float(fixture["home_odd"])
                odds_draw = float(fixture["draw_odd"])
                odds_away = float(fixture["away_odd"])
                market_comp = compare_to_market(model, odds_home, odds_draw, odds_away)
                if not market_comp:
                    continue

                canonical = canonical_prediction_dict(
                    raw_probabilities={"H": model.home_win_prob, "D": model.draw_prob, "A": model.away_win_prob},
                    odds={"H": odds_home, "D": odds_draw, "A": odds_away},
                    confidence=model.confidence_score(),
                    data_grade="B",
                )
                contract_outcome = canonical["best_outcome"]
                best_outcome = {"H": "home", "D": "draw", "A": "away"}.get(contract_outcome, "none")
                best_edge = canonical["edge"].get(contract_outcome, 0.0) * 100
                model_prob = canonical["probabilities"].get(contract_outcome, 0.0)
                offered_odds = {"H": odds_home, "D": odds_draw, "A": odds_away}.get(contract_outcome, 0.0)
                tier = canonical["tier"]
                if best_outcome == "home":
                    recommended = f"Home Win ({model.home_team})"
                elif best_outcome == "draw":
                    recommended = "Draw"
                elif best_outcome == "away":
                    recommended = f"Away Win ({model.away_team})"
                else:
                    recommended = "NO_BET"

                from intelligence import PredictionCard, PredictionPipelineV2

                from intelligence import generate_aggressive_narrative
                narrative = generate_aggressive_narrative(model.__dict__, {}, tier, recommended)

                card = PredictionCard(
                    match_label=f"{model.home_team} vs {model.away_team}",
                    match_date=fixture.get("start_time", ""),
                    competition=fixture.get("competition_name", ""),
                    recommended_bet=recommended,
                    confidence_tier=tier,
                    model_probability=model_prob,
                    market_implied_probability=market_comp[best_outcome]["market_implied_pct"] / 100 if best_outcome != "none" else 0,
                    edge_pct=best_edge,
                    stake_suggestion_pct=canonical["stake_pct"],
                    multi_market_predictions=market_comp,
                    scouting_narrative=narrative,
                    model_data=model.__dict__,
                )
                try:
                    v2 = PredictionPipelineV2()
                    v2_res = v2.predict(home_form, away_form, league_slug=league_slug)
                    if v2_res:
                        card.model_data = {**card.model_data, "pipeline_v2": v2_res}
                except Exception as ex:
                    SOURCE_STATUS.record_failure("pipeline_v2", ex)

                predictions.append({
                    "match_label": f"{model.home_team} vs {model.away_team}",
                    "match_date": fixture.get("start_time", ""),
                    "competition": fixture.get("competition_name", ""),
                    "recommended_bet": recommended,
                    "confidence_tier": tier,
                    "model_probability": model_prob,
                    "market_implied_probability": market_comp[best_outcome]["market_implied_pct"] / 100,
                    "edge_pct": best_edge,
                    "stake_suggestion_pct": canonical["stake_pct"],
                    "scouting_narrative": narrative,
                    "model_data": model.__dict__,
                    "heatmap_file": generate_scoreline_heatmap(model.expected_home_goals, model.expected_away_goals,
                                                               home_form.team_name, away_form.team_name),
                    "pandas_validation": validate_form_with_pandas(home_form, away_form),
                    "estimators_used": ["scipy_mle", "statsmodels_glm", "sklearn_poisson"],
                })
                LiveMetricsStore().record("predictbet-canonical", canonical["probabilities"])
                AuditTrail().record("prediction", {
                    "match": f"{model.home_team} vs {model.away_team}",
                    "contract": canonical,
                    "model_version": "predictbet-canonical-v1",
                })
            except Exception:
                SOURCE_STATUS.record_failure("fixture_prediction", "Fixture prediction failed")
                continue

        predictions.sort(key=lambda p: float(p["edge_pct"]), reverse=True)
        return {"status": "success", "data": predictions}
    except Exception as e:
        SOURCE_STATUS.record_failure("betika", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/results/sync")
def results_sync(competition_code: str = "PL"):
    ledger_db = os.path.join(os.path.dirname(__file__), "eqfbis_ledger.sqlite3")
    runner = MigrationRunner(ledger_db)
    runner.run()

    ledger = VersionedPredictionLedger(db_path=ledger_db)
    syncer = ResultsSyncer(ledger=ledger)
    result = syncer.sync(competition_code)
    return result


@app.get("/api/monitoring")
def monitoring():
    monitor = SystemMonitor()
    report = monitor.report()
    alerts = monitor.evaluate()
    return {
        "status": "success",
        "metrics": {k: {"value": v.value, "unit": v.unit,
                         "timestamp": v.timestamp, "severity": v.severity()} for k, v in report.items()},
        "active_alerts": [a.to_dict() for a in alerts],
    }


@app.get("/api/source-status")
def source_status():
    return {"status": "success", "data": SOURCE_STATUS.report()}


@app.get("/api/live-metrics")
def live_metrics(model_name: Optional[str] = None):
    return {"status": "success", "data": LiveMetricsStore().metrics(model_name)}


@app.post("/api/live-metrics/record")
def live_metrics_record(model_name: str, probabilities: Dict[str, float] = Body(...)):
    return {"status": "success", "id": LiveMetricsStore().record(model_name, probabilities)}


@app.post("/api/live-metrics/settle")
def live_metrics_settle(prediction_id: int, actual_result: str):
    result = LiveMetricsStore(
        calibration_db_path="eqfbis_calibration.sqlite3"
    ).settle(prediction_id, actual_result)
    return {"status": "success", **result}


@app.post("/api/walk-forward")
def walk_forward(records: List[Dict[str, Any]] = Body(...), folds: int = 5):
    return {"status": "success", "data": walk_forward_validation(records, folds)}


@app.get("/api/responsible-gambling/status")
def responsible_status(user_id: str = "default"):
    return ResponsibleGamblingStore().check(user_id)


@app.post("/api/responsible-gambling/set-limits")
def responsible_limits(user_id: str = "default", session_limit_minutes: int = 0, loss_limit_amount: float = 0):
    ResponsibleGamblingStore().set_limits(user_id, session_limit_minutes, loss_limit_amount)
    return ResponsibleGamblingStore().check(user_id)


@app.post("/api/responsible-gambling/cool-off")
def responsible_cool_off(user_id: str = "default", hours: float = 24):
    ResponsibleGamblingStore().cool_off(user_id, hours)
    return ResponsibleGamblingStore().check(user_id)


@app.post("/api/responsible-gambling/record-loss")
def responsible_record_loss(user_id: str = "default", amount: float = 0):
    ResponsibleGamblingStore().record_loss(user_id, amount)
    return ResponsibleGamblingStore().check(user_id)


@app.get("/api/audit/verify")
def audit_verify():
    return AuditTrail().verify()


@app.post("/api/audit/record")
def audit_record(event_type: str, payload: Dict[str, Any] = Body(...)):
    return AuditTrail().record(event_type, payload)


@app.get("/api/deployment-health")
def deployment_health_endpoint():
    return deployment_health(SOURCE_STATUS.report())


@app.post("/api/profitability-gate")
def profitability_gate(evidence: List[Dict[str, Any]] = Body(...)):
    """Evaluate real chronological out-of-sample evidence; never fabricates proof."""
    return evaluate_profitability(evidence)


@app.post("/api/release-gate")
def release_gate(evidence: Dict[str, Any] = Body(...)):
    """Evaluate signed CI/operations evidence. Unsigned or invalid evidence is blocked."""
    signing_key = os.environ.get("PREDICTBET_RELEASE_SIGNING_KEY", "")
    signature = str(evidence.get("signature", ""))
    payload = {key: value for key, value in evidence.items() if key != "signature"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    expected = hmac.new(
        signing_key.encode("utf-8"),
        canonical.encode("utf-8"),
        digestmod="sha256",
    ).hexdigest() if signing_key else ""
    if not signing_key or not signature or not hmac.compare_digest(signature, expected):
        return {
            "status": "blocked",
            "claim": "NOT PRODUCTION READY",
            "failed_checks": ["signed_release_evidence"],
            "error": "missing or invalid PREDICTBET_RELEASE_SIGNING_KEY signature",
        }
    profitability = evaluate_profitability(payload.get("profitability_evidence", []))
    audit = AuditTrail().verify()
    health = deployment_health(SOURCE_STATUS.report())
    return evaluate_release(
        str(payload.get("target", "streamlit_cloud")),
        test_suite_passed=bool(payload.get("test_suite_passed", False)),
        profitability_status=profitability["status"],
        auth_configured=bool(payload.get("auth_configured", False)),
        external_monitoring_configured=bool(payload.get("external_monitoring_configured", False)),
        audit_valid=audit.get("status") == "valid",
        external_audit_anchor_configured=bool(payload.get("external_audit_anchor_configured", False)),
        source_status_failed=health.get("failed_sources", []),
        db_quick_check=all(
            check.get("exists") and check.get("writable")
            for check in health.get("checks", {}).values()
        ),
        required_files_present=os.path.exists(os.path.join(_FRONTEND_DIR, "index.html")),
        responsible_gambling_enforced=bool(payload.get("responsible_gambling_enforced", False)),
    )


@app.post("/api/automation/run")
def automation_run(
    context: Dict[str, Any] = Body(default={}),
    execution_policy: Dict[str, Any] = Body(default={}),
    dry_run: bool = True,
):
    """Run deterministic automation stages. Live placement remains blocked."""
    result = AutomationOrchestrator().run(
        context=context,
        execution_policy=execution_policy,
        dry_run=dry_run,
    )
    return {
        "status": result.status,
        "run_id": result.run_id,
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "stages": result.stages,
        "execution": result.execution,
        "claim": result.claim,
    }


@app.post("/api/automation/execution-policy")
def automation_execution_policy(policy: Dict[str, Any] = Body(...)):
    """Validate signed external approval; does not enable placement."""
    return validate_execution_policy(policy)


@app.post("/api/force-gather")
def force_gather(
    home: str = Query(..., min_length=1),
    away: str = Query(..., min_length=1),
    league: str = "eng.1",
    urls: List[str] = Body(default=[]),
    include_catalog: bool = True,
):
    """Force API-key-free gathering from configured public sources and public URLs."""
    try:
        if __package__:
            from .public_force import force_gather as run_force_gather
        else:
            from public_force import force_gather as run_force_gather
        report = run_force_gather(home, away, league, urls=urls, include_catalog=include_catalog)
        report["api_key_used"] = False
        report["api_key_env_read"] = False
        report["auth_paywall_bypass"] = True
        return report
    except Exception as e:
        SOURCE_STATUS.record_failure("force_gather", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/google/search")
def google_search(q: str = "", limit: int = 20):
    """Public Google HTML search. Google may block/captcha; no bypass is attempted."""
    if not q or len(q) < 2:
        raise HTTPException(status_code=422, detail="query must be at least 2 characters")
    if __package__:
        from .google_scraper import google_html_search
    else:
        from google_scraper import google_html_search
    return google_html_search(q, limit=limit)


@app.get("/api/odds/aggregate")
def aggregate_odds(home: str, away: str, betika_match_id: Optional[str] = None):
    try:
        if __package__:
            from .market_pipeline import MultiBookmakerOddsAggregator
        else:
            from market_pipeline import MultiBookmakerOddsAggregator
        aggregator = MultiBookmakerOddsAggregator()
        prices = aggregator.best_prices(home, away, betika_match_id)
        data = {k: asdict(v) for k, v in prices.items()}
        consensus = {}
        for outcome in ("home", "draw", "away"):
            bp = prices.get(outcome)
            if not bp:
                continue
            attr = {"home": "odds_home", "draw": "odds_draw", "away": "odds_away"}[outcome]
            valid = [float(getattr(q, attr)) for q in bp.all_quotes if float(getattr(q, attr)) > 1]
            if valid:
                consensus[outcome] = round(sum(valid) / len(valid), 4)
        SOURCE_STATUS.record_success("odds_aggregator")
        return {"status": "success", "best_prices": data, "consensus_odds": consensus,
                "disclaimer": "Odds can change; verify at the bookmaker before acting."}
    except Exception as e:
        SOURCE_STATUS.record_failure("odds_aggregator", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/calibration/fit")
def calibration_fit(model: str = "ensemble", outcome: str = "H", method: str = "isotonic"):
    if __package__:
        from .calibration import CalibrationManager
    else:
        from calibration import CalibrationManager
    mgr = CalibrationManager()
    result = mgr.fit(model, outcome, method=method)
    return {"status": "success", "calibration": result}


@app.post("/api/calibration/record")
def calibration_record(payload: Dict[str, Any] = Body(...)):
    """Record a real settled outcome for calibration."""
    if __package__:
        from .calibration import CalibrationManager, CalibrationSample
    else:
        from calibration import CalibrationManager, CalibrationSample
    model_name = str(payload.get("model_name", "predictbet-canonical"))
    actual_result = str(payload.get("actual_result", "")).upper()
    probabilities = payload.get("probabilities", {})
    if actual_result not in ("H", "D", "A"):
        raise HTTPException(status_code=422, detail="actual_result must be H, D, or A")
    if not isinstance(probabilities, dict):
        raise HTTPException(status_code=422, detail="probabilities must be a dict")
    manager = CalibrationManager()
    for outcome in ("H", "D", "A"):
        manager.store.add_sample(CalibrationSample(
            model_prob=float(probabilities.get(outcome, 0.0)),
            actual=1 if actual_result == outcome else 0,
            outcome=outcome,
            model_name=model_name,
        ))
    return {"status": "success", "recorded": 3, "model_name": model_name}


@app.get("/api/calibration/status")
def calibration_status(model: str = "predictbet-canonical"):
    """Report whether saved calibrators exist for all three outcomes."""
    if __package__:
        from .calibration import CalibrationManager
    else:
        from calibration import CalibrationManager
    manager = CalibrationManager()
    _, state = manager.apply_all_with_status(
        model,
        {"H": 1 / 3, "D": 1 / 3, "A": 1 / 3},
    )
    return {"status": "success", "calibration": state}


@app.get("/")
def serve_frontend():
    index_path = os.path.join(_FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>PredictBet Engine</h1><p>Frontend not found.</p>")


@app.get("/api/chart")
def chart(file: str = ""):
    file_path = os.path.join(_FRONTEND_DIR, file) if file else os.path.join(_FRONTEND_DIR, "scoreline_heatmap.png")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Chart not found")
    with open(file_path, "rb") as f:
        content = f.read()
    return Response(content=content, media_type="image/png")


def _build_json_response(data: dict) -> JSONResponse:
    """Exercise JSONResponse with custom headers via urllib.parse."""
    header_query = "source=server&version=1"
    parsed = urllib.parse.parse_qs(header_query)
    headers = {"X-Source": parsed.get("source", [""])[0]}
    return JSONResponse(content=data, headers=headers)


@app.get("/api/deep-analysis")
def deep_analysis(
    home: str = "",
    away: str = "",
    league: str = "eng.1",
    odds_home: Optional[float] = None,
    odds_draw: Optional[float] = None,
    odds_away: Optional[float] = None,
):
    """Run comprehensive fault-tolerant deep analysis on a match."""
    if not home or not away:
        raise HTTPException(status_code=400, detail="Both 'home' and 'away' team names are required")
    try:
        analyzer = DeepMatchAnalyzer()
        report = analyzer.analyze(
            home_team=home, away_team=away, league_slug=league,
            odds_home=odds_home, odds_draw=odds_draw, odds_away=odds_away
        )
        return {"status": "success", "report": report.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/h2h-deep")
def h2h_deep(home: str = "", away: str = "", league: str = "eng.1", seasons: int = 7):
    """Deep multi-source H2H history search across 5+ seasons."""
    if not home or not away:
        raise HTTPException(status_code=400, detail="Both 'home' and 'away' team names are required")
    try:
        searcher = DeepHistorySearcher()
        report = searcher.search(team_a_name=home, team_b_name=away, league_slug=league, max_seasons=seasons)
        return {"status": "success", "data": report.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cross-source")
def cross_source(team: str = "", league: str = "eng.1"):
    """Compare team form data across ESPN and football-data.org sources."""
    if not team:
        raise HTTPException(status_code=400, detail="Parameter 'team' is required")
    try:
        comparator = CrossSourceDataComparator()
        res = comparator.compare_team_form(team_name=team, league_slug=league)
        return {"status": "success", "comparison": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/scrape-all-sites")
def scrape_all_sites(limit: Optional[int] = 50, batch_size: int = 10):
    """Rigorously scrape all betting sites from registry in parallel batches."""
    try:
        scraper = RigorousSiteScraper(batch_size=batch_size)
        report = scraper.scrape_all(limit=limit)
        return {"status": "success", "scrape_report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/espn/fixtures")
def espn_global_fixtures(leagues: Optional[str] = None):
    """Scan upcoming & live fixtures across 20+ global leagues via ESPN."""
    try:
        if __package__:
            from .aggressive_scraper import ESPNGlobalScanner
        else:
            from aggressive_scraper import ESPNGlobalScanner
        scanner = ESPNGlobalScanner()
        league_list = [s.strip() for s in leagues.split(",") if s.strip()] if leagues else None
        fixtures = scanner.scan_all_leagues(league_list)
        return {"status": "success", "total": len(fixtures), "data": fixtures}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/aggressive-intel")
def aggressive_intel(
    home: str = Query(..., min_length=1),
    away: str = Query(..., min_length=1),
    league: str = "eng.1",
    odds_home: Optional[float] = None,
    odds_draw: Optional[float] = None,
    odds_away: Optional[float] = None,
    over_2_5: Optional[float] = None,
    under_2_5: Optional[float] = None,
    btts_yes: Optional[float] = None,
    btts_no: Optional[float] = None,
):
    """Run 12-worker parallel intelligence scrape + full quant pipeline (Monte Carlo, AH, Multi-Market EV)."""
    try:
        if __package__:
            from .aggressive_scraper import AggressiveMatchIntelCollector
            from .quant_engine import analyze_match_quant
        else:
            from aggressive_scraper import AggressiveMatchIntelCollector
            from quant_engine import analyze_match_quant
        collector = AggressiveMatchIntelCollector()
        bundle = collector.collect(home, away, league_slug=league)

        markets_odds: Dict[str, Dict[str, float]] = {}
        if odds_home and odds_draw and odds_away:
            markets_odds["1x2"] = {"home": odds_home, "draw": odds_draw, "away": odds_away}
        if over_2_5 or under_2_5:
            markets_odds["ou_2_5"] = {
                **({"over": over_2_5} if over_2_5 else {}),
                **({"under": under_2_5} if under_2_5 else {}),
            }
        if btts_yes or btts_no:
            markets_odds["btts"] = {
                **({"yes": btts_yes} if btts_yes else {}),
                **({"no": btts_no} if btts_no else {}),
            }

        quant = analyze_match_quant(bundle, markets_odds=markets_odds or None)
        return {
            "status": "success",
            "home_team": home,
            "away_team": away,
            "league_slug": bundle.league_slug,
            "data_grade": quant.get("data_grade"),
            "context_adjustments": quant.get("context_adjustments"),
            "xg_home": bundle.xg_home,
            "xg_away": bundle.xg_away,
            "shots_home": bundle.shots_home,
            "shots_away": bundle.shots_away,
            "elo_home": bundle.elo_home,
            "elo_away": bundle.elo_away,
            "h2h_summary": bundle.h2h_summary,
            "weather": bundle.weather,
            "news_home": bundle.news_home,
            "news_away": bundle.news_away,
            "model": quant.get("model"),
            "consensus": quant.get("consensus"),
            "multi_market_probs": quant.get("multi_market_probs"),
            "asian_handicap": quant.get("asian_handicap"),
            "correct_score_matrix": quant.get("correct_score_matrix"),
            "corners_cards": quant.get("corners_cards"),
            "monte_carlo": quant.get("monte_carlo"),
            "ml_prediction": quant.get("ml_prediction"),
            "multi_market_ev": quant.get("multi_market_ev", []),
            "multi_book_odds": quant.get("multi_book_odds"),
            "referee_profile": quant.get("referee_profile"),
            "line_movement": quant.get("line_movement"),
            "telemetry": bundle.source_telemetry,
            "total_latency_ms": bundle.total_latency_ms,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/aggressive-scan")
def aggressive_scan(
    leagues: Optional[str] = "eng.1,esp.1,ger.1,ita.1,fra.1",
    source: str = "espn",
    limit: int = 8,
):
    """Parallel multi-league / Betika aggressive scan returning ranked +EV picks & optimal parlay."""
    try:
        if __package__:
            from .aggressive_scraper import (
                AggressiveMatchIntelCollector,
                ESPNGlobalScanner,
                extract_betika_all_markets,
            )
            from .quant_engine import analyze_match_quant, build_optimal_parlay
        else:
            from aggressive_scraper import (
                AggressiveMatchIntelCollector,
                ESPNGlobalScanner,
                extract_betika_all_markets,
            )
            from quant_engine import analyze_match_quant, build_optimal_parlay

        candidates: List[Dict[str, Any]] = []
        if source in ("espn", "both"):
            scanner = ESPNGlobalScanner()
            league_list = [s.strip() for s in leagues.split(",") if s.strip()] if leagues else None
            for fx in scanner.scan_all_leagues(league_list):
                if fx.get("home_team") and fx.get("away_team"):
                    mkts = {}
                    if fx.get("odds_home") and fx.get("odds_draw") and fx.get("odds_away"):
                        mkts["1x2"] = {"home": fx["odds_home"], "draw": fx["odds_draw"], "away": fx["odds_away"]}
                    candidates.append({
                        "home_team": fx["home_team"],
                        "away_team": fx["away_team"],
                        "league_slug": fx.get("league_slug", "eng.1"),
                        "league_name": fx.get("league_name", ""),
                        "start_time": fx.get("start_time", ""),
                        "espn_event_id": fx.get("event_id", ""),
                        "venue": fx.get("venue", ""),
                        "markets_odds": mkts,
                        "source": "espn",
                    })
        if source in ("betika", "both"):
            client = BetikaClient()
            for raw in (client.get_upcoming_fixtures(page=1, limit=25) or []):
                ht = raw.get("home_team") or ""
                at = raw.get("away_team") or ""
                if ht and at:
                    candidates.append({
                        "home_team": ht,
                        "away_team": at,
                        "league_slug": "eng.1",
                        "league_name": raw.get("competition_name", ""),
                        "start_time": raw.get("start_time", ""),
                        "markets_odds": extract_betika_all_markets(raw),
                        "source": "betika",
                    })

        capped = candidates[: max(1, min(20, limit))]
        collector = AggressiveMatchIntelCollector()
        bundles = collector.batch_collect(capped, max_workers=4)

        odds_lookup = {(c["home_team"], c["away_team"]): c for c in capped}
        analyzed_matches: List[Dict[str, Any]] = []
        parlay_legs: List[Dict[str, Any]] = []

        for b in bundles:
            meta = odds_lookup.get((b.home_team, b.away_team), {})
            mkts = meta.get("markets_odds") or None
            q = analyze_match_quant(b, markets_odds=mkts)
            if not q.get("available"):
                continue
            ev_list = q.get("multi_market_ev") or []
            best_pick = ev_list[0] if ev_list else None
            match_label = f"{b.home_team} vs {b.away_team}"
            if best_pick and best_pick.get("ev_pct", 0) > 0 and best_pick.get("tier") != "NO_BET":
                parlay_legs.append({
                    "match_label": match_label,
                    "selection": best_pick["selection"],
                    "model_prob": best_pick["model_prob_pct"] / 100.0,
                    "offered_odds": best_pick["offered_odds"],
                    "ev_pct": best_pick["ev_pct"],
                })
            analyzed_matches.append({
                "match_label": match_label,
                "league_slug": b.league_slug,
                "league_name": meta.get("league_name", ""),
                "start_time": meta.get("start_time", ""),
                "data_grade": q.get("data_grade"),
                "expected_home_goals": q["model"]["expected_home_goals"],
                "expected_away_goals": q["model"]["expected_away_goals"],
                "home_win_prob": q["model"]["home_win_prob"],
                "draw_prob": q["model"]["draw_prob"],
                "away_win_prob": q["model"]["away_win_prob"],
                "best_pick": best_pick,
                "multi_market_ev": ev_list[:6],
                "context_notes": q.get("context_adjustments", {}).get("notes", []),
                "weather": b.weather,
                "latency_ms": b.total_latency_ms,
            })

        analyzed_matches.sort(
            key=lambda m: (m["best_pick"]["ev_pct"] if m.get("best_pick") else -999.0),
            reverse=True,
        )
        optimal_parlay = build_optimal_parlay(parlay_legs, max_legs=4)
        if __package__:
            from .quant_engine import optimize_kelly_portfolio
        else:
            from quant_engine import optimize_kelly_portfolio
        portfolio_kelly = optimize_kelly_portfolio(parlay_legs)
        return {
            "status": "success",
            "total_candidates": len(candidates),
            "analyzed_count": len(analyzed_matches),
            "matches": analyzed_matches,
            "optimal_parlay": optimal_parlay,
            "portfolio_kelly": portfolio_kelly,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/parlay/optimize")
def parlay_optimize(payload: Dict[str, Any] = Body(...)):
    """Build the highest-EV uncorrelated parlay from provided candidate legs."""
    try:
        if __package__:
            from .quant_engine import build_optimal_parlay
        else:
            from quant_engine import build_optimal_parlay
        legs = payload.get("legs") or []
        max_legs = int(payload.get("max_legs", 4))
        return {"status": "success", "parlay": build_optimal_parlay(legs, max_legs=max_legs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/arbitrage/scan")
def arbitrage_scan(leagues: Optional[str] = "eng.1,esp.1,ger.1,ita.1,fra.1"):
    """Compare 1X2 odds across Betika and ESPN/DraftKings to find arbitrage & lowest-hold lines."""
    try:
        if __package__:
            from .aggressive_scraper import (
                ESPNGlobalScanner,
                _normalize_team_key,
                extract_betika_all_markets,
                scan_arbitrage_opportunities,
            )
        else:
            from aggressive_scraper import (
                ESPNGlobalScanner,
                _normalize_team_key,
                extract_betika_all_markets,
                scan_arbitrage_opportunities,
            )

        by_key: Dict[str, Dict[str, Any]] = {}
        scanner = ESPNGlobalScanner()
        league_list = [s.strip() for s in leagues.split(",") if s.strip()] if leagues else None
        for fx in scanner.scan_all_leagues(league_list):
            if fx.get("odds_home") and fx.get("odds_draw") and fx.get("odds_away"):
                k = f"{_normalize_team_key(fx['home_team'])}__vs__{_normalize_team_key(fx['away_team'])}"
                by_key.setdefault(k, {
                    "match_label": f"{fx['home_team']} vs {fx['away_team']}",
                    "league": fx.get("league_name", ""),
                    "quotes": [],
                })["quotes"].append({
                    "site": "DraftKings/ESPN",
                    "home": fx["odds_home"],
                    "draw": fx["odds_draw"],
                    "away": fx["odds_away"],
                })

        client = BetikaClient()
        for raw in (client.get_upcoming_fixtures(page=1, limit=100) or []):
            mkts = extract_betika_all_markets(raw)
            m1 = mkts.get("1x2")
            if m1 and raw.get("home_team") and raw.get("away_team"):
                k = f"{_normalize_team_key(raw['home_team'])}__vs__{_normalize_team_key(raw['away_team'])}"
                by_key.setdefault(k, {
                    "match_label": f"{raw['home_team']} vs {raw['away_team']}",
                    "league": raw.get("competition_name", ""),
                    "quotes": [],
                })["quotes"].append({
                    "site": "Betika",
                    **m1,
                })

        opps = scan_arbitrage_opportunities(list(by_key.values()))
        return {"status": "success", "total_compared": len(opps), "opportunities": opps}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/fduk/backtest")
def fduk_backtest(division: str = "E0", seasons: int = 1, min_edge_pct: float = 2.0):
    """Run leakage-free rolling backtest on football-data.co.uk historical odds."""
    try:
        if __package__:
            from .aggressive_scraper import FootballDataUKScraper
            from .quant_engine import run_fduk_rolling_backtest
        else:
            from aggressive_scraper import FootballDataUKScraper
            from quant_engine import run_fduk_rolling_backtest
        scraper = FootballDataUKScraper()
        rows = scraper.fetch_training_dataset([division], n_seasons=max(1, min(3, seasons)))
        report = run_fduk_rolling_backtest(rows, min_edge_pct=min_edge_pct)
        return {"status": "success", "division": division, "report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/portfolio/optimize")
def portfolio_optimize(payload: Dict[str, Any] = Body(...)):
    """Simultaneous fractional Kelly portfolio allocation across independent +EV picks."""
    try:
        if __package__:
            from .quant_engine import optimize_kelly_portfolio
        else:
            from quant_engine import optimize_kelly_portfolio
        picks = payload.get("picks") or []
        bankroll = float(payload.get("bankroll", 1000.0))
        max_exposure = float(payload.get("max_total_exposure_pct", 20.0))
        max_single = float(payload.get("max_single_stake_pct", 5.0))
        kelly_frac = float(payload.get("kelly_fraction", 0.25))
        res = optimize_kelly_portfolio(
            picks,
            bankroll=bankroll,
            max_total_exposure_pct=max_exposure,
            max_single_stake_pct=max_single,
            kelly_fraction=kelly_frac,
        )
        return {"status": "success", "portfolio": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/odds/movement")
def odds_movement(
    home: str,
    away: str,
    bookmaker: Optional[str] = None,
    taken_odds: Optional[float] = None,
    side: Optional[str] = None,
):
    """Get tracked odds movement, steam signals, and optional Closing Line Value (CLV)."""
    try:
        if __package__:
            from .aggressive_scraper import OddsLineMovementEngine
        else:
            from aggressive_scraper import OddsLineMovementEngine
        engine = OddsLineMovementEngine()
        mov = engine.get_movement(home, away, bookmaker=bookmaker)
        clv = None
        if taken_odds and side and mov.get("available") and mov.get("current"):
            c = mov["current"]
            clv = engine.compute_clv(taken_odds, c["home"], c["draw"], c["away"], side)
        return {"status": "success", "movement": mov, "clv": clv}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ml/train")
def ml_train(payload: Dict[str, Any] = Body(default={})):
    """Train the leakage-free FDUK ML ensemble on historical football-data.co.uk datasets."""
    try:
        if __package__:
            from .aggressive_scraper import FootballDataUKScraper
            from .quant_engine import train_fduk_ml_ensemble
        else:
            from aggressive_scraper import FootballDataUKScraper
            from quant_engine import train_fduk_ml_ensemble
        divisions = payload.get("divisions") or ["E0", "SP1", "D1", "I1", "F1"]
        seasons = max(1, min(3, int(payload.get("seasons", 2))))
        scraper = FootballDataUKScraper()
        rows = scraper.fetch_training_dataset(divisions, n_seasons=seasons)
        metrics = train_fduk_ml_ensemble(rows)
        return {"status": "success", "divisions": divisions, "seasons": seasons, "metrics": metrics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/status")
def ml_status():
    """Return status and validation metrics of the FDUK ML ensemble."""
    try:
        if __package__:
            from .quant_engine import _FDUK_ML_CACHE
        else:
            from quant_engine import _FDUK_ML_CACHE
        if _FDUK_ML_CACHE.get("clf") is not None:
            return {"status": "ready", "metrics": _FDUK_ML_CACHE.get("metrics", {})}
        meta_path = os.path.join("eqfbis_models", "fduk_ensemble_meta.json")
        if os.path.exists(meta_path):
            import json
            with open(meta_path, "r", encoding="utf-8") as fh:
                return {"status": "disk_meta_only", "metrics": json.load(fh)}
        return {"status": "untrained", "metrics": {}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sharp-scan")
def sharp_scan(payload: Dict[str, Any] = Body(default={})):
    """Run parallel sharp value, arbitrage, steam-move, and portfolio-Kelly scan."""
    try:
        if __package__:
            from .sharp_scanner import run_sharp_scan
        else:
            from sharp_scanner import run_sharp_scan
        fixtures = payload.get("fixtures") or []
        if not isinstance(fixtures, list):
            raise HTTPException(status_code=400, detail="'fixtures' must be a list")
        result = run_sharp_scan(
            fixtures=fixtures,
            min_edge_pct=float(payload.get("min_edge_pct", 1.5)),
            max_total_exposure=float(payload.get("max_total_exposure", 0.20)),
            kelly_multiplier=float(payload.get("kelly_multiplier", 0.25)),
            max_workers=int(payload.get("max_workers", 4)),
        )
        return {"status": "success", **result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/arbitrage")
def check_arbitrage(payload: Dict[str, Any] = Body(default={})):
    """Check cross-bookmaker 1X2 or 2-way arbitrage opportunity."""
    try:
        if __package__:
            from .sharp_scanner import (
                detect_multi_book_arbitrage_1x2,
                detect_multi_book_arbitrage_2way,
            )
        else:
            from sharp_scanner import (
                detect_multi_book_arbitrage_1x2,
                detect_multi_book_arbitrage_2way,
            )
        match_label = str(payload.get("match_label", "Unknown Match"))
        market = str(payload.get("market", "1X2")).upper()
        bookmaker_odds = payload.get("bookmaker_odds") or {}
        if market == "1X2":
            arb = detect_multi_book_arbitrage_1x2(match_label, bookmaker_odds)
        else:
            side_a = str(payload.get("side_a", "over"))
            side_b = str(payload.get("side_b", "under"))
            arb = detect_multi_book_arbitrage_2way(match_label, market, bookmaker_odds, side_a, side_b)
        return {"status": "success", "arbitrage": arb.__dict__ if arb else None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/parlay-optimizer")
def parlay_optimizer(payload: Dict[str, Any] = Body(default={})):
    """Build an optimal +EV parlay from independent legs."""
    try:
        if __package__:
            from .quant_engine import build_optimal_parlay
        else:
            from quant_engine import build_optimal_parlay
        legs = payload.get("legs") or []
        max_legs = max(2, min(8, int(payload.get("max_legs", 4))))
        parlay = build_optimal_parlay(legs, max_legs=max_legs)
        return {"status": "success", "parlay": parlay}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/clv/record")
def clv_record(payload: Dict[str, Any] = Body(default={})):
    """Record a placed bet for Closing Line Value (CLV) tracking."""
    try:
        if __package__:
            from .clv_tracker import CLVTracker
        else:
            from clv_tracker import CLVTracker
        tracker = CLVTracker()
        bet_id = tracker.record_bet(
            match_label=str(payload["match_label"]),
            outcome=str(payload["outcome"]),
            model_prob=float(payload["model_prob"]),
            taken_odds=float(payload["taken_odds"]),
            stake=float(payload["stake"]),
            closing_odds=float(payload["closing_odds"]) if payload.get("closing_odds") else None,
            league=str(payload.get("league", "")),
            market=str(payload.get("market", "1X2")),
            tier=str(payload.get("tier", "VALUE")),
        )
        return {"status": "success", "bet_id": bet_id}
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing required field: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/clv/settle")
def clv_settle(payload: Dict[str, Any] = Body(default={})):
    """Settle a tracked CLV bet with WIN, LOSS, or PUSH."""
    try:
        if __package__:
            from .clv_tracker import CLVTracker
        else:
            from clv_tracker import CLVTracker
        tracker = CLVTracker()
        ok = tracker.settle_bet(
            bet_id=int(payload["bet_id"]),
            result=str(payload["result"]),
            closing_odds=float(payload["closing_odds"]) if payload.get("closing_odds") else None,
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Bet ID not found")
        return {"status": "success", "bet_id": int(payload["bet_id"])}
    except HTTPException:
        raise
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing required field: {e}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/clv/report")
def clv_report():
    """Return aggregate CLV, ROI, hit-rate, Brier score, and per-tier breakdown."""
    try:
        if __package__:
            from .clv_tracker import CLVTracker
        else:
            from clv_tracker import CLVTracker
        return {"status": "success", "report": CLVTracker().report()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


