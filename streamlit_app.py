"""
PredictBet AI — Institutional-Grade Football Betting Intelligence Engine
======================================================================
Bloomberg Terminal meets Opta meets Football Manager analytics.

Fully automated workflow:
1. Fixture ingestion (Betika + football-data.org)
2. Team form, xG, ELO, H2H, squad value
3. Model ensemble (Poisson GLM + Bayesian + ELO + ML)
4. Multi-bookmaker odds + de-vigging
5. EV, Kelly, risk scoring, confidence grading
6. Professional report generation
7. Auto-refresh + rankings

Rules:
- Never fabricate data — reduce confidence when unavailable
- Recommend bets only when positive EV exists
- Conservative bankroll management (fractional Kelly)
- Insufficient evidence → NO BET
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

import streamlit as st
try:
    from streamlit_option_menu import option_menu
except ImportError:
    option_menu = None

_BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

# ---------------------------------------------------------------------------
# Backend imports
# ---------------------------------------------------------------------------
from backend.deep_scraper import (
    BetikaClient,
    ESPNScraperClient,
    FootballDataClient,
    WikipediaTeamScraper,
    HeadToHeadFetcher,
    FormMomentumCalculator,
    MultiMarketPredictor,
    EloRatingScraper,
    TeamForm,
    build_model,
    compare_to_market,
    devig_1x2,
    devig_shin_1x2,
    dixon_coles_tau,
    poisson_pmf,
    betting_site_registry,
    fetch_team_stock_data,
    DeepMatchAnalyzer,
    DeepHistorySearcher,
    CrossSourceDataComparator,
    RigorousSiteScraper,
    FaultTolerantScrapingOrchestrator,
    H2HDeepReport,
    MatchAnalysisReport,
)
from backend.analytics import (
    fit_poisson_glm_ratings,
    fit_statsmodels_glm_ratings,
    fit_sklearn_poisson_ratings,
    _blend_estimator_goals,
    update_model_probabilities,
    generate_scoreline_heatmap,
    kelly_simultaneous_scale,
    simulate_bankroll_paths,
)
from backend.intelligence import (
    ConfidenceTier,
    AggressiveStakeEngine,
    generate_aggressive_narrative,
    generate_scouting_narrative,
    suggest_stake,
    build_ensemble,
    PredictionCard,
    PredictionPipelineV2,
    MLEnhancedEnsemble,
    PredictionLedger,
)
from backend.contracts import canonical_stake, canonical_prediction_dict
from backend.performance import GAME_ANALYSIS_CACHE
from backend.source_status import SOURCE_STATUS
from backend.aiBetModel.integration import (
    build_market_assessments,
    build_stake_recommendations,
    build_data_quality_checklist,
    build_comparison_from_model,
    render_match_report,
)
from backend.aiBetModel.quality import EvidenceChecklist, grade_data_quality
from backend.aiBetModel.market import expected_value, devig_proportional, devig_shin, implied_probability, classify_efficiency
from backend.aiBetModel.models import monte_carlo_simulation
from backend.aggressive_scraper import (
    AggressiveMatchIntelCollector,
    ESPNGlobalScanner,
    FootballDataUKScraper,
    GLOBAL_ESPN_LEAGUES,
    FOOTBALL_DATA_UK_DIVISIONS,
    extract_betika_all_markets,
    detect_arbitrage_1x2,
)
from backend.quant_engine import (
    compute_context_adjustments,
    evaluate_all_markets,
    build_optimal_parlay,
    run_fduk_rolling_backtest,
)
from backend.pdf_report import build_dashboard_pdf, build_pdf

# ---------------------------------------------------------------------------
# Theme system
# ---------------------------------------------------------------------------
THEME_KEY = "app_theme"

def _get_theme() -> str:
    return st.session_state.get(THEME_KEY, "dark")

def _toggle_theme():
    current = _get_theme()
    st.session_state[THEME_KEY] = "light" if current == "dark" else "dark"

def _inject_theme_css():
    theme = _get_theme()
    if theme == "dark":
        bg = "#0F131C"
        panel = "#1A202C"
        border = "#2D3748"
        text = "#E8EBF0"
        text_dim = "#A0AEC0"
        accent = "#00E5FF"
        accent2 = "#7C3AED"
        pos = "#22C55E"
        neg = "#EF4444"
        warn = "#F59E0B"
    else:
        bg = "#F8FAFC"
        panel = "#FFFFFF"
        border = "#E2E8F0"
        text = "#1E293B"
        text_dim = "#64748B"
        accent = "#0891B2"
        accent2 = "#7C3AED"
        pos = "#16A34A"
        neg = "#DC2626"
        warn = "#D97706"

    st.markdown(f"""
    <style>
    :root {{
        --bg: {bg};
        --panel: {panel};
        --border: {border};
        --text: {text};
        --text-dim: {text_dim};
        --accent: {accent};
        --accent2: {accent2};
        --pos: {pos};
        --neg: {neg};
        --warn: {warn};
    }}
    .stApp {{
        background-color: var(--bg);
        color: var(--text);
    }}
    .main-header {{
        font-size: 2.0rem;
        font-weight: 800;
        color: var(--accent);
        margin-bottom: 0rem;
        letter-spacing: -0.02em;
    }}
    .sub-header {{
        font-size: 1.0rem;
        color: var(--text-dim);
        margin-bottom: 1.5rem;
    }}
    .card {{
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem;
    }}
    .tier-LOCK {{
        background: var(--neg);
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
    }}
    .tier-STRONG {{
        background: var(--warn);
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
    }}
    .tier-VALUE {{
        background: var(--pos);
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
    }}
    .tier-LEAN {{
        background: var(--accent2);
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
    }}
    .tier-NO_BET {{
        background: var(--border);
        color: var(--text-dim);
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
    }}
    .section-divider {{
        border: 0;
        height: 2px;
        background: var(--border);
        margin: 1.5rem 0;
    }}
    .metric-positive {{
        color: var(--pos);
        font-weight: 700;
    }}
    .metric-negative {{
        color: var(--neg);
        font-weight: 700;
    }}
    .stButton>button {{
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }}
    .stSelectbox>div>div {{
        border-radius: 8px;
    }}
    </style>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOP_LEAGUES = [
    "Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1",
    "Champions League", "Europa League", "Kenyan Premier League",
    "Nigerian Professional Football League", "South African Premier Division",
    "CAF Champions League", "FIFA World Cup Qualifiers", "MLS", "Brasileirão",
    "Argentine Primera División", "J1 League", "A-League", "Indian Super League",
]

REFRESH_OPTIONS = {
    "Off": 0,
    "Every 5 min": 300,
    "Every 10 min": 600,
    "Every 30 min": 1800,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_start_time(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


def _day_label(dt: Optional[datetime], now: datetime) -> str:
    if dt is None:
        return "Unknown"
    local = dt.astimezone(now.tzinfo) if dt.tzinfo else dt
    local_now = now.astimezone(now.tzinfo) if now.tzinfo else now
    diff = (local.date() - local_now.date()).days
    if diff == 0:
        return "Today"
    if diff == 1:
        return "Tomorrow"
    if diff == 2:
        return "In 2 Days"
    if 3 <= diff < 7:
        return f"In {diff} Days"
    return local.strftime("%a, %d %b")


def _tier_for_edge(edge_pct: float, confidence: int = 50, data_grade: str = "B") -> str:
    if data_grade.upper() in ("D", "F"):
        return "NO_BET"
    if edge_pct > 15 and confidence >= 60 and data_grade.upper() == "A":
        return "LOCK"
    if edge_pct > 8 and confidence >= 50 and data_grade.upper() in ("A", "B"):
        return "STRONG"
    if edge_pct > 3 and confidence >= 35:
        return "VALUE"
    if edge_pct > 0:
        return "LEAN"
    return "NO_BET"


def _outcome_odds(row: dict) -> float:
    best_outcome = str(row.get("best_outcome", "none")).lower()
    if best_outcome == "home":
        return _safe_float(row.get("home_odd") or row.get("offered_odds"))
    if best_outcome == "draw":
        return _safe_float(row.get("draw_odd") or row.get("offered_odds"))
    if best_outcome == "away":
        return _safe_float(row.get("away_odd") or row.get("offered_odds"))
    return _safe_float(row.get("offered_odds"))


def _outcome_prob(row: dict) -> float:
    best_outcome = str(row.get("best_outcome", "none")).lower()
    if best_outcome == "home":
        return _safe_float(row.get("home_win_prob"))
    if best_outcome == "draw":
        return _safe_float(row.get("draw_prob"))
    if best_outcome == "away":
        return _safe_float(row.get("away_win_prob"))
    return _safe_float(row.get("model_prob_best"))


def _upsert_predictions(new_recs: list[dict]):
    """Insert or update predictions in session state deduplicated by fixture identity."""
    existing = st.session_state.predictions
    index_map = {}
    for idx, rec in enumerate(existing):
        key = (
            str(rec.get("home_team", "")).strip().lower(),
            str(rec.get("away_team", "")).strip().lower(),
            str(rec.get("start_time", "")).strip(),
        )
        index_map[key] = idx
    for rec in new_recs:
        key = (
            str(rec.get("home_team", "")).strip().lower(),
            str(rec.get("away_team", "")).strip().lower(),
            str(rec.get("start_time", "")).strip(),
        )
        if key in index_map:
            existing[index_map[key]] = rec
        else:
            index_map[key] = len(existing)
            existing.append(rec)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


_TIER_ORDER = {"LOCK": 0, "STRONG": 1, "VALUE": 2, "LEAN": 3, "NO_BET": 4}


def _sorted_predictions() -> list[dict]:
    def sort_key(p: dict) -> tuple[int, float, float]:
        tier_rank = _TIER_ORDER.get(str(p.get("confidence_tier", "NO_BET")).upper(), 99)
        confidence = float(p.get("confidence_score", 0) or 0)
        edge = float(p.get("edge_pct", 0) or 0)
        return (tier_rank, -confidence, -edge)

    return sorted(st.session_state.predictions, key=sort_key)


def _init_session():
    if "predictions" not in st.session_state:
        st.session_state.predictions = []
    if "scan_running" not in st.session_state:
        st.session_state.scan_running = False
    if "last_refresh" not in st.session_state:
        st.session_state.last_refresh = time.time()
    if "refresh_interval" not in st.session_state:
        st.session_state.refresh_interval = 0
    if "league_filter" not in st.session_state:
        st.session_state.league_filter = []
    if "day_filter" not in st.session_state:
        st.session_state.day_filter = "All Days"
    if "highlight_filter" not in st.session_state:
        st.session_state.highlight_filter = "All"
    if "selected_match_label" not in st.session_state:
        st.session_state.selected_match_label = None
    if "auto_analyze" not in st.session_state:
        st.session_state.auto_analyze = True
    if "auto_analyze_running" not in st.session_state:
        st.session_state.auto_analyze_running = False
    if "last_analyzed_refresh" not in st.session_state:
        st.session_state.last_analyzed_refresh = 0
    if THEME_KEY not in st.session_state:
        st.session_state[THEME_KEY] = "dark"


# ---------------------------------------------------------------------------
# Data quality & evidence checker
# ---------------------------------------------------------------------------

def _evidence_checklist_from_row(row: dict) -> EvidenceChecklist:
    return EvidenceChecklist(
        lineups_confirmed=bool(row.get("lineups_confirmed", False)),
        injuries_verified=bool(row.get("injuries_verified", False)),
        odds_verified=row.get("market_comparison") is not None,
        xg_data_available=bool(row.get("xg_available", False)),
        team_strength_metrics_available=bool(row.get("elo_available", False)),
        historical_h2h_available=bool(row.get("h2h_available", False)),
        conflicting_sources=bool(row.get("conflicting_sources", False)),
        small_sample_size=bool((row.get("sample_size_home", 0) + row.get("sample_size_away", 0)) < 6),
    )


# ---------------------------------------------------------------------------
# Model builder — fully automated pipeline
# ---------------------------------------------------------------------------

def _fetch_team_intel(team_name: str, league_slug: str) -> dict:
    info: dict[str, Any] = {"elo": None, "squad_value": None, "manager": None, "stadium": None, "wikipedia_available": False}
    try:
        elo_scraper = EloRatingScraper()
        info["elo"] = elo_scraper.get_club_elo(team_name)
    except Exception as ex:
        SOURCE_STATUS.record_failure("aggressive_intel", ex)
    try:
        wiki = WikipediaTeamScraper()
        wiki_info = wiki.get_team_info(team_name)
        if wiki_info:
            info["manager"] = wiki_info.get("manager")
            info["stadium"] = wiki_info.get("stadium")
            info["wikipedia_available"] = True
    except Exception as ex:
        SOURCE_STATUS.record_failure("aggressive_intel", ex)
    try:
        stock = fetch_team_stock_data(team_name)
        if stock:
            info["squad_value"] = stock.get("market_cap")
    except Exception as ex:
        SOURCE_STATUS.record_failure("wiki", ex)
    return info


def _search_espn_team_variants(espn: ESPNScraperClient, team_name: str) -> list[dict]:
    res = espn.search_team(team_name)
    if res:
        return res
    variants = [
        team_name.split(" FC")[0].strip(),
        team_name.split(" BK")[0].strip(),
        team_name.split(" AC ")[-1].strip() if "AC " in team_name else team_name,
        team_name.split(" AFC")[0].strip(),
        team_name.split(" SC")[0].strip(),
        team_name.split(" CF")[0].strip(),
        team_name.replace("United", "Utd").strip(),
        team_name.replace("Utd", "United").strip(),
    ]
    for alt in variants:
        if alt and alt != team_name:
            res = espn.search_team(alt)
            if res:
                return res
    return []


def _insufficient_data_record(
    home_name: str,
    away_name: str,
    odds_h: float,
    odds_d: float,
    odds_a: float,
    league_slug: str,
    home_intel: dict,
    away_intel: dict,
    reason: str,
    sample_home: int = 0,
    sample_away: int = 0,
) -> dict:
    """Return an honest NO_BET record when real match history is missing (never fabricate data)."""
    has_odds = (odds_h > 1.0 and odds_d > 1.0 and odds_a > 1.0)
    shin_probs = devig_shin_1x2(odds_h, odds_d, odds_a) if has_odds else (0.0, 0.0, 0.0)
    overround_pct = round((1.0 / odds_h + 1.0 / odds_d + 1.0 / odds_a - 1.0) * 100.0, 2) if has_odds else None
    return {
        "match_label": f"{home_name} vs {away_name}",
        "home_team": home_name,
        "away_team": away_name,
        "start_time": "",
        "competition_name": league_slug,
        "category": "",
        "home_odd": odds_h if odds_h > 1.0 else None,
        "draw_odd": odds_d if odds_d > 1.0 else None,
        "away_odd": odds_a if odds_a > 1.0 else None,
        "offered_odds": None,
        "venue": home_intel.get("stadium"),
        "manager_home": home_intel.get("manager"),
        "manager_away": away_intel.get("manager"),
        "squad_value_home": home_intel.get("squad_value"),
        "squad_value_away": away_intel.get("squad_value"),
        "elo_home": home_intel.get("elo"),
        "elo_away": away_intel.get("elo"),
        "expected_home_goals": 0.0,
        "expected_away_goals": 0.0,
        "xga_home": 0.0,
        "xga_away": 0.0,
        "home_win_prob": round(shin_probs[0] * 100, 1) if has_odds else 0.0,
        "draw_prob": round(shin_probs[1] * 100, 1) if has_odds else 0.0,
        "away_win_prob": round(shin_probs[2] * 100, 1) if has_odds else 0.0,
        "over_1_5_prob": 0.0,
        "over_2_5_prob": 0.0,
        "over_3_5_prob": 0.0,
        "under_2_5_prob": 0.0,
        "btts_yes_prob": 0.0,
        "double_chance_1x": 0.0,
        "double_chance_12": 0.0,
        "double_chance_x2": 0.0,
        "correct_score_top5": [],
        "most_likely_score": "N/A",
        "home_over_0_5": 0.0,
        "home_over_1_5": 0.0,
        "away_over_0_5": 0.0,
        "away_over_1_5": 0.0,
        "best_outcome": "none",
        "edge_pct": 0.0,
        "shin_edge_pct": 0.0,
        "ev_pct": 0.0,
        "fair_odds_best": 0.0,
        "market_fair_odds_best": 0.0,
        "confidence_tier": "NO_BET",
        "confidence_score": 0,
        "risk_score": 100,
        "risk_label": "High",
        "stake_suggestion_pct": 0.0,
        "conservative_stake_pct": 0.0,
        "conservative_stake_note": reason,
        "market_efficiency": "N/A",
        "market_assessments": [],
        "stake_recommendations": {},
        "conservative_scouting_narrative": reason,
        "comparison_table_md": "",
        "implied_probs_list": [implied_probability(o) for o in (odds_h, odds_d, odds_a)] if has_odds else [],
        "fair_probs_list": devig_shin([odds_h, odds_d, odds_a]) if has_odds else [],
        "data_grade": "F",
        "data_available": False,
        "market_overround_pct": overround_pct,
        "model_prob_best": 0.0,
        "market_implied_best": 0.0,
        "model": {},
        "market_comparison": None,
        "momentum_home": {"available": False},
        "momentum_away": {"available": False},
        "h2h_summary": {},
        "h2h_available": False,
        "h2h_matches": [],
        "scouting_narrative": f"NO BET — {reason}",
        "sample_size_home": sample_home,
        "sample_size_away": sample_away,
        "reasons_for": [],
        "reasons_against": [reason],
        "elo_available": home_intel.get("elo") is not None and away_intel.get("elo") is not None,
        "xg_available": False,
        "lineups_confirmed": False,
        "injuries_verified": False,
        "conflicting_sources": False,
        "model_agreement_score": 0.0,
        "estimators_used": [],
        "estimator_breakdown": [],
    }


def _build_match_model(home_name: str, away_name: str, odds_h: float = 0, odds_d: float = 0, odds_a: float = 0,
                        decay: float = 0.92, shrinkage_k: float = 6.0, home_advantage: float = 1.0,
                        fixture: Optional[dict] = None):
    fixture_event = str(fixture.get("espn_event_id", "")) if fixture else ""
    fixture_venue = str(fixture.get("venue", "")) if fixture else ""
    fixture_match = str(fixture.get("match_id", "")) if fixture else ""
    cache_key = (
        f"streamlit:{home_name.lower().strip()}|{away_name.lower().strip()}|"
        f"{(fixture.get('competition_name') or fixture.get('league_slug') or 'eng.1') if fixture else 'eng.1'}|"
        f"{odds_h}|{odds_d}|{odds_a}|{decay}|{shrinkage_k}|{home_advantage}|"
        f"{fixture_match}|{fixture_event}|{fixture_venue}"
    )
    cached = GAME_ANALYSIS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    espn = ESPNScraperClient()
    home_results = _search_espn_team_variants(espn, home_name)
    away_results = _search_espn_team_variants(espn, away_name)

    league_slug = (fixture.get("competition_name") or fixture.get("league_slug") or "eng.1") if fixture else "eng.1"
    home_info = home_results[0] if home_results else {"id": "", "name": home_name, "league": league_slug}
    away_info = away_results[0] if away_results else {"id": "", "name": away_name, "league": league_slug}
    resolved_league = home_info.get("league") or away_info.get("league") or "eng.1"

    home_form = espn.fetch_recent_matches(home_info["id"], resolved_league) if home_info.get("id") else TeamForm(home_name, 0, [], [])
    away_form = espn.fetch_recent_matches(away_info["id"], resolved_league) if away_info.get("id") else TeamForm(away_name, 0, [], [])
    league_home, league_away = espn.fetch_league_averages(resolved_league)

    if home_form.matches_played == 0 or away_form.matches_played == 0:
        try:
            fd = FootballDataClient()
            if fd.api_key:
                if home_form.matches_played == 0:
                    t_id = fd.find_team_id(home_name)
                    if t_id:
                        home_form = fd.recent_results(t_id, home_name)
                if away_form.matches_played == 0:
                    t_id = fd.find_team_id(away_name)
                    if t_id:
                        away_form = fd.recent_results(t_id, away_name)
        except Exception as ex:
            SOURCE_STATUS.record_failure("stock", ex)

    home_intel = _fetch_team_intel(home_name, resolved_league)
    away_intel = _fetch_team_intel(away_name, resolved_league)

    if home_form.matches_played == 0 or away_form.matches_played == 0:
        missing = []
        if home_form.matches_played == 0:
            missing.append(home_name)
        if away_form.matches_played == 0:
            missing.append(away_name)
        insufficient = _insufficient_data_record(
            home_name, away_name, odds_h, odds_d, odds_a, resolved_league,
            home_intel, away_intel,
            f"No verified match history found for {', '.join(missing)} (data never fabricated).",
            sample_home=home_form.matches_played,
            sample_away=away_form.matches_played,
        )
        GAME_ANALYSIS_CACHE.cache(cache_key, insufficient, ttl=60.0)
        return insufficient

    model = build_model(home_form, away_form, league_home, league_away,
                        home_advantage=home_advantage, decay=decay, shrinkage_k=shrinkage_k)
    base_xg_home = model.expected_home_goals
    base_xg_away = model.expected_away_goals

    glm_res = fit_poisson_glm_ratings(home_form, away_form, league_home, league_away)
    sm_res = fit_statsmodels_glm_ratings(home_form, away_form, league_home, league_away)
    sk_res = fit_sklearn_poisson_ratings(home_form, away_form, league_home, league_away)

    estimator_breakdown = [
        {"Model": "Shrinkage + Dixon-Coles + ELO", "xG Home": round(base_xg_home, 2), "xG Away": round(base_xg_away, 2)},
    ]
    if glm_res:
        estimator_breakdown.append({"Model": "Scipy Poisson MLE", "xG Home": round(glm_res[0] * home_advantage, 2), "xG Away": round(glm_res[1], 2)})
    if sm_res:
        estimator_breakdown.append({"Model": "Statsmodels Poisson GLM", "xG Home": round(sm_res[0] * home_advantage, 2), "xG Away": round(sm_res[1], 2)})
    if sk_res:
        estimator_breakdown.append({"Model": "Sklearn Poisson Regressor", "xG Home": round(sk_res[0] * home_advantage, 2), "xG Away": round(sk_res[1], 2)})

    ensemble = build_ensemble(home_form, away_form, base_xg_home, base_xg_away,
                              league_home, league_away, shrinkage_model=model)
    blended = _blend_estimator_goals([
        (base_xg_home / max(home_advantage, 1e-6), base_xg_away),
        glm_res,
        sm_res,
        sk_res,
        (ensemble.expected_home_goals / max(home_advantage, 1e-6), ensemble.expected_away_goals) if ensemble else None,
    ])
    if blended:
        update_model_probabilities(model, blended[0] * home_advantage, blended[1])
        estimator_breakdown.append({
            "Model": f"Final Ensemble (agreement {ensemble.agreement_score if ensemble else 0.5:.2f})",
            "xG Home": round(model.expected_home_goals, 2),
            "xG Away": round(model.expected_away_goals, 2),
        })

    # Aggressive multi-source context enrichment (Understat xG, fduk shots, Open-Meteo weather, RSS news)
    intel_bundle = None
    ctx_adj = {"home_multiplier": 1.0, "away_multiplier": 1.0, "notes": [], "home_regression": None, "away_regression": None}
    try:
        collector = AggressiveMatchIntelCollector()
        intel_bundle = collector.collect(
            home_name, away_name, league_slug=resolved_league,
            espn_event_id=str(fixture.get("espn_event_id", "")) if fixture else "",
            venue_hint=str(fixture.get("venue") or home_intel.get("stadium") or "") if fixture else str(home_intel.get("stadium") or ""),
        )
        ctx_adj = compute_context_adjustments(intel_bundle)
        if ctx_adj["home_multiplier"] != 1.0 or ctx_adj["away_multiplier"] != 1.0:
            adj_h = model.expected_home_goals * ctx_adj["home_multiplier"]
            adj_a = model.expected_away_goals * ctx_adj["away_multiplier"]
            update_model_probabilities(model, adj_h, adj_a)
            estimator_breakdown.append({
                "Model": "Context-Adjusted (xG + Weather + Fatigue + News)",
                "xG Home": round(model.expected_home_goals, 2),
                "xG Away": round(model.expected_away_goals, 2),
            })
        if intel_bundle.elo_home and not home_intel.get("elo"):
            home_intel["elo"] = intel_bundle.elo_home
        if intel_bundle.elo_away and not away_intel.get("elo"):
            away_intel["elo"] = intel_bundle.elo_away
        if intel_bundle.wiki_home and not home_intel.get("stadium"):
            home_intel["stadium"] = intel_bundle.wiki_home.get("stadium")
            home_intel["manager"] = home_intel.get("manager") or intel_bundle.wiki_home.get("manager")
        if intel_bundle.wiki_away and not away_intel.get("manager"):
            away_intel["manager"] = intel_bundle.wiki_away.get("manager")
    except Exception as ex:
        SOURCE_STATUS.record_failure("aggressive_intel", ex)

    canonical = canonical_prediction_dict(
        raw_probabilities={"H": model.home_win_prob, "D": model.draw_prob, "A": model.away_win_prob},
        odds={"H": odds_h, "D": odds_d, "A": odds_a},
        confidence=model.confidence_score(),
        data_grade="B",
    )
    model.home_win_prob = canonical["probabilities"]["H"]
    model.draw_prob = canonical["probabilities"]["D"]
    model.away_win_prob = canonical["probabilities"]["A"]

    has_odds = (odds_h > 1.0 and odds_d > 1.0 and odds_a > 1.0)
    markets_odds = extract_betika_all_markets(fixture) if fixture else {}
    if has_odds and "1x2" not in markets_odds:
        markets_odds["1x2"] = {"home": odds_h, "draw": odds_d, "away": odds_a}
    if fixture and fixture.get("over_odd") and fixture.get("under_odd") and str(fixture.get("ou_line", "")) == "2.5":
        markets_odds.setdefault("ou_2_5", {"over": _safe_float(fixture["over_odd"]), "under": _safe_float(fixture["under_odd"])})
    market_comp = compare_to_market(model, odds_h, odds_d, odds_a) if has_odds else None
    devig_probs = devig_shin_1x2(odds_h, odds_d, odds_a) if has_odds else (0.0, 0.0, 0.0)

    multi = MultiMarketPredictor.predict(model.expected_home_goals, model.expected_away_goals)
    momentum_home = FormMomentumCalculator.calculate(home_form)
    momentum_away = FormMomentumCalculator.calculate(away_form)

    try:
        h2h_fetcher = HeadToHeadFetcher()
        h2h_raw = h2h_fetcher.get_h2h(home_info.get("id"), away_info.get("id"), resolved_league) if home_info.get("id") and away_info.get("id") else []
        h2h_summary = h2h_fetcher.h2h_summary(home_info.get("id"), away_info.get("id"), home_name, away_name, resolved_league) if h2h_raw else {}
    except Exception as ex:
        SOURCE_STATUS.record_failure("h2h", ex)
        h2h_raw = []
        h2h_summary = {}

    confidence_raw = model.confidence_score()

    row_for_evidence = {
        "sample_size_home": home_form.matches_played,
        "sample_size_away": away_form.matches_played,
        "market_comparison": market_comp,
        "xg_available": True,
        "elo_available": home_intel.get("elo") is not None and away_intel.get("elo") is not None,
        "h2h_available": bool(h2h_raw),
        "conflicting_sources": ensemble.agreement_score < 0.6 if ensemble else False,
    }
    data_grade = build_data_quality_checklist(
        model.home_win_prob, model.draw_prob, model.away_win_prob,
        odds_home=odds_h if has_odds else None,
        odds_draw=odds_d if has_odds else None,
        odds_away=odds_a if has_odds else None,
        xg_available=True,
        team_strength_metrics_available=row_for_evidence["elo_available"],
        historical_h2h_available=bool(h2h_raw),
        lineups_confirmed=False,
        injuries_verified=False,
        conflicting_sources=row_for_evidence["conflicting_sources"],
        small_sample_size=(home_form.matches_played + away_form.matches_played) < 10,
    ) or grade_data_quality(_evidence_checklist_from_row(row_for_evidence))

    # Select best +EV 1X2 outcome using Shin favorite-longshot-adjusted edge and positive EV
    outcome_candidates = {}
    if market_comp:
        for side, mod_p, odd_val in (
            ("home", model.home_win_prob, odds_h),
            ("draw", model.draw_prob, odds_d),
            ("away", model.away_win_prob, odds_a),
        ):
            ev_val = expected_value(mod_p, odd_val) * 100.0
            shin_edge_val = market_comp[side].get("shin_edge_pct_points", market_comp[side]["edge_pct_points"])
            outcome_candidates[side] = {
                "ev_pct": ev_val,
                "shin_edge": shin_edge_val,
                "prop_edge": market_comp[side]["edge_pct_points"],
                "odds": odd_val,
                "prob": mod_p,
                "market_implied_pct": market_comp[side].get("shin_implied_pct", market_comp[side]["market_implied_pct"]),
            }

    best_outcome = "none"
    if outcome_candidates:
        positive_ev = {k: v for k, v in outcome_candidates.items() if v["ev_pct"] > 0 and v["shin_edge"] > 0}
        if positive_ev:
            best_outcome = max(positive_ev, key=lambda k: positive_ev[k]["ev_pct"])
        else:
            best_outcome = max(outcome_candidates, key=lambda k: outcome_candidates[k]["shin_edge"])

    best_info = outcome_candidates.get(best_outcome, {})
    best_edge = best_info.get("prop_edge", 0.0)
    best_shin_edge = best_info.get("shin_edge", 0.0)
    ev_pct = best_info.get("ev_pct", 0.0)
    offered = best_info.get("odds", 0.0)
    best_model_prob = best_info.get("prob", 0.0)
    best_market_implied = best_info.get("market_implied_pct", 0.0)

    tier = _tier_for_edge(best_shin_edge if ev_pct > 0 else 0.0, confidence_raw, data_grade=data_grade)
    if ev_pct <= 0 or best_shin_edge <= 0:
        tier = "NO_BET"

    stake_res = canonical_stake(tier, max(best_shin_edge / 100.0, 0.0), offered)
    stake_pct = stake_res.get("stake_pct", 0.0)

    fair_odds = (1.0 / best_model_prob) if best_model_prob > 0 else 0.0
    market_fair_odds = (100.0 / best_market_implied) if best_market_implied > 0 else 0.0

    risk_score = max(0, 100 - confidence_raw - max(best_shin_edge, 0) * 2)
    if (home_form.matches_played + away_form.matches_played) < 10:
        risk_score = min(100, risk_score + 20)
    if ensemble and ensemble.agreement_score < 0.6:
        risk_score = min(100, risk_score + 15)
    risk_label = "Low" if risk_score < 35 else ("Medium" if risk_score < 65 else "High")

    implied_probs_list = [implied_probability(o) for o in (odds_h, odds_d, odds_a)] if has_odds else []
    fair_probs_list = devig_shin([odds_h, odds_d, odds_a]) if has_odds else []
    efficiency_class = classify_efficiency(best_shin_edge / 100.0) if best_outcome != "none" else "N/A"

    market_assessments_data = build_market_assessments(
        model.home_win_prob, model.draw_prob, model.away_win_prob,
        odds_h, odds_d, odds_a
    ) if has_odds else []

    conservative_stake_obj = (
        suggest_stake(best_model_prob, offered, best_outcome, confidence_raw / 100.0)
        if has_odds and offered > 1.0 and best_model_prob > 0 and tier != "NO_BET"
        else None
    )

    stake_recs_data = build_stake_recommendations(
        model.home_win_prob, model.draw_prob, model.away_win_prob,
        odds_h, odds_d, odds_a,
        confidence="high" if confidence_raw >= 60 else "medium",
        data_grade=data_grade,
        model_disagreement_pts=(1.0 - (ensemble.agreement_score if ensemble else 0.5)) * 100
    ) if has_odds else {}

    conservative_narrative = generate_scouting_narrative(model, ensemble, market_comp)
    comparison_table_md = build_comparison_from_model(
        model.expected_home_goals, model.expected_away_goals,
        model.home_win_prob, model.away_win_prob, model.draw_prob,
        home_intel.get("elo"), away_intel.get("elo")
    )

    reasons_for = []
    reasons_against = []
    if best_shin_edge > 3 and ev_pct > 0:
        reasons_for.append(f"Positive Shin-adjusted edge: +{best_shin_edge:.1f} pts (EV {ev_pct:+.1f}%)")
    if ensemble and ensemble.agreement_score > 0.75:
        reasons_for.append(f"Estimators agree (score {ensemble.agreement_score:.2f})")
    if home_intel.get("elo") and away_intel.get("elo"):
        diff = home_intel["elo"] - away_intel["elo"]
        if best_outcome == "home" and diff > 50:
            reasons_for.append(f"ELO advantage home: +{diff:.0f} pts")
        elif best_outcome == "away" and diff < -50:
            reasons_for.append(f"ELO advantage away: +{abs(diff):.0f} pts")
    if confidence_raw >= 60:
        reasons_for.append(f"Solid sample size, confidence {confidence_raw}/100")
    if h2h_summary.get("available") and h2h_summary.get("matches", 0) >= 3:
        reasons_for.append(f"H2H history: {h2h_summary.get('matches')} matches")
    if ev_pct <= 0 or best_shin_edge <= 0:
        reasons_against.append("No positive +EV edge after Shin de-vigging")
    if market_comp and market_comp.get("bookmaker_overround_pct", 0) > 8:
        reasons_against.append(f"High bookmaker margin: {market_comp['bookmaker_overround_pct']:.1f}%")
    if risk_score > 65:
        reasons_against.append("Elevated risk score — small sample or estimator disagreement")
    if data_grade in ("C", "D", "F"):
        reasons_against.append(f"Data quality grade {data_grade} — evidence is limited")

    narrative = generate_aggressive_narrative(model.__dict__, {
        "home_momentum": momentum_home,
        "away_momentum": momentum_away,
    }, ConfidenceTier[tier], best_outcome.capitalize() + " Win" if best_outcome != "none" else "")

    multi_market_ev = evaluate_all_markets(
        model.expected_home_goals,
        model.expected_away_goals,
        markets_odds,
        confidence_score=confidence_raw,
        data_grade=data_grade,
    ) if markets_odds else []
    best_multi_pick = next((m for m in multi_market_ev if m.get("ev_pct", 0) > 0), None)

    ctx_notes = ctx_adj.get("notes")
    for ctx_note in (ctx_notes if isinstance(ctx_notes, list) else []):
        reasons_for.append(ctx_note)

    result = {
        "match_label": f"{home_form.team_name} vs {away_form.team_name}",
        "home_team": home_form.team_name,
        "away_team": away_form.team_name,
        "start_time": "",
        "competition_name": resolved_league,
        "category": "",
        "home_odd": odds_h if odds_h > 1.0 else None,
        "draw_odd": odds_d if odds_d > 1.0 else None,
        "away_odd": odds_a if odds_a > 1.0 else None,
        "offered_odds": offered if offered > 1.0 else None,
        "venue": home_intel.get("stadium"),
        "manager_home": home_intel.get("manager"),
        "manager_away": away_intel.get("manager"),
        "squad_value_home": home_intel.get("squad_value"),
        "squad_value_away": away_intel.get("squad_value"),
        "elo_home": home_intel.get("elo"),
        "elo_away": away_intel.get("elo"),
        "expected_home_goals": round(model.expected_home_goals, 2),
        "expected_away_goals": round(model.expected_away_goals, 2),
        "xga_home": round(model.expected_away_goals, 2),
        "xga_away": round(model.expected_home_goals, 2),
        "home_win_prob": round(model.home_win_prob * 100, 1),
        "draw_prob": round(model.draw_prob * 100, 1),
        "away_win_prob": round(model.away_win_prob * 100, 1),
        "over_1_5_prob": round(multi.get("over_1_5_prob", 0) * 100, 1),
        "over_2_5_prob": round(model.over_2_5_prob * 100, 1),
        "over_3_5_prob": round(multi.get("over_3_5_prob", 0) * 100, 1),
        "under_2_5_prob": round(multi.get("under_2_5_prob", 0) * 100, 1),
        "btts_yes_prob": round(multi.get("btts_yes_prob", 0) * 100, 1),
        "double_chance_1x": round(multi.get("double_chance_1x", 0) * 100, 1),
        "double_chance_12": round(multi.get("double_chance_12", 0) * 100, 1),
        "double_chance_x2": round(multi.get("double_chance_x2", 0) * 100, 1),
        "correct_score_top5": multi.get("correct_score_top5", []),
        "most_likely_score": multi.get("most_likely_score", "0-0"),
        "home_over_0_5": round(multi.get("home_over_0_5", 0) * 100, 1),
        "home_over_1_5": round(multi.get("home_over_1_5", 0) * 100, 1),
        "away_over_0_5": round(multi.get("away_over_0_5", 0) * 100, 1),
        "away_over_1_5": round(multi.get("away_over_1_5", 0) * 100, 1),
        "best_outcome": best_outcome,
        "edge_pct": round(best_edge, 1),
        "shin_edge_pct": round(best_shin_edge, 1),
        "ev_pct": round(ev_pct, 1),
        "fair_odds_best": round(fair_odds, 2),
        "market_fair_odds_best": round(market_fair_odds, 2),
        "confidence_tier": tier,
        "confidence_score": confidence_raw,
        "risk_score": round(risk_score, 0),
        "risk_label": risk_label,
        "stake_suggestion_pct": round(stake_pct, 2),
        "conservative_stake_pct": round(conservative_stake_obj.capped_fraction * 100, 2) if conservative_stake_obj else 0.0,
        "conservative_stake_note": conservative_stake_obj.note if conservative_stake_obj else "No qualifying +EV bet.",
        "market_efficiency": efficiency_class,
        "market_assessments": market_assessments_data,
        "stake_recommendations": stake_recs_data,
        "conservative_scouting_narrative": conservative_narrative,
        "comparison_table_md": comparison_table_md,
        "implied_probs_list": implied_probs_list,
        "fair_probs_list": fair_probs_list,
        "data_grade": data_grade,
        "data_available": True,
        "market_overround_pct": market_comp.get("bookmaker_overround_pct") if market_comp else None,
        "model_prob_best": round(best_model_prob * 100, 1) if best_outcome != "none" else None,
        "market_implied_best": round(best_market_implied, 1) if best_outcome != "none" else None,
        "model": model.__dict__,
        "market_comparison": market_comp,
        "momentum_home": momentum_home,
        "momentum_away": momentum_away,
        "h2h_summary": h2h_summary,
        "h2h_available": bool(h2h_raw),
        "h2h_matches": h2h_raw[:5] if h2h_raw else [],
        "scouting_narrative": narrative,
        "sample_size_home": home_form.matches_played,
        "sample_size_away": away_form.matches_played,
        "reasons_for": reasons_for,
        "reasons_against": reasons_against,
        "elo_available": row_for_evidence["elo_available"],
        "xg_available": True,
        "lineups_confirmed": False,
        "injuries_verified": False,
        "conflicting_sources": row_for_evidence["conflicting_sources"],
        "model_agreement_score": ensemble.agreement_score if ensemble else 0.5,
        "estimators_used": [e["Model"] for e in estimator_breakdown],
        "estimator_breakdown": estimator_breakdown,
        "multi_market_ev": multi_market_ev,
        "best_multi_market_pick": best_multi_pick,
        "xg_profile_home": intel_bundle.xg_home if intel_bundle else {"available": False},
        "xg_profile_away": intel_bundle.xg_away if intel_bundle else {"available": False},
        "shots_home": intel_bundle.shots_home if intel_bundle else {"available": False},
        "shots_away": intel_bundle.shots_away if intel_bundle else {"available": False},
        "weather": intel_bundle.weather if intel_bundle else {"available": False},
        "news_home": intel_bundle.news_home if intel_bundle else {},
        "news_away": intel_bundle.news_away if intel_bundle else {},
        "context_adjustments": ctx_adj,
        "source_telemetry": intel_bundle.source_telemetry if intel_bundle else {},
    }

    card = PredictionCard(
        match_label=result.get("match_label", ""),
        match_date=result.get("start_time", ""),
        competition=result.get("competition_name", ""),
        recommended_bet=result.get("best_outcome", ""),
        confidence_tier=result.get("confidence_tier", "NO_BET"),
        model_probability=float(result.get("model_prob_best") or 0) / 100,
        market_implied_probability=float(result.get("market_implied_best") or 0) / 100,
        edge_pct=result.get("shin_edge_pct", 0),
        stake_suggestion_pct=result.get("stake_suggestion_pct", 0),
        signals={
            "home_momentum": momentum_home,
            "away_momentum": momentum_away,
        },
        multi_market_predictions=market_comp,
        scouting_narrative=narrative,
        model_data=model.__dict__,
    )

    try:
        ledger = PredictionLedger()
        ledger.log(
            model=model,
            agreement_score=ensemble.agreement_score if ensemble else 1.0,
        )
    except Exception as ex:
        SOURCE_STATUS.record_failure("prediction_ledger", ex)

    try:
        v2 = PredictionPipelineV2()
        v2_result = v2.predict(
            home_form, away_form, league_slug=resolved_league,
            match_date=result.get("start_time", ""),
            odds_home=odds_h, odds_draw=odds_d, odds_away=odds_a,
            match_id=fixture.get("match_id", "") if fixture else "",
        )
        if v2_result:
            card.model_data = {**card.model_data, "pipeline_v2": v2_result}
    except Exception as ex:
        SOURCE_STATUS.record_failure("pipeline_v2", ex)

    result["prediction_card_object"] = card.__dict__
    GAME_ANALYSIS_CACHE.cache(cache_key, result, ttl=90.0)
    return result


def _scan_fixture_worker(fixture: dict, decay: float = 0.92,
                         shrinkage_k: float = 6.0, home_advantage: float = 1.0) -> Optional[dict]:
    try:
        oh = _safe_float(fixture.get("home_odd"))
        od = _safe_float(fixture.get("draw_odd"))
        oa = _safe_float(fixture.get("away_odd"))
        rec = _build_match_model(
            fixture["home_team"], fixture["away_team"], oh, od, oa,
            decay=decay, shrinkage_k=shrinkage_k, home_advantage=home_advantage,
            fixture=fixture,
        )
        for k in ("start_time", "competition_name", "category", "match_id",
                  "home_odd", "draw_odd", "away_odd"):
            rec[k] = fixture.get(k, rec.get(k, ""))
        return rec
    except Exception as ex:
        return {"_error": f"{fixture.get('home_team', '?')} vs {fixture.get('away_team', '?')}: {str(ex)[:120]}"}


# ---------------------------------------------------------------------------
# Auto-refresh logic
# ---------------------------------------------------------------------------

def _check_auto_refresh():
    interval = st.session_state.get("refresh_interval", 0)
    if interval <= 0:
        return
    elapsed = time.time() - st.session_state.get("last_refresh", 0)
    if elapsed >= interval:
        st.session_state.last_refresh = time.time()
        st.rerun()


# ---------------------------------------------------------------------------
# Top Value Bets table
# ---------------------------------------------------------------------------

def _tier_badge(tier: str) -> str:
    return f'<span class="tier-{tier}">{tier}</span>'


def _format_winning_team(row: dict) -> str:
    hp = row.get("home_win_prob", 0)
    dp = row.get("draw_prob", 0)
    ap = row.get("away_win_prob", 0)
    home_team = row.get("home_team", "Home")
    away_team = row.get("away_team", "Away")

    if hp >= ap and hp >= dp:
        return f"🏆 <b>{home_team}</b> ({hp:.1f}%)"
    elif ap >= hp and ap >= dp:
        return f"🏆 <b>{away_team}</b> ({ap:.1f}%)"
    else:
        return f"🤝 <b>Draw</b> ({dp:.1f}%)"


def _format_suggested_bet(row: dict) -> str:
    best_outcome = str(row.get("best_outcome", "none")).lower()
    tier = str(row.get("confidence_tier", "NO_BET")).upper()
    badge = _tier_badge(tier)
    if tier == "NO_BET" or best_outcome == "none":
        return f"⛔ <b>SKIP / NO BET</b> &nbsp; {badge}"

    home_team = row.get("home_team", "Home")
    away_team = row.get("away_team", "Away")

    if "home" in best_outcome or best_outcome == "1":
        bet_desc = f"{home_team} Win"
    elif "away" in best_outcome or best_outcome == "2":
        bet_desc = f"{away_team} Win"
    elif "draw" in best_outcome or best_outcome == "x":
        bet_desc = "Draw"
    elif "over" in best_outcome or "2_5" in best_outcome:
        bet_desc = "Over 2.5 Goals"
    elif "btts" in best_outcome:
        bet_desc = "Both Teams To Score"
    else:
        bet_desc = "No Qualifying Edge"

    return f"🎯 <b>{bet_desc}</b> &nbsp; {badge}"


def _format_best_odds(row: dict) -> str:
    best_outcome = str(row.get("best_outcome", "none")).lower()
    best = row.get("best_available_odds") or {}
    best_side = best.get(best_outcome) or best.get("home") or {}
    if isinstance(best_side, dict) and best_side.get("odd"):
        return f"<b>{best_side.get('odd')}</b> <small>({best_side.get('site', 'Feed')})</small>"

    odd = _outcome_odds(row)
    if odd > 1.0:
        return f"<b>{odd:.2f}</b>"
    return "N/A"


def _render_top_value_bets_table(df: pd.DataFrame):
    if df.empty:
        st.warning("No value bets match current filters.")
        return

    table_df = df.copy()
    table_df["Tier"] = table_df["confidence_tier"].apply(_tier_badge)
    table_df["Backed Odds"] = table_df.apply(lambda r: _format_best_odds(r.to_dict()), axis=1)
    table_df["Backed Prob %"] = table_df.apply(lambda r: f"{_outcome_prob(r.to_dict()):.1f}%", axis=1)
    table_df["Fair Odds"] = table_df["fair_odds_best"].apply(lambda x: f"{_safe_float(x):.2f}" if _safe_float(x) > 1.0 else "—")
    table_df["Shin Edge"] = table_df.apply(
        lambda r: f"{_safe_float(r.get('shin_edge_pct', r.get('edge_pct', 0))):+.1f}%", axis=1
    )
    table_df["EV %"] = table_df["ev_pct"].apply(lambda x: f"{_safe_float(x):+.1f}%")
    table_df["Kelly Stake"] = table_df["stake_suggestion_pct"].apply(lambda x: f"{_safe_float(x):.2f}%")
    table_df["xG"] = table_df.apply(lambda r: f"{_safe_float(r.get('expected_home_goals')):.2f}–{_safe_float(r.get('expected_away_goals')):.2f}", axis=1)
    table_df["Possible Winner"] = table_df.apply(lambda r: _format_winning_team(r.to_dict()), axis=1)
    table_df["Suggested Bet"] = table_df.apply(lambda r: _format_suggested_bet(r.to_dict()), axis=1)

    columns = [
        "match_label", "start_time", "competition_name", "Suggested Bet",
        "Possible Winner", "xG", "Backed Prob %", "Fair Odds", "Backed Odds",
        "Shin Edge", "EV %", "Kelly Stake", "confidence_score", "data_grade", "risk_label",
    ]
    rename_map = {
        "match_label": "Match",
        "start_time": "Kickoff",
        "competition_name": "League",
        "confidence_score": "Conf",
        "data_grade": "Grade",
        "risk_label": "Risk",
    }

    present = [c for c in columns if c in table_df.columns]
    display = table_df[present].rename(columns=rename_map)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(display.to_html(escape=False, index=False, classes=["dataframe"]), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Match Analysis Detail
# ---------------------------------------------------------------------------

def _render_match_detail(row: dict):
    st.markdown("---")
    st.subheader(f"{row['home_team']} vs {row['away_team']}")
    st.caption(f"**Competition:** {row.get('competition_name', 'N/A')} | **Grade:** {row.get('data_grade', 'N/A')} | "
               f"**Samples:** {row.get('sample_size_home', 0)}H / {row.get('sample_size_away', 0)}A")

    pdf_key = f"pdf_bytes_{row.get('match_label', row.get('home_team', 'h'))}_{row.get('away_team', 'a')}"
    if pdf_key not in st.session_state:
        try:
            st.session_state[pdf_key] = build_pdf(row)
        except Exception:
            st.session_state[pdf_key] = None
    pdf_bytes = st.session_state.get(pdf_key)
    if pdf_bytes:
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"predictbet_report_{row.get('match_label', 'match').replace(' ', '_').lower()}.pdf",
            mime="application/pdf",
            key=f"btn_pdf_{pdf_key}",
            help="Generate and download a single-match PDF prediction report.",
        )
    st.markdown("")

    if not row.get("data_available", True) or row.get("data_grade") == "F":
        st.error("⛔ **Insufficient Verified Match Data — NO BET.** " + (row.get("scouting_narrative") or ""))
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    with c1:
        st.metric("xG Home", f"{row['expected_home_goals']:.2f}")
    with c2:
        st.metric("xG Away", f"{row['expected_away_goals']:.2f}")
    with c3:
        st.metric("Over 2.5", f"{row['over_2_5_prob']:.1f}%")
    with c4:
        st.metric("BTTS", f"{row['btts_yes_prob']:.1f}%")
    with c5:
        st.metric("Confidence", f"{row['confidence_score']}")
    with c6:
        ev_val = row.get("ev_pct", 0)
        st.metric("EV", f"{ev_val:+.1f}%" if ev_val else "0.0%")
    with c7:
        st.metric("Risk", row.get("risk_label", "N/A"))

    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        try:
            prob_df = pd.DataFrame({
                "Outcome": ["Home Win", "Draw", "Away Win"],
                "Probability": [row.get("home_win_prob", 0), row.get("draw_prob", 0), row.get("away_win_prob", 0)],
            })
            fig_probs = px.bar(
                prob_df,
                x="Outcome",
                y="Probability",
                title="Win Probabilities",
                color="Outcome",
                color_discrete_map={"Home Win": "#00E5FF", "Draw": "#7C3AED", "Away Win": "#EF4444"},
            )
            fig_probs.update_layout(yaxis_title="Probability (%)", showlegend=False)
            st.plotly_chart(fig_probs, use_container_width=True)
        except Exception:
            st.caption("Probability chart unavailable.")
    with chart_c2:
        try:
            gauge_val = min(max(row.get("confidence_score", 0), 0), 100)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=gauge_val,
                title={"text": "Confidence Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#00E5FF"},
                    "steps": [
                        {"range": [0, 35], "color": "#EF4444"},
                        {"range": [35, 60], "color": "#F59E0B"},
                        {"range": [60, 100], "color": "#22C55E"},
                    ],
                },
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)
        except Exception:
            st.caption("Gauge chart unavailable.")

    tab_market, tab_edge, tab_team, tab_momentum, tab_models, tab_narrative, tab_report = st.tabs([
        "Markets", "Market Edge", "Team Comparison", "Momentum & Form", "Model Agreement", "Narrative", "Full Report"
    ])

    with tab_market:
        mkt = pd.DataFrame([
            {"Market": "Home Win", "Prob %": row["home_win_prob"]},
            {"Market": "Draw", "Prob %": row["draw_prob"]},
            {"Market": "Away Win", "Prob %": row["away_win_prob"]},
            {"Market": "Over 1.5", "Prob %": row["over_1_5_prob"]},
            {"Market": "Over 2.5", "Prob %": row["over_2_5_prob"]},
            {"Market": "Over 3.5", "Prob %": row["over_3_5_prob"]},
            {"Market": "BTTS Yes", "Prob %": row["btts_yes_prob"]},
            {"Market": "DC 1X", "Prob %": row["double_chance_1x"]},
            {"Market": "DC 12", "Prob %": row["double_chance_12"]},
            {"Market": "DC X2", "Prob %": row["double_chance_x2"]},
            {"Market": "Home O0.5", "Prob %": row["home_over_0_5"]},
            {"Market": "Home O1.5", "Prob %": row["home_over_1_5"]},
            {"Market": "Away O0.5", "Prob %": row["away_over_0_5"]},
            {"Market": "Away O1.5", "Prob %": row["away_over_1_5"]},
        ])
        st.dataframe(mkt, use_container_width=True, hide_index=True)
        top5 = row.get("correct_score_top5", [])
        if top5:
            st.write("**Top 5 Correct Scores**")
            cs_df = pd.DataFrame(top5)
            st.dataframe(cs_df, use_container_width=True, hide_index=True)
        st.write(f"**Most Likely Score:** {row.get('most_likely_score', 'N/A')}")

        try:
            exp_h = _safe_float(row.get("expected_home_goals"))
            exp_a = _safe_float(row.get("expected_away_goals"))
            if exp_h > 0 and exp_a > 0:
                max_goals = 6
                z = []
                total_mass = 0.0
                for hg in range(max_goals + 1):
                    row_probs = []
                    for ag in range(max_goals + 1):
                        tau = dixon_coles_tau(hg, ag, exp_h, exp_a, -0.15)
                        p = poisson_pmf(hg, exp_h) * poisson_pmf(ag, exp_a) * tau
                        row_probs.append(p)
                        total_mass += p
                    z.append(row_probs)
                if total_mass > 0:
                    z = [[round((p / total_mass) * 100, 2) for p in r] for r in z]
                fig_hm = go.Figure(data=go.Heatmap(
                    z=z,
                    x=[str(g) for g in range(max_goals + 1)],
                    y=[str(g) for g in range(max_goals + 1)],
                    colorscale="Viridis",
                    colorbar={"title": "Prob (%)"},
                    hovertemplate="Home %{y} - Away %{x}: %{z:.2f}%<extra></extra>",
                ))
                fig_hm.update_layout(
                    title="Dixon-Coles Scoreline Probability Heatmap (%)",
                    xaxis_title="Away Goals",
                    yaxis_title="Home Goals",
                )
                st.plotly_chart(fig_hm, use_container_width=True)

                mc_sim = monte_carlo_simulation(exp_h, exp_a, n_sims=10_000, seed=42)
                st.caption(
                    f"10,000-Trial Monte Carlo Check — Home: {mc_sim['home_win']*100:.1f}% | "
                    f"Draw: {mc_sim['draw']*100:.1f}% | Away: {mc_sim['away_win']*100:.1f}% | "
                    f"Over 2.5: {mc_sim['over_2_5']*100:.1f}% | BTTS: {mc_sim['btts_yes']*100:.1f}%"
                )
        except Exception:
            st.caption("Heatmap unavailable.")

    with tab_edge:
        mc = row.get("market_comparison")
        if mc:
            def _safe_ev(model_prob_pct, odd):
                try:
                    return expected_value(float(model_prob_pct) / 100.0, float(odd)) * 100
                except (TypeError, ValueError):
                    return 0.0

            comp_rows = [
                {"Outcome": "Home Win", "Model %": f"{mc['home']['model_prob_pct']:.1f}%",
                 "Fair Odds": f"{100.0 / mc['home']['model_prob_pct']:.2f}" if mc['home']['model_prob_pct'] > 0 else "—",
                 "Shin Fair %": f"{mc['home'].get('shin_implied_pct', mc['home']['market_implied_pct']):.1f}%",
                 "Shin Edge (pts)": f"{mc['home'].get('shin_edge_pct_points', mc['home']['edge_pct_points']):+.1f}",
                 "EV %": f"{_safe_ev(mc['home']['model_prob_pct'], row.get('home_odd', 0)):+.1f}%"},
                {"Outcome": "Draw", "Model %": f"{mc['draw']['model_prob_pct']:.1f}%",
                 "Fair Odds": f"{100.0 / mc['draw']['model_prob_pct']:.2f}" if mc['draw']['model_prob_pct'] > 0 else "—",
                 "Shin Fair %": f"{mc['draw'].get('shin_implied_pct', mc['draw']['market_implied_pct']):.1f}%",
                 "Shin Edge (pts)": f"{mc['draw'].get('shin_edge_pct_points', mc['draw']['edge_pct_points']):+.1f}",
                 "EV %": f"{_safe_ev(mc['draw']['model_prob_pct'], row.get('draw_odd', 0)):+.1f}%"},
                {"Outcome": "Away Win", "Model %": f"{mc['away']['model_prob_pct']:.1f}%",
                 "Fair Odds": f"{100.0 / mc['away']['model_prob_pct']:.2f}" if mc['away']['model_prob_pct'] > 0 else "—",
                 "Shin Fair %": f"{mc['away'].get('shin_implied_pct', mc['away']['market_implied_pct']):.1f}%",
                 "Shin Edge (pts)": f"{mc['away'].get('shin_edge_pct_points', mc['away']['edge_pct_points']):+.1f}",
                 "EV %": f"{_safe_ev(mc['away']['model_prob_pct'], row.get('away_odd', 0)):+.1f}%"},
            ]
            st.table(pd.DataFrame(comp_rows))
            st.caption(f"Bookmaker Overround: {mc.get('bookmaker_overround_pct', 'N/A')}% — {mc.get('note', '')}")

            st.markdown("**What-If Odds & Kelly Sensitivity Simulator**")
            best_p = _outcome_prob(row) / 100.0
            default_odd = max(1.05, _outcome_odds(row) or 2.0)
            if best_p > 0:
                sim_c1, sim_c2, sim_c3 = st.columns(3)
                with sim_c1:
                    sim_odds = st.slider(
                        "Simulated Decimal Odds",
                        1.05, 10.0, min(10.0, float(default_odd)), 0.05,
                        key=f"whatif_odds_{row.get('match_label', 'm')}",
                    )
                with sim_c2:
                    sim_kelly_mult = st.slider(
                        "Kelly Fraction Multiplier",
                        0.1, 1.0, 0.25, 0.05,
                        key=f"whatif_k_{row.get('match_label', 'm')}",
                    )
                with sim_c3:
                    sim_bankroll = st.number_input(
                        "Bankroll", min_value=10.0, value=1000.0, step=50.0,
                        key=f"whatif_br_{row.get('match_label', 'm')}",
                    )
                sim_ev = expected_value(best_p, sim_odds) * 100.0
                break_even = 1.0 / best_p
                raw_k = max(0.0, (best_p * sim_odds - 1.0) / (sim_odds - 1.0)) if sim_odds > 1.0 else 0.0
                applied_k = min(0.10, raw_k * sim_kelly_mult)
                st.info(
                    f"Break-Even Odds: **{break_even:.2f}** | "
                    f"Simulated EV: **{sim_ev:+.1f}%** | "
                    f"Recommended Stake: **{applied_k*100:.2f}%** (${sim_bankroll * applied_k:.2f})"
                )
        else:
            st.info("No market odds available — enter odds to compare.")

    with tab_team:
        st.markdown("**Team Comparison**")
        home_elo = row.get("elo_home")
        away_elo = row.get("elo_away")
        if home_elo and away_elo:
            elo_edge = "Home" if home_elo > away_elo else ("Away" if away_elo > home_elo else "Even")
        else:
            elo_edge = "N/A"
        comparison_rows = [
            {"Metric": "ELO Rating", "Home": home_elo or "N/A", "Away": away_elo or "N/A", "Edge": elo_edge},
            {"Metric": "Expected Goals", "Home": f"{row.get('expected_home_goals',0):.2f}", "Away": f"{row.get('expected_away_goals',0):.2f}", "Edge": "Home" if row.get("expected_home_goals",0) > row.get("expected_away_goals",0) else "Away"},
            {"Metric": "xGA (Expected Goals Against)", "Home": f"{row.get('xga_home',0):.2f}", "Away": f"{row.get('xga_away',0):.2f}", "Edge": "Home" if row.get("xga_home",0) < row.get("xga_away",0) else "Away"},
            {"Metric": "Form Streak Home", "Home": row.get("momentum_home", {}).get("form_streak", "N/A"), "Away": row.get("momentum_away", {}).get("form_streak", "N/A"), "Edge": "—"},
            {"Metric": "Manager", "Home": row.get("manager_home") or "N/A", "Away": row.get("manager_away") or "N/A", "Edge": "—"},
            {"Metric": "Squad Value", "Home": row.get("squad_value_home") or "N/A", "Away": row.get("squad_value_away") or "N/A", "Edge": "—"},
        ]
        st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

        # Multi-source xG, Shots, Weather & News Intelligence Panel
        xg_h = row.get("xg_profile_home") or {}
        xg_a = row.get("xg_profile_away") or {}
        sh_h = row.get("shots_home") or {}
        sh_a = row.get("shots_away") or {}
        wx = row.get("weather") or {}
        nh = row.get("news_home") or {}
        na = row.get("news_away") or {}

        if any(x.get("available") for x in (xg_h, xg_a, sh_h, sh_a, wx)) or nh.get("injury_alerts") or na.get("injury_alerts"):
            st.markdown("**Aggressive Multi-Source Intelligence (xG · Shots · Weather · News)**")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                if xg_h.get("available") or xg_a.get("available"):
                    st.write("**Understat xG / xPTS**")
                    if xg_h.get("available"):
                        st.caption(f"{row['home_team']}: xG {xg_h.get('avg_xg_for')} / xGA {xg_h.get('avg_xg_against')} | xPTS {xg_h.get('avg_xpts')} ({xg_h.get('regression_flag')})")
                    if xg_a.get("available"):
                        st.caption(f"{row['away_team']}: xG {xg_a.get('avg_xg_for')} / xGA {xg_a.get('avg_xg_against')} | xPTS {xg_a.get('avg_xpts')} ({xg_a.get('regression_flag')})")
                elif sh_h.get("available") or sh_a.get("available"):
                    st.write("**Shot & Dominance Metrics**")
                    if sh_h.get("available"):
                        st.caption(f"{row['home_team']}: {sh_h.get('avg_shots_for')} sh ({sh_h.get('avg_sot_for')} SOT) | SOT share {sh_h.get('sot_share_pct')}%")
                    if sh_a.get("available"):
                        st.caption(f"{row['away_team']}: {sh_a.get('avg_shots_for')} sh ({sh_a.get('avg_sot_for')} SOT) | SOT share {sh_a.get('sot_share_pct')}%")
            with ic2:
                if wx.get("available"):
                    st.write("**Live Stadium Weather (Open-Meteo)**")
                    st.caption(f"{wx.get('location')}: {wx.get('temperature_c')}°C | Wind {wx.get('wind_kmh')} km/h | Rain {wx.get('rain_mm')} mm | {wx.get('pitch_impact')}")
            with ic3:
                st.write("**News & Injury Risk**")
                st.caption(f"{row['home_team']}: {nh.get('risk_level', 'LOW')} ({nh.get('headlines_count', 0)} hits) | {row['away_team']}: {na.get('risk_level', 'LOW')} ({na.get('headlines_count', 0)} hits)")
                for al in (nh.get("injury_alerts", []) + na.get("injury_alerts", []))[:4]:
                    st.caption(f"• [{al.get('severity')}] {al.get('title')}")

        mm_ev = row.get("multi_market_ev") or []
        if mm_ev:
            st.markdown("**Full Multi-Market EV Scanner (1X2 · DC · O/U · BTTS · DNB)**")
            st.dataframe(pd.DataFrame(mm_ev), use_container_width=True, hide_index=True)

        telem = row.get("source_telemetry") or {}
        if telem:
            with st.expander("Scraper Source Telemetry"):
                st.dataframe(pd.DataFrame([{"Source": k, **v} for k, v in telem.items()]), use_container_width=True, hide_index=True)

        if row.get("h2h_available") and row.get("h2h_matches"):
            st.write("**Recent Head-to-Head**")
            h2h_df = pd.DataFrame(row["h2h_matches"])
            st.dataframe(h2h_df, use_container_width=True, hide_index=True)

    with tab_momentum:
        colm1, colm2 = st.columns(2)
        with colm1:
            st.write(f"**{row['home_team']} Form Momentum**")
            mh = row.get("momentum_home", {})
            if mh.get("available"):
                st.write(f"Last 5: {mh.get('last_5_record')} | Streak: {mh.get('form_streak')}")
                st.write(f"PPG: {mh.get('ppg')} | Trajectory: {mh.get('ppg_trajectory')}")
                st.write(f"Scoring: {mh.get('scoring_trend')} | Defensive: {mh.get('defensive_trend')}")
                st.write(f"Win Rate: {mh.get('win_rate_pct')}% | Clean Sheets: {mh.get('clean_sheet_pct')}%")
            else:
                st.caption("No momentum data.")
        with colm2:
            st.write(f"**{row['away_team']} Form Momentum**")
            ma = row.get("momentum_away", {})
            if ma.get("available"):
                st.write(f"Last 5: {ma.get('last_5_record')} | Streak: {ma.get('form_streak')}")
                st.write(f"PPG: {ma.get('ppg')} | Trajectory: {ma.get('ppg_trajectory')}")
                st.write(f"Scoring: {ma.get('scoring_trend')} | Defensive: {ma.get('defensive_trend')}")
                st.write(f"Win Rate: {ma.get('win_rate_pct')}% | Clean Sheets: {ma.get('clean_sheet_pct')}%")
            else:
                st.caption("No momentum data.")

    with tab_models:
        st.write("**Ensemble Estimators**")
        model_rows = row.get("estimator_breakdown") or []
        if not model_rows:
            model_dict = row.get("model", {})
            model_rows = [
                {"Model": "Poisson GLM (scipy MLE)", "xG Home": f"{model_dict.get('expected_home_goals',0):.2f}", "xG Away": f"{model_dict.get('expected_away_goals',0):.2f}"},
                {"Model": f"Ensemble (agreement {row.get('model_agreement_score',0):.2f})", "xG Home": f"{row.get('expected_home_goals',0):.2f}", "xG Away": f"{row.get('expected_away_goals',0):.2f}"},
            ]
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)
        mc = row.get("market_comparison")
        if mc:
            model_outcomes = pd.DataFrame([
                {"Model": "Poisson+Ensemble", "Home %": row["home_win_prob"], "Draw %": row["draw_prob"], "Away %": row["away_win_prob"]},
                {"Model": "Market Fair", "Home %": f"{mc['home']['market_implied_pct']:.1f}", "Draw %": f"{mc['draw']['market_implied_pct']:.1f}", "Away %": f"{mc['away']['market_implied_pct']:.1f}"},
            ])
            st.dataframe(model_outcomes, use_container_width=True, hide_index=True)

            try:
                outcomes = ["Home Win", "Draw", "Away Win"]
                model_vals = [row["home_win_prob"], row["draw_prob"], row["away_win_prob"]]
                market_vals = [mc["home"]["market_implied_pct"], mc["draw"]["market_implied_pct"], mc["away"]["market_implied_pct"]]
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(name="Model", x=outcomes, y=model_vals, marker_color="#00E5FF"))
                fig_cmp.add_trace(go.Bar(name="Market Fair", x=outcomes, y=market_vals, marker_color="#7C3AED"))
                fig_cmp.update_layout(barmode="group", title="Model vs Market Probabilities", yaxis_title="Probability (%)")
                st.plotly_chart(fig_cmp, use_container_width=True)
            except Exception:
                st.caption("Comparison chart unavailable.")

    with tab_narrative:
        st.write(row.get("scouting_narrative", "Narrative unavailable."))
        if row.get("reasons_for"):
            st.write("**Reasons For:**")
            for r in row["reasons_for"]:
                st.write(f"- {r}")
        if row.get("reasons_against"):
            st.write("**Reasons Against:**")
            for r in row["reasons_against"]:
                st.write(f"- {r}")
        st.caption("Note: Past accuracy does not guarantee future results. Markets adapt. Treat as probabilistic estimates only.")

    with tab_report:
        try:
            oh = _safe_float(row.get("home_odd"))
            od = _safe_float(row.get("draw_odd"))
            oa = _safe_float(row.get("away_odd"))
            if oh > 1 and od > 1 and oa > 1:
                report_md = render_match_report(
                    home_team=row["home_team"],
                    away_team=row["away_team"],
                    league=row.get("competition_name", ""),
                    match_date=row.get("start_time", datetime.now(timezone.utc).isoformat()),
                    model_home_prob=row["home_win_prob"] / 100,
                    model_draw_prob=row["draw_prob"] / 100,
                    model_away_prob=row["away_win_prob"] / 100,
                    expected_home_goals=row["expected_home_goals"],
                    expected_away_goals=row["expected_away_goals"],
                    odds_home=oh,
                    odds_draw=od,
                    odds_away=oa,
                    confidence="high" if row["confidence_score"] >= 60 else ("medium" if row["confidence_score"] >= 40 else "low"),
                    data_grade=row.get("data_grade", "C"),
                    model_disagreement_pts=(1 - row.get("model_agreement_score", 0.5)) * 100,
                    home_elo=row.get("elo_home"),
                    away_elo=row.get("elo_away"),
                    reasons_for=row.get("reasons_for", []),
                    reasons_against=row.get("reasons_against", []),
                )
                st.markdown(report_md)
            else:
                st.info("Enter bookmaker odds to generate full report.")
        except Exception as ex:
            st.info(f"Report generation unavailable: {ex}")


# ---------------------------------------------------------------------------
# Page: Today's Value Bets Dashboard
# ---------------------------------------------------------------------------

def render_value_bets_dashboard():
    st.markdown('<div class="main-header">Institutional Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Poisson GLM · Bayesian · ELO · Monte Carlo · Ensemble — Automated EV Ranking</div>',
                unsafe_allow_html=True)

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    preds = _sorted_predictions()
    with col_m1:
        st.metric("Total Analyzed", len(preds))
    with col_m2:
        tiers = {"LOCK": 0, "STRONG": 0, "VALUE": 0}
        for p in preds:
            t = p.get("confidence_tier")
            if t in tiers:
                tiers[t] += 1
        st.metric("Value Bets", f'{tiers["LOCK"]+tiers["STRONG"]+tiers["VALUE"]}', delta="LOCK/STRONG/VALUE")
    with col_m3:
        no_bet = sum(1 for p in preds if p.get("confidence_tier") == "NO_BET")
        st.metric("NO BET", no_bet)
    with col_m4:
        avg_ev = np.mean([p.get("ev_pct", 0) for p in preds]) if preds else 0
        st.metric("Avg EV", f"{avg_ev:+.1f}%")
    with col_m5:
        avg_conf = np.mean([p.get("confidence_score", 0) for p in preds]) if preds else 0
        st.metric("Avg Confidence", f"{avg_conf:.0f}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    if preds:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            ev_vals = [p.get("ev_pct", 0) for p in preds if p.get("ev_pct", 0) != 0]
            if ev_vals:
                fig_ev = px.histogram(
                    x=ev_vals,
                    nbins=20,
                    title="EV % Distribution",
                    labels={"x": "Expected Value (%)", "y": "Count"},
                    color_discrete_sequence=["#00E5FF"],
                )
                fig_ev.add_vline(x=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig_ev, use_container_width=True)
        with chart_col2:
            tier_counts = {}
            for p in preds:
                t = p.get("confidence_tier", "NO_BET")
                tier_counts[t] = tier_counts.get(t, 0) + 1
            if tier_counts:
                fig_tier = px.pie(
                    names=list(tier_counts.keys()),
                    values=list(tier_counts.values()),
                    title="Prediction Tier Breakdown",
                    color=list(tier_counts.keys()),
                    color_discrete_map={
                        "LOCK": "#EF4444",
                        "STRONG": "#F59E0B",
                        "VALUE": "#22C55E",
                        "LEAN": "#7C3AED",
                        "NO_BET": "#64748B",
                    },
                )
                st.plotly_chart(fig_tier, use_container_width=True)

    st.subheader("Top Value Bets (Ranked by Expected Value)")
    df = pd.DataFrame(preds) if preds else pd.DataFrame()
    if not df.empty:
        col_f1, col_f2, col_f3, col_f4 = st.columns([2, 2, 2, 3])
        with col_f1:
            league_filter = st.multiselect("League", options=TOP_LEAGUES, default=st.session_state.league_filter, key="val_league")
        with col_f2:
            day_mode = st.selectbox("Day", ["Today", "Tomorrow", "Next 3 Days", "This Week", "All Days"],
                                    index=4, key="val_day")
        with col_f3:
            tier_filter = st.multiselect("Tier", options=["LOCK", "STRONG", "VALUE", "LEAN", "NO_BET"],
                                         default=["LOCK", "STRONG", "VALUE"], key="val_tier")
        with col_f4:
            search_term = st.text_input("Search", placeholder="Filter by team or league...", key="val_search")

        df["_dt"] = df["start_time"].apply(_parse_start_time)
        now_utc = datetime.now(timezone.utc)
        df["_day"] = df["_dt"].apply(lambda d: _day_label(d, now_utc))

        if day_mode == "Today":
            mask = df["_day"] == "Today"
        elif day_mode == "Tomorrow":
            mask = df["_day"] == "Tomorrow"
        elif day_mode == "Next 3 Days":
            mask = df["_dt"].apply(lambda d: d is not None and 0 <= (d.date() - now_utc.date()).days <= 3)
        elif day_mode == "This Week":
            mask = df["_dt"].apply(lambda d: d is not None and 0 <= (d.date() - now_utc.date()).days <= 7)
        else:
            mask = pd.Series([True] * len(df))
        df = df[mask].copy()

        if league_filter:
            df = df[df["competition_name"].apply(lambda c: any(l.lower() in str(c).lower() for l in league_filter))].copy()
        if tier_filter:
            df = df[df["confidence_tier"].isin(tier_filter)].copy()
        if search_term:
            df = df[df["match_label"].str.contains(search_term, case=False, na=False) |
                    df["competition_name"].str.contains(search_term, case=False, na=False)].copy()

        df = df.sort_values(by="ev_pct", ascending=False)
        _render_top_value_bets_table(df)

        actionable = [
            r for r in df.to_dict("records")
            if r.get("confidence_tier") in ("LOCK", "STRONG", "VALUE")
            and _outcome_odds(r) > 1.0
            and _outcome_prob(r) > 0
            and _safe_float(r.get("stake_suggestion_pct")) > 0
        ]
        if actionable:
            with st.expander("Portfolio Simultaneous Kelly & Monte Carlo Simulation (5,000 trials)", expanded=True):
                raw_stakes = [_safe_float(r.get("stake_suggestion_pct")) / 100.0 for r in actionable]
                max_exp = st.slider("Max Simultaneous Exposure (% Bankroll)", 5, 50, 25, 5, key="dash_max_exp") / 100.0
                scaled_stakes = kelly_simultaneous_scale(raw_stakes, max_total_exposure=max_exp)
                sim_bets = [
                    {
                        "prob": _outcome_prob(r) / 100.0,
                        "odds": _outcome_odds(r),
                        "stake_fraction": sf,
                    }
                    for r, sf in zip(actionable, scaled_stakes)
                ]
                sim = simulate_bankroll_paths(sim_bets, starting_bankroll=1000.0, n_sims=5000, seed=42)
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                with sc1:
                    st.metric("Active Picks", sim["n_bets"], delta=f"Exposure {sum(scaled_stakes)*100:.1f}%")
                with sc2:
                    st.metric("Expected Bankroll", f"${sim['mean_ending_bankroll']:.2f}", delta=f"{sim['expected_roi_pct']:+.1f}% ROI")
                with sc3:
                    st.metric("Median (P50)", f"${sim['median_ending_bankroll']:.2f}")
                with sc4:
                    st.metric("Prob of Profit", f"{sim['prob_profit_pct']:.1f}%")
                with sc5:
                    st.metric("20% Drawdown Risk", f"{sim['prob_drawdown_20pct']:.1f}%", delta=f"Sharpe {sim['sharpe_ratio']:.2f}")

                bands = sim.get("percentile_bands") or {}
                if bands:
                    steps_x = list(range(len(bands["p50"])))
                    fig_mc = go.Figure()
                    fig_mc.add_trace(go.Scatter(x=steps_x, y=bands["p95"], mode="lines", line={"width": 0}, showlegend=False))
                    fig_mc.add_trace(go.Scatter(x=steps_x, y=bands["p5"], mode="lines", line={"width": 0}, fill="tonexty", fillcolor="rgba(0,229,255,0.12)", name="5th–95th %ile"))
                    fig_mc.add_trace(go.Scatter(x=steps_x, y=bands["p50"], mode="lines+markers", line={"color": "#00E5FF", "width": 2.5}, name="Median Bankroll"))
                    fig_mc.add_hline(y=1000.0, line_dash="dash", line_color="gray")
                    fig_mc.update_layout(title="Simulated Bankroll Paths ($1,000 Base)", xaxis_title="Bet Sequence", yaxis_title="Bankroll ($)")
                    st.plotly_chart(fig_mc, use_container_width=True)

                # Optimal Parlay / Accumulator Optimizer
                parlay_legs = [
                    {
                        "match_label": r["match_label"],
                        "selection": f"{r['best_outcome'].upper()} ({r['home_team']} vs {r['away_team']})",
                        "model_prob": _outcome_prob(r) / 100.0,
                        "offered_odds": _outcome_odds(r),
                        "ev_pct": _safe_float(r.get("ev_pct")),
                    }
                    for r in actionable
                ]
                parlay = build_optimal_parlay(parlay_legs, max_legs=4)
                if parlay.get("available"):
                    st.markdown("**Optimal Independent +EV Parlay (Quarter-Kelly)**")
                    pc1, pc2, pc3, pc4 = st.columns(4)
                    with pc1:
                        st.metric("Legs", parlay["n_legs"])
                    with pc2:
                        st.metric("Combined Odds", f"{parlay['combined_odds']:.2f}", delta=f"Fair {parlay['fair_combined_odds']:.2f}")
                    with pc3:
                        st.metric("Parlay Prob", f"{parlay['combined_prob_pct']:.1f}%")
                    with pc4:
                        st.metric("Parlay EV", f"{parlay['parlay_ev_pct']:+.1f}%", delta=f"Stake {parlay['recommended_stake_pct']:.2f}%")
                    st.dataframe(pd.DataFrame(parlay["legs"]), use_container_width=True, hide_index=True)

        with st.expander("Download Full Analysis"):
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv, file_name="value_bets.csv", mime="text/csv")
            json_data = json.dumps(preds, default=str, indent=2).encode("utf-8")
            st.download_button("Download JSON", data=json_data, file_name="predictions_session.json", mime="application/json")
            try:
                google_report = st.session_state.get("google_search_report") or {}
                web_report = st.session_state.get("force_gather_report") or {}
                try:
                    dashboard_pdf = build_dashboard_pdf(
                        preds,
                        google_context=google_report.get("results"),
                        web_context=web_report.get("public_urls"),
                    )
                except TypeError as ex:
                    if "unexpected keyword argument" not in str(ex):
                        raise
                    dashboard_pdf = build_dashboard_pdf(preds)
                st.download_button(
                    "Download Full Dashboard PDF",
                    data=dashboard_pdf,
                    file_name="predictbet_dashboard_report.pdf",
                    mime="application/pdf",
                    key="btn_dashboard_pdf",
                )
            except Exception as ex:
                st.caption(f"Dashboard PDF unavailable: {ex}")

        if not df.empty:
            selected = st.selectbox("Select match for deep analysis", options=df["match_label"].tolist(), index=0, key="val_select")
            sel_row = df[df["match_label"] == selected]
            if not sel_row.empty:
                _render_match_detail(sel_row.iloc[0].to_dict())
    else:
        st.info("No predictions available. Go to **Betika Fixtures** and click **Auto-Scan All Fixtures**, or use **Manual Input** to build models.")


# ---------------------------------------------------------------------------
# Page: Match Analyzer
# ---------------------------------------------------------------------------

def render_match_analyzer():
    st.markdown('<div class="main-header">Match Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Deep-dive analysis with multi-model ensemble, team comparison, and EV quantification</div>',
                unsafe_allow_html=True)

    tab_source, tab_manual = st.tabs(["From Feed", "Manual Input"])

    with tab_source:
        sorted_preds = _sorted_predictions()
        if not sorted_preds:
            st.info("No predictions in feed. Use Manual Input or Betika Fixtures to add matches.")
        else:
            labels = [f"[{p.get('confidence_tier', 'NO_BET')}] {p['home_team']} vs {p['away_team']}" for p in sorted_preds]
            sel_label = st.selectbox("Choose fixture", options=labels, key="analyzer_feed_select")
            idx = labels.index(sel_label) if sel_label in labels else 0
            selected_pred = sorted_preds[idx]
            if st.button("Re-Scan This Match", type="primary"):
                with st.spinner(f"Re-scanning {sel_label}..."):
                    try:
                        oh = _safe_float(selected_pred.get("home_odd", 0))
                        od = _safe_float(selected_pred.get("draw_odd", 0))
                        oa = _safe_float(selected_pred.get("away_odd", 0))
                        rec = _build_match_model(
                            selected_pred["home_team"], selected_pred["away_team"], oh, od, oa,
                            decay=_safe_float(st.session_state.get("default_decay"), 0.92),
                            shrinkage_k=_safe_float(st.session_state.get("default_shrinkage_k"), 6.0),
                            home_advantage=_safe_float(st.session_state.get("default_home_adv"), 1.0),
                        )
                        rec["start_time"] = selected_pred.get("start_time", "")
                        rec["competition_name"] = selected_pred.get("competition_name", "")
                        rec["category"] = selected_pred.get("category", "")
                        _upsert_predictions([rec])
                        st.success("Match re-scanned.")
                        st.rerun()
                    except Exception as ex:
                        st.error(str(ex))
            if sorted_preds:
                _render_match_detail(selected_pred)

    with tab_manual:
        colh, cola = st.columns(2)
        with colh:
            home_name = st.text_input("Home Team Name", "Arsenal", key="manual_home")
        with cola:
            away_name = st.text_input("Away Team Name", "Chelsea", key="manual_away")

        with st.expander("Model Parameters", expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                decay = st.slider("Recency Decay", 0.50, 1.00, 0.92, 0.01, key="manual_decay")
            with c2:
                shrinkage_k = st.slider("Bayesian Shrinkage K", 0.1, 20.0, 6.0, 0.5, key="manual_k")
            with c3:
                home_adv = st.slider("Home Advantage", 0.5, 2.0, 1.0, 0.05, key="manual_hadv")

        with st.expander("Bookmaker Odds (Optional)", expanded=False):
            o1, o2, o3 = st.columns(3)
            with o1:
                odds_h = st.number_input("Home Odds", min_value=1.0, value=2.10, step=0.05, key="manual_oh")
            with o2:
                odds_d = st.number_input("Draw Odds", min_value=1.0, value=3.40, step=0.05, key="manual_od")
            with o3:
                odds_a = st.number_input("Away Odds", min_value=1.0, value=3.60, step=0.05, key="manual_oa")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            build = st.button("Build Model", type="primary", use_container_width=True, key="manual_build")
        with col_b2:
            add_to_feed = st.checkbox("Add to Feed", value=True, key="manual_add_feed")

        if build:
            with st.spinner(f"Building model for {home_name} vs {away_name}..."):
                try:
                    rec = _build_match_model(home_name, away_name, odds_h, odds_d, odds_a, decay, shrinkage_k, home_adv)
                    if add_to_feed:
                        _upsert_predictions([rec])
                        st.success(f"Model built and updated in feed ({len(st.session_state.predictions)} total).")
                    else:
                        st.success("Model built.")
                    _render_match_detail(rec)
                except Exception as ex:
                    st.error(f"Error: {ex}")


# ---------------------------------------------------------------------------
# Page: Betika Fixtures (Today's Fixtures + Live)
# ---------------------------------------------------------------------------

def render_betika_fixtures():
    st.markdown('<div class="main-header">Today\'s Fixtures & Live Matches</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated ingestion from Betika (betika.com/en-ke) — normalize, filter, one-click analyze</div>',
                unsafe_allow_html=True)

    tab_up, tab_live, tab_espn = st.tabs(["Betika Today's Fixtures", "Betika Live Matches", "ESPN Global (20+ Leagues)"])

    @st.cache_data(ttl=300)
    def _load_upcoming(_key: str = "upcoming_v1") -> list[dict]:
        betika = BetikaClient()
        return betika.get_all_fixtures()

    @st.cache_data(ttl=60)
    def _load_live(_key: str = "live_v1") -> list[dict]:
        betika = BetikaClient()
        return betika.get_live_matches() or []

    @st.cache_data(ttl=180)
    def _load_espn_global(leagues: tuple[str, ...]) -> list[dict]:
        return ESPNGlobalScanner().scan_all_leagues(list(leagues))

    with tab_up:
        try:
            fixtures = _load_upcoming()
            if not fixtures:
                st.warning("No upcoming fixtures available.")
            else:
                fallback_count = sum(
                    1 for fixture in fixtures
                    if fixture.get("ingestion_source") == "espn_fallback"
                )
                if fallback_count:
                    st.warning(
                        f"Betika returned a blocked/error response. "
                        f"Showing {fallback_count} ESPN fallback fixtures."
                    )
                stale_count = sum(
                    1 for fixture in fixtures
                    if fixture.get("ingestion_source") == "betika_stale"
                )
                if stale_count:
                    st.warning(
                        f"Betika circuit is open and ESPN fallback unavailable. "
                        f"Showing {stale_count} last-known-good Betika fixtures."
                    )
                df = pd.DataFrame(fixtures).reindex(
                    columns=["match_id", "home_team", "away_team", "start_time",
                             "competition_name", "home_odd", "draw_odd", "away_odd", "category"]
                )
                league_opts = sorted(df["competition_name"].dropna().unique().tolist())
                col_f1, col_f2, col_f3 = st.columns([2, 2, 2])
                with col_f1:
                    f_league = st.multiselect("Filter league", options=league_opts, key="up_league_filter")
                with col_f2:
                    f_search = st.text_input("Search team", key="up_team_search", placeholder="Type team name...")
                with col_f3:
                    only_odds = st.checkbox("Only with odds", value=True, key="up_only_odds")
                if f_league:
                    df = df[df["competition_name"].isin(f_league)]
                if f_search:
                    df = df[df["home_team"].str.contains(f_search, case=False, na=False) |
                            df["away_team"].str.contains(f_search, case=False, na=False)]
                if only_odds:
                    df = df[df["home_odd"].notna() & df["draw_odd"].notna() & df["away_odd"].notna()]
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(f"Showing {len(df)} fixtures")
                if st.session_state.get("auto_analyze", False) and not st.session_state.get("auto_analyze_running", False):
                    st.session_state.auto_analyze_running = True
                    progress = st.progress(0.0, text="Auto-analyzing all fixtures...")
                    results = []
                    errors = []
                    for i, (idx, row) in enumerate(df.iterrows()):
                        rec = _analyze_fixture_row(row)
                        if rec and "_error" not in rec:
                            results.append(rec)
                        elif rec and "_error" in rec:
                            errors.append(rec["_error"])
                        progress.progress((i + 1) / len(df), text=f"Processed {i + 1}/{len(df)}")
                    st.session_state.predictions.extend(results)
                    st.session_state.auto_analyze_running = False
                    if errors:
                        st.warning(f"Auto-analyzed: added {len(results)}, {len(errors)} failed.")
                    else:
                        st.success(f"Auto-analyzed {len(results)} fixtures. Results are now in the feed.")
                    progress.progress(1.0, text="Done.")
                _batch_analyze(df, "Today")
        except Exception as ex:
            st.error(f"Error fetching upcoming fixtures: {ex}")

    with tab_live:
        try:
            live = _load_live()
            if not live:
                st.warning("No live matches currently.")
            else:
                fallback_count = sum(
                    1 for fixture in live
                    if fixture.get("ingestion_source") == "espn_fallback"
                )
                if fallback_count:
                    st.warning(
                        f"Betika returned a blocked/error response. "
                        f"Showing {fallback_count} ESPN live fallback fixtures."
                    )
                stale_count = sum(
                    1 for fixture in live
                    if fixture.get("ingestion_source") == "betika_stale"
                )
                if stale_count:
                    st.warning(
                        f"Betika circuit is open and ESPN fallback unavailable. "
                        f"Showing {stale_count} last-known-good Betika live fixtures."
                    )
                df = pd.DataFrame(live).reindex(
                    columns=["match_id", "home_team", "away_team", "start_time",
                             "competition_name", "home_odd", "draw_odd", "away_odd", "category"]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(f"Showing {len(df)} live matches")
                if st.session_state.get("auto_analyze", False) and not st.session_state.get("auto_analyze_running", False):
                    st.session_state.auto_analyze_running = True
                    progress = st.progress(0.0, text="Auto-analyzing live matches...")
                    results = []
                    errors = []
                    for i, (idx, row) in enumerate(df.iterrows()):
                        rec = _analyze_fixture_row(row)
                        if rec and "_error" not in rec:
                            results.append(rec)
                        elif rec and "_error" in rec:
                            errors.append(rec["_error"])
                        progress.progress((i + 1) / len(df), text=f"Processed {i + 1}/{len(df)}")
                    st.session_state.predictions.extend(results)
                    st.session_state.auto_analyze_running = False
                    if errors:
                        st.warning(f"Auto-analyzed: added {len(results)}, {len(errors)} failed.")
                    else:
                        st.success(f"Auto-analyzed {len(results)} live matches. Results are now in the feed.")
                    progress.progress(1.0, text="Done.")
                _batch_analyze(df, "Live")
        except Exception as ex:
            st.error(f"Error fetching live matches: {ex}")

    with tab_espn:
        sel_leagues = st.multiselect(
            "Leagues to Scrape",
            options=list(GLOBAL_ESPN_LEAGUES.keys()),
            default=["eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "uefa.champions"],
            format_func=lambda k: f"{GLOBAL_ESPN_LEAGUES.get(k, k)} ({k})",
            key="espn_global_leagues",
        )
        if st.button("Scan Global ESPN Leagues", type="primary", key="btn_espn_scan") or sel_leagues:
            try:
                espn_fx = _load_espn_global(tuple(sel_leagues))
                if not espn_fx:
                    st.info("No ESPN scoreboard fixtures returned for selected leagues right now.")
                else:
                    df_e = pd.DataFrame(espn_fx)
                    cols = [c for c in ["match_id", "home_team", "away_team", "start_time", "competition_name",
                                        "status_detail", "home_odd", "draw_odd", "away_odd", "venue", "league_slug", "espn_event_id"] if c in df_e.columns]
                    st.dataframe(df_e[cols], use_container_width=True, hide_index=True)
                    st.caption(f"Scraped {len(df_e)} global fixtures across {len(sel_leagues)} leagues")
                    _batch_analyze(df_e, "ESPN_Global")
            except Exception as ex:
                st.error(f"ESPN global scan failed: {ex}")


def _analyze_fixture_row(row, decay: float = 0.92, shrinkage_k: float = 6.0, home_advantage: float = 1.0) -> Optional[dict]:
    try:
        fixture = dict(row)
        return _scan_fixture_worker(fixture, decay=decay, shrinkage_k=shrinkage_k, home_advantage=home_advantage)
    except Exception as ex:
        return {"_error": f"{row['home_team']} vs {row['away_team']}: {str(ex)[:120]}"}


def _parallel_scan_df(df: pd.DataFrame, progress_label: str = "Analyzing") -> tuple[list[dict], list[str]]:
    decay = _safe_float(st.session_state.get("default_decay"), 0.92)
    shrinkage_k = _safe_float(st.session_state.get("default_shrinkage_k"), 6.0)
    home_adv = _safe_float(st.session_state.get("default_home_adv"), 1.0)
    fixtures = df.to_dict("records")
    total = len(fixtures)
    progress = st.progress(0.0, text=f"{progress_label} 0/{total}...")
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {
            pool.submit(_scan_fixture_worker, fx, decay, shrinkage_k, home_adv): fx
            for fx in fixtures
        }
        done_count = 0
        for fut in concurrent.futures.as_completed(future_map):
            done_count += 1
            rec = fut.result()
            if rec and "_error" not in rec:
                results.append(rec)
            elif rec and "_error" in rec:
                errors.append(rec["_error"])
            progress.progress(done_count / max(total, 1), text=f"{progress_label} {done_count}/{total}")
    progress.progress(1.0, text="Done.")
    return results, errors


def _batch_analyze(df: pd.DataFrame, context: str):
    if df.empty:
        return
    st.markdown(f"**Build Market Models for {context} Fixtures**")
    col_a1, col_a2, col_a3 = st.columns([2, 2, 2])
    with col_a1:
        if st.button(f"Auto-Scan All {context} Fixtures", key=f"btn_{context}_auto", type="primary"):
            results, errors = _parallel_scan_df(df, f"Scanning {context} fixtures")
            _upsert_predictions(results)
            if errors:
                st.warning(f"Updated {len(results)} predictions. {len(errors)} failed:\n" + "\n".join(errors[:10]))
            else:
                st.success(f"Updated {len(results)} predictions in the feed.")
    with col_a2:
        st.caption(f"Total fixtures available: {len(df)}")
    with col_a3:
        st.caption(f"Currently in feed: {len(_sorted_predictions())}")

    options = [f"{r.home_team} vs {r.away_team} — {r.competition_name}" for r in df.itertuples()]
    selected = st.multiselect("Select fixtures to analyze", options=options, key=f"sel_{context}_batch")
    if selected and st.button("Analyze Selected", key=f"btn_{context}_batch", type="primary"):
        sel_indices = [options.index(s) for s in selected]
        results, errors = _parallel_scan_df(df.iloc[sel_indices], "Analyzing selected")
        _upsert_predictions(results)
        if errors:
            st.warning(f"Updated {len(results)} predictions. {len(errors)} failed:\n" + "\n".join(errors[:10]))
        else:
            st.success(f"Updated {len(results)} predictions in the feed. Open Dashboard to view.")


# ---------------------------------------------------------------------------
# Page: Historical Performance
# ---------------------------------------------------------------------------

def _settled_bets_from_df(df_bt: pd.DataFrame) -> list:
    """Convert an uploaded backtest DataFrame into SettledBet records."""
    from backend.backtest import SettledBet
    bets = []
    for i, r in enumerate(df_bt.to_dict("records")):
        label = str(r.get("match_label", "") if pd.notna(r.get("match_label")) else "")
        has_home = pd.notna(r.get("home_team")) and bool(str(r.get("home_team")).strip())
        has_away = pd.notna(r.get("away_team")) and bool(str(r.get("away_team")).strip())
        if " vs " in label and not (has_home and has_away):
            parts = label.split(" vs ", 1)
            ht, at = parts[0].strip(), parts[1].strip()
        else:
            ht = str(r.get("home_team")).strip() if has_home else f"Home {i+1}"
            at = str(r.get("away_team")).strip() if has_away else f"Away {i+1}"
        bets.append(
            SettledBet(
                date=str(r.get("date", r.get("match_date", ""))),
                home_team=ht,
                away_team=at,
                outcome_backed=str(r.get("outcome_backed", "H")).strip().upper(),
                model_prob=float(r.get("model_prob", 0.5)),
                odds_taken=float(r.get("odds_taken", 2.0)),
                actual_result=str(r.get("actual_result", "H")).strip().upper(),
                market_prob_home=float(r["market_prob_home"]) if pd.notna(r.get("market_prob_home")) else None,
                market_prob_draw=float(r["market_prob_draw"]) if pd.notna(r.get("market_prob_draw")) else None,
                market_prob_away=float(r["market_prob_away"]) if pd.notna(r.get("market_prob_away")) else None,
                closing_odds=float(r["closing_odds"]) if pd.notna(r.get("closing_odds")) else None,
                stake_fraction=float(r["stake_fraction"]) if pd.notna(r.get("stake_fraction")) else None,
            )
        )
    return bets


def render_historical_performance():
    st.markdown('<div class="main-header">Historical Performance & Backtesting</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Live SQLite Prediction Ledger · Calibration Reliability Curve · Settled Bet Backtesting</div>',
                unsafe_allow_html=True)

    ledger = PredictionLedger()
    summary = ledger.ledger_summary()
    cal = ledger.calibration_report()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Logged Predictions", summary.get("total_predictions", 0))
    with k2:
        st.metric("Settled", summary.get("scored_predictions", 0))
    with k3:
        st.metric("Brier Score", f"{cal['brier_score']:.4f}" if cal.get("brier_score") is not None else "Pending (<20)")
    with k4:
        st.metric("Log Loss", f"{cal['log_loss']:.4f}" if cal.get("log_loss") is not None else "Pending (<20)")

    tab_ledger, tab_settle, tab_upload, tab_fduk = st.tabs([
        "Calibration & Ledger", "Settle Pending Matches", "Backtest Settled CSV/JSON", "Live Historical Sync (football-data.co.uk)"
    ])

    with tab_ledger:
        cal_table = cal.get("calibration_table") or {}
        if cal_table:
            mids = [v["predicted_midpoint"] for v in cal_table.values() if v.get("actual_hit_rate") is not None]
            acts = [v["actual_hit_rate"] for v in cal_table.values() if v.get("actual_hit_rate") is not None]
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line={"dash": "dash", "color": "gray"}))
            fig_cal.add_trace(go.Scatter(x=mids, y=acts, mode="lines+markers", name="Model Empirical", line={"color": "#00E5FF", "width": 3}))
            fig_cal.update_layout(title="Probability Calibration Reliability Diagram", xaxis_title="Predicted Probability", yaxis_title="Empirical Win Rate")
            st.plotly_chart(fig_cal, use_container_width=True)
        else:
            st.info(cal.get("note", "Score at least 20 predictions in the ledger to plot the calibration curve."))

        recent = ledger.list_predictions(limit=50)
        if recent:
            st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)

    with tab_settle:
        pending = ledger.list_predictions(limit=50, pending_only=True)
        if not pending:
            st.info("No pending predictions in the ledger awaiting settlement.")
        else:
            opts = [f"#{r['id']} — {r['home_team']} vs {r['away_team']} (H {r['home_win_prob']:.0%} / D {r['draw_prob']:.0%} / A {r['away_win_prob']:.0%})" for r in pending]
            sel = st.selectbox("Select prediction to settle", opts, key="ledger_settle_sel")
            sel_row = pending[opts.index(sel)]
            sc1, sc2 = st.columns(2)
            with sc1:
                hg = st.number_input("Actual Home Goals", min_value=0, value=1, step=1, key="settle_hg")
            with sc2:
                ag = st.number_input("Actual Away Goals", min_value=0, value=0, step=1, key="settle_ag")
            actual_res = "H" if hg > ag else ("D" if hg == ag else "A")
            if st.button(f"Record Result ({actual_res})", type="primary", key="btn_record_ledger"):
                ledger.record_result(sel_row["id"], actual_res)
                st.success(f"Recorded {actual_res} ({hg}-{ag}) for {sel_row['home_team']} vs {sel_row['away_team']}.")
                st.rerun()

    with tab_upload:
        st.caption("Upload historical settled bets (CSV or JSON with columns: date, home_team, away_team, outcome_backed, model_prob, odds_taken, actual_result) for full ROI, Kelly, and CLV analysis.")
        uploaded = st.file_uploader("Upload Settled Bets", type=["csv", "json"], key="bt_upload")
        if uploaded is not None:
            try:
                from backend.backtest import full_accuracy_report, SettledBet
                if uploaded.name.endswith(".json"):
                    raw = json.loads(uploaded.read().decode("utf-8"))
                    df_bt = pd.DataFrame(raw)
                else:
                    df_bt = pd.read_csv(uploaded)
                bets = _settled_bets_from_df(df_bt)
                report = full_accuracy_report(bets)
                st.json(report)
            except Exception as ex:
                st.error(f"Backtest error: {ex}")

    with tab_fduk:
        st.caption("Download real historical matches + closing Pinnacle/Bet365 odds from football-data.co.uk and run leakage-free walk-forward backtesting.")
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            sel_div = st.selectbox(
                "League Division",
                options=list(FOOTBALL_DATA_UK_DIVISIONS.keys()),
                format_func=lambda k: f"{FOOTBALL_DATA_UK_DIVISIONS[k][0]} ({k})",
                key="fduk_div",
            )
        with fc2:
            n_seasons = st.slider("Seasons", 1, 3, 1, key="fduk_seasons")
        with fc3:
            min_edge_bt = st.slider("Min Shin Edge (%)", 0.5, 10.0, 2.5, 0.5, key="fduk_min_edge")
        if st.button("Run Walk-Forward Historical Backtest", type="primary", key="btn_fduk_bt"):
            with st.spinner(f"Scraping {sel_div} historical CSVs and running walk-forward backtest..."):
                rows = FootballDataUKScraper().fetch_training_dataset([sel_div], n_seasons=n_seasons)
                bt_res = run_fduk_rolling_backtest(rows, min_edge_pct=min_edge_bt)
            if bt_res.get("status") != "ok":
                st.warning(f"Backtest status: {bt_res.get('status')} (matches fetched: {len(rows)})")
            else:
                b1, b2, b3, b4, b5 = st.columns(5)
                with b1:
                    st.metric("Evaluated", bt_res["n_evaluated"])
                with b2:
                    st.metric("Bets Taken", bt_res["bets_taken"], delta=f"Win {bt_res['hit_rate_pct']:.1f}%")
                with b3:
                    st.metric("ROI %", f"{bt_res['roi_pct']:+.2f}%")
                with b4:
                    st.metric("Ending Bankroll", f"${bt_res['ending_bankroll']:.2f}")
                with b5:
                    st.metric("Brier / LogLoss", f"{bt_res['brier_score']:.4f}", delta=f"LL {bt_res['log_loss']:.4f}")
                eq = bt_res.get("equity_curve") or []
                if len(eq) > 1:
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(y=eq, mode="lines", name="Bankroll ($)", line={"color": "#00E5FF", "width": 2.5}))
                    fig_eq.add_hline(y=1000.0, line_dash="dash", line_color="gray")
                    fig_eq.update_layout(title=f"Walk-Forward Equity Curve — {FOOTBALL_DATA_UK_DIVISIONS[sel_div][0]}", xaxis_title="Bet #", yaxis_title="Bankroll ($)")
                    st.plotly_chart(fig_eq, use_container_width=True)
                if bt_res.get("sample_bets"):
                    st.dataframe(pd.DataFrame(bt_res["sample_bets"]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Team Intel
# ---------------------------------------------------------------------------

def render_google_search():
    st.markdown('<div class="main-header">Google Web Search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Public Google HTML search for team/player/news and general web research</div>',
        unsafe_allow_html=True,
    )
    st.warning(
        "This uses public Google HTML scraping. Google may block/captcha requests and "
        "may prohibit automated scraping under its terms. No captcha/auth bypass is attempted."
    )
    scope = st.selectbox(
        "Search scope",
        ["General web", "Team/player/news"],
        key="google_scope",
    )
    query = st.text_input("Search query", key="google_query", placeholder="e.g. Arsenal injury latest")
    limit = st.slider("Maximum results", 5, 50, 20, key="google_limit")
    if st.button("Search Google", type="primary", key="btn_google_search") and query:
        from backend.google_scraper import google_html_search
        effective_query = query
        if scope == "Team/player/news":
            effective_query = f"{query} football team player injury news"
        with st.spinner("Scraping public Google HTML..."):
            report = google_html_search(effective_query, limit=limit)
        st.session_state["google_search_report"] = report
    report = st.session_state.get("google_search_report")
    if report:
        status = report.get("status")
        if status == "ok":
            st.success(f"Found {report.get('result_count', 0)} results")
            results = report.get("results", [])
            if results:
                st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
                csv = pd.DataFrame(results).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Google Results CSV",
                    data=csv,
                    file_name="google_search_results.csv",
                    mime="text/csv",
                    key="btn_google_csv",
                )
        elif status == "blocked":
            st.error(report.get("error", "Google blocked the request"))
        elif status == "no_results":
            st.info("Google HTML returned no parseable results.")
        else:
            st.error(report.get("error", "Google search failed"))
        st.caption(report.get("terms_warning", ""))


def render_team_intel():
    st.markdown('<div class="main-header">Team Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Wikipedia overview · ELO · Squad value · Form momentum · H2H</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        query_home = st.text_input("Home Team", placeholder="e.g. Arsenal", key="team_intel_home")
    with col2:
        query_away = st.text_input("Away Team", placeholder="e.g. Chelsea", key="team_intel_away")

    if query_home and len(query_home) >= 2:
        try:
            espn = ESPNScraperClient()
            res = espn.search_team(query_home)
            if res:
                info = res[0]
                league = info.get("league", "N/A")
                team_id = info.get("id", "")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.write(f"**Name:** {info.get('name')}")
                    st.write(f"**League:** {league}")
                with col_b:
                    form = espn.fetch_recent_matches(team_id, league)
                    momentum = FormMomentumCalculator.calculate(form)
                    st.write(f"**Matches:** {form.matches_played}")
                    st.write(f"**Form:** {momentum.get('last_5_record', 'N/A')}")
                try:
                    elo = EloRatingScraper().get_club_elo(query_home, form=form)
                    st.write(f"**ELO:** {elo:.0f}")
                except Exception:
                    pass
        except Exception as ex:
            st.error(f"Error: {ex}")

    if query_away and len(query_away) >= 2:
        try:
            espn = ESPNScraperClient()
            res = espn.search_team(query_away)
            if res:
                info = res[0]
                league = info.get("league", "N/A")
                team_id = info.get("id", "")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.write(f"**Name:** {info.get('name')}")
                    st.write(f"**League:** {league}")
                with col_b:
                    form = espn.fetch_recent_matches(team_id, league)
                    momentum = FormMomentumCalculator.calculate(form)
                    st.write(f"**Matches:** {form.matches_played}")
                    st.write(f"**Form:** {momentum.get('last_5_record', 'N/A')}")
                try:
                    elo = EloRatingScraper().get_club_elo(query_away, form=form)
                    st.write(f"**ELO:** {elo:.0f}")
                except Exception:
                    pass
        except Exception as ex:
            st.error(f"Error: {ex}")


# ---------------------------------------------------------------------------
# Page: Betting Sites Directory
# ---------------------------------------------------------------------------

def render_data_sources():
    st.markdown('<div class="main-header">Global Betting Sites & Links Scraper</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Live Scraping, Data Cleaning, and Line Shopping from football_betting_sites.json</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        search_q = st.text_input("Search Betting Site or Domain", "")
    with col2:
        scrape_btn = st.button("⚡ Scrape All Links Now", type="primary")

    if scrape_btn:
        with st.spinner("Scraping all site links and cleaning data using pandas/polars..."):
            try:
                from backend.scraper import json_site_scraper
                report = json_site_scraper.scrape_all_sites(team_query=search_q if search_q else None, limit=30)
                st.session_state["scraped_sites_report"] = report
                st.success(f"Scraped {report.get('total_sites')} sites successfully!")
            except Exception as ex:
                st.error(f"Scraping error: {ex}")

    report = st.session_state.get("scraped_sites_report")
    if report:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Sites", report.get("total_sites", 0))
        with c2:
            st.metric("Successful Scrapes", report.get("successful_sites", 0))
        with c3:
            st.metric("Sites with Valid Odds", report.get("sites_with_odds", 0))
        with c4:
            st.metric("Failed / Blocked", report.get("failed_sites", 0))

        line_shop = report.get("line_shopping", {})
        if line_shop:
            st.subheader("💡 Best Line Shopping Odds Found Across Scraped Links")
            ls_col1, ls_col2, ls_col3 = st.columns(3)
            with ls_col1:
                bh = line_shop.get("best_home_odds")
                if bh:
                    st.metric("Best Home Odds", f"{bh.get('odd')}", delta=bh.get("site"))
            with ls_col2:
                bd = line_shop.get("best_draw_odds")
                if bd:
                    st.metric("Best Draw Odds", f"{bd.get('odd')}", delta=bd.get("site"))
            with ls_col3:
                ba = line_shop.get("best_away_odds")
                if ba:
                    st.metric("Best Away Odds", f"{ba.get('odd')}", delta=ba.get("site"))

            quotes = [
                {"site": d.get("name", ""), "home": d.get("home_odd"), "draw": d.get("draw_odd"), "away": d.get("away_odd")}
                for d in (report.get("sites_data") or [])
                if d.get("has_odds")
            ]
            arb = detect_arbitrage_1x2(quotes) if quotes else {"available": False}
            if arb.get("available"):
                if arb.get("is_arbitrage"):
                    st.success(f"⚡ ARBITRAGE DETECTED! Synthetic ROI: +{arb['arbitrage_roi_pct']:.2f}% | Stake split: {arb['stake_split_pct']}")
                else:
                    st.info(f"Synthetic Best-Price Overround across scraped books: {arb['synthetic_overround_pct']:+.2f}%")

        st.subheader("Cleaned & Validated Site Data Matrix")
        sites_data = report.get("sites_data", [])
        if sites_data and pd is not None:
            st.dataframe(pd.DataFrame(sites_data), use_container_width=True, hide_index=True)

    sites = betting_site_registry.search_sites(search_q)
    st.write(f"Showing **{len(sites)}** registered betting sites in JSON registry:")
    if pd is not None:
        st.dataframe(pd.DataFrame(sites), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: System Health & Automation Status
# ---------------------------------------------------------------------------

def render_system_health():
    st.markdown('<div class="main-header">System Health & Automation Status</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Operational metrics, data source status, and automation configuration</div>',
                unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Status", "Healthy", delta="Operational")
    with col2:
        st.metric("Predictions in Feed", len(_sorted_predictions()))
    with col3:
        st.metric("Betting Sites", len(betting_site_registry.get_all_sites()))
    with col4:
        last_ref = datetime.fromtimestamp(st.session_state.get("last_refresh", 0)).strftime("%H:%M:%S")
        st.metric("Last Refresh", last_ref)

    st.subheader("Automation Controls")
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        refresh_label = st.selectbox("Auto-refresh interval", options=list(REFRESH_OPTIONS.keys()), index=0)
        st.session_state.refresh_interval = REFRESH_OPTIONS[refresh_label]
    with col_a2:
        if st.button("Refresh Now", type="primary"):
            st.session_state.last_refresh = time.time()
            st.rerun()

    st.subheader("Data Sources & Status")
    try:
        from backend.source_status import SOURCE_STATUS
        st.json(SOURCE_STATUS.report())
    except Exception as ex:
        st.error(f"Source status unavailable: {ex}")
    sources = pd.DataFrame([
        {"Source": "Betika API", "Status": "Active", "Coverage": "East Africa fixtures, odds, live"},
        {"Source": "ESPN API", "Status": "Active", "Coverage": "Global team form, league averages"},
        {"Source": "Wikipedia", "Status": "Active", "Coverage": "Club overviews, managers, stadiums"},
        {"Source": "ClubELO / Empirical", "Status": "Active (fallback)", "Coverage": "Live ELO ratings"},
        {"Source": "yfinance", "Status": "Active", "Coverage": "Club stock / market cap"},
        {"Source": "ScraperCache (SQLite)", "Status": "Active", "Coverage": "Cached ESPN/Betika responses"},
        {"Source": "Poisson GLM (scipy)", "Status": "Active", "Coverage": "MLE attack/defense ratings"},
        {"Source": "statsmodels GLM", "Status": "Active", "Coverage": "Poisson regression ensemble"},
        {"Source": "sklearn Poisson", "Status": "Active", "Coverage": "Regularized Poisson ensemble"},
        {"Source": "aiBetModel Market Engine", "Status": "Active", "Coverage": "EV, Kelly, tier classification"},
        {"Source": "PredictionLedger", "Status": "Active", "Coverage": "SQLite audit trail, Brier, calibration"},
        {"Source": "PredictionPipelineV2", "Status": "Active", "Coverage": "Next-gen ensemble with ML + calibration"},
        {"Source": "PaperTradingTracker", "Status": "Active", "Coverage": "Bankroll simulation, P&L, hit rate"},
        {"Source": "Plotly Charts", "Status": "Active", "Coverage": "EV histograms, tier pies, gauges, P&L curves"},
        {"Source": "streamlit-option-menu", "Status": "Active", "Coverage": "Icon-based sidebar navigation"},
    ])
    st.dataframe(sources, use_container_width=True, hide_index=True)

    st.subheader("API-Key-Free Forced Gathering")
    force_home = st.text_input("Home team", value="Arsenal", key="force_home")
    force_away = st.text_input("Away team", value="Chelsea", key="force_away")
    force_league = st.text_input("League slug", value="eng.1", key="force_league")
    force_urls = st.text_area(
        "Additional public URLs (one per line)",
        value="",
        help="Public HTTP/HTTPS pages only. Authentication, paywalls, robots.txt restrictions, and private/internal URLs are not bypassed.",
    )
    include_catalog = st.checkbox("Gather every configured public source root page", value=True)
    if st.button("Force Gather All Public Sources", type="primary"):
        from backend.public_force import force_gather
        urls = [u.strip() for u in force_urls.splitlines() if u.strip()]
        with st.spinner("Gathering configured public sources and public URLs..."):
            report = force_gather(
                force_home,
                force_away,
                league_slug=force_league,
                urls=urls,
                include_catalog=include_catalog,
            )
        st.session_state["force_gather_report"] = report
        st.success(f"Gathered {report.get('url_count', 0)} public URLs")
        st.json(report)
    st.caption("No API key is used. Authentication/paywalls are not bypassed. robots.txt and private/internal URL protections remain active.")

    st.subheader("Live Calibration Metrics")
    from backend.live_metrics import LiveMetricsStore
    st.json(LiveMetricsStore().metrics())
    st.subheader("Immutable Audit Verification")
    from backend.audit_trail import AuditTrail
    st.json(AuditTrail().verify())

    st.subheader("Responsible Gambling Controls")
    from backend.responsible_gambling import ResponsibleGamblingStore
    rg = ResponsibleGamblingStore()
    session_limit = st.number_input("Session limit (minutes)", min_value=0, max_value=1440, value=0, step=15)
    loss_limit = st.number_input("Loss limit (currency units)", min_value=0.0, value=0.0, step=10.0)
    if st.button("Save responsible limits"):
        rg.set_limits("streamlit-default", int(session_limit), float(loss_limit))
        st.success("Limits saved.")
    cool_hours = st.number_input("Cooling-off (hours)", min_value=1.0, value=24.0, step=1.0)
    if st.button("Start cooling-off"):
        rg.cool_off("streamlit-default", float(cool_hours))
        st.warning("Cooling-off active.")
    st.json(rg.check("streamlit-default"))
    st.caption("Statistical estimates are not guarantees. Never stake money you cannot afford to lose.")

    st.subheader("Automation Log")
    log_entries = [f"[{datetime.now().strftime('%H:%M:%S')}] System initialized — {len(st.session_state.predictions)} predictions loaded"]
    st.text_area("Automation Log", value="\n".join(log_entries), height=120, disabled=True)


# ---------------------------------------------------------------------------
# Page: Bankroll & Portfolio
# ---------------------------------------------------------------------------

def render_bankroll_portfolio():
    st.markdown('<div class="main-header">Bankroll & Portfolio Tracker</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Paper trading, stake sizing, and portfolio analytics</div>',
                unsafe_allow_html=True)

    try:
        from backend.monitoring import PaperTradingTracker
        from backend.intelligence import PredictionLedger

        if "bankroll_tracker" not in st.session_state:
            st.session_state.bankroll_tracker = PaperTradingTracker(starting_bankroll=1000.0)

        tracker = st.session_state.bankroll_tracker
        ledger = PredictionLedger()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Starting Bankroll", f"${tracker.starting_bankroll:.2f}")
        with col2:
            st.metric("Current Bankroll", f"${tracker.bankroll:.2f}", delta=f"{tracker.bankroll - tracker.starting_bankroll:+.2f}")
        with col3:
            summary = tracker.summary()
            st.metric("Total P&L", f"${summary['total_pnl']:+.2f}", delta=f"ROI {summary['roi_pct']:+.1f}%")
        with col4:
            st.metric("Active Bets", summary["n_pending"], delta=f"Win rate {summary['hit_rate_pct']:.0f}%")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Place Paper Trade")
            preds = [p for p in _sorted_predictions() if p.get("confidence_tier") != "NO_BET" and _outcome_odds(p) > 1.0]
            if preds:
                options = [
                    f"[{p.get('confidence_tier', 'NO_BET')}] {p['home_team']} vs {p['away_team']} — {p.get('best_outcome', 'N/A').upper()} @ {_outcome_odds(p):.2f}"
                    for p in preds
                ]
                sel = st.selectbox("Select prediction", options=options, key="bankroll_sel")
                idx = options.index(sel) if sel in options else 0
                p = preds[idx]
                default_stake = max(0.1, min(10.0, float(p.get("stake_suggestion_pct", 1.0) or 1.0)))
                stake_pct = st.slider("Stake % of bankroll", 0.1, 10.0, default_stake, 0.1, key="bankroll_stake")
                backed_odds = _outcome_odds(p)
                backed_prob = _outcome_prob(p) / 100.0
                if st.button("Place Paper Bet", type="primary", use_container_width=True, key="bankroll_place"):
                    try:
                        tracker.record_bet(
                            p["match_label"],
                            p.get("best_outcome", "home"),
                            backed_prob,
                            backed_odds,
                            stake_pct / 100.0,
                        )
                        st.success(f"Placed paper bet: {p.get('best_outcome', '').upper()} @ {backed_odds:.2f} ({stake_pct:.1f}%).")
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Error placing bet: {ex}")
            else:
                st.info("No qualifying +EV predictions with odds available. Scan fixtures or analyze a match first.")

        with col_b:
            st.subheader("Settle Result")
            pending = [t for t in tracker._trades if t.result is None]
            if pending:
                settle_options = [f"{t.match_label} — {t.outcome.upper()}" for t in pending]
                settle_sel = st.selectbox("Pending bets", options=settle_options, key="bankroll_settle")
                settle_idx = settle_options.index(settle_sel) if settle_sel in settle_options else 0
                t = pending[settle_idx]
                result_choice = st.selectbox("Actual result", ["H", "D", "A"], key="bankroll_result")
                if st.button("Settle Bet", type="primary", use_container_width=True, key="bankroll_settle_btn"):
                    try:
                        tracker.settle(t.match_label, result_choice)
                        st.success("Bet settled.")
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Error settling bet: {ex}")
            else:
                st.info("No pending bets.")

        st.subheader("Trade History")
        history = [t for t in tracker._trades if t.result is not None]
        if history:
            pnl_series = [t.pnl or 0.0 for t in history]
            cumulative = np.cumsum(pnl_series)
            fig_pnl = go.Figure()
            fig_pnl.add_trace(go.Scatter(y=cumulative, mode="lines+markers", name="Cumulative P&L", line={"color": "#00E5FF"}))
            fig_pnl.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_pnl.update_layout(title="Cumulative P&L", xaxis_title="Trade #", yaxis_title="USD")
            st.plotly_chart(fig_pnl, use_container_width=True)

            hist_df = pd.DataFrame([
                {
                    "Match": t.match_label,
                    "Backed": t.outcome.upper(),
                    "Model Prob": f"{t.model_prob:.1%}",
                    "Odds": f"{t.odds_taken:.2f}",
                    "Stake %": f"{t.stake_fraction * 100:.1f}%",
                    "P&L": f"${t.pnl:+.2f}" if t.pnl else "—",
                    "Result": t.result,
                }
                for t in history
            ])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            if st.button("Clear History", key="bankroll_clear"):
                tracker._trades = [t for t in tracker._trades if t.result is None]
                st.success("History cleared.")
                st.rerun()
        else:
            st.caption("No settled trades yet.")

    except Exception as ex:
        st.error(f"Bankroll module unavailable: {ex}")


# ---------------------------------------------------------------------------
# Page: Settings
# ---------------------------------------------------------------------------

def render_settings():
    st.markdown('<div class="main-header">Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Model parameters, defaults, and preferences</div>',
                unsafe_allow_html=True)

    st.subheader("Model Defaults")
    c1, c2, c3 = st.columns(3)
    with c1:
        decay = st.slider("Recency Decay", 0.50, 1.00, 0.92, 0.01, key="set_decay")
        st.session_state["default_decay"] = decay
    with c2:
        shrinkage_k = st.slider("Bayesian Shrinkage K", 0.1, 20.0, 6.0, 0.5, key="set_k")
        st.session_state["default_shrinkage_k"] = shrinkage_k
    with c3:
        home_adv = st.slider("Home Advantage", 0.5, 2.0, 1.0, 0.05, key="set_hadv")
        st.session_state["default_home_adv"] = home_adv

    st.subheader("Display")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.session_state["default_league"] = st.selectbox(
            "Default League",
            ["eng.1", "es.1", "de.1", "it.1", "fr.1", "ken.1", "ng.1", "za.1"],
            index=0,
            key="set_league",
        )
    with col_d2:
        st.session_state["currency"] = st.selectbox("Currency", ["USD", "EUR", "GBP", "KES", "NGN", "ZAR"], index=0, key="set_currency")

    st.subheader("Data & Cache")
    if st.button("Clear Session Cache", key="set_clear_cache"):
        st.cache_data.clear()
        st.success("Cache cleared.")

    st.subheader("About")
    st.markdown("""
    **PredictBet AI** — Institutional-Grade Football Betting Intelligence Engine

    - Poisson GLM + Bayesian + ELO + ML ensemble
    - Multi-bookmaker de-vigging and EV calculation
    - Automated NO-BET refusal logic
    - Paper trading and bankroll management
    """)


def render_deep_analysis_view():
    st.header("🔍 Deep Analysis & Rigorous Scraper")
    st.caption("Multi-source data collection, fault-tolerant retries, 5+ season H2H deep history, and cross-validation.")

    tab1, tab2, tab3, tab4 = st.tabs([
        "⚡ Rigorous Game Analysis",
        "📜 5+ Season H2H History",
        "⚖️ Cross-Source Validation",
        "🌐 Betting Site Scraper",
    ])

    # -----------------------------------------------------------------------
    # TAB 1: Rigorous Game Analysis
    # -----------------------------------------------------------------------
    with tab1:
        st.subheader("Deep Match Analyzer")
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            home_input = st.text_input("Home Team", value="Arsenal", key="deep_home")
        with c2:
            away_input = st.text_input("Away Team", value="Chelsea", key="deep_away")
        with c3:
            league_input = st.selectbox("League", ["eng.1", "es.1", "de.1", "it.1", "fr.1"], key="deep_league")

        st.caption("Optional bookmaker odds for market benchmarking:")
        co1, co2, co3 = st.columns(3)
        with co1:
            oh = st.number_input("Home Odds", value=2.10, step=0.05, key="deep_oh")
        with co2:
            od = st.number_input("Draw Odds", value=3.40, step=0.05, key="deep_od")
        with co3:
            oa = st.number_input("Away Odds", value=3.50, step=0.05, key="deep_oa")

        if st.button("Run Deep Analysis 🚀", type="primary", key="btn_run_deep"):
            with st.spinner(f"Analyzing {home_input} vs {away_input} across all modules..."):
                analyzer = DeepMatchAnalyzer()
                report = analyzer.analyze(
                    home_team=home_input, away_team=away_input,
                    league_slug=league_input,
                    odds_home=oh, odds_draw=od, odds_away=oa,
                )

            st.success(f"Analysis Complete! Quality: **{report.data_quality.upper()}** | Confidence: **{report.confidence_score}/100**")

            # Metrics row
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Data Quality", report.data_quality.capitalize())
            with m2:
                st.metric("Model Confidence", f"{report.confidence_score}%")
            with m3:
                st.metric("Sources Consulted", len(report.sources_consulted))
            with m4:
                elo_diff = report.elo_comparison.get("elo_diff", 0) if report.elo_comparison else 0
                st.metric("ELO Differential", f"{elo_diff:+.1f}")

            st.markdown("---")

            # H2H summary card
            if report.h2h_report:
                st.subheader("H2H Deep Search Summary")
                st.info(report.h2h_report.get("summary", "No summary available"))

            # Multi-market predictions
            if report.multi_market:
                st.subheader("Multi-Market Model Probabilities")
                mm_df = pd.DataFrame(report.multi_market).T
                st.dataframe(mm_df, use_container_width=True)

            # Market comparison
            if report.market_comparison:
                st.subheader("Market Benchmark & Value Edges")
                st.json(report.market_comparison)

            # Data quality breakdown
            st.subheader("Data Quality Checklist")
            st.json(report.data_quality_breakdown)

            if report.errors_encountered:
                with st.expander("Encountered Source Warnings/Errors"):
                    for err in report.errors_encountered:
                        st.warning(err)

    # -----------------------------------------------------------------------
    # TAB 2: 5+ Season H2H History
    # -----------------------------------------------------------------------
    with tab2:
        st.subheader("Deep Head-to-Head History Search")
        ch1, ch2, ch3 = st.columns([2, 2, 1])
        with ch1:
            h2h_a = st.text_input("Team A", value="Liverpool", key="h2h_a")
        with ch2:
            h2h_b = st.text_input("Team B", value="Manchester United", key="h2h_b")
        with ch3:
            h2h_seasons = st.slider("Max Seasons", 3, 10, 7, key="h2h_seasons")

        if st.button("Search H2H History 🔎", key="btn_search_h2h"):
            with st.spinner("Searching multi-source archives..."):
                searcher = DeepHistorySearcher()
                rep = searcher.search(h2h_a, h2h_b, max_seasons=h2h_seasons)

            if rep.total_matches == 0:
                st.warning("No head-to-head matches found.")
            else:
                st.success(rep.summary_text())

                hm1, hm2, hm3, hm4, hm5 = st.columns(5)
                with hm1:
                    st.metric("Total Matches", rep.total_matches)
                with hm2:
                    st.metric("BTTS Rate", f"{rep.btts_rate:.0f}%")
                with hm3:
                    st.metric("Over 2.5 Rate", f"{rep.over_2_5_rate:.0f}%")
                with hm4:
                    st.metric("Avg Goals", f"{rep.avg_goals_per_match:.2f}")
                with hm5:
                    st.metric("Dominance Score", f"{rep.dominance_score:+.1f}")

                st.subheader("Recent Encounters")
                if rep.matches:
                    m_df = pd.DataFrame(rep.matches)
                    st.dataframe(m_df, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 3: Cross-Source Form Validation
    # -----------------------------------------------------------------------
    with tab3:
        st.subheader("Cross-Source Team Form Comparator")
        ct1, ct2 = st.columns([3, 1])
        with ct1:
            team_to_compare = st.text_input("Team Name", value="Arsenal", key="comp_team")
        with ct2:
            comp_league = st.selectbox("League", ["eng.1", "es.1", "de.1", "it.1", "fr.1"], key="comp_league")

        if st.button("Cross-Validate Form ⚖️", key="btn_cross_val"):
            with st.spinner("Fetching form from ESPN & football-data.org..."):
                comparator = CrossSourceDataComparator()
                comp_res = comparator.compare_team_form(team_to_compare, comp_league)

            st.metric("Agreement Score", f"{comp_res.get('agreement_score', 0)}/100")
            if comp_res.get("discrepancies"):
                st.warning("Detected Discrepancies:")
                for d in comp_res["discrepancies"]:
                    st.write(f"- {d}")
            else:
                st.success("All sources in 100% agreement!")

            st.json(comp_res)

    # -----------------------------------------------------------------------
    # TAB 4: Betting Site Scraper
    # -----------------------------------------------------------------------
    with tab4:
        st.subheader("Rigorous Betting Site & API Link Scraper")
        st.caption("Scrapes configured betting sites from registry and code API links using parallel batch execution with fault-tolerant retries.")

        cs1, cs2 = st.columns(2)
        with cs1:
            site_limit = st.number_input("Max Sites to Scrape", value=20, min_value=5, max_value=150, step=5, key="site_limit")
        with cs2:
            batch_sz = st.slider("Batch Size", 2, 20, 10, key="batch_sz")

        if st.button("Run Full Site Scrape 🌐", key="btn_run_scrape"):
            with st.spinner("Scraping betting sites with fault-tolerant circuit breakers..."):
                scraper = RigorousSiteScraper(batch_size=batch_sz)
                scrape_rep = scraper.scrape_all(limit=site_limit)

            st.success(f"Scraped {scrape_rep.get('total_sites_scraped')} sites. Reachable: {scrape_rep.get('successful_connections')}")

            sm1, sm2, sm3, sm4 = st.columns(4)
            with sm1:
                st.metric("Total Scraped", scrape_rep.get("total_sites_scraped", 0))
            with sm2:
                st.metric("Successful", scrape_rep.get("successful_connections", 0))
            with sm3:
                st.metric("With Odds", scrape_rep.get("sites_with_odds", 0))
            with sm4:
                st.metric("Valid Records", scrape_rep.get("valid_odds_records", 0))

            st.markdown("---")
            st.subheader("Scrape Report Summary")
            st.json({
                "cleaned_summary": scrape_rep.get("cleaned_results", {}).get("line_shopping"),
                "consensus_market_prob": scrape_rep.get("cleaned_results", {}).get("consensus_market_prob"),
                "arbitrage": scrape_rep.get("arbitrage"),
                "comparison": scrape_rep.get("comparison"),
                "fastest_sites": scrape_rep.get("fastest_sites"),
            })


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_app():
    if st is None:
        print("Streamlit is not installed. Please install streamlit using: pip install streamlit")
        return

    _init_session()
    _inject_theme_css()
    _check_auto_refresh()

    # Auto-analyze all fixtures on every load / refresh cycle
    if st.session_state.get("auto_analyze", False):
        last_refresh = st.session_state.get("last_refresh", 0)
        if last_refresh != st.session_state.get("last_analyzed_refresh", 0):
            st.session_state.last_analyzed_refresh = last_refresh
            try:
                betika = BetikaClient()
                fixtures = betika.get_all_fixtures()
                if fixtures:
                    df = pd.DataFrame(fixtures).reindex(
                        columns=["match_id", "home_team", "away_team", "start_time",
                                 "competition_name", "home_odd", "draw_odd", "away_odd", "category"]
                    )
                    df = df[df["home_odd"].notna() & df["draw_odd"].notna() & df["away_odd"].notna()]
                    if not df.empty:
                        decay = _safe_float(st.session_state.get("default_decay"), 0.92)
                        shrinkage_k = _safe_float(st.session_state.get("default_shrinkage_k"), 6.0)
                        home_adv = _safe_float(st.session_state.get("default_home_adv"), 1.0)
                        results, errors = [], []
                        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                            future_map = {
                                pool.submit(_scan_fixture_worker, fx, decay, shrinkage_k, home_adv): fx
                                for fx in df.to_dict("records")
                            }
                            for fut in concurrent.futures.as_completed(future_map):
                                rec = fut.result()
                                if rec and "_error" not in rec:
                                    results.append(rec)
                                elif rec and "_error" in rec:
                                    errors.append(rec["_error"])
                        if results:
                            _upsert_predictions(results)
            except Exception:
                # Fail silently on load; user can manually scan from Fixtures page.
                pass

    st.set_page_config(
        page_title="PredictBet AI — Football Intelligence Engine",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        col_logo, col_theme = st.columns([3, 1])
        with col_logo:
            st.title("PredictBet AI")
            st.caption("Institutional Intelligence Engine")
        with col_theme:
            theme_icon = "🌙" if _get_theme() == "dark" else "☀️"
            st.button(theme_icon, key="theme_toggle", on_click=_toggle_theme, help="Toggle theme")

        st.markdown("---")
        st.caption("Statistical estimates are not guarantees. Never stake money you cannot afford to lose.")

        if option_menu is not None:
            page = option_menu(
                "Navigation",
                [
                    "Dashboard",
                    "Deep Analysis & H2H",
                    "Match Analyzer",
                    "Fixtures",
                    "Backtesting",
                    "Team Intel",
                    "Google Search",
                    "Arbitrage & Sites",
                    "Bankroll",
                    "Settings",
                    "System Health",
                ],
                icons=[
                    "speedometer2",
                    "search",
                    "graph-up-arrow",
                    "calendar-event",
                    "clipboard-data",
                    "people",
                    "google",
                    "globe2",
                    "wallet2",
                    "gear",
                    "heart-pulse",
                ],
                menu_icon="cast",
                default_index=0,
                styles={
                    "container": {"padding": "0!important", "background-color": "transparent"},
                    "icon": {"color": "var(--accent)", "font-size": "1.2rem"},
                    "nav-link": {"font-size": "0.95rem", "text-align": "left", "margin": "2px 0"},
                    "nav-link-selected": {"background-color": "var(--accent2)", "color": "white"},
                },
            )
        else:
            page = st.radio(
                "Navigation",
                [
                    "Dashboard (Value Bets)",
                    "Deep Analysis & H2H",
                    "Match Analyzer",
                    "Today's Fixtures",
                    "Backtesting",
                    "Team Intel",
                    "Google Search",
                    "Arbitrage & Sites",
                    "Bankroll & Portfolio",
                    "Settings",
                    "System Health",
                ],
            )

        st.markdown("---")
        st.caption("Automated workflow:\n1. Fetch fixtures\n2. Scrape form + xG\n3. Ensemble models\n4. De-vig markets\n5. EV + Kelly\n6. Rank & report")
        st.caption("Never fabricate data.\nInsufficient evidence → NO BET.")

        st.markdown("---")
        st.subheader("Automation")
        st.session_state.auto_analyze = st.checkbox(
            "Auto-analyze all fixtures on load",
            value=st.session_state.get("auto_analyze", False),
            key="auto_analyze_toggle",
            help="Automatically analyze every fixture when the Fixtures page loads."
        )
        st.session_state.refresh_interval = st.slider(
            "Auto-refresh interval (seconds)",
            min_value=0,
            max_value=1800,
            value=int(st.session_state.get("refresh_interval", 0)),
            step=60,
            key="refresh_slider",
            help="0 = disabled. Re-runs the app every N seconds."
        )

    page_map = {
        "Dashboard (Value Bets)": "Dashboard (Value Bets)",
        "Dashboard": "Dashboard (Value Bets)",
        "Deep Analysis & H2H": "Deep Analysis & H2H",
        "Match Analyzer": "Match Analyzer",
        "Fixtures": "Today's Fixtures",
        "Today's Fixtures": "Today's Fixtures",
        "Team Intel": "Team Intel",
        "Google Search": "Google Search",
        "Arbitrage & Sites": "Arbitrage & Sites",
        "Backtesting": "Backtesting",
        "Bankroll & Portfolio": "Bankroll & Portfolio",
        "Bankroll": "Bankroll & Portfolio",
        "Settings": "Settings",
        "System Health": "System Health",
    }
    target = page_map.get(page, page)

    if target == "Dashboard (Value Bets)":
        render_value_bets_dashboard()
    elif target == "Deep Analysis & H2H":
        render_deep_analysis_view()
    elif target == "Match Analyzer":
        render_match_analyzer()
    elif target == "Today's Fixtures":
        render_betika_fixtures()
    elif target == "Backtesting":
        render_historical_performance()
    elif target == "Team Intel":
        render_team_intel()
    elif target == "Google Search":
        render_google_search()
    elif target == "Arbitrage & Sites":
        st.markdown("### ⚡ Sharp Value, Steam & Portfolio Kelly Scanner")
        if st.button("Run Sharp Scan on Loaded Predictions", type="primary", key="btn_sharp_scan_st"):
            try:
                from backend.sharp_scanner import run_sharp_scan
                raw_preds = st.session_state.get("predictions") or []
                fixtures_payload = []
                for p in raw_preds:
                    odds = p.get("odds") or {}
                    probs = p.get("probabilities") or p.get("model_probs") or {}
                    if all(odds.get(k) for k in ("home", "draw", "away")) and all(probs.get(k) is not None for k in ("home", "draw", "away")):
                        fixtures_payload.append({
                            "match_label": p.get("match_label") or f"{p.get('home_team', '?')} vs {p.get('away_team', '?')}",
                            "odds": odds,
                            "opening_odds": p.get("opening_odds") or {},
                            "bookmaker_odds": p.get("bookmaker_odds") or {},
                            "model_probs": probs,
                        })
                report = run_sharp_scan(fixtures_payload, min_edge_pct=1.5, max_total_exposure=0.20, kelly_multiplier=0.25)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Fixtures Scanned", report["fixtures_scanned"])
                c2.metric("Value Picks", report["value_picks_count"])
                c3.metric("Surebets", report["arbitrage_count"])
                c4.metric("Steam Signals", report["steam_signals_count"])
                if report["value_picks"]:
                    st.dataframe(report["value_picks"], use_container_width=True)
                if report["arbitrage_opportunities"]:
                    st.markdown("#### Cross-Bookmaker Surebets")
                    st.dataframe(report["arbitrage_opportunities"], use_container_width=True)
                if report["warnings"]:
                    st.warning("Scanner warnings: " + " | ".join(report["warnings"]))
            except Exception as exc:
                st.error(f"Sharp scan failed: {exc}")
        st.markdown("---")
        render_data_sources()
    elif target == "Bankroll & Portfolio":
        render_bankroll_portfolio()
    elif target == "Settings":
        render_settings()
    elif target == "System Health":
        render_system_health()


if __name__ == "__main__":
    run_app()
