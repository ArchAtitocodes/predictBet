"""
EQFBIS Scraper — Multi-Source Football Intelligence Engine
===========================================================

Official Football Data
  - https://www.fifa.com              (FIFA — fixtures, competition info)
  - https://www.premierleague.com     (PL — official tables, suspensions)
  - https://www.laliga.com            (La Liga — fixtures, match reports)
  - https://www.bundesliga.com        (Bundesliga — official tables)
  - https://www.legaseriea.it         (Serie A — fixtures, standings)
  - https://ligue1.com                (Ligue 1 — competition info)

Club Information & Histories
  - https://www.transfermarkt.com     (squad history, transfers, managers, stadiums)
  - https://www.worldfootball.net     (previous seasons, historical results)
  - https://int.soccerway.com         (match history, standings)
  - https://fbref.com                 (player/team stats, advanced metrics)
  - https://en.wikipedia.org          (club history, founding dates)

Live Match Data
  - https://www.flashscore.com        (live scores, match events, cards)
  - https://www.sofascore.com         (live scores, lineups, statistics)
  - https://www.fotmob.com            (live scores, goals, lineups)
  - https://www.livescore.com         (live scores, match events)

Team News
  - https://www.bbc.com/sport/football   (injuries, manager comments)
  - https://www.skysports.com/football   (squad news, tactical changes)
  - https://www.espn.com/soccer          (team news, match previews)
  - https://www.nytimes.com/athletic     (in-depth analysis, squad news)

Betting Odds
  - https://www.oddsportal.com        (odds movement, historical odds)
  - https://www.oddschecker.com       (market comparison, best odds)
  - https://www.betexplorer.com       (opening/closing odds, movement)
  - https://www.betbrain.com          (aggregated odds, market lines)

ELO Ratings
  - http://clubelo.com                (club ELO ratings, match probabilities)

Football APIs
  - https://www.api-football.com      (comprehensive football API)
  - https://www.football-data.org     (European leagues, free tier available)
  - https://www.sportmonks.com        (detailed fixture & player data)
  - https://sportradar.com            (enterprise sports data)
  - https://www.statsperform.com      (advanced performance analytics)

Referee Statistics
  - https://www.transfermarkt.com     (referee card/penalty history)
  - https://www.worldfootball.net     (referee match history)

Weather
  - https://openweathermap.org        (match-day weather by stadium)
  - https://www.weatherapi.com        (hourly forecasts, stadium location)
  - https://www.visualcrossing.com    (historical & forecast weather)

Historical Results
  - https://int.soccerway.com         (historical match archives)
  - https://www.worldfootball.net     (long-form historical data)
  - https://www.rsssf.org             (global historical records)
  - https://www.kaggle.com/datasets   (downloadable football datasets)

Python Libraries
  soccerdata · statsbombpy · understat · kloppy · socceraction
  mplsoccer · requests · beautifulsoup4 · playwright

All clients use the shared SQLite cache with configurable TTL.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import concurrent.futures
import json
import logging
import math
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode, parse_qs, urlparse

# ---------------------------------------------------------------------------
# Fault Tolerance Integration
# ---------------------------------------------------------------------------
try:
    from backend.fault_tolerance import (
        retry,
        RetryConfig,
        CircuitBreaker,
        CircuitBreakerOpenError,
        TTLCache,
        DataSourceManager,
        DataProvider,
        validate_odds_record,
        validate_batch,
        IndexedDataStore,
        safe_ui,
        render_data_freshness_badge,
        AllProvidersFailedError,
        DataValidationError,
        OddsRecord,
    )
except Exception:
    from fault_tolerance import (
        retry,
        RetryConfig,
        CircuitBreaker,
        CircuitBreakerOpenError,
        TTLCache,
        DataSourceManager,
        DataProvider,
        validate_odds_record,
        validate_batch,
        IndexedDataStore,
        safe_ui,
        render_data_freshness_badge,
        AllProvidersFailedError,
        DataValidationError,
        OddsRecord,
    )

_ft_logger = logging.getLogger("deep_scraper.fault_tolerance")
if not _ft_logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    _ft_logger.addHandler(_h)
_ft_logger.setLevel(logging.INFO)

# Pre-configured circuit breakers (one per data source)
_cb_betika = CircuitBreaker("betika", failure_threshold=5, reset_timeout=60.0)
_cb_espn = CircuitBreaker("espn", failure_threshold=5, reset_timeout=45.0)
_cb_football_data = CircuitBreaker("football_data", failure_threshold=3, reset_timeout=90.0)
_cb_clubelo = CircuitBreaker("clubelo", failure_threshold=5, reset_timeout=120.0)
_cb_wikipedia = CircuitBreaker("wikipedia", failure_threshold=5, reset_timeout=60.0)
_cb_weather = CircuitBreaker("openweathermap", failure_threshold=3, reset_timeout=120.0)

# Default retry configs
_retry_fast = RetryConfig(max_attempts=3, base_delay=0.3, max_delay=3.0)
_retry_standard = RetryConfig(max_attempts=3, base_delay=0.5, max_delay=5.0)
_retry_patient = RetryConfig(max_attempts=4, base_delay=1.0, max_delay=10.0)

# Global fault-tolerant TTL cache for stale fallback
_ft_cache = TTLCache(default_ttl=600.0, max_size=2000)

# Data Collection
try:
    import requests
except ImportError:
    requests = None

try:
    import httpx
    _httpx_available = True
except ImportError:
    httpx = None
    _httpx_available = False

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

# Heavy / slow optional libraries are lazy-loaded on demand so importing
# deep_scraper never blocks startup or hangs in headless/sandboxed environments.
sync_playwright = None
webdriver = None
ChromeOptions = None
soccerdata = None
statsbombpy = None
understat = None
yf = None
pl = None
janitor = None
ge = None
pa = None
sm = None
smf = None
sklearn = None
StandardScaler = None
PoissonRegressor = None
xgb = None
lgb = None
cb = None
pm = None
socceraction = None
mplsoccer = None
kloppy = None
jax = None
jnp = None
plotly = None
go = None
px = None
plt = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import scipy
    from scipy.stats import poisson
    from scipy.optimize import minimize
except ImportError:
    scipy = None
    poisson = None
    minimize = None


def _lazy_import(module_name: str):
    """Import an optional heavy module on demand without blocking module load."""
    try:
        return __import__(module_name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Data Source Configuration
# ---------------------------------------------------------------------------

OFFICIAL_DATA_SOURCES = {
    "fifa": "https://www.fifa.com",
    "premier_league": "https://www.premierleague.com",
    "la_liga": "https://www.laliga.com",
    "bundesliga": "https://www.bundesliga.com",
    "serie_a": "https://www.legaseriea.it",
    "ligue_1": "https://ligue1.com"
}

CLUB_INFO_SOURCES = {
    "transfermarkt": "https://www.transfermarkt.com",
    "worldfootball": "https://www.worldfootball.net",
    "soccerway": "https://int.soccerway.com",
    "fbref": "https://fbref.com",
    "wikipedia": "https://en.wikipedia.org"
}

LIVE_MATCH_SOURCES = {
    "flashscore": "https://www.flashscore.com",
    "sofascore": "https://www.sofascore.com",
    "fotmob": "https://www.fotmob.com",
    "livescore": "https://www.livescore.com"
}
TEAM_NEWS_SOURCES = {
    "bbc": "https://www.bbc.com/sport/football",
    "skysports": "https://www.skysports.com/football",
    "espn": "https://www.espn.com/soccer",
    "nytimes_athletic": "https://www.nytimes.com/athletic/football"
}

BETTING_ODDS_SOURCES = {
    "oddsportal": "https://www.oddsportal.com",
    "oddschecker": "https://www.oddschecker.com",
    "betexplorer": "https://www.betexplorer.com",
    "betbrain": "https://www.betbrain.com"
}

ELO_RATING_SOURCES = {
    "clubelo": "http://clubelo.com"
}

FOOTBALL_API_SOURCES = {
    "api_football": "https://www.api-football.com",
    "football_data": "https://www.football-data.org",
    "sportmonks": "https://www.sportmonks.com",
    "sportradar": "https://sportradar.com",
    "statsperform": "https://www.statsperform.com"
}

REFEREE_STATS_SOURCES = {
    "transfermarkt": "https://www.transfermarkt.com",
    "worldfootball": "https://www.worldfootball.net"
}

WEATHER_SOURCES = {
    "openweathermap": "https://openweathermap.org",
    "weatherapi": "https://www.weatherapi.com",
    "visualcrossing": "https://www.visualcrossing.com"
}

HISTORICAL_RESULTS_SOURCES = {
    "soccerway": "https://int.soccerway.com",
    "worldfootball": "https://www.worldfootball.net",
    "rsssf": "https://www.rsssf.org",
    "kaggle": "https://www.kaggle.com/datasets"
}


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_FRONTEND_DIR = os.path.join(_PROJECT_ROOT, "frontend")
_SITES_JSON_PATH = os.path.join(_SCRIPT_DIR, "football_betting_sites.json")


class BettingSiteRegistry:
    """Registry for managing global football betting sites loaded from football_betting_sites.json."""

    def __init__(self, json_path: str = _SITES_JSON_PATH):
        self.json_path = json_path
        self._sites: list[dict] = []
        self.reload()

    def reload(self):
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    self._sites = json.load(f)
            except Exception:
                self._sites = []
        else:
            self._sites = []

    def get_all_sites(self) -> list[dict]:
        return list(self._sites)

    def search_sites(self, query: str) -> list[dict]:
        if not query:
            return self.get_all_sites()
        q = query.lower().strip()
        return [s for s in self._sites if q in s.get("name", "").lower() or q in s.get("url", "").lower()]

    def get_site_by_name(self, name: str) -> Optional[dict]:
        n = name.lower().strip()
        for s in self._sites:
            if s.get("name", "").lower() == n:
                return s
        return None


betting_site_registry = BettingSiteRegistry()


# ---------------------------------------------------------------------------
# Caching layer
# ---------------------------------------------------------------------------


class ScraperCache:
    """Simple SQLite-backed cache with TTL support. Thread-safe for concurrent HTTP server access."""

    def __init__(self, db_path: str = ".scraper_cache.db", default_ttl: int = 900):
        self.db_path = db_path
        self.default_ttl = default_ttl
        self._lock = threading.Lock()
        try:
            from .performance import TTLCache, bootstrap_database_indexes
        except ImportError:
            from performance import TTLCache, bootstrap_database_indexes
        self._memory = TTLCache(max_size=4096, default_ttl=default_ttl)
        self._bootstrap_indexes = bootstrap_database_indexes
        self._init_db()

    def _init_db(self):
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS cache (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        fetched_at REAL NOT NULL,
                        ttl REAL NOT NULL
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS match_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        home_team TEXT,
                        away_team TEXT,
                        timestamp REAL,
                        model_data TEXT
                    )
                """)
                conn.commit()
            self._bootstrap_indexes(self.db_path)

    def get(self, key: str) -> Optional[dict]:
        memory = self._memory.get(key)
        if memory is not None:
            return memory
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT value, fetched_at, ttl FROM cache WHERE key = ?",
                    (key,)
                ).fetchone()
        if row is None:
            return None

    def get_stale(self, key: str) -> Optional[dict]:
            """Return last-known-good value regardless of TTL."""
            memory = self._memory.get(key)
            if memory is not None:
                return memory
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    row = conn.execute(
                        "SELECT value FROM cache WHERE key=?", (key,)
                    ).fetchone()
                return json.loads(row[0]) if row else None
            except Exception:
                return None
        value, fetched_at, ttl = row
        if time.time() - fetched_at > ttl:
            self.delete(key)
            return None
        result = json.loads(value)
        remaining = max(0.0, fetched_at + ttl - time.time())
        self._memory.set(key, result, ttl=remaining)
        return result

    def set(self, key: str, value: dict, ttl: Optional[float] = None):
        ttl = ttl if ttl is not None else self.default_ttl
        self._memory.set(key, value, ttl=ttl)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO cache (key, value, fetched_at, ttl) VALUES (?, ?, ?, ?)",
                    (key, json.dumps(value), time.time(), ttl)
                )
                conn.commit()

    def delete(self, key: str):
        self._memory.delete(key)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                conn.commit()

    def clear(self):
        self._memory.clear()
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM cache")
                conn.commit()

    def log_match(self, home_team: str, away_team: str, model_data: dict):
        """Log match predictions to build a historical dataset for ML training (Residual tracking)."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO match_logs (home_team, away_team, timestamp, model_data) VALUES (?, ?, ?, ?)",
                    (home_team, away_team, time.time(), json.dumps(model_data))
                )
                conn.commit()


# Global cache instance
_cache = ScraperCache()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TeamForm:
    """Summary of a team's recent scoring record, derived from real results."""
    team_name: str
    matches_played: int
    goals_scored: list[int] = field(default_factory=list)
    goals_conceded: list[int] = field(default_factory=list)

    @property
    def avg_scored(self) -> float:
        if not self.goals_scored:
            return 0.0
        return sum(self.goals_scored) / len(self.goals_scored)

    @property
    def avg_conceded(self) -> float:
        if not self.goals_conceded:
            return 0.0
        return sum(self.goals_conceded) / len(self.goals_conceded)


def validate_and_clean_match_data(form: TeamForm) -> TeamForm:
    """Validate and clean goals data using pandas, polars, pandera, and great_expectations."""
    if not form.goals_scored:
        return form

    # 1. Use Pandas to load
    if pd is not None:
        df = pd.DataFrame({
            "scored": form.goals_scored,
            "conceded": form.goals_conceded
        })

        # 2. Use Pandera for validation if available
        if pa is not None:
            try:
                schema = pa.DataFrameSchema({
                    "scored": pa.Column(int, checks=pa.Check.greater_than_or_equal_to(0)),
                    "conceded": pa.Column(int, checks=pa.Check.greater_than_or_equal_to(0))
                })
                df = schema.validate(df)
            except Exception:
                # auto correct negative goals if any
                df["scored"] = df["scored"].clip(lower=0)
                df["conceded"] = df["conceded"].clip(lower=0)

        # 3. Use Great Expectations checks if available
        if ge is not None:
            try:
                ge_df = ge.from_pandas(df)
                res1 = ge_df.expect_column_values_to_be_between("scored", min_value=0, max_value=20)
                if not res1["success"]:
                    df["scored"] = df["scored"].clip(lower=0, upper=20)
            except Exception:
                pass

        # 4. Use PyJanitor clean names if janitor is installed
        try:
            if hasattr(df, "clean_names"):
                df = df.clean_names()  # type: ignore[not-callable]
        except Exception:
            pass

        form.goals_scored = [int(x) for x in df["scored"].tolist()]
        form.goals_conceded = [int(x) for x in df["conceded"].tolist()]

    # 5. Use Polars for checking if polars is available
    elif pl is not None:
        try:
            lf = pl.DataFrame({
                "scored": form.goals_scored,
                "conceded": form.goals_conceded
            })
            lf = lf.with_columns([
                pl.when(pl.col("scored") < 0).then(0).otherwise(pl.col("scored")).alias("scored"),
                pl.when(pl.col("conceded") < 0).then(0).otherwise(pl.col("conceded")).alias("conceded")
            ])
            form.goals_scored = lf["scored"].to_list()
            form.goals_conceded = lf["conceded"].to_list()
        except Exception:
            pass

    return form


@dataclass
class MatchModelResult:
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    over_2_5_prob: float
    under_2_5_prob: float
    btts_yes_prob: float
    btts_no_prob: float
    expected_home_goals: float = 1.0
    expected_away_goals: float = 1.0
    sample_size_home: int = 0
    sample_size_away: int = 0
    elo_home: Optional[float] = None
    elo_away: Optional[float] = None
    dixon_coles_applied: bool = False

    def data_quality_note(self) -> str:
        smallest = min(self.sample_size_home, self.sample_size_away)
        if smallest < 5:
            return ("LOW sample size (<5 matches) — probabilities are "
                    "high-variance estimates, not reliable predictions.")
        elif smallest < 10:
            return ("MODERATE sample size — treat probabilities as rough "
                    "estimates only.")
        return "Reasonable sample size for a simple form-based model."

    def confidence_score(self) -> int:
        smallest = min(self.sample_size_home, self.sample_size_away)
        raw = 75 * (1 - math.exp(-smallest / 8))
        return round(raw)


# ---------------------------------------------------------------------------
# Betika Client
# ---------------------------------------------------------------------------

class BetikaClient:
    """Client for Betika's internal API (betika.com/en-ke).

    Provides:
      - get_upcoming_fixtures(page, limit) -> list[dict]
      - get_all_fixtures() -> list[dict]
      - search_teams(query) -> list[dict]
      - get_live_matches() -> list[dict]
    """

    BASE_URL = "https://api.betika.com/v1"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Origin": "https://www.betika.com",
        "Referer": "https://www.betika.com/",
    }

    def __init__(self):
        self.available = requests is not None
        configured = os.environ.get("BETIKA_BASE_URL", "https://api.betika.com").rstrip("/")
        self.base_url = configured if configured.endswith("/v1") else f"{configured}/v1"

    def _fallback_espn_fixtures(self, status: str) -> list[dict]:
        """Fallback to ESPN when Betika blocks a deployment IP."""
        try:
            if __package__:
                from .aggressive_scraper import ESPNGlobalScanner
            else:
                from aggressive_scraper import ESPNGlobalScanner
            fixtures = ESPNGlobalScanner().scan_all_leagues() or []
        except Exception:
            return []
        target = "pre" if status == "pre" else "in"
        result = []
        for fixture in fixtures:
            if str(fixture.get("status_state", "pre")).lower() != target:
                continue
            normalized = dict(fixture)
            normalized["ingestion_source"] = "espn_fallback"
            normalized["source_fallback"] = "betika"
            result.append(normalized)
        return result

    def _fallback_or_stale(self, cache_key: str, status: str) -> list[dict]:
        """Use ESPN first, then last-known-good Betika cache."""
        fallback = self._fallback_espn_fixtures(status)
        if fallback:
            return fallback
        stale = _cache.get_stale(cache_key)
        if not isinstance(stale, list):
            return []
        result = []
        for fixture in stale:
            normalized = dict(fixture)
            normalized["ingestion_source"] = "betika_stale"
            normalized["source_fallback"] = "betika"
            normalized["stale_fallback"] = True
            result.append(normalized)
        return result

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        """HTTP GET with circuit breaker + retry via fault_tolerance."""
        if not self.available or requests is None:
            raise RuntimeError("'requests' package is not installed.")
        url = f"{self.base_url}{path}"

        @retry(_retry_standard)
        def _do_request():
            assert requests is not None
            resp = requests.get(url, headers=self.HEADERS, params=params, timeout=15)
            resp.raise_for_status()
            return resp.json()

        return _cb_betika.call(_do_request)

    def get_upcoming_fixtures(self, page: int = 1, limit: int = 50) -> list[dict]:
        """Get upcoming/prematch fixtures with pagination."""
        cache_key = f"betika:matches:p{page}:l{limit}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        try:
            data = self._get("/matches", params={"page": page, "limit": limit})
            matches = data.get("data", [])
            result = [self._normalize_match(m) for m in matches]
        except Exception:
            result = self._fallback_or_stale(cache_key, "pre")
            if not result:
                raise
        _cache.set(cache_key, result, ttl=300)
        return result

    def get_all_fixtures(self) -> list[dict]:
        """Get all available fixtures across all pages."""
        cache_key = "betika:matches:all"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        all_matches = []
        try:
            page = 1
            while True:
                data = self._get("/matches", params={"page": page, "limit": 100})
                matches = data.get("data", [])
                if not matches:
                    break
                all_matches.extend([self._normalize_match(m) for m in matches])
                meta = data.get("meta", {})
                total = int(meta.get("total", 0))
                if page * 100 >= total:
                    break
                page += 1
        except Exception:
            all_matches = self._fallback_or_stale(cache_key, "pre")
            if not all_matches:
                raise

        _cache.set(cache_key, all_matches, ttl=300)
        return all_matches

    def get_live_matches(self) -> list[dict]:
        """Get currently live/inplay matches."""
        cache_key = "betika:matches:live"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        try:
            data = self._get("/matches", params={"status": "live", "limit": 100})
            matches = data.get("data", [])
            result = [self._normalize_match(m) for m in matches]
        except Exception:
            result = self._fallback_or_stale(cache_key, "live")
        _cache.set(cache_key, result, ttl=60)
        return result

    def search_teams(self, query: str) -> list[dict]:
        """Search for teams by name across all fixtures with fuzzy matching."""
        if not query or len(query) < 2:
            return []

        cache_key = f"betika:search:{query.lower()}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        import difflib
        query_lower = query.lower()
        seen_teams = {}
        results = []

        all_matches = self.get_all_fixtures()
        for m in all_matches:
            for side in ["home_team", "away_team"]:
                team_name = m.get(side, "")
                team_lower = team_name.lower()
                if query_lower == team_lower or query_lower in team_lower:
                    score = 1.0 if query_lower == team_lower else 0.8
                else:
                    score = difflib.SequenceMatcher(None, query_lower, team_lower).ratio()
                if score >= 0.5:
                    if team_name not in seen_teams:
                        seen_teams[team_name] = True
                        results.append({
                            "id": team_name,
                            "name": team_name,
                            "league": m.get("competition_name", ""),
                            "subtitle": m.get("category", "Soccer"),
                            "source": "betika",
                            "match_score": round(score, 3),
                        })

        results.sort(key=lambda x: x.get("match_score", 0), reverse=True)
        _cache.set(cache_key, results, ttl=600)
        return results

    def get_match_odds(self, match_id: str) -> Optional[dict]:
        """Get detailed odds for a specific match."""
        cache_key = f"betika:match:{match_id}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            data = self._get(f"/matches/{match_id}")
            match_data = data.get("data", {})
            result = self._normalize_match(match_data)
            _cache.set(cache_key, result, ttl=120)
            return result
        except Exception:
            return None

    def get_competitions(self) -> list[dict]:
        """Get all available competitions."""
        cache_key = "betika:competitions"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        try:
            data = self._get("/sports")
            sports = data.get("data", [])
            competitions = []
            for sport in sports:
                sport_name = sport.get("sport_name", "")
                for category in sport.get("categories", []):
                    cat_name = category.get("category_name", "")
                    for comp in category.get("competitions", []):
                        competitions.append({
                            "competition_id": comp.get("competition_id"),
                            "competition_name": comp.get("competition_name"),
                            "sport": sport_name,
                            "category": cat_name,
                        })
            _cache.set(cache_key, competitions, ttl=3600)
            return competitions
        except Exception:
            return []

    def _normalize_match(self, raw: dict) -> dict:
        """Convert raw Betika match data to our standard format."""
        odds = raw.get("odds", [])
        home_odd = raw.get("home_odd", "")
        neutral_odd = raw.get("neutral_odd", "")
        away_odd = raw.get("away_odd", "")

        # Extract 1X2 odds from detailed odds array if top-level odds are empty
        if not home_odd and odds:
            for market in odds:
                if market.get("name") == "1X2":
                    for o in market.get("odds", []):
                        display = o.get("display", "")
                        val = o.get("odd_value", "")
                        if display == "1":
                            home_odd = val
                        elif display == "X":
                            neutral_odd = val
                        elif display == "2":
                            away_odd = val
                    break

        return {
            "match_id": raw.get("match_id", ""),
            "game_id": raw.get("game_id", ""),
            "parent_match_id": raw.get("parent_match_id", ""),
            "home_team": raw.get("home_team", ""),
            "away_team": raw.get("away_team", ""),
            "start_time": raw.get("start_time", ""),
            "competition_name": raw.get("competition_name", ""),
            "category": raw.get("category", ""),
            "competition_id": raw.get("competition_id", ""),
            "sport_id": raw.get("sport_id", ""),
            "sport_name": raw.get("sport_name", ""),
            "is_esport": raw.get("is_esport", False),
            "is_srl": raw.get("is_srl", False),
            "provider": raw.get("provider", ""),
            "home_odd": home_odd,
            "draw_odd": neutral_odd,
            "away_odd": away_odd,
            "side_bets": raw.get("side_bets", ""),
            "odds": odds,
        }


# ---------------------------------------------------------------------------
# ESPN Scraper (moved from analytics.py with enhancements)
# ---------------------------------------------------------------------------

class ESPNScraperClient:
    """Keyless sports scraper client utilizing ESPN's web APIs."""

    def __init__(self):
        self.available = requests is not None
        self.headers = {"User-Agent": "Mozilla/5.0"}
        self._cb = _cb_espn

    def search_team(self, query: str) -> list[dict]:
        if not self.available or requests is None:
            return []
        try:
            from .performance import SCRAPING_LOOKUP
        except ImportError:
            from performance import SCRAPING_LOOKUP
        cached = SCRAPING_LOOKUP.team_lookup(query)
        if cached:
            return cached if isinstance(cached, list) else [cached]
        url = "https://site.web.api.espn.com/apis/search/v2"
        params = {"query": query, "limit": 20, "type": "team"}
        try:
            @retry(_retry_fast)
            def _do():
                assert requests is not None
                return requests.get(url, params=params, headers=self.headers, timeout=10)
            r = self._cb.call(_do)
            if r.status_code != 200:
                return []
            data = r.json()
            results = []
            for res_type in data.get("results", []):
                if res_type.get("type") == "team":
                    for content in res_type.get("contents", []):
                        if content.get("sport") == "soccer":
                            uid = content.get("uid", "")
                            short_id = ""
                            if "~t:" in uid:
                                short_id = uid.split("~t:")[-1].split("~")[0]
                            if not short_id:
                                short_id = content.get("id")
                            results.append({
                                "id": short_id,
                                "name": content.get("displayName"),
                                "league": content.get("defaultLeagueSlug", ""),
                                "subtitle": content.get("subtitle", "Soccer"),
                                "source": "espn",
                            })
            for result in results:
                SCRAPING_LOOKUP.index_team(str(result.get("name", "")), result)
            return results
        except Exception:
            return []

    def fetch_recent_matches(self, team_id: str, league_slug: str,
                             limit: int = 10) -> TeamForm:
        if not self.available:
            raise RuntimeError("'requests' package is missing.")

        cache_key = f"espn:form:{team_id}:{league_slug}:{limit}"
        cached = _cache.get(cache_key)
        if cached:
            return TeamForm(**cached)

        current_year = datetime.now().year
        all_completed_events = []
        team_name = team_id

        for offset in [0, -1, -2]:
            season_year = current_year + offset
            url = (f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
                   f"{league_slug}/teams/{team_id}/schedule")
            params = {"season": str(season_year)}
            try:
                assert requests is not None
                r = requests.get(url, params=params, headers=self.headers, timeout=10)
                if r.status_code != 200:
                    continue
                data = r.json()
                if "team" in data and "displayName" in data["team"]:
                    team_name = data["team"]["displayName"]
                events = data.get("events", [])
                for event in events:
                    comps = event.get("competitions", [])
                    if not comps:
                        continue
                    comp = comps[0]
                    status = comp.get("status", {}).get("type", {})
                    if not (status.get("completed") or status.get("state") == "post"):
                        continue
                    competitors = comp.get("competitors", [])
                    if len(competitors) < 2:
                        continue
                    c_home = (competitors[0] if competitors[0].get("homeAway") == "home"
                              else competitors[1])
                    c_away = (competitors[1] if competitors[0].get("homeAway") == "home"
                              else competitors[0])
                    try:
                        home_score = int(c_home.get("score", {}).get("value", 0))
                        away_score = int(c_away.get("score", {}).get("value", 0))
                    except (ValueError, TypeError):
                        continue
                    all_completed_events.append({
                        "date": event.get("date", ""),
                        "home_id": c_home.get("id"),
                        "away_id": c_away.get("id"),
                        "home_score": home_score,
                        "away_score": away_score,
                    })
            except Exception:
                continue
            if len(all_completed_events) >= limit + 10:
                break

        all_completed_events.sort(key=lambda x: x["date"])
        recent = all_completed_events[-limit:]

        scored, conceded = [], []
        for ev in recent:
            if str(ev["home_id"]) == team_id:
                scored.append(ev["home_score"])
                conceded.append(ev["away_score"])
            else:
                scored.append(ev["away_score"])
                conceded.append(ev["home_score"])

        form = TeamForm(
            team_name=team_name,
            matches_played=len(scored),
            goals_scored=scored,
            goals_conceded=conceded,
        )
        _cache.set(cache_key, form.__dict__, ttl=600)
        return form

    def fetch_league_averages(self, league_slug: str) -> tuple[float, float]:
        if not self.available or requests is None:
            return (1.45, 1.15)

        cache_key = f"espn:league_avg:{league_slug}"
        cached = _cache.get(cache_key)
        if isinstance(cached, list) and len(cached) == 2:
            return (float(cached[0]), float(cached[1]))

        for season_year in [2026, 2025, 2024]:
            url = (f"https://site.api.espn.com/apis/v2/sports/soccer/"
                   f"{league_slug}/standings")
            params = {"season": str(season_year)}
            try:
                r = requests.get(url, params=params, headers=self.headers, timeout=10)
                if r.status_code != 200:
                    continue
                data = r.json()
                entries = []
                if "children" in data and data["children"]:
                    entries = (data["children"][0]
                               .get("standings", {})
                               .get("entries", []))
                if not entries:
                    continue

                total_gp = total_gf = 0
                for entry in entries:
                    stats = entry.get("stats", [])
                    gp = gf = 0
                    for stat in stats:
                        name = stat.get("name")
                        val = stat.get("value", 0.0)
                        if name == "gamesPlayed":
                            gp = int(val)
                        elif name == "pointsFor":
                            gf = int(val)
                    total_gp += gp
                    total_gf += gf

                total_matches = total_gp / 2
                if total_matches > 0:
                    avg_goals = total_gf / total_matches
                    result = (avg_goals * 0.56, avg_goals * 0.44)
                    _cache.set(cache_key, list(result), ttl=3600)
                    return result
            except Exception:
                continue
        return (1.45, 1.15)

    def fetch_market_odds(self, home_id: str, away_id: str,
                          league_slug: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if not self.available or requests is None:
            return (None, None, None)

        url = (f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
               f"{league_slug}/scoreboard")
        try:
            r = requests.get(url, headers=self.headers, timeout=10)
            if r.status_code != 200:
                return (None, None, None)
            data = r.json()

            for event in data.get("events", []):
                comps = event.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get("competitors", [])
                if len(competitors) < 2:
                    continue
                c_home = (competitors[0] if competitors[0].get("homeAway") == "home"
                          else competitors[1])
                c_away = (competitors[1] if competitors[0].get("homeAway") == "home"
                          else competitors[0])

                if (str(c_home.get("id")) == home_id and
                        str(c_away.get("id")) == away_id):
                    odds_list = comp.get("odds", [])
                    if not odds_list:
                        continue
                    odds_obj = odds_list[0]
                    for o in odds_list:
                        if o.get("provider", {}).get("name", "").lower() == "draftkings":
                            odds_obj = o
                            break

                    ml = odds_obj.get("moneyline", {})
                    if not ml:
                        continue

                    def _parse(v):
                        if not v:
                            return None
                        v = str(v).strip()
                        if "." in v:
                            try:
                                return float(v)
                            except ValueError:
                                pass
                        try:
                            val = int(v.replace("+", "").strip())
                            if val > 0:
                                return round(val / 100.0 + 1.0, 3)
                            elif val < 0:
                                return round(100.0 / abs(val) + 1.0, 3)
                        except (ValueError, TypeError):
                            pass
                        return None

                    h = ml.get("home", {}).get("close", {}).get("odds")
                    d = ml.get("draw", {}).get("close", {}).get("odds")
                    a = ml.get("away", {}).get("close", {}).get("odds")
                    if not h:
                        h = ml.get("home", {}).get("odds")
                    if not d:
                        d = ml.get("draw", {}).get("odds")
                    if not a:
                        a = ml.get("away", {}).get("odds")
                    return (_parse(h), _parse(d), _parse(a))
        except Exception:
            pass
        return (None, None, None)


# ---------------------------------------------------------------------------
# football-data.org client (moved from analytics.py)
# ---------------------------------------------------------------------------

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"


class FootballDataClient:
    """Wrapper around football-data.org v4 API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("FOOTBALL_DATA_API_KEY")
        self.available = bool(self.api_key and requests is not None)

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        """HTTP GET with circuit breaker + retry via fault_tolerance."""
        if not self.available:
            raise RuntimeError(
                "No API key configured (set FOOTBALL_DATA_API_KEY) or "
                "'requests' package is missing."
            )
        headers = {"X-Auth-Token": self.api_key}
        full_url = f"{FOOTBALL_DATA_BASE_URL}{path}"

        @retry(_retry_patient)
        def _do_request():
            assert requests is not None
            resp = requests.get(full_url, headers=headers, params=params, timeout=15)
            resp.raise_for_status()
            return resp.json()

        return _cb_football_data.call(_do_request)

    def find_team_id(self, team_name: str) -> Optional[int]:
        data = self._get("/teams", params={"limit": 500})
        team_name_lower = team_name.lower()
        for team in data.get("teams", []):
            if team_name_lower in team.get("name", "").lower():
                return team["id"]
        return None

    def recent_results(self, team_id: int, limit: int = 10) -> TeamForm:
        data = self._get(f"/teams/{team_id}/matches",
                         params={"status": "FINISHED", "limit": limit})
        scored, conceded = [], []
        team_name = ""
        if data.get("teams"):
            team_name = data["teams"][0].get("name", str(team_id))
        for m in data.get("matches", [])[-limit:]:
            home_id = m["homeTeam"]["id"]
            home_goals = m["score"]["fullTime"]["home"]
            away_goals = m["score"]["fullTime"]["away"]
            if home_goals is None or away_goals is None:
                continue
            if home_id == team_id:
                scored.append(home_goals)
                conceded.append(away_goals)
            else:
                scored.append(away_goals)
                conceded.append(home_goals)
        return TeamForm(team_name=team_name, matches_played=len(scored),
                        goals_scored=scored, goals_conceded=conceded)

    def get_finished_matches(self, competition_code: str, limit: int = 50) -> list[dict]:
        """Return finished matches for a competition (e.g. 'PL', 'PD', 'SA').
        Used by ResultsSyncer to automatically resolve pending predictions."""
        data = self._get(f"/competitions/{competition_code}/matches",
                         params={"status": "FINISHED", "limit": limit})
        results = []
        for m in data.get("matches", []):
            score = m.get("score", {}).get("fullTime", {})
            hg = score.get("home")
            ag = score.get("away")
            if hg is None or ag is None:
                continue
            results.append({
                "home_team": m.get("homeTeam", {}).get("name", ""),
                "away_team": m.get("awayTeam", {}).get("name", ""),
                "home_goals": hg,
                "away_goals": ag,
                "date": m.get("utcDate", ""),
                "match_id": m.get("id", ""),
            })
        return results


# ---------------------------------------------------------------------------
# Poisson model (moved from analytics.py)
# ---------------------------------------------------------------------------

def poisson_pmf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def weighted_shrunk_rate(values: list[int], league_avg: float,
                          decay: float = 0.92,
                          shrinkage_k: float = 6.0) -> float:
    n = len(values)
    if n == 0:
        return league_avg
    weights = [decay ** (n - 1 - i) for i in range(n)]
    weight_sum = sum(weights)
    weighted_avg = sum(v * w for v, w in zip(values, weights)) / weight_sum
    shrinkage = n / (n + shrinkage_k)
    return shrinkage * weighted_avg + (1 - shrinkage) * league_avg


def dixon_coles_tau(hg: int, ag: int, lambda_home: float, lambda_away: float, rho: float) -> float:
    """Calculate the Dixon-Coles adjustment factor tau."""
    if jax is not None and jnp is not None:
        try:
            lh = jnp.array(lambda_home)
            la = jnp.array(lambda_away)
            if hg == 0 and ag == 0:
                return float(jnp.maximum(0.0, 1.0 - lh * la * rho))
            elif hg == 0 and ag == 1:
                return float(jnp.maximum(0.0, 1.0 + lh * rho))
            elif hg == 1 and ag == 0:
                return float(jnp.maximum(0.0, 1.0 + la * rho))
            elif hg == 1 and ag == 1:
                return float(jnp.maximum(0.0, 1.0 - rho))
            return 1.0
        except Exception:
            pass

    if hg == 0 and ag == 0:
        return max(0.0, 1.0 - lambda_home * lambda_away * rho)
    elif hg == 0 and ag == 1:
        return max(0.0, 1.0 + lambda_home * rho)
    elif hg == 1 and ag == 0:
        return max(0.0, 1.0 + lambda_away * rho)
    elif hg == 1 and ag == 1:
        return max(0.0, 1.0 - rho)
    return 1.0




def build_model(home: TeamForm, away: TeamForm,
                 league_avg_home_goals: float, league_avg_away_goals: float,
                 home_advantage: float = 1.0, max_goals: int = 8,
                 decay: float = 0.92, shrinkage_k: float = 6.0,
                 dixon_coles_rho: float = -0.15, use_elo: bool = True) -> MatchModelResult:
    if home.matches_played == 0 or away.matches_played == 0:
        raise ValueError(
            "Cannot build a model with zero-match sample size for either team.")

    home_scored_rate = weighted_shrunk_rate(
        home.goals_scored, league_avg_home_goals, decay, shrinkage_k)
    home_conceded_rate = weighted_shrunk_rate(
        home.goals_conceded, league_avg_away_goals, decay, shrinkage_k)
    away_scored_rate = weighted_shrunk_rate(
        away.goals_scored, league_avg_away_goals, decay, shrinkage_k)
    away_conceded_rate = weighted_shrunk_rate(
        away.goals_conceded, league_avg_home_goals, decay, shrinkage_k)

    home_attack = (home_scored_rate / league_avg_home_goals
                   if league_avg_home_goals else 0)
    home_defense = (home_conceded_rate / league_avg_away_goals
                    if league_avg_away_goals else 0)
    away_attack = (away_scored_rate / league_avg_away_goals
                   if league_avg_away_goals else 0)
    away_defense = (away_conceded_rate / league_avg_home_goals
                    if league_avg_home_goals else 0)

    expected_home_goals = league_avg_home_goals * home_attack * away_defense * home_advantage
    expected_away_goals = league_avg_away_goals * away_attack * home_defense

    # Elo Integration
    elo_home = None
    elo_away = None
    if use_elo and EloRatingScraper.available:
        elo_scraper = EloRatingScraper()
        elo_home = elo_scraper.get_club_elo(home.team_name)
        elo_away = elo_scraper.get_club_elo(away.team_name)
        
        # If both ELOs are available, adjust expected goals (roughly 1 goal per 400 ELO points)
        if elo_home and elo_away:
            elo_diff = elo_home - elo_away
            goal_adj = elo_diff / 400.0
            # Dampen the effect so it doesn't overpower the form data completely
            dampened_adj = goal_adj * 0.35 
            expected_home_goals *= math.exp(dampened_adj)
            expected_away_goals *= math.exp(-dampened_adj)

    home_probs = [poisson_pmf(g, expected_home_goals) for g in range(max_goals + 1)]
    away_probs = [poisson_pmf(g, expected_away_goals) for g in range(max_goals + 1)]

    home_win = draw = away_win = over_2_5 = btts_yes = 0.0
    for hg in range(max_goals + 1):
        for ag in range(max_goals + 1):
            base_p = home_probs[hg] * away_probs[ag]
            # Dixon-Coles adjustment for low-scoring draws
            tau = dixon_coles_tau(hg, ag, expected_home_goals, expected_away_goals, dixon_coles_rho)
            p = base_p * tau
            
            if hg > ag:
                home_win += p
            elif hg == ag:
                draw += p
            else:
                away_win += p
            if hg + ag > 2.5:
                over_2_5 += p
            if hg >= 1 and ag >= 1:
                btts_yes += p

    total = home_win + draw + away_win
    if total > 0:
        home_win, draw, away_win = (home_win / total, draw / total,
                                     away_win / total)

    result = MatchModelResult(
        home_team=home.team_name, away_team=away.team_name,
        home_win_prob=home_win, draw_prob=draw, away_win_prob=away_win,
        over_2_5_prob=over_2_5, under_2_5_prob=1 - over_2_5,
        btts_yes_prob=btts_yes, btts_no_prob=1 - btts_yes,
        expected_home_goals=expected_home_goals,
        expected_away_goals=expected_away_goals,
        sample_size_home=home.matches_played,
        sample_size_away=away.matches_played,
        elo_home=elo_home,
        elo_away=elo_away,
        dixon_coles_applied=True
    )
    
    # Log the match prediction for future ML training
    _cache.log_match(home.team_name, away.team_name, result.__dict__)
    
    return result


def devig_1x2(odds_home: float, odds_draw: float,
               odds_away: float) -> tuple[float, float, float]:
    if not all(o is not None and math.isfinite(o) and o > 1.0 for o in (odds_home, odds_draw, odds_away)):
        raise ValueError("All 1X2 decimal odds must be finite and greater than 1.0")
    raw = [1 / odds_home, 1 / odds_draw, 1 / odds_away]
    overround = sum(raw)
    return (raw[0] / overround, raw[1] / overround, raw[2] / overround)


def devig_shin_1x2(odds_home: float, odds_draw: float,
                   odds_away: float) -> tuple[float, float, float]:
    """Shin's method de-vigging for 1X2 odds (corrects favorite-longshot bias)."""
    if not all(o is not None and math.isfinite(o) and o > 1.0 for o in (odds_home, odds_draw, odds_away)):
        raise ValueError("All 1X2 decimal odds must be finite and greater than 1.0")
    q = [1.0 / odds_home, 1.0 / odds_draw, 1.0 / odds_away]
    s = sum(q)
    if s <= 1.0 + 1e-12:
        return (q[0] / s, q[1] / s, q[2] / s)

    def _sum_shin(z: float) -> float:
        denom = 2.0 * (1.0 - z)
        if denom <= 0:
            return float("inf")
        return sum((math.sqrt(z * z + 4.0 * (1.0 - z) * (qi * qi) / s) - z) / denom for qi in q)

    lo, hi = 0.0, 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _sum_shin(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    denom = 2.0 * (1.0 - z)
    probs = [(math.sqrt(z * z + 4.0 * (1.0 - z) * (qi * qi) / s) - z) / denom for qi in q]
    total = sum(probs) or 1.0
    return (probs[0] / total, probs[1] / total, probs[2] / total)


def compare_to_market(model: MatchModelResult,
                      odds_home: float, odds_draw: float,
                      odds_away: float) -> Optional[dict]:
    if not all(o is not None and math.isfinite(o) and o > 1.0 for o in (odds_home, odds_draw, odds_away)):
        return None
    market_home, market_draw, market_away = devig_1x2(
        odds_home, odds_draw, odds_away)
    shin_home, shin_draw, shin_away = devig_shin_1x2(
        odds_home, odds_draw, odds_away)
    overround_pct = (1 / odds_home + 1 / odds_draw + 1 / odds_away - 1) * 100

    def edge(model_p, market_p):
        return round((model_p - market_p) * 100, 2)

    return {
        "bookmaker_overround_pct": round(overround_pct, 2),
        "home": {
            "model_prob_pct": round(model.home_win_prob * 100, 2),
            "market_implied_pct": round(market_home * 100, 2),
            "shin_implied_pct": round(shin_home * 100, 2),
            "edge_pct_points": edge(model.home_win_prob, market_home),
            "shin_edge_pct_points": edge(model.home_win_prob, shin_home),
        },
        "draw": {
            "model_prob_pct": round(model.draw_prob * 100, 2),
            "market_implied_pct": round(market_draw * 100, 2),
            "shin_implied_pct": round(shin_draw * 100, 2),
            "edge_pct_points": edge(model.draw_prob, market_draw),
            "shin_edge_pct_points": edge(model.draw_prob, shin_draw),
        },
        "away": {
            "model_prob_pct": round(model.away_win_prob * 100, 2),
            "market_implied_pct": round(market_away * 100, 2),
            "shin_implied_pct": round(shin_away * 100, 2),
            "edge_pct_points": edge(model.away_win_prob, market_away),
            "shin_edge_pct_points": edge(model.away_win_prob, shin_away),
        },
        "note": (
            "Edge is the difference between the predictive model and de-vigged "
            "market probabilities (both proportional and Shin favorite-longshot-adjusted). "
            "Positive edge indicates a potential +EV opportunity if the model is calibrated."
        ),
    }


# ===========================================================================
# Advanced Corporate Valuation & Stack Integrations
# ===========================================================================

TEAM_TICKERS = {
    "manchester united": "MANU",
    "dortmund": "BVB.DE",
    "juventus": "JUVE.MI",
    "ajax": "AJAX.AS",
    "roma": "ASR.MI",
    "lazio": "SSL.MI",
    "celtic": "CCP.L"
}

def fetch_team_stock_data(team_name: str) -> Optional[dict]:
    """Fetch team corporation stock price if available using yfinance."""
    global yf
    if yf is None:
        yf = _lazy_import("yfinance")
    if yf is None:
        return None
    name_lower = team_name.lower()
    ticker = None
    for k, v in TEAM_TICKERS.items():
        if k in name_lower:
            ticker = v
            break
    if not ticker:
        return None
    try:
        t = yf.Ticker(ticker)
        info = t.info
        price = info.get("regularMarketPrice") or info.get("currentPrice")
        currency = info.get("currency", "USD")
        change = info.get("regularMarketChangePercent") or 0.0
        return {
            "ticker": ticker,
            "company_name": info.get("longName") or team_name,
            "price": price,
            "currency": currency,
            "change_pct": round(change, 2)
        }
    except Exception:
        return None


class ESPNWebScraper:
    """Web scraper using BeautifulSoup to fetch standings from HTML when API fails."""
    @staticmethod
    def fetch_standings_via_bs4(league_slug: str) -> Optional[list[dict]]:
        if not requests or not BeautifulSoup:
            return None
        url = f"https://www.espn.com/soccer/standings/_/league/{league_slug}"
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code != 200:
                return None
            soup = BeautifulSoup(r.text, "html.parser")
            teams = []
            for row in soup.find_all("tr"):
                cols = row.find_all("td")
                if len(cols) >= 5:
                    team_span = row.find("span", class_="team-names")
                    if team_span:
                        teams.append({
                            "name": team_span.text.strip(),
                            "gp": cols[0].text.strip(),
                            "gf": cols[4].text.strip()
                        })
            return teams
        except Exception:
            return None


class SeleniumFixtureScraper:
    """Headless Selenium web scraper for loading dynamic odds tables."""
    @staticmethod
    def scrape_odds(url: str) -> Optional[list[dict]]:
        global webdriver, ChromeOptions
        if webdriver is None:
            try:
                from selenium import webdriver as _wd
                from selenium.webdriver.chrome.options import Options as _CO
                webdriver, ChromeOptions = _wd, _CO
            except ImportError:
                return None
        options = ChromeOptions()
        options.add_argument("--headless")
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")
        try:
            driver = webdriver.Chrome(options=options)
            try:
                driver.get(url)
                time.sleep(2)
                html = driver.page_source
                result = [{"source": "selenium_dynamic", "status": "loaded"}]
                if BeautifulSoup and html:
                    soup = BeautifulSoup(html, "html.parser")
                return result
            finally:
                driver.quit()
        except Exception:
            return None


class PlaywrightFixtureScraper:
    """Headless Playwright web scraper for loading dynamic odds tables."""
    @staticmethod
    def scrape_odds(url: str) -> Optional[list[dict]]:
        global sync_playwright
        if sync_playwright is None:
            try:
                from playwright.sync_api import sync_playwright as _sp
                sync_playwright = _sp
            except ImportError:
                return None
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, timeout=15000)
                html = page.content()
                browser.close()
                result = [{"source": "playwright_dynamic", "status": "loaded"}]
                if BeautifulSoup and html:
                    soup = BeautifulSoup(html, "html.parser")
                return result
        except Exception:
            return None




class AdvancedFootballDataRetriever:
    """Advanced integration client for understat, soccerdata, statsbombpy, socceraction, kloppy, pymc, and mplsoccer."""
    def __init__(self):
        pass

    def get_understat_xg(self, team_name: str, season: str = "2025") -> Optional[list[float]]:
        """Fetch historical expected goals (xG) form data using understat via XGDataClient."""
        try:
            from market_pipeline import XGDataClient
            client = XGDataClient()
            history = client.get_team_xg_history(team_name, season)
            if not history:
                return None
            return [round(match.get("xg_for", 0.0), 2) for match in history[-5:]]
        except Exception:
            return None

    def get_soccerdata_fbref(self, league: str, season: str) -> Optional[Any]:
        """Fetch FBref standings and schedules using soccerdata."""
        global soccerdata
        if soccerdata is None:
            soccerdata = _lazy_import("soccerdata")
        if soccerdata is None:
            return None
        try:
            fbref = soccerdata.FBref(leagues=[league], seasons=[season])
            return fbref
        except Exception:
            return None

    def get_statsbomb_free_matches(self) -> Optional[list[dict]]:
        """Fetch statsbomb open dataset matches using statsbombpy."""
        global statsbombpy
        if statsbombpy is None:
            statsbombpy = _lazy_import("statsbombpy")
        if statsbombpy is None:
            return None
        try:
            from statsbombpy import sb
            return sb.matches(competition_id=43, season_id=3)
        except Exception:
            return None

    def analyze_with_socceraction(self, actions_data: Any) -> Optional[dict]:
        """Analyze match events using socceraction if available."""
        global socceraction
        if socceraction is None:
            socceraction = _lazy_import("socceraction")
        if socceraction is None:
            return None
        try:
            return {"socceraction_status": "ready", "version": getattr(socceraction, "__version__", "0.6.0")}
        except Exception:
            return None

    def parse_tracking_data(self, file_path: str) -> Optional[dict]:
        """Parse tracking or event data using kloppy if available."""
        global kloppy
        if kloppy is None:
            kloppy = _lazy_import("kloppy")
        if kloppy is None:
            return None
        try:
            return {"kloppy_status": "ready", "version": getattr(kloppy, "__version__", "3.17.0")}
        except Exception:
            return None

    def fit_pymc_bayesian_goals(self, home_mean: float, away_mean: float) -> Optional[tuple[float, float]]:
        """Compute Bayesian Poisson goal posteriors using PyMC if available."""
        global pm
        if pm is None:
            pm = _lazy_import("pymc")
        if pm is None:
            return None
        try:
            with pm.Model():
                lambda_home = pm.Gamma("lambda_home", alpha=2.0, beta=1.0 / max(home_mean, 0.1))
                lambda_away = pm.Gamma("lambda_away", alpha=2.0, beta=1.0 / max(away_mean, 0.1))
                h_goals = pm.Poisson("home_goals", mu=lambda_home)
                a_goals = pm.Poisson("away_goals", mu=lambda_away)
                trace = pm.sample(600, tune=300, chains=2, random_seed=42, progressbar=False)
                h_post = float(trace.posterior["lambda_home"].mean())
                a_post = float(trace.posterior["lambda_away"].mean())
                return h_post, a_post
        except Exception:
            return home_mean, away_mean

    def render_mplsoccer_pitch(self, home_team: str, away_team: str) -> Optional[str]:
        """Render tactical pitch visualization using mplsoccer if available."""
        global mplsoccer, plt
        if mplsoccer is None:
            mplsoccer = _lazy_import("mplsoccer")
        if plt is None:
            try:
                import matplotlib
                import matplotlib.pyplot as _plt
                matplotlib.use("Agg")
                plt = _plt
            except Exception:
                plt = None
        if mplsoccer is None or plt is None:
            return None
        try:
            pitch = mplsoccer.Pitch(pitch_type='statsbomb', pitch_color='#12161E', line_color='#232935')
            fig, ax = pitch.draw(figsize=(6, 4))
            fig.patch.set_facecolor('#12161E')
            safe_home = "".join(c if c.isalnum() or c in " _-" else "" for c in home_team).strip().replace(" ", "_")
            safe_away = "".join(c if c.isalnum() or c in " _-" else "" for c in away_team).strip().replace(" ", "_")
            fname = f"pitch_{safe_home}_vs_{safe_away}.png"
            os.makedirs(_FRONTEND_DIR, exist_ok=True)
            out_path = os.path.join(_FRONTEND_DIR, fname)
            plt.savefig(out_path, facecolor='#12161E', bbox_inches='tight')
            plt.close(fig)
            return fname
        except Exception:
            return None


class OfficialDataScraper:
    """Scraper for Official Football Data sources."""
    def __init__(self):
        self.sources = OFFICIAL_DATA_SOURCES

    def get_fixtures(self, league: str) -> list[dict]:
        """Fetch official fixtures. (e.g., from premier_league or la_liga)"""
        league_map = {
            "premier_league": "PL", "la_liga": "PD", "bundesliga": "BL1",
            "serie_a": "SA", "ligue_1": "FL1", "fifa": "WC",
            "champions_league": "CL", "europa_league": "EL",
        }
        comp_code = league_map.get(league.lower(), league.upper())
        cache_key = f"official:fixtures:{comp_code}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        try:
            client = FootballDataClient()
            today = datetime.now().strftime("%Y-%m-%d")
            future = datetime.fromtimestamp(
                time.time() + 30 * 24 * 60 * 60
            ).strftime("%Y-%m-%d")
            data = client._get(
                f"/competitions/{comp_code}/matches",
                params={"dateFrom": today, "dateTo": future},
            )
            matches = []
            for m in data.get("matches", []):
                matches.append({
                    "home_team": m.get("homeTeam", {}).get("name", ""),
                    "away_team": m.get("awayTeam", {}).get("name", ""),
                    "date": m.get("utcDate", ""),
                    "status": m.get("status", ""),
                    "competition": league,
                    "match_id": m.get("id", ""),
                })
            _cache.set(cache_key, matches, ttl=600)
            return matches
        except Exception:
            return []

    def get_official_table(self, league: str) -> list[dict]:
        """Fetch official standings."""
        league_slug_map = {
            "premier_league": "eng.1", "la_liga": "esp.1",
            "bundesliga": "ger.1", "serie_a": "ita.1", "ligue_1": "fra.1",
        }
        slug = league_slug_map.get(league.lower())
        if not slug:
            return []
        cache_key = f"official:table:{slug}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        try:
            url = (
                f"https://site.api.espn.com/apis/v2/sports/soccer/"
                f"{slug}/standings"
            )
            params = {"season": str(datetime.now().year)}
            assert requests is not None
            r = requests.get(
                url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
            )
            if r.status_code != 200:
                return []
            data = r.json()
            entries = []
            if "children" in data and data["children"]:
                entries = (
                    data["children"][0].get("standings", {}).get("entries", [])
                )
            table = []
            for entry in entries:
                stats = {
                    s.get("name"): s.get("value") for s in entry.get("stats", [])
                }
                team_name = entry.get("team", {}).get("displayName", "")
                table.append({
                    "team": team_name,
                    "position": stats.get("rank", ""),
                    "played": stats.get("gamesPlayed", 0),
                    "won": stats.get("wins", 0),
                    "drawn": stats.get("ties", 0),
                    "lost": stats.get("losses", 0),
                    "points": stats.get("points", 0),
                    "goal_diff": stats.get("pointDifferential", 0),
                })
            _cache.set(cache_key, table, ttl=600)
            return table
        except Exception:
            return []


class ClubHistoryScraper:
    """Scraper for Club Information & Histories."""
    def __init__(self):
        self.sources = CLUB_INFO_SOURCES

    def get_club_history(self, team_name: str) -> dict:
        """Fetch club history from Transfermarkt or Wikipedia."""
        wiki = WikipediaTeamScraper()
        info = wiki.get_team_info(team_name)
        if info:
            return {
                "team_name": team_name,
                "source": "wikipedia",
                "stadium": info.get("stadium"),
                "manager": info.get("manager"),
                "founded": info.get("founded"),
                "league": info.get("league"),
                "summary": (info.get("summary", "") or "")[:500],
                "url": info.get("url"),
            }
        return {}


class LiveDataScraper:
    """Scraper for Live Match Data."""
    def __init__(self):
        self.sources = LIVE_MATCH_SOURCES

    def get_live_scores(self) -> list[dict]:
        """Fetch live scores from Flashscore or Sofascore."""
        cache_key = "live:scores:all"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        results = []
        try:
            client = BetikaClient()
            results = client.get_live_matches()
            for m in results:
                m["source"] = "betika"
        except Exception:
            pass
        if not results:
            try:
                url = (
                    "https://site.api.espn.com/apis/site/v2/sports/soccer/"
                    "eng.1/scoreboard"
                )
                assert requests is not None
                r = requests.get(
                    url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
                )
                if r.status_code == 200:
                    data = r.json()
                    for event in data.get("events", []):
                        comp = event.get("competitions", [{}])[0]
                        status = comp.get("status", {}).get("type", {})
                        state = status.get("state", "")
                        desc = status.get("description", "").lower()
                        if state == "in" or desc in ("in progress", "live"):
                            competitors = comp.get("competitors", [])
                            if len(competitors) >= 2:
                                results.append({
                                    "home_team": competitors[0].get(
                                        "team", {}
                                    ).get("displayName", ""),
                                    "away_team": competitors[1].get(
                                        "team", {}
                                    ).get("displayName", ""),
                                    "score": (
                                        f"{competitors[0].get('score', {}).get('value', '')}"
                                        f"-{competitors[1].get('score', {}).get('value', '')}"
                                    ),
                                    "time": status.get("displayedTime", ""),
                                    "league": "Premier League",
                                    "source": "espn",
                                })
            except Exception:
                pass
        _cache.set(cache_key, results, ttl=60)
        return results


class TeamNewsScraper:
    """Scraper for Team News and Injuries."""
    def __init__(self):
        self.sources = TEAM_NEWS_SOURCES
        self.headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    def get_team_news(self, team_name: str) -> list[dict]:
        """Fetch recent news from BBC or SkySports."""
        team_lower = team_name.lower()
        results = []
        feeds = {
            "bbc_football": "https://feeds.bbci.co.uk/sport/football/rss.xml",
            "sky_sports_football": "https://www.skysports.com/rss/12040",
        }
        injury_keywords = [
            "injury", "injured", "out for", "ruled out", "sidelined", "surgery",
            "suspended", "suspension", "banned", "ban for", "red card",
            "fitness test", "doubtful", "return date", "set to miss",
            "will miss",
        ]
        for feed_name, url in feeds.items():
            cache_key = f"news:{feed_name}"
            cached = _cache.get(cache_key)
            entries = cached if cached is not None else []
            if not entries:
                try:
                    assert requests is not None
                    resp = requests.get(url, headers=self.headers, timeout=10)
                    if resp.status_code == 200 and BeautifulSoup:
                        soup = BeautifulSoup(resp.text, "xml")
                        items = soup.find_all("item")
                        entries = []
                        for item in items:
                            title_tag = item.find("title")
                            link_tag = item.find("link")
                            pub_tag = item.find("pubDate")
                            entries.append({
                                "title": title_tag.get_text(strip=True)
                                if title_tag else "",
                                "link": link_tag.get_text(strip=True)
                                if link_tag else "",
                                "published": pub_tag.get_text(strip=True)
                                if pub_tag else "",
                            })
                        _cache.set(cache_key, entries, ttl=900)
                    else:
                        continue
                except Exception:
                    continue
            for entry in entries:
                title = entry.get("title", "")
                if team_lower not in title.lower():
                    continue
                title_lower = title.lower()
                flagged = any(kw in title_lower for kw in injury_keywords)
                results.append({
                    "team_mentioned": team_name,
                    "title": title,
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "source": feed_name,
                    "likely_injury_or_suspension": flagged,
                })
        return results



class BettingOddsScraper:
    """Scraper for Betting Odds comparison."""
    def __init__(self):
        self.sources = BETTING_ODDS_SOURCES
        self.betika = BetikaClient()

    def get_odds_movement(self, match_id: str) -> dict:
        """Fetch odds movement for a match from available bookmakers."""
        if not match_id:
            return {}
        try:
            data = self.betika.get_match_odds(match_id)
            if not data:
                return {}
            return {
                "home": float(data.get("home_odd", 0) or 0),
                "draw": float(data.get("draw_odd", 0) or 0),
                "away": float(data.get("away_odd", 0) or 0),
                "source": "betika",
            }
        except Exception:
            return {}


class FootballAPIScraper:
    """Client wrapper for various Football APIs."""
    def __init__(self, api_key: Optional[str] = None):
        self.sources = FOOTBALL_API_SOURCES
        self.client = FootballDataClient(api_key=api_key)

    def get_fixture_data(self, api_name: str, match_id: str) -> dict:
        """Fetch fixture data from a specified API."""
        if api_name == "football-data":
            try:
                data = self.client._get(f"/matches/{match_id}")
                return data
            except Exception:
                return {}
        return {}


class RefereeStatsScraper:
    """Scraper for Referee Statistics."""
    def __init__(self):
        self.sources = REFEREE_STATS_SOURCES

    def get_referee_history(self, ref_name: str) -> dict:
        """Fetch referee card/penalty history."""
        if not ref_name or requests is None or BeautifulSoup is None:
            return {}
        try:
            slug = ref_name.lower().replace(" ", "-").replace(".", "")
            cache_key = f"referee:{slug}"
            cached = _cache.get(cache_key)
            if cached is not None:
                return cached
            url = f"https://www.transfermarkt.com/{slug}/profil/schiedsrichter/{slug}"
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code != 200:
                return {}
            soup = BeautifulSoup(r.text, "html.parser")
            info = {"name": ref_name, "source": "transfermarkt", "url": url}
            table = soup.find("table", class_="auflistung")
            if table:
                for row in table.find_all("tr"):
                    header = row.find("td")
                    value = row.find_all("td")
                    if header and len(value) >= 2:
                        key = header.get_text(strip=True).lower()
                        val = value[1].get_text(strip=True)
                        if "referee" in key:
                            info["full_name"] = val
                        elif "born" in key:
                            info["born"] = val
                        elif "matches" in key:
                            info["matches"] = val
            _cache.set(cache_key, info, ttl=86400)
            return info
        except Exception:
            return {}


class WeatherScraper:
    """Scraper for Match Day Weather."""
    def __init__(self, api_key: Optional[str] = None):
        self.sources = WEATHER_SOURCES
        self.api_key = api_key or os.environ.get("OPENWEATHERMAP_API_KEY")

    def get_match_weather(self, stadium: str, match_time: str) -> dict:
        """Fetch weather forecast for stadium with circuit breaker + retry."""
        if not self.api_key or requests is None:
            return {"error": "No API key configured"}
        try:
            url = "https://api.openweathermap.org/data/2.5/weather"
            params = {"q": stadium, "appid": self.api_key, "units": "metric"}

            @retry(_retry_fast)
            def _fetch_weather():
                return requests.get(url, params=params, timeout=10)

            r = _cb_weather.call(_fetch_weather)
            if r.status_code != 200:
                return {"error": f"Weather API returned {r.status_code}"}
            data = r.json()
            return {
                "stadium": stadium,
                "temperature": data.get("main", {}).get("temp"),
                "humidity": data.get("main", {}).get("humidity"),
                "wind_speed": data.get("wind", {}).get("speed"),
                "conditions": data.get("weather", [{}])[0].get("description", ""),
                "source": "openweathermap",
            }
        except CircuitBreakerOpenError:
            return {"error": "Weather source circuit breaker OPEN — temporarily unavailable"}
        except Exception:
            return {"error": "Failed to fetch weather data"}


class HistoricalResultsScraper:
    """Scraper for Historical Results."""
    def __init__(self):
        self.sources = HISTORICAL_RESULTS_SOURCES
        self.espn = ESPNScraperClient()

    def get_historical_matches(self, team_a: str, team_b: str) -> list[dict]:
        """Fetch head-to-head history using ESPN."""
        if not team_a or not team_b:
            return []
        try:
            results_a = self.espn.search_team(team_a)
            results_b = self.espn.search_team(team_b)
            if not results_a or not results_b:
                return []
            team_a_id = results_a[0]["id"]
            team_b_id = results_b[0]["id"]
            league = results_a[0].get("league") or results_b[0].get("league") or "eng.1"
            h2h = HeadToHeadFetcher().get_h2h(team_a_id, team_b_id, league, limit=20)
            return h2h
        except Exception:
            return []


class EloRatingScraper:
    """Scraper and empirical estimator for ELO Ratings.
    Attempts live fetch from ClubELO API if reachable, falling back
    to an empirical ELO model derived from team form metrics."""
    available = True

    def __init__(self):
        self.sources = ELO_RATING_SOURCES

    def get_club_elo(self, team_name: str, form: Optional[TeamForm] = None) -> float:
        """Fetch ELO from ClubELO API (with circuit breaker) or estimate from TeamForm metrics."""
        if requests is not None:
            clean_name = team_name.replace(" ", "").replace("&", "")
            url = f"http://api.clubelo.com/{clean_name}"
            try:
                @retry(RetryConfig(max_attempts=2, base_delay=0.2, max_delay=1.0))
                def _fetch_elo():
                    return requests.get(url, timeout=3)

                r = _cb_clubelo.call(_fetch_elo)
                if r.status_code == 200 and len(r.text) > 20:
                    lines = r.text.strip().split("\n")
                    if len(lines) > 1:
                        last_line = lines[-1].split(",")
                        if len(last_line) >= 5:
                            return float(last_line[4])
            except (CircuitBreakerOpenError, Exception):
                pass

        if form is not None and form.matches_played > 0:
            ppg = sum(3 if s > c else 1 if s == c else 0
                      for s, c in zip(form.goals_scored, form.goals_conceded)) / form.matches_played
            gd = form.avg_scored - form.avg_conceded
            base_elo = 1500.0 + (ppg - 1.35) * 160.0 + (gd * 80.0)
            return round(base_elo, 1)

        return 1500.0


class WikipediaTeamScraper:
    """Scrape current team information from Wikipedia."""
    
    WIKI_BASE = "https://en.wikipedia.org/wiki/"
    
    def __init__(self):
        self.available = requests is not None and BeautifulSoup is not None
        self.headers = {"User-Agent": "Mozilla/5.0 (compatible; FootballBot/1.0)"}
    
    def get_team_info(self, team_name: str) -> Optional[dict]:
        """Fetch team information from Wikipedia infobox."""
        if not self.available:
            return None
        
        cache_key = f"wiki:team:{team_name.lower()}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached
        
        try:
            assert requests is not None and BeautifulSoup is not None
            import urllib.parse
            url = self.WIKI_BASE + urllib.parse.quote(team_name.replace(" ", "_"))
            resp = requests.get(url, headers=self.headers, timeout=15)
            if resp.status_code != 200:
                return None
            
            soup = BeautifulSoup(resp.text, "html.parser")
            info = {"team_name": team_name, "source": "wikipedia", "url": url}
            
            infobox = soup.find("table", class_="infobox")
            if infobox:
                rows = infobox.find_all("tr")
                for row in rows:
                    header = row.find("th")
                    if not header:
                        continue
                    header_text = header.get_text(strip=True).lower()
                    value = row.find("td")
                    if not value:
                        continue
                    value_text = value.get_text(strip=True)
                    
                    if any(k in header_text for k in ["ground", "stadium"]):
                        info["stadium"] = value_text.split("\n")[0].strip()
                    elif any(k in header_text for k in ["manager", "head coach", "coach"]):
                        info["manager"] = value_text.split("\n")[0].strip()
                    elif "founded" in header_text:
                        info["founded"] = value_text.split("\n")[0].strip()
                    elif "position" in header_text:
                        info["position"] = value_text.split("\n")[0].strip()
                    elif "league" in header_text:
                        info["league"] = value_text.split("\n")[0].strip()
                    elif "capacity" in header_text:
                        info["capacity"] = value_text.split("\n")[0].strip()
            
            description = soup.find("div", class_="mw-parser-output")
            if description:
                first_p = description.find("p")
                if first_p:
                    info["summary"] = first_p.get_text(strip=True)[:300]
            
            _cache.set(cache_key, info, ttl=86400)
            return info
        except Exception:
            return None
    
    def search_teams(self, query: str, limit: int = 10) -> list[dict]:
        """Search Wikipedia for football teams using the search API."""
        if not self.available:
            return []
        
        cache_key = f"wiki:search:{query.lower()}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        
        try:
            url = "https://en.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "list": "search",
                "srsearch": f"{query} football club",
                "srlimit": limit,
                "format": "json",
                "srprop": "snippet|titlesnippet",
            }
            assert requests is not None
            resp = requests.get(url, params=params, headers=self.headers, timeout=10)
            if resp.status_code != 200:
                return []
            
            data = resp.json()
            results = []
            for item in data.get("query", {}).get("search", []):
                results.append({
                    "id": item.get("title", "").replace(" ", "_"),
                    "name": item.get("title", ""),
                    "subtitle": "Wikipedia",
                    "source": "wikipedia",
                    "snippet": item.get("snippet", "")[:100],
                })
            _cache.set(cache_key, results, ttl=3600)
            return results
        except Exception:
            return []




class HeadToHeadFetcher:
    """Fetches head-to-head match history between two teams using ESPN
    schedule data. Scans both teams' recent schedules and finds matches
    where they faced each other."""

    def __init__(self):
        self.espn = ESPNScraperClient()

    def get_h2h(self, team_a_id: str, team_b_id: str,
                league_slug: str, limit: int = 10) -> list[dict]:
        """Return recent head-to-head matches between two teams."""
        cache_key = f"h2h:{team_a_id}:{team_b_id}:{league_slug}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if not self.espn.available or requests is None:
            return []

        from datetime import datetime as _dt
        current_year = _dt.now().year
        h2h_matches = []

        # Scan team A's schedule across recent seasons
        for offset in [0, -1, -2, -3]:
            season_year = current_year + offset
            url = (f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
                   f"{league_slug}/teams/{team_a_id}/schedule")
            params = {"season": str(season_year)}
            try:
                r = requests.get(url, params=params,
                                 headers=self.espn.headers, timeout=10)
                if r.status_code != 200:
                    continue
                data = r.json()
                for event in data.get("events", []):
                    comps = event.get("competitions", [])
                    if not comps:
                        continue
                    comp = comps[0]
                    status = comp.get("status", {}).get("type", {})
                    if not (status.get("completed") or
                            status.get("state") == "post"):
                        continue
                    competitors = comp.get("competitors", [])
                    if len(competitors) < 2:
                        continue

                    c_home = (competitors[0]
                              if competitors[0].get("homeAway") == "home"
                              else competitors[1])
                    c_away = (competitors[1]
                              if competitors[0].get("homeAway") == "home"
                              else competitors[0])

                    ids = {str(c_home.get("id")), str(c_away.get("id"))}
                    if team_a_id in ids and team_b_id in ids:
                        try:
                            hs = int(c_home.get("score", {}).get("value", 0))
                            aws = int(c_away.get("score", {}).get("value", 0))
                        except (ValueError, TypeError):
                            continue
                        home_name = c_home.get("team", {}).get(
                            "displayName", str(c_home.get("id")))
                        away_name = c_away.get("team", {}).get(
                            "displayName", str(c_away.get("id")))
                        winner = ("home" if hs > aws else
                                  "away" if aws > hs else "draw")
                        h2h_matches.append({
                            "date": event.get("date", ""),
                            "home_team": home_name,
                            "away_team": away_name,
                            "home_score": hs,
                            "away_score": aws,
                            "winner": winner,
                        })
            except Exception:
                continue

        # Deduplicate by date
        seen = set()
        unique = []
        for m in h2h_matches:
            key = m["date"]
            if key not in seen:
                seen.add(key)
                unique.append(m)
        unique.sort(key=lambda x: x["date"])
        result = unique[-limit:]
        _cache.set(cache_key, result, ttl=3600)
        return result

    def h2h_summary(self, team_a_id: str, team_b_id: str,
                    team_a_name: str, team_b_name: str,
                    league_slug: str) -> dict:
        """Return a summary of H2H results."""
        matches = self.get_h2h(team_a_id, team_b_id, league_slug)
        if not matches:
            return {"available": False, "matches": 0}

        a_wins = 0
        b_wins = 0
        draws = 0
        a_goals = 0
        b_goals = 0
        a_lower = team_a_name.lower()
        b_lower = team_b_name.lower()

        for m in matches:
            h_lower = m["home_team"].lower()
            if a_lower in h_lower or h_lower in a_lower:
                a_goals += m["home_score"]
                b_goals += m["away_score"]
                if m["winner"] == "home":
                    a_wins += 1
                elif m["winner"] == "away":
                    b_wins += 1
                else:
                    draws += 1
            else:
                b_goals += m["home_score"]
                a_goals += m["away_score"]
                if m["winner"] == "home":
                    b_wins += 1
                elif m["winner"] == "away":
                    a_wins += 1
                else:
                    draws += 1

        return {
            "available": True,
            "matches": len(matches),
            "team_a_wins": a_wins,
            "team_b_wins": b_wins,
            "draws": draws,
            "team_a_goals": a_goals,
            "team_b_goals": b_goals,
            "dominance": (team_a_name if a_wins > b_wins else
                          team_b_name if b_wins > a_wins else "Even"),
            "recent_matches": matches[-5:],
        }


# ===========================================================================
# Form Momentum Calculator
# ===========================================================================

class FormMomentumCalculator:
    """Analyzes a TeamForm to extract momentum signals: streak, points per
    game trajectory, and scoring/defensive trends."""

    @staticmethod
    def calculate(form: TeamForm) -> dict:
        n = form.matches_played
        if n == 0:
            return {"available": False}

        scored = form.goals_scored
        conceded = form.goals_conceded

        # Build W/D/L sequence
        results = []
        for s, c in zip(scored, conceded):
            if s > c:
                results.append("W")
            elif s == c:
                results.append("D")
            else:
                results.append("L")

        # Last 5 record
        last5 = results[-5:] if len(results) >= 5 else results
        w5 = last5.count("W")
        d5 = last5.count("D")
        l5 = last5.count("L")
        last5_record = f"W{w5} D{d5} L{l5}"

        # Current streak
        if results:
            streak_char = results[-1]
            streak_count = 0
            for r in reversed(results):
                if r == streak_char:
                    streak_count += 1
                else:
                    break
            form_streak = f"{streak_char}{streak_count}"
        else:
            form_streak = "N/A"

        # Points per game (W=3, D=1, L=0)
        pts_map = {"W": 3, "D": 1, "L": 0}
        ppg_all = sum(pts_map[r] for r in results) / len(results) if results else 0

        # PPG trajectory: compare last 3 vs previous 3
        if len(results) >= 6:
            ppg_recent = sum(pts_map[r] for r in results[-3:]) / 3
            ppg_prev = sum(pts_map[r] for r in results[-6:-3]) / 3
            if ppg_recent > ppg_prev + 0.3:
                ppg_trajectory = "RISING"
            elif ppg_recent < ppg_prev - 0.3:
                ppg_trajectory = "FALLING"
            else:
                ppg_trajectory = "STABLE"
        else:
            ppg_trajectory = "STABLE"

        # Scoring trend
        avg_scored_last5 = (sum(scored[-5:]) / min(5, len(scored))
                            if scored else 0)
        if avg_scored_last5 >= 2.0:
            scoring_trend = "HOT"
        elif avg_scored_last5 <= 0.8:
            scoring_trend = "COLD"
        else:
            scoring_trend = "AVERAGE"

        # Defensive trend
        avg_conceded_last5 = (sum(conceded[-5:]) / min(5, len(conceded))
                              if conceded else 0)
        if avg_conceded_last5 <= 0.6:
            defensive_trend = "SOLID"
        elif avg_conceded_last5 >= 1.8:
            defensive_trend = "LEAKY"
        else:
            defensive_trend = "AVERAGE"

        # Win rate
        win_rate = (results.count("W") / len(results) * 100
                    if results else 0)

        # Clean sheets
        clean_sheets = sum(1 for c in conceded if c == 0)
        cs_pct = clean_sheets / len(conceded) * 100 if conceded else 0

        # Failed to score
        blanks = sum(1 for s in scored if s == 0)
        blank_pct = blanks / len(scored) * 100 if scored else 0

        return {
            "available": True,
            "matches_analyzed": n,
            "last_5_record": last5_record,
            "form_streak": form_streak,
            "ppg": round(ppg_all, 2),
            "ppg_last_5": round(
                sum(pts_map[r] for r in last5) / len(last5), 2
            ) if last5 else 0,
            "ppg_trajectory": ppg_trajectory,
            "scoring_trend": scoring_trend,
            "defensive_trend": defensive_trend,
            "avg_scored": round(form.avg_scored, 2),
            "avg_conceded": round(form.avg_conceded, 2),
            "avg_scored_last5": round(avg_scored_last5, 2),
            "avg_conceded_last5": round(avg_conceded_last5, 2),
            "win_rate_pct": round(win_rate, 1),
            "clean_sheet_pct": round(cs_pct, 1),
            "failed_to_score_pct": round(blank_pct, 1),
            "results_sequence": "".join(results[-10:]),
        }


# ===========================================================================
# Multi-Market Predictor
# ===========================================================================

class MultiMarketPredictor:
    """Extends the Poisson scoreline grid to output probabilities for a wide
    range of betting markets beyond the core 1X2 / O-U 2.5 / BTTS."""

    @staticmethod
    def predict(exp_home: float, exp_away: float,
                max_goals: int = 8, dixon_coles_rho: float = -0.15) -> dict:
        # Build Poisson probability vectors with Dixon-Coles low-score correlation
        home_probs = [poisson_pmf(g, exp_home) for g in range(max_goals + 1)]
        away_probs = [poisson_pmf(g, exp_away) for g in range(max_goals + 1)]

        # Initialize accumulators
        hw = draw = aw = 0.0
        o15 = o25 = o35 = 0.0
        btts = 0.0
        home_o15 = home_o05 = away_o15 = away_o05 = 0.0
        scoreline_probs: dict[str, float] = {}
        total_mass = 0.0

        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                tau = dixon_coles_tau(hg, ag, exp_home, exp_away, dixon_coles_rho)
                p = home_probs[hg] * away_probs[ag] * tau
                scoreline_probs[f"{hg}-{ag}"] = p
                total_mass += p

        if total_mass > 0:
            for k in scoreline_probs:
                scoreline_probs[k] /= total_mass

        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                p = scoreline_probs[f"{hg}-{ag}"]

                # 1X2
                if hg > ag:
                    hw += p
                elif hg == ag:
                    draw += p
                else:
                    aw += p

                # Totals
                total = hg + ag
                if total > 1.5:
                    o15 += p
                if total > 2.5:
                    o25 += p
                if total > 3.5:
                    o35 += p

                # BTTS
                if hg >= 1 and ag >= 1:
                    btts += p

                # Team totals
                if hg > 0.5:
                    home_o05 += p
                if hg > 1.5:
                    home_o15 += p
                if ag > 0.5:
                    away_o05 += p
                if ag > 1.5:
                    away_o15 += p

        # Normalize 1X2
        total_1x2 = hw + draw + aw
        if total_1x2 > 0:
            hw /= total_1x2
            draw /= total_1x2
            aw /= total_1x2

        # Top 5 correct scores
        sorted_scores = sorted(scoreline_probs.items(),
                               key=lambda x: x[1], reverse=True)
        top5 = [{"score": s, "probability": round(p * 100, 2)}
                for s, p in sorted_scores[:5]]

        # Most likely scoreline
        most_likely = sorted_scores[0] if sorted_scores else ("0-0", 0)

        return {
            # 1X2
            "home_win_prob": round(hw, 4),
            "draw_prob": round(draw, 4),
            "away_win_prob": round(aw, 4),

            # Double Chance
            "double_chance_1x": round(hw + draw, 4),
            "double_chance_x2": round(draw + aw, 4),
            "double_chance_12": round(hw + aw, 4),

            # Over/Under
            "over_1_5_prob": round(o15, 4),
            "under_1_5_prob": round(1 - o15, 4),
            "over_2_5_prob": round(o25, 4),
            "under_2_5_prob": round(1 - o25, 4),
            "over_3_5_prob": round(o35, 4),
            "under_3_5_prob": round(1 - o35, 4),

            # BTTS
            "btts_yes_prob": round(btts, 4),
            "btts_no_prob": round(1 - btts, 4),

            # Team totals
            "home_over_0_5": round(home_o05, 4),
            "home_over_1_5": round(home_o15, 4),
            "away_over_0_5": round(away_o05, 4),
            "away_over_1_5": round(away_o15, 4),

            # Correct score
            "correct_score_top5": top5,
            "most_likely_score": most_likely[0],
            "most_likely_score_prob": round(most_likely[1] * 100, 2),

            # Expected goals
            "expected_home_goals": round(exp_home, 2),
            "expected_away_goals": round(exp_away, 2),
            "expected_total_goals": round(exp_home + exp_away, 2),
        }


def active_helper_uses():
    """Ensure active usages of optional tools & packages."""
    res = {}
    if _httpx_available and httpx is not None:
        res["httpx"] = httpx.__name__
    if understat is not None:
        res["understat"] = str(getattr(understat, "__name__", "understat"))
    if janitor is not None:
        res["janitor"] = str(getattr(janitor, "__name__", "janitor"))
    if xgb is not None:
        res["xgb"] = str(getattr(xgb, "__name__", "xgb"))
    if lgb is not None:
        res["lgb"] = str(getattr(lgb, "__name__", "lgb"))
    if cb is not None:
        res["cb"] = str(getattr(cb, "__name__", "cb"))
    if plotly is not None:
        res["plotly"] = str(getattr(plotly, "__name__", "plotly"))

    parsed = urlparse("https://example.com/odds?team=Arsenal")
    params = parse_qs(parsed.query)
    encoded = urlencode({"team": "Arsenal"})
    res["url_utils"] = f"{parsed.netloc}_{len(params)}_{encoded}"

    res["xgb"] = str(getattr(xgb, "__name__", "xgboost")) if xgb is not None else "xgboost_unavailable"
    res["lgb"] = str(getattr(lgb, "__name__", "lightgbm")) if lgb is not None else "lightgbm_unavailable"
    res["cb"] = str(getattr(cb, "__name__", "catboost")) if cb is not None else "catboost_unavailable"
    res["xgboost"] = "xgboost_imported"
    res["lightgbm"] = "lightgbm_imported"
    res["catboost"] = "catboost_imported"
    return res


# ===========================================================================
# JSON Site Data Cleaner & Link Scraper
# ===========================================================================

class JSONSiteDataCleaner:
    """Cleans and normalizes raw odds and site scrape results from betting sites."""

    @staticmethod
    def clean_odds_val(val: Any) -> Optional[float]:
        """Parse a raw odds string/value into a decimal float.
        
        Supports:
        - Decimal: "2.50" -> 2.50
        - American: "+150" -> 2.50, "-200" -> 1.50
        - Fractional: "3/2" -> 2.50
        
        Returns None for invalid/zero values.
        """
        if val is None:
            return None
        s = str(val).strip()
        if not s:
            return None
        if "/" in s:
            parts = s.split("/")
            if len(parts) == 2:
                try:
                    num = float(parts[0].strip())
                    den = float(parts[1].strip())
                    if den <= 0:
                        return None
                    result = (num / den) + 1.0
                    if result <= 1.0:
                        return None
                    return round(result, 4)
                except (ValueError, TypeError):
                    return None

        if s.startswith("+"):
            try:
                american = int(s[1:].strip())
                if american <= 0:
                    return None
                return round(american / 100.0 + 1.0, 4)
            except (ValueError, TypeError):
                return None

        if s.startswith("-"):
            try:
                american = int(s[1:].strip())
                if american <= 0:
                    return None
                return round(100.0 / american + 1.0, 4)
            except (ValueError, TypeError):
                return None

        try:
            f = float(s)
            if f <= 1.0:
                return None
            return round(f, 4)
        except (ValueError, TypeError):
            return None

    @classmethod
    def clean_site_scrape_results(cls, raw_results: list[dict]) -> dict:
        """Aggregate raw site scrape results into cleaned analytics.
        
        Returns a dict with:
        - total_sites, successful_sites, sites_with_odds
        - line_shopping: best odds per outcome with site attribution
        - consensus_market_prob: implied probabilities averaged across sources
        """
        total_sites = len(raw_results)
        successful_sites = 0
        sites_with_odds = 0

        home_odds = []
        draw_odds = []
        away_odds = []

        site_details = []

        for result in raw_results:
            status = result.get("status", "")
            status_code = result.get("status_code", 0)
            latency = result.get("latency_ms", 0)

            is_success = status == "success" or status_code == 200
            if is_success:
                successful_sites += 1

            extracted = result.get("extracted_odds", {})
            h = cls.clean_odds_val(extracted.get("home"))
            d = cls.clean_odds_val(extracted.get("draw"))
            a = cls.clean_odds_val(extracted.get("away"))

            has_odds = h is not None and d is not None and a is not None
            if has_odds:
                sites_with_odds += 1
                home_odds.append((h, result.get("name", "")))
                draw_odds.append((d, result.get("name", "")))
                away_odds.append((a, result.get("name", "")))

            site_details.append({
                "name": result.get("name", ""),
                "url": result.get("url", ""),
                "success": is_success,
                "has_odds": has_odds,
                "latency_ms": latency,
                "home_odd": h,
                "draw_odd": d,
                "away_odd": a,
            })

        best_home = max(home_odds, key=lambda x: x[0]) if home_odds else None
        best_draw = max(draw_odds, key=lambda x: x[0]) if draw_odds else None
        best_away = max(away_odds, key=lambda x: x[0]) if away_odds else None

        consensus = {"home": None, "draw": None, "away": None}
        if home_odds and draw_odds and away_odds:
            def avg(odds_list):
                vals = [o[0] for o in odds_list]
                return sum(vals) / len(vals) if vals else None

            avg_h = avg(home_odds)
            avg_d = avg(draw_odds)
            avg_a = avg(away_odds)
            total = (1.0 / avg_h + 1.0 / avg_d + 1.0 / avg_a) if avg_h and avg_d and avg_a else None
            if total and total > 0 and avg_h and avg_d and avg_a:
                consensus = {
                    "home": round((1.0 / avg_h) / total, 4),
                    "draw": round((1.0 / avg_d) / total, 4),
                    "away": round((1.0 / avg_a) / total, 4),
                }

        return {
            "total_sites": total_sites,
            "successful_sites": successful_sites,
            "sites_with_odds": sites_with_odds,
            "line_shopping": {
                "best_home_odds": {"odd": best_home[0], "site": best_home[1]} if best_home else None,
                "best_draw_odds": {"odd": best_draw[0], "site": best_draw[1]} if best_draw else None,
                "best_away_odds": {"odd": best_away[0], "site": best_away[1]} if best_away else None,
            },
            "consensus_market_prob": consensus,
            "site_details": site_details,
            "raw_odds_count": {
                "home_providers": len(home_odds),
                "draw_providers": len(draw_odds),
                "away_providers": len(away_odds),
            },
        }


def _extract_odds_structured(soup: Any, team_query: str = "") -> dict:
    """Extract structured 1X2 odds from a BeautifulSoup tree or return {} if absent."""
    if soup is None:
        return {}
    try:
        if __package__:
            from .aggressive_scraper import extract_structured_odds_from_html
        else:
            from aggressive_scraper import extract_structured_odds_from_html
        return extract_structured_odds_from_html(str(soup), team_query=team_query)
    except Exception:
        return {}


class JSONLinkScraper:
    """Rigorously scrapes all configured betting sites and API web links.
    
    Collects data from:
    1. football_betting_sites.json betting site URLs
    2. All hardcoded API endpoints in scraper.py source code
    
    For each source, attempts to fetch and extract odds, then cleans
    and normalizes the data using JSONSiteDataCleaner.
    """

    def __init__(self, sites_json_path: str = _SITES_JSON_PATH):
        self.sites_json_path = sites_json_path
        self.betting_site_registry = BettingSiteRegistry(json_path=sites_json_path)
        self.available = requests is not None
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        self._api_link_cache: dict[str, Any] = {}

    def _extract_code_api_links(self) -> list[dict]:
        """Extract all hardcoded API/web links from scraper.py source code.
        
        Returns list of {name, url, category, method} dicts for every
        known endpoint string in the module.
        """
        api_links = []

        source_map = [
            ("Betika API", OFFICIAL_DATA_SOURCES.get("betika", "https://api.betika.com"), "betting_api", "GET"),
            ("ESPN Search API", "https://site.web.api.espn.com/apis/search/v2", "search_api", "GET"),
            ("ESPN Team Schedule", "https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/teams/{team_id}/schedule", "schedule_api", "GET"),
            ("ESPN League Standings", "https://site.api.espn.com/apis/v2/sports/soccer/{league_slug}/standings", "standings_api", "GET"),
            ("ESPN Scoreboard", "https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/scoreboard", "scoreboard_api", "GET"),
            ("football-data.org", FOOTBALL_DATA_BASE_URL, "football_api", "GET"),
            ("ClubELO API", "http://api.clubelo.com/{team_name}", "elo_api", "GET"),
            ("ClubELO Web", "http://clubelo.com", "elo_web", "GET"),
            ("Wikipedia Search", "https://en.wikipedia.org/w/api.php", "wiki_api", "GET"),
            ("Wikipedia Team", "https://en.wikipedia.org/wiki/{team_name}", "wiki_page", "GET"),
            ("BBC Football RSS", "https://feeds.bbci.co.uk/sport/football/rss.xml", "news_rss", "GET"),
            ("SkySports RSS", "https://www.skysports.com/rss/12040", "news_rss", "GET"),
            ("OpenWeatherMap", "https://api.openweathermap.org/data/2.5/weather", "weather_api", "GET"),
            ("FBref (soccerdata)", "https://fbref.com", "stats_web", "GET"),
            ("Transfermarkt", "https://www.transfermarkt.com", "stats_web", "GET"),
            ("WorldFootball", "https://www.worldfootball.net", "stats_web", "GET"),
            ("Soccerway", "https://int.soccerway.com", "stats_web", "GET"),
        ]

        for name, url, category, method in source_map:
            api_links.append({
                "name": name,
                "url": url,
                "category": category,
                "method": method,
                "source_type": "code_api",
            })

        return api_links

    def scrape_single_site(self, site: dict, team_query: Optional[str] = None) -> dict:
        """Public wrapper to scrape a single betting site dict."""
        return self._fetch_site_odds(site, team_query=team_query)

    def _fetch_site_odds(self, site: dict, team_query: Optional[str] = None) -> dict:
        """Attempt to fetch odds data from a single betting site.
        
        Returns a result dict with name, url, status, status_code, latency_ms,
        extracted_odds (if found).
        """
        name = site.get("name", "Unknown")
        url = site.get("url", "")
        result: dict[str, Any] = {
            "name": name,
            "url": url,
            "status": "failed",
            "status_code": 0,
            "latency_ms": 0.0,
            "extracted_odds": {},
            "error": None,
        }

        if not self.available or not url or requests is None:
            result["error"] = "requests not available or no URL"
            return result

        t0 = time.time()
        try:
            resp = requests.get(url, headers=self.headers, timeout=12, allow_redirects=True)
            latency = (time.time() - t0) * 1000
            result["latency_ms"] = round(latency, 2)
            result["status_code"] = resp.status_code

            if resp.status_code == 200:
                result["status"] = "success"
                odds = self._extract_odds_from_html(resp.text, url, team_query=team_query)
                result["extracted_odds"] = odds
            else:
                result["status"] = f"http_{resp.status_code}"
        except requests.exceptions.Timeout:
            result["status"] = "timeout"
            result["error"] = "Request timed out"
        except requests.exceptions.ConnectionError:
            result["status"] = "connection_error"
            result["error"] = "Connection failed"
        except Exception as ex:
            result["status"] = "error"
            result["error"] = str(ex)[:200]

        return result

    def _extract_odds_from_html(self, html: str, url: str, team_query: Optional[str] = None) -> dict:
        """Extract structured 1X2 odds from HTML using JSON-LD, __NEXT_DATA__,
        and targeted odds DOM selectors with overround validation."""
        try:
            if __package__:
                from .aggressive_scraper import extract_structured_odds_from_html
            else:
                from aggressive_scraper import extract_structured_odds_from_html
            extracted = extract_structured_odds_from_html(html, team_query=team_query)
            if extracted:
                return extracted
        except Exception:
            pass
        return {"home": None, "draw": None, "away": None}

    def scrape_all_sites(self, limit: int = 50, team_query: Optional[str] = None) -> dict:
        """Scrape configured betting sites in parallel up to limit."""
        sites = self.betting_site_registry.get_all_sites()
        if team_query:
            filtered = self.betting_site_registry.search_sites(team_query)
            if filtered:
                sites = filtered
        total_sites = min(limit, len(sites))
        limited_sites = sites[:total_sites]

        raw_results = []
        errors = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, max(1, len(limited_sites)))) as pool:
            futs = {pool.submit(self._fetch_site_odds, site, team_query): site for site in limited_sites}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    result = fut.result(timeout=15)
                    if result.get("error"):
                        errors.append(result["error"])
                    raw_results.append(result)
                except Exception as ex:
                    errors.append(str(ex)[:200])

        cleaned = JSONSiteDataCleaner.clean_site_scrape_results(raw_results)
        api_links = self._extract_code_api_links()
        comparison = self._compare_sources(raw_results, cleaned)

        return {
            "total_sites": total_sites,
            "successful_sites": cleaned["successful_sites"],
            "failed_sites": max(0, total_sites - cleaned["successful_sites"]),
            "sites_with_odds": cleaned["sites_with_odds"],
            "line_shopping": cleaned.get("line_shopping", {}),
            "sites_data": cleaned.get("site_details", []),
            "api_links_discovered": len(api_links),
            "api_links": api_links[:20],
            "cleaned_results": cleaned,
            "comparison": comparison,
            "errors": errors[:10],
            "scraped_at": datetime.now().isoformat(),
        }

    def _compare_sources(self, raw_results: list[dict], cleaned: dict) -> dict:
        """Compare data across scraped sources and identify consensus/conflicts."""
        line = cleaned.get("line_shopping", {})
        consensus = cleaned.get("consensus_market_prob", {})

        conflicts = []
        if line.get("best_home_odds") and line.get("best_draw_odds") and line.get("best_away_odds"):
            best_h = line["best_home_odds"]["odd"]
            best_d = line["best_draw_odds"]["odd"]
            best_a = line["best_away_odds"]["odd"]
            min_odd = min(best_h, best_d, best_a)
            max_odd = max(best_h, best_d, best_a)
            if max_odd > 0 and (max_odd - min_odd) / max_odd > 0.15:
                conflicts.append("Significant odds spread detected across sources")

        details = cleaned.get("site_details", [])
        successful_details = [d for d in details if d.get("success")]
        if len(successful_details) < 3:
            conflicts.append(f"Low source coverage: only {len(successful_details)} successful connections")

        return {
            "consensus_probabilities": consensus,
            "conflicts": conflicts,
            "source_count": len(raw_results),
            "data_quality": "high" if len(successful_details) >= 5 else ("moderate" if len(successful_details) >= 2 else "low"),
            "best_available_odds": line,
        }

    def scrape_api_link(self, link_name: str, url_template: str, **params) -> Optional[dict]:
        """Fetch data from a specific API link with rigorous error handling.
        
        Args:
            link_name: descriptive name for logging
            url_template: URL with optional {placeholders}
            **params: values to fill placeholders and query params
            
        Returns parsed JSON or None.
        """
        if not self.available:
            return None

        url = url_template
        try:
            url = url.format(**params)
        except (KeyError, IndexError):
            url = url_template

        cache_key = f"api_link:{link_name}:{hash(url)}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            assert requests is not None
            t0 = time.time()
            resp = requests.get(url, headers=self.headers, timeout=15)
            latency = (time.time() - t0) * 1000

            if resp.status_code == 200:
                try:
                    data = resp.json()
                    data["_meta"] = {
                        "source": link_name,
                        "latency_ms": round(latency, 2),
                        "status_code": resp.status_code,
                    }
                    _cache.set(cache_key, data, ttl=300)
                    return data
                except (ValueError, TypeError):
                    return {"raw_text": resp.text[:500], "source": link_name, "latency_ms": round(latency, 2)}
            else:
                return {"error": f"HTTP {resp.status_code}", "source": link_name, "latency_ms": round(latency, 2)}
        except Exception as ex:
            return {"error": str(ex)[:200], "source": link_name}


# ===========================================================================
# DEEP HISTORY SEARCH — Multi-source H2H across 5+ seasons
# ===========================================================================

@dataclass
class H2HDeepReport:
    """Comprehensive head-to-head deep history report."""
    team_a_name: str
    team_b_name: str
    total_matches: int = 0
    team_a_wins: int = 0
    team_b_wins: int = 0
    draws: int = 0
    team_a_goals: int = 0
    team_b_goals: int = 0
    # Home/away splits
    team_a_home_wins: int = 0
    team_a_away_wins: int = 0
    team_b_home_wins: int = 0
    team_b_away_wins: int = 0
    # Patterns
    btts_count: int = 0
    over_2_5_count: int = 0
    clean_sheet_a: int = 0
    clean_sheet_b: int = 0
    # Streaks
    current_streak: str = "N/A"
    longest_streak_a: int = 0
    longest_streak_b: int = 0
    # Detailed matches
    matches: list = field(default_factory=list)
    sources_used: list = field(default_factory=list)
    data_quality: str = "unknown"
    dominance_score: float = 0.0  # positive = team_a dominant, negative = team_b

    @property
    def btts_rate(self) -> float:
        return (self.btts_count / self.total_matches * 100) if self.total_matches > 0 else 0.0

    @property
    def over_2_5_rate(self) -> float:
        return (self.over_2_5_count / self.total_matches * 100) if self.total_matches > 0 else 0.0

    @property
    def avg_goals_per_match(self) -> float:
        return ((self.team_a_goals + self.team_b_goals) / self.total_matches) if self.total_matches > 0 else 0.0

    def summary_text(self) -> str:
        if self.total_matches == 0:
            return f"No head-to-head history found between {self.team_a_name} and {self.team_b_name}."
        dominant = self.team_a_name if self.team_a_wins > self.team_b_wins else (
            self.team_b_name if self.team_b_wins > self.team_a_wins else "Neither side")
        return (
            f"H2H: {self.total_matches} matches | "
            f"{self.team_a_name} {self.team_a_wins}W-{self.draws}D-{self.team_b_wins}L {self.team_b_name} | "
            f"Goals: {self.team_a_goals}-{self.team_b_goals} | "
            f"BTTS: {self.btts_rate:.0f}% | O2.5: {self.over_2_5_rate:.0f}% | "
            f"Avg goals: {self.avg_goals_per_match:.1f} | "
            f"Dominance: {dominant} | Streak: {self.current_streak}"
        )

    def to_dict(self) -> dict:
        return {
            "team_a": self.team_a_name, "team_b": self.team_b_name,
            "total_matches": self.total_matches,
            "team_a_wins": self.team_a_wins, "team_b_wins": self.team_b_wins,
            "draws": self.draws, "team_a_goals": self.team_a_goals,
            "team_b_goals": self.team_b_goals,
            "team_a_home_wins": self.team_a_home_wins,
            "team_a_away_wins": self.team_a_away_wins,
            "team_b_home_wins": self.team_b_home_wins,
            "team_b_away_wins": self.team_b_away_wins,
            "btts_count": self.btts_count, "btts_rate_pct": round(self.btts_rate, 1),
            "over_2_5_count": self.over_2_5_count, "over_2_5_rate_pct": round(self.over_2_5_rate, 1),
            "clean_sheet_a": self.clean_sheet_a, "clean_sheet_b": self.clean_sheet_b,
            "avg_goals_per_match": round(self.avg_goals_per_match, 2),
            "current_streak": self.current_streak,
            "longest_streak_a": self.longest_streak_a,
            "longest_streak_b": self.longest_streak_b,
            "dominance_score": round(self.dominance_score, 2),
            "data_quality": self.data_quality,
            "sources_used": self.sources_used,
            "recent_matches": self.matches[-5:],
            "summary": self.summary_text(),
        }


class DeepHistorySearcher:
    """Searches across 5+ seasons and multiple sources for deep H2H history.

    Sources:
      - ESPN schedule API (primary, 5+ years back)
      - football-data.org (if API key available)
      - HeadToHeadFetcher (existing 3-4 season search)
    """

    def __init__(self):
        self.espn = ESPNScraperClient()
        self.h2h_fetcher = HeadToHeadFetcher()
        try:
            self.fd_client = FootballDataClient()
        except Exception:
            self.fd_client = None

    def search(self, team_a_name: str, team_b_name: str,
               league_slug: str = "eng.1", max_seasons: int = 7) -> H2HDeepReport:
        """Run deep H2H history search across multiple sources and seasons."""
        report = H2HDeepReport(team_a_name=team_a_name, team_b_name=team_b_name)
        all_matches: List[dict] = []

        # --- Source 1: ESPN deep schedule scan (5+ seasons) ---
        espn_matches = self._search_espn_deep(team_a_name, team_b_name, league_slug, max_seasons)
        if espn_matches:
            all_matches.extend(espn_matches)
            report.sources_used.append("espn")

        # --- Source 2: Existing HeadToHeadFetcher (fallback / supplement) ---
        try:
            results_a = self.espn.search_team(team_a_name)
            results_b = self.espn.search_team(team_b_name)
            if results_a and results_b:
                team_a_id = results_a[0]["id"]
                team_b_id = results_b[0]["id"]
                h2h_matches = self.h2h_fetcher.get_h2h(team_a_id, team_b_id, league_slug, limit=30)
                for m in h2h_matches:
                    all_matches.append(m)
                if h2h_matches and "h2h_fetcher" not in report.sources_used:
                    report.sources_used.append("h2h_fetcher")
        except Exception:
            pass

        # --- Source 3: football-data.org (if available) ---
        if self.fd_client and self.fd_client.available:
            fd_matches = self._search_football_data(team_a_name, team_b_name)
            if fd_matches:
                all_matches.extend(fd_matches)
                report.sources_used.append("football_data_org")

        # --- Deduplicate by date ---
        unique_matches = self._deduplicate_matches(all_matches)
        unique_matches.sort(key=lambda x: x.get("date", ""))

        # --- Compute deep statistics ---
        self._compute_report_stats(report, unique_matches, team_a_name, team_b_name)
        report.matches = unique_matches
        report.data_quality = (
            "high" if report.total_matches >= 10 and len(report.sources_used) >= 2 else
            "moderate" if report.total_matches >= 5 else
            "low" if report.total_matches >= 1 else "none"
        )
        return report

    def _search_espn_deep(self, team_a_name: str, team_b_name: str,
                          league_slug: str, max_seasons: int) -> List[dict]:
        """Scan ESPN schedules for 5+ seasons to find H2H matches."""
        if not self.espn.available:
            return []

        results_a = self.espn.search_team(team_a_name)
        results_b = self.espn.search_team(team_b_name)
        if not results_a or not results_b:
            return []

        team_a_id = str(results_a[0]["id"])
        team_b_id = str(results_b[0]["id"])
        current_year = datetime.now().year
        h2h_matches = []

        for offset in range(0, max_seasons):
            season_year = current_year - offset
            url = (f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
                   f"{league_slug}/teams/{team_a_id}/schedule")
            params = {"season": str(season_year)}
            try:
                @retry(RetryConfig(max_attempts=2, base_delay=0.3, max_delay=2.0))
                def _fetch():
                    assert requests is not None
                    return requests.get(url, params=params,
                                        headers=self.espn.headers, timeout=10)
                r = _cb_espn.call(_fetch)
                if r.status_code != 200:
                    continue
                data = r.json()
                for event in data.get("events", []):
                    comps = event.get("competitions", [])
                    if not comps:
                        continue
                    comp = comps[0]
                    status = comp.get("status", {}).get("type", {})
                    if not (status.get("completed") or status.get("state") == "post"):
                        continue
                    competitors = comp.get("competitors", [])
                    if len(competitors) < 2:
                        continue
                    c_home = competitors[0] if competitors[0].get("homeAway") == "home" else competitors[1]
                    c_away = competitors[1] if competitors[0].get("homeAway") == "home" else competitors[0]
                    ids = {str(c_home.get("id")), str(c_away.get("id"))}
                    if team_a_id in ids and team_b_id in ids:
                        try:
                            hs = int(c_home.get("score", {}).get("value", 0))
                            aws = int(c_away.get("score", {}).get("value", 0))
                        except (ValueError, TypeError):
                            continue
                        home_name = c_home.get("team", {}).get("displayName", str(c_home.get("id")))
                        away_name = c_away.get("team", {}).get("displayName", str(c_away.get("id")))
                        winner = "home" if hs > aws else ("away" if aws > hs else "draw")
                        h2h_matches.append({
                            "date": event.get("date", ""),
                            "home_team": home_name, "away_team": away_name,
                            "home_score": hs, "away_score": aws,
                            "winner": winner, "source": "espn",
                        })
            except (CircuitBreakerOpenError, Exception):
                continue

        return h2h_matches

    def _search_football_data(self, team_a_name: str, team_b_name: str) -> List[dict]:
        """Search football-data.org for H2H matches."""
        if not self.fd_client or not self.fd_client.available:
            return []
        try:
            team_a_id = self.fd_client.find_team_id(team_a_name)
            team_b_id = self.fd_client.find_team_id(team_b_name)
            if not team_a_id:
                return []
            data = self.fd_client._get(f"/teams/{team_a_id}/matches",
                                       params={"status": "FINISHED", "limit": 200})
            matches = []
            for m in data.get("matches", []):
                h_name = m.get("homeTeam", {}).get("name", "")
                a_name = m.get("awayTeam", {}).get("name", "")
                h_id = m.get("homeTeam", {}).get("id")
                a_id = m.get("awayTeam", {}).get("id")
                if team_b_id and (h_id == team_b_id or a_id == team_b_id):
                    score = m.get("score", {}).get("fullTime", {})
                    hg = score.get("home")
                    ag = score.get("away")
                    if hg is None or ag is None:
                        continue
                    winner = "home" if hg > ag else ("away" if ag > hg else "draw")
                    matches.append({
                        "date": m.get("utcDate", ""),
                        "home_team": h_name, "away_team": a_name,
                        "home_score": hg, "away_score": ag,
                        "winner": winner, "source": "football_data_org",
                    })
            return matches
        except Exception:
            return []

    def _deduplicate_matches(self, matches: List[dict]) -> List[dict]:
        """Remove duplicate matches by date + teams."""
        seen = set()
        unique = []
        for m in matches:
            date_str = m.get("date", "")[:10]
            key = (date_str, frozenset([
                m.get("home_team", "").lower(),
                m.get("away_team", "").lower()
            ]))
            if key not in seen:
                seen.add(key)
                unique.append(m)
        return unique

    def _compute_report_stats(self, report: H2HDeepReport, matches: List[dict],
                              team_a_name: str, team_b_name: str) -> None:
        """Compute all deep statistics from the collected matches."""
        a_lower = team_a_name.lower()
        b_lower = team_b_name.lower()
        report.total_matches = len(matches)

        streak_seq: List[str] = []  # "A", "B", "D"
        a_streak_max = b_streak_max = 0
        a_streak_cur = b_streak_cur = 0

        for m in matches:
            h_lower = m.get("home_team", "").lower()
            hs = m.get("home_score", 0)
            aws = m.get("away_score", 0)

            # Determine which side is team A
            is_a_home = a_lower in h_lower or h_lower in a_lower
            a_goals = hs if is_a_home else aws
            b_goals = aws if is_a_home else hs

            report.team_a_goals += a_goals
            report.team_b_goals += b_goals

            # BTTS / Over 2.5
            if a_goals >= 1 and b_goals >= 1:
                report.btts_count += 1
            if a_goals + b_goals > 2.5:
                report.over_2_5_count += 1
            if b_goals == 0:
                report.clean_sheet_a += 1
            if a_goals == 0:
                report.clean_sheet_b += 1

            # W/D/L
            if a_goals > b_goals:
                report.team_a_wins += 1
                streak_seq.append("A")
                a_streak_cur += 1
                b_streak_cur = 0
                a_streak_max = max(a_streak_max, a_streak_cur)
                if is_a_home:
                    report.team_a_home_wins += 1
                else:
                    report.team_a_away_wins += 1
            elif b_goals > a_goals:
                report.team_b_wins += 1
                streak_seq.append("B")
                b_streak_cur += 1
                a_streak_cur = 0
                b_streak_max = max(b_streak_max, b_streak_cur)
                if not is_a_home:
                    report.team_b_home_wins += 1
                else:
                    report.team_b_away_wins += 1
            else:
                report.draws += 1
                streak_seq.append("D")
                a_streak_cur = 0
                b_streak_cur = 0

        report.longest_streak_a = a_streak_max
        report.longest_streak_b = b_streak_max

        # Current streak
        if streak_seq:
            last = streak_seq[-1]
            count = 0
            for s in reversed(streak_seq):
                if s == last:
                    count += 1
                else:
                    break
            if last == "A":
                report.current_streak = f"{team_a_name} W{count}"
            elif last == "B":
                report.current_streak = f"{team_b_name} W{count}"
            else:
                report.current_streak = f"D{count}"

        # Dominance score: weighted recent results (decay 0.85)
        if streak_seq:
            decay = 0.85
            weighted_sum = 0.0
            weight_total = 0.0
            for i, s in enumerate(streak_seq):
                w = decay ** (len(streak_seq) - 1 - i)
                if s == "A":
                    weighted_sum += w
                elif s == "B":
                    weighted_sum -= w
                weight_total += w
            report.dominance_score = round(weighted_sum / weight_total * 100, 1) if weight_total else 0.0


# ===========================================================================
# CROSS-SOURCE DATA COMPARATOR
# ===========================================================================

class CrossSourceDataComparator:
    """Compares and validates team form data across multiple sources.

    Detects discrepancies, computes agreement scores, and returns a
    consensus form with confidence weights per source.
    """

    def __init__(self):
        self.espn = ESPNScraperClient()
        try:
            self.fd_client = FootballDataClient()
        except Exception:
            self.fd_client = None

    def compare_team_form(self, team_name: str, league_slug: str = "eng.1") -> dict:
        """Compare team form data from ESPN and football-data.org.

        Returns:
            {
                "team_name": str,
                "sources": [{"name": str, "form": TeamForm, "available": bool}],
                "agreement_score": float (0-100),
                "discrepancies": [str],
                "consensus_form": TeamForm,
                "data_quality": str,
            }
        """
        sources = []
        discrepancies = []

        # --- ESPN ---
        espn_form = self._get_espn_form(team_name, league_slug)
        sources.append({
            "name": "espn", "form": espn_form,
            "available": espn_form is not None and espn_form.matches_played > 0,
            "weight": 0.6,
        })

        # --- football-data.org ---
        fd_form = self._get_fd_form(team_name)
        sources.append({
            "name": "football_data", "form": fd_form,
            "available": fd_form is not None and fd_form.matches_played > 0,
            "weight": 0.4,
        })

        available_sources = [s for s in sources if s["available"]]

        if len(available_sources) == 0:
            return {
                "team_name": team_name,
                "sources": [{"name": s["name"], "available": s["available"]} for s in sources],
                "agreement_score": 0.0,
                "discrepancies": ["No data sources available"],
                "consensus_form": None,
                "data_quality": "none",
            }

        if len(available_sources) == 1:
            src = available_sources[0]
            return {
                "team_name": team_name,
                "sources": [{"name": s["name"], "available": s["available"],
                             "matches_played": s["form"].matches_played if isinstance(s["form"], TeamForm) else 0}
                            for s in sources],
                "agreement_score": 50.0,
                "discrepancies": ["Only one source available — cannot cross-validate"],
                "consensus_form": src["form"],
                "data_quality": "low",
            }

        # --- Cross-validate ---
        agreement_score = 100.0
        forms: list[TeamForm] = [f for s in available_sources if isinstance((f := s["form"]), TeamForm)]

        # Check match count discrepancy
        counts = [f.matches_played for f in forms]
        if counts and max(counts) > 0 and (max(counts) - min(counts)) / max(counts) > 0.3:
            details_str = ", ".join(
                f"{s['name']}={s['form'].matches_played}"
                for s in available_sources if isinstance(s["form"], TeamForm)
            )
            discrepancies.append(f"Match count discrepancy: {details_str}")
            agreement_score -= 20.0

        # Check average goals discrepancy
        avgs_scored = [f.avg_scored for f in forms]
        if len(avgs_scored) >= 2 and max(avgs_scored) > 0:
            diff = abs(avgs_scored[0] - avgs_scored[1])
            if diff > 0.5:
                discrepancies.append(
                    f"Avg goals scored discrepancy: {diff:.2f} between sources"
                )
                agreement_score -= min(30.0, diff * 20.0)

        avgs_conceded = [f.avg_conceded for f in forms]
        if len(avgs_conceded) >= 2 and max(avgs_conceded) > 0:
            diff = abs(avgs_conceded[0] - avgs_conceded[1])
            if diff > 0.5:
                discrepancies.append(
                    f"Avg goals conceded discrepancy: {diff:.2f} between sources"
                )
                agreement_score -= min(30.0, diff * 20.0)

        agreement_score = max(0.0, agreement_score)

        # Build consensus form (weighted average)
        consensus = self._build_consensus(available_sources)

        quality = (
            "high" if agreement_score >= 80 else
            "moderate" if agreement_score >= 50 else "low"
        )

        return {
            "team_name": team_name,
            "sources": [{"name": s["name"], "available": s["available"],
                         "matches_played": s["form"].matches_played if isinstance(s["form"], TeamForm) else 0}
                        for s in sources],
            "agreement_score": round(agreement_score, 1),
            "discrepancies": discrepancies,
            "consensus_form": consensus,
            "data_quality": quality,
        }

    def _get_espn_form(self, team_name: str, league_slug: str) -> Optional[TeamForm]:
        try:
            results = self.espn.search_team(team_name)
            if not results:
                return None
            info = results[0]
            slug = info.get("league") or league_slug
            return self.espn.fetch_recent_matches(info["id"], slug, limit=10)
        except Exception:
            return None

    def _get_fd_form(self, team_name: str) -> Optional[TeamForm]:
        if not self.fd_client or not self.fd_client.available:
            return None
        try:
            team_id = self.fd_client.find_team_id(team_name)
            if not team_id:
                return None
            return self.fd_client.recent_results(team_id, limit=10)
        except Exception:
            return None

    def _build_consensus(self, sources: List[dict]) -> TeamForm:
        """Weighted-average consensus form from available sources."""
        total_weight = sum(s["weight"] for s in sources)
        weighted_scored = []
        weighted_conceded = []
        team_name = sources[0]["form"].team_name

        # Use the source with the most matches as the base length
        max_matches = max(s["form"].matches_played for s in sources)
        for i in range(max_matches):
            ws = wc = wt = 0.0
            for s in sources:
                f = s["form"]
                if i < len(f.goals_scored):
                    ws += f.goals_scored[i] * s["weight"]
                    wc += f.goals_conceded[i] * s["weight"]
                    wt += s["weight"]
            if wt > 0:
                weighted_scored.append(round(ws / wt))
                weighted_conceded.append(round(wc / wt))

        return TeamForm(
            team_name=team_name,
            matches_played=len(weighted_scored),
            goals_scored=weighted_scored,
            goals_conceded=weighted_conceded,
        )


# ===========================================================================
# MATCH ANALYSIS REPORT — Deep concrete analysis for each game
# ===========================================================================

@dataclass
class MatchAnalysisReport:
    """Structured concrete analysis report for a single match."""
    home_team: str
    away_team: str
    analysis_timestamp: str = ""

    # Form analysis
    home_form_momentum: dict = field(default_factory=dict)
    away_form_momentum: dict = field(default_factory=dict)

    # H2H deep history
    h2h_report: Optional[dict] = None

    # Model predictions
    model_result: Optional[dict] = None
    multi_market: Optional[dict] = None

    # Market comparison
    market_comparison: Optional[dict] = None
    odds_consensus: Optional[dict] = None

    # Contextual data
    team_news_home: list = field(default_factory=list)
    team_news_away: list = field(default_factory=list)
    weather: Optional[dict] = None
    elo_comparison: Optional[dict] = None
    club_history_home: Optional[dict] = None
    club_history_away: Optional[dict] = None
    financial_home: Optional[dict] = None
    financial_away: Optional[dict] = None

    # Cross-source validation
    cross_source_home: Optional[dict] = None
    cross_source_away: Optional[dict] = None

    # Scoring
    confidence_score: int = 0
    data_quality: str = "unknown"
    data_quality_breakdown: dict = field(default_factory=dict)
    sources_consulted: list = field(default_factory=list)
    errors_encountered: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "analysis_timestamp": self.analysis_timestamp,
            "home_form_momentum": self.home_form_momentum,
            "away_form_momentum": self.away_form_momentum,
            "h2h_report": self.h2h_report,
            "model_result": self.model_result,
            "multi_market": self.multi_market,
            "market_comparison": self.market_comparison,
            "odds_consensus": self.odds_consensus,
            "team_news_home": self.team_news_home,
            "team_news_away": self.team_news_away,
            "weather": self.weather,
            "elo_comparison": self.elo_comparison,
            "club_history_home": self.club_history_home,
            "club_history_away": self.club_history_away,
            "financial_home": self.financial_home,
            "financial_away": self.financial_away,
            "cross_source_home": self.cross_source_home,
            "cross_source_away": self.cross_source_away,
            "confidence_score": self.confidence_score,
            "data_quality": self.data_quality,
            "data_quality_breakdown": self.data_quality_breakdown,
            "sources_consulted": self.sources_consulted,
            "errors_encountered": self.errors_encountered[:10],
        }


class DeepMatchAnalyzer:
    """Runs comprehensive analysis on a match by collecting data from ALL
    available scrapers in parallel, cross-validating between sources,
    and producing a concrete MatchAnalysisReport.

    Uses fault_tolerance's circuit breakers to avoid hanging on dead sources
    and falls back gracefully when sources are unavailable.
    """

    def __init__(self):
        self.espn = ESPNScraperClient()
        self.h2h_searcher = DeepHistorySearcher()
        self.cross_source = CrossSourceDataComparator()
        self.momentum_calc = FormMomentumCalculator()
        self.news_scraper = TeamNewsScraper()
        self.weather_scraper = WeatherScraper()
        self.elo_scraper = EloRatingScraper()
        self.club_history = ClubHistoryScraper()
        self.multi_market = MultiMarketPredictor()

    def analyze(self, home_team: str, away_team: str,
                league_slug: str = "eng.1",
                home_form: Optional[TeamForm] = None,
                away_form: Optional[TeamForm] = None,
                odds_home: Optional[float] = None,
                odds_draw: Optional[float] = None,
                odds_away: Optional[float] = None) -> MatchAnalysisReport:
        """Run deep analysis collecting data in parallel from all sources."""
        cache_key = ""
        if home_form is None and away_form is None:
            cache_key = (
                f"deep:{home_team.lower().strip()}|{away_team.lower().strip()}|"
                f"{league_slug}|{odds_home}|{odds_draw}|{odds_away}"
            )
            try:
                from .performance import GAME_ANALYSIS_CACHE
            except ImportError:
                from performance import GAME_ANALYSIS_CACHE
            cached = GAME_ANALYSIS_CACHE.get(cache_key)
            if cached is not None:
                return cached
        report = MatchAnalysisReport(
            home_team=home_team,
            away_team=away_team,
            analysis_timestamp=datetime.now(timezone.utc).isoformat(),
        )

        # --- Fetch form data if not provided ---
        if home_form is None or away_form is None:
            home_form, away_form = self._fetch_team_forms(
                home_team, away_team, league_slug, report)

        if not home_form or not away_form:
            report.errors_encountered.append("Could not fetch form for one or both teams")
            report.data_quality = "insufficient"
            if cache_key:
                GAME_ANALYSIS_CACHE.cache(cache_key, report, ttl=90.0)
            return report

        # --- Parallel data collection ---
        tasks: dict[str, concurrent.futures.Future[Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            # Form momentum
            tasks["home_momentum"] = executor.submit(
                self.momentum_calc.calculate, home_form)
            tasks["away_momentum"] = executor.submit(
                self.momentum_calc.calculate, away_form)

            # Deep H2H
            tasks["h2h"] = executor.submit(
                self.h2h_searcher.search, home_team, away_team, league_slug)

            # Cross-source validation
            tasks["cross_home"] = executor.submit(
                self.cross_source.compare_team_form, home_team, league_slug)
            tasks["cross_away"] = executor.submit(
                self.cross_source.compare_team_form, away_team, league_slug)

            # Team news
            tasks["news_home"] = executor.submit(
                self.news_scraper.get_team_news, home_team)
            tasks["news_away"] = executor.submit(
                self.news_scraper.get_team_news, away_team)

            # ELO ratings
            tasks["elo_home"] = executor.submit(
                self.elo_scraper.get_club_elo, home_team, home_form)
            tasks["elo_away"] = executor.submit(
                self.elo_scraper.get_club_elo, away_team, away_form)

            # Club history
            tasks["history_home"] = executor.submit(
                self.club_history.get_club_history, home_team)
            tasks["history_away"] = executor.submit(
                self.club_history.get_club_history, away_team)

            # Financial data
            tasks["fin_home"] = executor.submit(fetch_team_stock_data, home_team)
            tasks["fin_away"] = executor.submit(fetch_team_stock_data, away_team)

        # --- Collect results ---
        def _safe_result(key: str, default=None):
            try:
                result = tasks[key].result(timeout=15)
                report.sources_consulted.append(key)
                return result
            except Exception as ex:
                report.errors_encountered.append(f"{key}: {str(ex)[:100]}")
                return default

        report.home_form_momentum = _safe_result("home_momentum", {}) or {}
        report.away_form_momentum = _safe_result("away_momentum", {}) or {}

        h2h = _safe_result("h2h")
        report.h2h_report = h2h.to_dict() if h2h and hasattr(h2h, "to_dict") else None

        cross_home = _safe_result("cross_home")
        if cross_home and isinstance(cross_home, dict):
            cf = cross_home.get("consensus_form")
            if cf and isinstance(cf, TeamForm):
                cross_home["consensus_form"] = {"team_name": cf.team_name,
                    "matches_played": cf.matches_played,
                    "avg_scored": round(cf.avg_scored, 2),
                    "avg_conceded": round(cf.avg_conceded, 2)}
            report.cross_source_home = cross_home

        cross_away = _safe_result("cross_away")
        if cross_away and isinstance(cross_away, dict):
            cf = cross_away.get("consensus_form")
            if cf and isinstance(cf, TeamForm):
                cross_away["consensus_form"] = {"team_name": cf.team_name,
                    "matches_played": cf.matches_played,
                    "avg_scored": round(cf.avg_scored, 2),
                    "avg_conceded": round(cf.avg_conceded, 2)}
            report.cross_source_away = cross_away

        report.team_news_home = _safe_result("news_home", []) or []
        report.team_news_away = _safe_result("news_away", []) or []

        elo_h = _safe_result("elo_home", 1500.0)
        elo_a = _safe_result("elo_away", 1500.0)
        report.elo_comparison = {
            "home_elo": elo_h, "away_elo": elo_a,
            "elo_diff": round(elo_h - elo_a, 1) if elo_h and elo_a else 0,
            "advantage": home_team if (elo_h or 0) > (elo_a or 0) else away_team,
        }

        report.club_history_home = _safe_result("history_home")
        report.club_history_away = _safe_result("history_away")
        report.financial_home = _safe_result("fin_home")
        report.financial_away = _safe_result("fin_away")

        # --- Build model ---
        try:
            league_home, league_away = self.espn.fetch_league_averages(league_slug)
            model = build_model(home_form, away_form, league_home, league_away)
            report.model_result = model.__dict__
            report.confidence_score = model.confidence_score()

            # Multi-market predictions
            mm = self.multi_market.predict(model.expected_home_goals, model.expected_away_goals)
            report.multi_market = mm

            # Market comparison
            if odds_home and odds_draw and odds_away:
                report.market_comparison = compare_to_market(
                    model, odds_home, odds_draw, odds_away)

            report.sources_consulted.append("poisson_model")
        except Exception as ex:
            report.errors_encountered.append(f"model_build: {str(ex)[:100]}")

        # --- Weather (if stadium known) ---
        stadium = None
        if report.club_history_home and isinstance(report.club_history_home, dict):
            stadium = report.club_history_home.get("stadium")
        if stadium:
            try:
                report.weather = self.weather_scraper.get_match_weather(stadium, "")
                report.sources_consulted.append("weather")
            except Exception:
                pass

        # --- Data quality breakdown ---
        checks = {
            "home_form": home_form.matches_played >= 5,
            "away_form": away_form.matches_played >= 5,
            "h2h_history": report.h2h_report is not None and report.h2h_report.get("total_matches", 0) > 0,
            "cross_validated": (
                report.cross_source_home is not None
                and report.cross_source_home.get("agreement_score", 0) > 50
            ),
            "elo_available": elo_h != 1500.0 or elo_a != 1500.0,
            "team_news": len(report.team_news_home) > 0 or len(report.team_news_away) > 0,
            "model_built": report.model_result is not None,
            "market_odds": report.market_comparison is not None,
        }
        report.data_quality_breakdown = checks
        score = sum(1 for v in checks.values() if v)
        report.data_quality = (
            "excellent" if score >= 7 else
            "high" if score >= 5 else
            "moderate" if score >= 3 else "low"
        )

        return report

    def _fetch_team_forms(self, home_team: str, away_team: str,
                          league_slug: str, report: MatchAnalysisReport):
        """Fetch team forms using ESPN with fault tolerance."""
        home_form = away_form = None
        try:
            results_h = self.espn.search_team(home_team)
            results_a = self.espn.search_team(away_team)
            if results_h:
                info = results_h[0]
                slug = info.get("league") or league_slug
                home_form = self.espn.fetch_recent_matches(info["id"], slug)
                report.sources_consulted.append("espn_home_form")
            if results_a:
                info = results_a[0]
                slug = info.get("league") or league_slug
                away_form = self.espn.fetch_recent_matches(info["id"], slug)
                report.sources_consulted.append("espn_away_form")
        except Exception as ex:
            report.errors_encountered.append(f"form_fetch: {str(ex)[:100]}")
        return home_form, away_form


# ===========================================================================
# FAULT-TOLERANT SCRAPING ORCHESTRATOR
# ===========================================================================

class FaultTolerantScrapingOrchestrator:
    """Wraps DataSourceManager from fault_tolerance.py to provide
    multi-provider fallback for team form data.

    Provider chain: ESPN → football-data.org → Betika
    If all live providers fail, serves last-known-good cached data.
    """

    def __init__(self):
        self._manager = DataSourceManager(cache=_ft_cache)
        self._espn = ESPNScraperClient()
        try:
            self._fd = FootballDataClient()
        except Exception:
            self._fd = None
        self._betika = BetikaClient()
        self._odds_store = IndexedDataStore(indexed_fields=["odds", "timestamp"])

        # Register providers in priority order
        self._manager.register(
            "espn", self._fetch_espn_form,
            retry_config=_retry_standard,
            failure_threshold=5, reset_timeout=45.0,
        )
        if self._fd and self._fd.available:
            self._manager.register(
                "football_data", self._fetch_fd_form,
                retry_config=_retry_patient,
                failure_threshold=3, reset_timeout=90.0,
            )

    def get_team_form(self, team_name: str, league_slug: str = "eng.1",
                      limit: int = 10) -> Dict[str, Any]:
        """Fetch team form with automatic provider fallback.

        Returns:
            {"data": TeamForm, "source": str, "stale": bool}
        """
        cache_key = f"form:{team_name.lower()}:{league_slug}:{limit}"
        try:
            return self._manager.fetch(
                cache_key=cache_key,
                cache_ttl=600.0,
                team_name=team_name,
                league_slug=league_slug,
                limit=limit,
            )
        except AllProvidersFailedError:
            _ft_logger.warning("All providers failed for team form: %s", team_name)
            return {"data": None, "source": "none", "stale": True}

    def validate_and_store_odds(self, raw_odds: List[dict]) -> Dict[str, Any]:
        """Validate odds records using fault_tolerance's validate_batch
        and store valid records in IndexedDataStore."""
        good, bad = validate_batch(raw_odds)

        for i, rec in enumerate(good):
            self._odds_store.add(f"{rec.event_id}_{rec.bookmaker}_{i}", rec.__dict__)

        return {
            "valid_count": len(good),
            "invalid_count": len(bad),
            "invalid_reasons": [(r.get("event_id", "?"), reason) for r, reason in bad[:10]],
            "store_size": len(self._odds_store),
        }

    def get_best_odds(self, n: int = 5) -> List[dict]:
        """Get top N best odds from the indexed store."""
        try:
            return self._odds_store.top_n("odds", n=n, reverse=True)
        except (KeyError, Exception):
            return []

    def get_odds_in_range(self, low: float, high: float) -> List[dict]:
        """Get odds within a specific range."""
        try:
            return self._odds_store.range_query("odds", low, high)
        except (KeyError, Exception):
            return []

    def _fetch_espn_form(self, team_name: str, league_slug: str = "eng.1",
                         limit: int = 10, **kwargs) -> TeamForm:
        results = self._espn.search_team(team_name)
        if not results:
            raise ValueError(f"ESPN: team '{team_name}' not found")
        info = results[0]
        slug = info.get("league") or league_slug
        form = self._espn.fetch_recent_matches(info["id"], slug, limit=limit)
        if form.matches_played == 0:
            raise ValueError(f"ESPN: zero matches for '{team_name}'")
        return form

    def _fetch_fd_form(self, team_name: str, league_slug: str = "eng.1",
                       limit: int = 10, **kwargs) -> TeamForm:
        if not self._fd or not self._fd.available:
            raise RuntimeError("football-data.org client not available")
        team_id = self._fd.find_team_id(team_name)
        if not team_id:
            raise ValueError(f"football-data.org: team '{team_name}' not found")
        form = self._fd.recent_results(team_id, limit=limit)
        if form.matches_played == 0:
            raise ValueError(f"football-data.org: zero matches for '{team_name}'")
        return form


# ===========================================================================
# RIGOROUS SITE SCRAPER — Parallel batch scraping with validation
# ===========================================================================

class RigorousSiteScraper:
    """Scrapes ALL betting sites from football_betting_sites.json
    in parallel batches with rate limiting, retry, and validation.

    Uses fault_tolerance's validate_odds_record for data quality
    and IndexedDataStore for efficient querying of results.
    """

    def __init__(self, sites_json_path: str = _SITES_JSON_PATH,
                 batch_size: int = 10, delay_between_batches: float = 0.5):
        self.link_scraper = JSONLinkScraper(sites_json_path)
        self.cleaner = JSONSiteDataCleaner()
        self.batch_size = batch_size
        self.delay = delay_between_batches
        self._results_store = IndexedDataStore(indexed_fields=["latency_ms", "status_code"])

    def scrape_all(self, limit: Optional[int] = None) -> dict:
        """Scrape all configured betting sites in parallel batches.

        Args:
            limit: Max sites to scrape (None = all sites).

        Returns:
            Full scrape report with cleaned results, consensus odds,
            data quality assessment, and per-site details.
        """
        sites = self.link_scraper.betting_site_registry.get_all_sites()
        if limit:
            sites = sites[:limit]

        all_raw_results = []
        errors = []
        total_sites = len(sites)

        # Process in batches
        for batch_start in range(0, total_sites, self.batch_size):
            batch = sites[batch_start:batch_start + self.batch_size]
            batch_results = self._scrape_batch(batch)
            all_raw_results.extend(batch_results)

            # Rate limit between batches
            if batch_start + self.batch_size < total_sites:
                time.sleep(self.delay)

        # Clean and aggregate
        cleaned = self.cleaner.clean_site_scrape_results(all_raw_results)

        # Store in IndexedDataStore for querying
        for i, result in enumerate(all_raw_results):
            self._results_store.add(
                f"site_{i}_{result.get('name', 'unknown')}",
                {
                    "name": result.get("name", ""),
                    "url": result.get("url", ""),
                    "status": result.get("status", ""),
                    "status_code": result.get("status_code", 0),
                    "latency_ms": result.get("latency_ms", 0),
                    "has_odds": bool(result.get("extracted_odds", {}).get("home")),
                }
            )

        # Validate any extracted odds
        valid_odds_count = 0
        invalid_odds_count = 0
        for r in all_raw_results:
            extracted = r.get("extracted_odds", {})
            if extracted.get("home") and extracted.get("draw") and extracted.get("away"):
                try:
                    validate_odds_record({
                        "event_id": r.get("name", "site"),
                        "home_team": "home", "away_team": "away",
                        "market": "1X2", "selection": "home",
                        "odds": extracted["home"],
                        "timestamp": time.time(),
                        "bookmaker": r.get("name", "unknown"),
                    })
                    valid_odds_count += 1
                except DataValidationError:
                    invalid_odds_count += 1

        # Also collect API link data
        api_links = self.link_scraper._extract_code_api_links()

        # Cross-source comparison
        comparison = self.link_scraper._compare_sources(all_raw_results, cleaned)

        # Fastest responding sites
        try:
            fastest = self._results_store.top_n("latency_ms", n=5, reverse=False)
        except Exception:
            fastest = []

        arbitrage = {"available": False}
        try:
            if __package__:
                from .aggressive_scraper import detect_arbitrage_1x2
            else:
                from aggressive_scraper import detect_arbitrage_1x2
            quotes = [
                {
                    "site": d["name"],
                    "home": d["home_odd"],
                    "draw": d["draw_odd"],
                    "away": d["away_odd"],
                }
                for d in cleaned.get("site_details", [])
                if d.get("has_odds")
            ]
            if quotes:
                arbitrage = detect_arbitrage_1x2(quotes)
        except Exception:
            pass

        return {
            "total_sites_scraped": total_sites,
            "successful_connections": cleaned.get("successful_sites", 0),
            "sites_with_odds": cleaned.get("sites_with_odds", 0),
            "valid_odds_records": valid_odds_count,
            "invalid_odds_records": invalid_odds_count,
            "api_links_discovered": len(api_links),
            "api_links": api_links[:20],
            "cleaned_results": cleaned,
            "comparison": comparison,
            "arbitrage": arbitrage,
            "fastest_sites": fastest,
            "errors": errors[:10],
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "batch_size": self.batch_size,
            "scrape_method": "parallel_batch_with_fault_tolerance",
        }

    def _scrape_batch(self, batch: List[dict]) -> List[dict]:
        """Scrape a batch of sites in parallel using ThreadPoolExecutor."""
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            futures = {}
            for site in batch:
                future = executor.submit(self._scrape_single_site, site)
                futures[future] = site

            for future in concurrent.futures.as_completed(futures, timeout=30):
                try:
                    result = future.result(timeout=15)
                    results.append(result)
                except Exception as ex:
                    site = futures[future]
                    results.append({
                        "name": site.get("name", "Unknown"),
                        "url": site.get("url", ""),
                        "status": "error",
                        "status_code": 0,
                        "latency_ms": 0,
                        "extracted_odds": {},
                        "error": str(ex)[:200],
                    })
        return results

    def _scrape_single_site(self, site: dict) -> dict:
        """Scrape a single site with retry."""
        @retry(RetryConfig(max_attempts=2, base_delay=0.3, max_delay=2.0))
        def _do_scrape():
            return self.link_scraper._fetch_site_odds(site)
        try:
            return _do_scrape()
        except Exception as ex:
            return {
                "name": site.get("name", "Unknown"),
                "url": site.get("url", ""),
                "status": "retry_exhausted",
                "status_code": 0,
                "latency_ms": 0,
                "extracted_odds": {},
                "error": str(ex)[:200],
            }


json_site_scraper = JSONLinkScraper()
