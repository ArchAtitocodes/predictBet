"""
PredictBet AI — Aggressive Multi-Source Football Scraping Engine
================================================================

High-throughput, fault-tolerant, multi-source intelligence collector:
  1. Pooled HTTP client with rotating realistic headers & per-domain circuit breakers
  2. Multi-league ESPN global scanner (20+ leagues, venue-split form, match stats,
     injuries/lineups, rest days, DraftKings/ESPN odds)
  3. Betika full-market odds extractor (1X2, O/U 1.5/2.5/3.5, BTTS, Double Chance, DNB)
  4. Football-Data.co.uk historical & live season CSV scraper (shots, shots on target,
     corners, cards, Pinnacle/Bet365/Max/Avg closing & opening odds)
  5. Understat deep xG / xGA / xPTS scraper with smart team-name alias resolution
  6. Open-Meteo keyless stadium weather & pitch impact scraper
  7. Multi-feed football news & injury/suspension risk NLP scorer (BBC, Sky, ESPN, Guardian)
  8. Structured HTML/JSON-LD/__NEXT_DATA__ bookmaker odds extractor + Arbitrage detector
  9. Unified parallel AggressiveMatchIntelCollector with per-source telemetry
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import logging
import math
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import feedparser
except ImportError:
    feedparser = None

if __package__:
    from .deep_scraper import (
        BetikaClient,
        BettingSiteRegistry,
        EloRatingScraper,
        ESPNScraperClient,
        FootballDataClient,
        HeadToHeadFetcher,
        JSONSiteDataCleaner,
        TeamForm,
        WikipediaTeamScraper,
        _cache,
        devig_shin_1x2,
    )
    from .fault_tolerance import CircuitBreaker, CircuitBreakerOpenError, RetryConfig, retry
else:
    from deep_scraper import (
        BetikaClient,
        BettingSiteRegistry,
        EloRatingScraper,
        ESPNScraperClient,
        FootballDataClient,
        HeadToHeadFetcher,
        JSONSiteDataCleaner,
        TeamForm,
        WikipediaTeamScraper,
        _cache,
        devig_shin_1x2,
    )
    from fault_tolerance import CircuitBreaker, CircuitBreakerOpenError, RetryConfig, retry

try:
    from .performance import bootstrap_database_indexes
except ImportError:
    from performance import bootstrap_database_indexes

_logger = logging.getLogger("predictbet.aggressive_scraper")

# ---------------------------------------------------------------------------
# Constants & Global League Coverage
# ---------------------------------------------------------------------------

GLOBAL_ESPN_LEAGUES: Dict[str, str] = {
    "eng.1": "Premier League",
    "eng.2": "EFL Championship",
    "esp.1": "La Liga",
    "ger.1": "Bundesliga",
    "ita.1": "Serie A",
    "fra.1": "Ligue 1",
    "uefa.champions": "UEFA Champions League",
    "uefa.europa": "UEFA Europa League",
    "uefa.europa.conf": "UEFA Conference League",
    "ned.1": "Eredivisie",
    "por.1": "Primeira Liga",
    "sco.1": "Scottish Premiership",
    "tur.1": "Turkish Super Lig",
    "bel.1": "Belgian Pro League",
    "usa.1": "MLS",
    "bra.1": "Brasileirão Série A",
    "arg.1": "Argentine Liga Profesional",
    "mex.1": "Liga MX",
    "aus.1": "A-League Men",
    "jpn.1": "J1 League",
}

FOOTBALL_DATA_UK_DIVISIONS: Dict[str, Tuple[str, str]] = {
    "E0": ("Premier League", "eng.1"),
    "E1": ("EFL Championship", "eng.2"),
    "E2": ("EFL League One", "eng.3"),
    "SP1": ("La Liga", "esp.1"),
    "SP2": ("La Liga 2", "esp.2"),
    "D1": ("Bundesliga", "ger.1"),
    "D2": ("2. Bundesliga", "ger.2"),
    "I1": ("Serie A", "ita.1"),
    "I2": ("Serie B", "ita.2"),
    "F1": ("Ligue 1", "fra.1"),
    "F2": ("Ligue 2", "fra.2"),
    "N1": ("Eredivisie", "ned.1"),
    "P1": ("Primeira Liga", "por.1"),
    "B1": ("Belgian Pro League", "bel.1"),
    "SC0": ("Scottish Premiership", "sco.1"),
    "T1": ("Turkish Super Lig", "tur.1"),
    "G1": ("Greek Super League", "gre.1"),
}

UNDERSTAT_TEAM_ALIASES: Dict[str, str] = {
    "man united": "Manchester_United",
    "manchester utd": "Manchester_United",
    "man utd": "Manchester_United",
    "man city": "Manchester_City",
    "newcastle": "Newcastle_United",
    "newcastle utd": "Newcastle_United",
    "wolves": "Wolverhampton_Wanderers",
    "wolverhampton": "Wolverhampton_Wanderers",
    "spurs": "Tottenham",
    "tottenham hotspur": "Tottenham",
    "nottm forest": "Nottingham_Forest",
    "nottingham": "Nottingham_Forest",
    "west ham": "West_Ham",
    "west ham united": "West_Ham",
    "brighton": "Brighton",
    "brighton & hove albion": "Brighton",
    "crystal palace": "Crystal_Palace",
    "aston villa": "Aston_Villa",
    "ipswich": "Ipswich",
    "leicester": "Leicester",
    "psg": "Paris_Saint_Germain",
    "paris saint-germain": "Paris_Saint_Germain",
    "paris sg": "Paris_Saint_Germain",
    "inter": "Inter",
    "inter milan": "Inter",
    "internazionale": "Inter",
    "ac milan": "AC_Milan",
    "milan": "AC_Milan",
    "bayern": "Bayern_Munich",
    "bayern munich": "Bayern_Munich",
    "bayern munchen": "Bayern_Munich",
    "dortmund": "Borussia_Dortmund",
    "borussia dortmund": "Borussia_Dortmund",
    "leverkusen": "Bayer_Leverkusen",
    "bayer leverkusen": "Bayer_Leverkusen",
    "rb leipzig": "RasenBallsport_Leipzig",
    "leipzig": "RasenBallsport_Leipzig",
    "atletico": "Atletico_Madrid",
    "atletico madrid": "Atletico_Madrid",
    "real madrid": "Real_Madrid",
    "real sociedad": "Real_Sociedad",
    "real betis": "Real_Betis",
    "athletic bilbao": "Athletic_Club",
    "athletic club": "Athletic_Club",
    "celta vigo": "Celta_Vigo",
    "aston villa fc": "Aston_Villa",
}

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0",
]

_cb_fduk = CircuitBreaker("football_data_uk", failure_threshold=5, reset_timeout=120.0)
_cb_understat = CircuitBreaker("understat", failure_threshold=5, reset_timeout=120.0)
_cb_openmeteo = CircuitBreaker("open_meteo", failure_threshold=5, reset_timeout=90.0)
_cb_news = CircuitBreaker("rss_news", failure_threshold=5, reset_timeout=60.0)

_session_lock = threading.Lock()
_shared_session = None


def get_pooled_session():
    """Return a thread-safe requests.Session configured with connection pooling."""
    global _shared_session
    if requests is None:
        return None
    if _shared_session is None:
        with _session_lock:
            if _shared_session is None:
                sess = requests.Session()
                if HTTPAdapter is not None:
                    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
                    sess.mount("https://", adapter)
                    sess.mount("http://", adapter)
                _shared_session = sess
    return _shared_session


def _random_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {
        "User-Agent": random.choice(_USER_AGENTS),
        "Accept": "application/json, text/html, application/xhtml+xml, */*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra:
        headers.update(extra)
    return headers


def _normalize_team_key(name: str) -> str:
    """Normalize a team name for cross-source fuzzy matching."""
    s = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    for tok in (" fc", " afc", " cf", " sc", " ac", " bk", " fk", " united", " utd"):
        pass
    tokens = [t for t in s.split() if t not in {"fc", "afc", "cf", "sc", "fk", "club", "the"}]
    return " ".join(tokens).strip()


# ---------------------------------------------------------------------------
# 1. Betika Full Multi-Market Odds Extractor
# ---------------------------------------------------------------------------

def extract_betika_all_markets(raw_match: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Extract 1X2, Over/Under (1.5, 2.5, 3.5), BTTS, Double Chance, and DNB
    from a Betika fixture payload without fabricating missing markets."""
    markets: Dict[str, Dict[str, float]] = {}

    def _to_float(v: Any) -> Optional[float]:
        try:
            f = float(v)
            return round(f, 4) if math.isfinite(f) and f > 1.0 else None
        except (TypeError, ValueError):
            return None

    h = _to_float(raw_match.get("home_odd"))
    d = _to_float(raw_match.get("draw_odd") or raw_match.get("neutral_odd"))
    a = _to_float(raw_match.get("away_odd"))
    if h and d and a:
        markets["1x2"] = {"home": h, "draw": d, "away": a}

    raw_odds = raw_match.get("odds") or []
    if not isinstance(raw_odds, list):
        return markets

    for mkt in raw_odds:
        if not isinstance(mkt, dict):
            continue
        mname = str(mkt.get("name") or mkt.get("sub_type_name") or "").strip().lower()
        entries = mkt.get("odds") or []
        if not isinstance(entries, list):
            continue
        parsed: Dict[str, float] = {}
        for o in entries:
            if not isinstance(o, dict):
                continue
            disp = str(o.get("display") or o.get("odd_key") or "").strip().lower()
            val = _to_float(o.get("odd_value") or o.get("value"))
            if disp and val:
                parsed[disp] = val

        if not parsed:
            continue

        if "1x2" in mname or mname in ("match result", "full time"):
            if all(k in parsed for k in ("1", "x", "2")):
                markets["1x2"] = {"home": parsed["1"], "draw": parsed["x"], "away": parsed["2"]}
        elif "double chance" in mname:
            dc = {}
            for k, v in parsed.items():
                kn = k.replace(" ", "")
                if kn in ("1x", "1/x", "homeordraw"):
                    dc["1x"] = v
                elif kn in ("12", "1/2", "homeoraway"):
                    dc["12"] = v
                elif kn in ("x2", "x/2", "draworaway"):
                    dc["x2"] = v
            if dc:
                markets["double_chance"] = dc
        elif "btts" in mname or "both teams to score" in mname or "gg/ng" in mname:
            btts = {}
            for k, v in parsed.items():
                if k in ("yes", "gg", "y"):
                    btts["yes"] = v
                elif k in ("no", "ng", "n"):
                    btts["no"] = v
            if btts:
                markets["btts"] = btts
        elif "total" in mname or "over/under" in mname or "o/u" in mname:
            for line in ("1.5", "2.5", "3.5"):
                over_v = next((v for k, v in parsed.items() if ("over" in k or k.startswith("o")) and line in k), None)
                under_v = next((v for k, v in parsed.items() if ("under" in k or k.startswith("u")) and line in k), None)
                if over_v or under_v:
                    key = f"ou_{line.replace('.', '_')}"
                    markets[key] = {}
                    if over_v:
                        markets[key]["over"] = over_v
                    if under_v:
                        markets[key]["under"] = under_v
        elif "draw no bet" in mname or "dnb" in mname:
            dnb = {}
            for k, v in parsed.items():
                if k in ("1", "home"):
                    dnb["home"] = v
                elif k in ("2", "away"):
                    dnb["away"] = v
            if dnb:
                markets["dnb"] = dnb
        elif "asian handicap" in mname or "handicap" in mname:
            ah_lines: Dict[str, Dict[str, float]] = {}
            for k, v in parsed.items():
                is_home = k.startswith("1") or "home" in k
                is_away = k.startswith("2") or "away" in k
                k_clean = re.sub(r"^(?:1|2|home|away)\s*", "", k)
                m_line = re.search(r"([+-]?\d+(?:\.\d+)?)", k_clean)
                if not m_line:
                    continue
                line_val = float(m_line.group(1))
                line_key = f"{line_val:+.1f}" if line_val != 0.0 else "0.0"
                if is_home:
                    ah_lines.setdefault(line_key, {})["home"] = v
                elif is_away:
                    ah_lines.setdefault(line_key, {})["away"] = v
            if ah_lines:
                markets["ah"] = ah_lines  # type: ignore[assignment]

    return markets


# ---------------------------------------------------------------------------
# 2. ESPN Global Multi-League Scanner & Venue-Split Form
# ---------------------------------------------------------------------------

@dataclass
class VenueSplitForm:
    """Team form separated into overall, home-only, and away-only splits,
    plus rest-day metadata from match timestamps."""
    team_name: str
    overall: TeamForm
    home_only: TeamForm
    away_only: TeamForm
    match_dates: List[str] = field(default_factory=list)
    rest_days_since_last: Optional[int] = None
    matches_last_14_days: int = 0


class ESPNGlobalScanner:
    """Aggressive concurrent ESPN scanner covering 20+ global football leagues."""

    def __init__(self, max_workers: int = 8):
        self.espn = ESPNScraperClient()
        self.max_workers = max_workers
        self.available = requests is not None

    def fetch_league_scoreboard(self, league_slug: str) -> List[Dict[str, Any]]:
        """Fetch fixtures, live scores, venues, and DraftKings/ESPN odds for one league."""
        if not self.available:
            return []
        cache_key = f"espn:scoreboard:v2:{league_slug}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        sess = get_pooled_session()
        if sess is None:
            return []
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/scoreboard"
        try:
            r = sess.get(url, headers=_random_headers(), timeout=10)
            if r.status_code != 200:
                return []
            data = r.json()
            league_name = GLOBAL_ESPN_LEAGUES.get(league_slug, league_slug)
            if data.get("leagues"):
                league_name = data["leagues"][0].get("name") or league_name

            fixtures: List[Dict[str, Any]] = []
            for event in data.get("events", []):
                comps = event.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get("competitors", [])
                if len(competitors) < 2:
                    continue
                c_home = competitors[0] if competitors[0].get("homeAway") == "home" else competitors[1]
                c_away = competitors[1] if competitors[0].get("homeAway") == "home" else competitors[0]
                status = comp.get("status", {}).get("type", {})
                state = status.get("state", "pre")

                odds_h = odds_d = odds_a = None
                ou_line = over_odd = under_odd = None
                odds_list = comp.get("odds", []) or []
                if odds_list:
                    odds_obj = next(
                        (o for o in odds_list if "draftkings" in str(o.get("provider", {}).get("name", "")).lower()),
                        odds_list[0],
                    )
                    ml = odds_obj.get("moneyline", {}) or {}
                    odds_h = self._parse_espn_odd(
                        ml.get("home", {}).get("close", {}).get("odds") or ml.get("home", {}).get("odds")
                    )
                    odds_d = self._parse_espn_odd(
                        ml.get("draw", {}).get("close", {}).get("odds") or ml.get("draw", {}).get("odds")
                    )
                    odds_a = self._parse_espn_odd(
                        ml.get("away", {}).get("close", {}).get("odds") or ml.get("away", {}).get("odds")
                    )
                    ou_line = odds_obj.get("overUnder")
                    total_obj = odds_obj.get("total", {}) or {}
                    over_odd = self._parse_espn_odd(total_obj.get("over", {}).get("close", {}).get("odds"))
                    under_odd = self._parse_espn_odd(total_obj.get("under", {}).get("close", {}).get("odds"))

                venue_obj = comp.get("venue", {}) or {}
                venue_name = venue_obj.get("fullName") or ""
                venue_city = (venue_obj.get("address", {}) or {}).get("city") or ""

                fixtures.append({
                    "match_id": f"espn_{league_slug}_{event.get('id', '')}",
                    "espn_event_id": str(event.get("id", "")),
                    "home_team": c_home.get("team", {}).get("displayName", ""),
                    "away_team": c_away.get("team", {}).get("displayName", ""),
                    "home_id": str(c_home.get("id", "")),
                    "away_id": str(c_away.get("id", "")),
                    "start_time": event.get("date", ""),
                    "competition_name": league_name,
                    "league_slug": league_slug,
                    "category": "Soccer",
                    "status_state": state,
                    "status_detail": status.get("shortDetail", ""),
                    "home_score": c_home.get("score"),
                    "away_score": c_away.get("score"),
                    "venue": venue_name,
                    "venue_city": venue_city,
                    "home_odd": odds_h,
                    "draw_odd": odds_d,
                    "away_odd": odds_a,
                    "ou_line": ou_line,
                    "over_odd": over_odd,
                    "under_odd": under_odd,
                    "ingestion_source": "espn",
                })

            _cache.set(cache_key, fixtures, ttl=180)
            return fixtures
        except Exception as exc:
            _logger.debug("ESPN scoreboard failed for %s: %s", league_slug, exc)
            return []

    def scan_all_leagues(self, leagues: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Concurrently fetch upcoming/live fixtures across all configured leagues."""
        target_leagues = leagues or list(GLOBAL_ESPN_LEAGUES.keys())
        all_fixtures: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(target_leagues)))) as ex:
            futs = [ex.submit(self.fetch_league_scoreboard, slug) for slug in target_leagues]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    all_fixtures.extend(fut.result(timeout=15) or [])
                except Exception:
                    pass
        return all_fixtures

    def fetch_venue_split_form(self, team_id: str, league_slug: str, limit: int = 15) -> Optional[VenueSplitForm]:
        """Fetch recent matches separated into home-at-home and away-at-away splits."""
        if not self.available or not team_id or not league_slug:
            return None

        cache_key = f"espn:vsplit:{league_slug}:{team_id}:{limit}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        sess = get_pooled_session()
        if sess is None:
            return None
        current_year = datetime.now().year
        events_parsed: List[Dict[str, Any]] = []
        team_name = team_id

        for offset in (0, -1, -2):
            season_year = current_year + offset
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/teams/{team_id}/schedule"
            try:
                r = sess.get(url, params={"season": str(season_year)}, headers=_random_headers(), timeout=10)
                if r.status_code != 200:
                    continue
                data = r.json()
                if "team" in data and "displayName" in data["team"]:
                    team_name = data["team"]["displayName"]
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
                    try:
                        hs = int(c_home.get("score", {}).get("value", 0))
                        aws = int(c_away.get("score", {}).get("value", 0))
                    except (TypeError, ValueError):
                        continue
                    is_home = str(c_home.get("id")) == team_id
                    events_parsed.append({
                        "date": event.get("date", ""),
                        "is_home": is_home,
                        "scored": hs if is_home else aws,
                        "conceded": aws if is_home else hs,
                    })
            except Exception:
                continue
            if len(events_parsed) >= limit + 10:
                break

        if not events_parsed:
            return None

        # Deduplicate by date and sort chronologically
        seen_dates = set()
        unique_events = []
        for ev in events_parsed:
            dk = ev["date"][:10]
            if dk and dk in seen_dates:
                continue
            if dk:
                seen_dates.add(dk)
            unique_events.append(ev)
        unique_events.sort(key=lambda x: x["date"])
        recent = unique_events[-limit:]

        ov_s = [e["scored"] for e in recent]
        ov_c = [e["conceded"] for e in recent]
        h_s = [e["scored"] for e in recent if e["is_home"]]
        h_c = [e["conceded"] for e in recent if e["is_home"]]
        a_s = [e["scored"] for e in recent if not e["is_home"]]
        a_c = [e["conceded"] for e in recent if not e["is_home"]]

        dates = [e["date"] for e in recent if e.get("date")]
        rest_days = None
        last_14 = 0
        now = datetime.now(timezone.utc)
        if dates:
            try:
                last_dt = datetime.fromisoformat(dates[-1].replace("Z", "+00:00"))
                rest_days = max(0, (now.date() - last_dt.date()).days)
            except Exception:
                pass
            for d_str in dates:
                try:
                    dt = datetime.fromisoformat(d_str.replace("Z", "+00:00"))
                    if 0 <= (now - dt).days <= 14:
                        last_14 += 1
                except Exception:
                    pass

        split = VenueSplitForm(
            team_name=team_name,
            overall=TeamForm(team_name, len(ov_s), ov_s, ov_c),
            home_only=TeamForm(team_name, len(h_s), h_s, h_c),
            away_only=TeamForm(team_name, len(a_s), a_s, a_c),
            match_dates=dates,
            rest_days_since_last=rest_days,
            matches_last_14_days=last_14,
        )
        _cache.set(cache_key, split, ttl=600)
        return split

    def fetch_match_summary(self, event_id: str, league_slug: str) -> Dict[str, Any]:
        """Fetch ESPN event summary: rosters/lineups, injuries, referee, venue."""
        if not self.available or not event_id or not league_slug:
            return {}
        cache_key = f"espn:summary:{league_slug}:{event_id}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        sess = get_pooled_session()
        if sess is None:
            return {}
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary"
        try:
            r = sess.get(url, params={"event": event_id}, headers=_random_headers(), timeout=10)
            if r.status_code != 200:
                return {}
            data = r.json()
            rosters = data.get("rosters", []) or []
            lineups_confirmed = len(rosters) >= 2 and all(bool(rt.get("roster")) for rt in rosters[:2])
            injuries_out: Dict[str, List[str]] = {}
            for inj_team in data.get("injuries", []) or []:
                t_name = (inj_team.get("team", {}) or {}).get("displayName", "Unknown")
                names = [
                    f"{(it.get('athlete', {}) or {}).get('displayName', '?')} ({it.get('status', '')})"
                    for it in (inj_team.get("injuries", []) or [])
                ]
                if names:
                    injuries_out[t_name] = names

            game_info = data.get("gameInfo", {}) or {}
            officials = [o.get("displayName", "") for o in (game_info.get("officials", []) or []) if o.get("displayName")]
            venue = (game_info.get("venue", {}) or {}).get("fullName", "")
            summary = {
                "lineups_confirmed": lineups_confirmed,
                "injuries": injuries_out,
                "officials": officials,
                "referee": officials[0] if officials else None,
                "venue": venue or None,
            }
            _cache.set(cache_key, summary, ttl=300)
            return summary
        except Exception:
            return {}

    @staticmethod
    def _parse_espn_odd(v: Any) -> Optional[float]:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        return JSONSiteDataCleaner.clean_odds_val(s)


# ---------------------------------------------------------------------------
# 3. Football-Data.co.uk Historical & Shot-Stats CSV Scraper
# ---------------------------------------------------------------------------

class FootballDataUKScraper:
    """Scrapes free historical & current-season CSV match files from
    football-data.co.uk containing full results, shots, shots on target,
    corners, cards, and real Pinnacle / Bet365 / Max / Avg odds."""

    BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"

    def __init__(self):
        self.available = requests is not None

    @staticmethod
    def season_codes(n_seasons: int = 2) -> List[str]:
        """Generate football-data.co.uk season codes (e.g. '2526', '2425')."""
        now = datetime.now()
        start_year = now.year if now.month >= 8 else now.year - 1
        codes = []
        for i in range(n_seasons):
            y1 = (start_year - i) % 100
            y2 = (y1 + 1) % 100
            codes.append(f"{y1:02d}{y2:02d}")
        return codes

    def fetch_division_csv(self, division_code: str = "E0", season_code: Optional[str] = None) -> List[Dict[str, Any]]:
        """Download and parse a football-data.co.uk CSV into normalized match dicts."""
        if not self.available:
            return []
        season = season_code or self.season_codes(1)[0]
        cache_key = f"fduk:{season}:{division_code}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        url = self.BASE_URL.format(season=season, div=division_code)
        sess = get_pooled_session()
        if sess is None:
            return []
        try:
            @retry(RetryConfig(max_attempts=2, base_delay=0.3, max_delay=2.0))
            def _fetch():
                resp = sess.get(url, headers=_random_headers(), timeout=12)
                resp.raise_for_status()
                return resp.text

            text = _cb_fduk.call(_fetch)
            rows: List[Dict[str, Any]] = []
            reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
            for raw in reader:
                ht = (raw.get("HomeTeam") or "").strip()
                at = (raw.get("AwayTeam") or "").strip()
                if not ht or not at:
                    continue
                try:
                    hg = int(raw["FTHG"])
                    ag = int(raw["FTAG"])
                except (KeyError, TypeError, ValueError):
                    continue

                def _opt_float(k: str) -> Optional[float]:
                    try:
                        val = float(raw.get(k, ""))
                        return val if math.isfinite(val) and val > 0 else None
                    except (TypeError, ValueError):
                        return None

                def _opt_int(k: str) -> Optional[int]:
                    try:
                        return int(float(raw.get(k, "")))
                    except (TypeError, ValueError):
                        return None

                rows.append({
                    "date": raw.get("Date", ""),
                    "division": division_code,
                    "home_team": ht,
                    "away_team": at,
                    "home_goals": hg,
                    "away_goals": ag,
                    "ftr": raw.get("FTR", "H" if hg > ag else ("A" if ag > hg else "D")),
                    "home_shots": _opt_int("HS"),
                    "away_shots": _opt_int("AS"),
                    "home_sot": _opt_int("HST"),
                    "away_sot": _opt_int("AST"),
                    "home_corners": _opt_int("HC"),
                    "away_corners": _opt_int("AC"),
                    "home_yellows": _opt_int("HY"),
                    "away_yellows": _opt_int("AY"),
                    "referee": (raw.get("Referee") or "").strip() or None,
                    "pinnacle_home": _opt_float("PSH") or _opt_float("PSCH"),
                    "pinnacle_draw": _opt_float("PSD") or _opt_float("PSCD"),
                    "pinnacle_away": _opt_float("PSA") or _opt_float("PSCA"),
                    "b365_home": _opt_float("B365H") or _opt_float("B365CH"),
                    "b365_draw": _opt_float("B365D") or _opt_float("B365CD"),
                    "b365_away": _opt_float("B365A") or _opt_float("B365CA"),
                    "max_home": _opt_float("MaxH") or _opt_float("MaxCH"),
                    "max_draw": _opt_float("MaxD") or _opt_float("MaxCD"),
                    "max_away": _opt_float("MaxA") or _opt_float("MaxCA"),
                    "avg_home": _opt_float("AvgH") or _opt_float("AvgCH"),
                    "avg_draw": _opt_float("AvgD") or _opt_float("AvgCD"),
                    "avg_away": _opt_float("AvgA") or _opt_float("AvgCA"),
                    "over_2_5_odd": _opt_float("B365>2.5") or _opt_float("P>2.5") or _opt_float("Max>2.5"),
                    "under_2_5_odd": _opt_float("B365<2.5") or _opt_float("P<2.5") or _opt_float("Max<2.5"),
                })

            _cache.set(cache_key, rows, ttl=3600)
            return rows
        except (CircuitBreakerOpenError, Exception) as exc:
            _logger.debug("football-data.co.uk %s/%s failed: %s", season, division_code, exc)
            return []

    def get_team_shot_metrics(self, team_name: str, division_code: str = "E0", last_n: int = 10) -> Dict[str, Any]:
        """Extract shots, shots on target, corners, and shot-conversion metrics."""
        rows = []
        for sc in self.season_codes(2):
            rows.extend(self.fetch_division_csv(division_code, sc))
        if not rows:
            return {"available": False}

        target = _normalize_team_key(team_name)
        team_matches = [
            r for r in rows
            if target in _normalize_team_key(r["home_team"])
            or _normalize_team_key(r["home_team"]) in target
            or target in _normalize_team_key(r["away_team"])
            or _normalize_team_key(r["away_team"]) in target
        ]
        if not team_matches:
            return {"available": False}

        recent = team_matches[-last_n:]
        shots_for, shots_ag, sot_for, sot_ag, corners_for, corners_ag, yellows_for, yellows_ag, goals_for, goals_ag = [], [], [], [], [], [], [], [], [], []
        for m in recent:
            is_home = target in _normalize_team_key(m["home_team"]) or _normalize_team_key(m["home_team"]) in target
            goals_for.append(m["home_goals"] if is_home else m["away_goals"])
            goals_ag.append(m["away_goals"] if is_home else m["home_goals"])
            sf = m["home_shots"] if is_home else m["away_shots"]
            sa = m["away_shots"] if is_home else m["home_shots"]
            sotf = m["home_sot"] if is_home else m["away_sot"]
            sota = m["away_sot"] if is_home else m["home_sot"]
            cf = m["home_corners"] if is_home else m["away_corners"]
            ca = m["away_corners"] if is_home else m["home_corners"]
            yf = m["home_yellows"] if is_home else m["away_yellows"]
            ya = m["away_yellows"] if is_home else m["home_yellows"]
            if sf is not None:
                shots_for.append(sf)
            if sa is not None:
                shots_ag.append(sa)
            if sotf is not None:
                sot_for.append(sotf)
            if sota is not None:
                sot_ag.append(sota)
            if cf is not None:
                corners_for.append(cf)
            if ca is not None:
                corners_ag.append(ca)
            if yf is not None:
                yellows_for.append(yf)
            if ya is not None:
                yellows_ag.append(ya)

        avg_sot_for = sum(sot_for) / len(sot_for) if sot_for else 0.0
        avg_sot_ag = sum(sot_ag) / len(sot_ag) if sot_ag else 0.0
        avg_shots_for = sum(shots_for) / len(shots_for) if shots_for else 0.0
        avg_shots_ag = sum(shots_ag) / len(shots_ag) if shots_ag else 0.0
        # Empirical xG proxy from shots & shots on target (~0.31 per SOT + 0.05 per non-SOT shot)
        xg_proxy = (
            max(0.2, 0.31 * avg_sot_for + 0.05 * max(0.0, avg_shots_for - avg_sot_for))
            if sot_for and shots_for else None
        )
        xga_proxy = (
            max(0.2, 0.31 * avg_sot_ag + 0.05 * max(0.0, avg_shots_ag - avg_sot_ag))
            if sot_ag and shots_ag else None
        )
        return {
            "available": True,
            "matches": len(recent),
            "avg_shots_for": round(avg_shots_for, 2),
            "avg_shots_against": round(avg_shots_ag, 2),
            "avg_sot_for": round(avg_sot_for, 2),
            "avg_sot_against": round(avg_sot_ag, 2),
            "avg_corners_for": round(sum(corners_for) / len(corners_for), 2) if corners_for else None,
            "avg_corners_against": round(sum(corners_ag) / len(corners_ag), 2) if corners_ag else None,
            "avg_yellows_for": round(sum(yellows_for) / len(yellows_for), 2) if yellows_for else None,
            "avg_yellows_against": round(sum(yellows_ag) / len(yellows_ag), 2) if yellows_ag else None,
            "sot_share_pct": round(100.0 * avg_sot_for / max(avg_sot_for + avg_sot_ag, 1e-6), 1) if (sot_for and sot_ag) else None,
            "xg_proxy": round(xg_proxy, 2) if xg_proxy is not None else None,
            "xga_proxy": round(xga_proxy, 2) if xga_proxy is not None else None,
        }

    def get_referee_profile(self, referee_name: str, division_code: str = "E0") -> Dict[str, Any]:
        """Compute historical referee strictness (cards/match), goal rate, and home win bias."""
        if not referee_name or not referee_name.strip():
            return {"available": False}
        rows: List[Dict[str, Any]] = []
        for sc in self.season_codes(2):
            rows.extend(self.fetch_division_csv(division_code, sc))
        if not rows:
            return {"available": False}

        ref_key = _normalize_team_key(referee_name)
        ref_matches = [
            r for r in rows
            if r.get("referee") and (
                ref_key in _normalize_team_key(r["referee"])
                or _normalize_team_key(r["referee"]) in ref_key
            )
        ]
        if len(ref_matches) < 3:
            return {"available": False, "referee": referee_name, "matches": len(ref_matches)}

        yellows = [
            (m["home_yellows"] or 0) + (m["away_yellows"] or 0)
            for m in ref_matches
            if m.get("home_yellows") is not None and m.get("away_yellows") is not None
        ]
        goals = [m["home_goals"] + m["away_goals"] for m in ref_matches]
        home_wins = sum(1 for m in ref_matches if m.get("ftr") == "H")
        avg_y = sum(yellows) / len(yellows) if yellows else 0.0
        avg_g = sum(goals) / len(goals) if goals else 0.0
        strictness = "STRICT" if avg_y >= 4.5 else ("MODERATE" if avg_y >= 3.2 else "LENIENT")
        return {
            "available": True,
            "referee": ref_matches[-1]["referee"],
            "matches": len(ref_matches),
            "avg_yellows_per_match": round(avg_y, 2),
            "avg_goals_per_match": round(avg_g, 2),
            "home_win_pct": round(100.0 * home_wins / len(ref_matches), 1),
            "strictness_tier": strictness,
        }

    def fetch_training_dataset(self, divisions: Optional[List[str]] = None, n_seasons: int = 2) -> List[Dict[str, Any]]:
        """Fetch real historical matches with closing odds for backtesting & ML training."""
        divs = divisions or ["E0", "SP1", "D1", "I1", "F1"]
        seasons = self.season_codes(n_seasons)
        tasks = [(d, s) for d in divs for s in seasons]
        all_rows: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(self.fetch_division_csv, d, s) for d, s in tasks]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    all_rows.extend(fut.result(timeout=15) or [])
                except Exception:
                    pass
        return all_rows


# ---------------------------------------------------------------------------
# 4. Understat Deep xG / xGA / xPTS Scraper
# ---------------------------------------------------------------------------

class UnderstatDeepScraper:
    """Fetches Understat match-level xG, xGA, xPTS, and finishing variance
    with smart team alias resolution and multi-season fallback."""

    TEAM_URL = "https://understat.com/team/{team}/{season}"
    _SCRIPT_VAR_RE = re.compile(r"var\s+datesData\s*=\s*JSON\.parse\('(.+?)'\);", re.S)

    def __init__(self):
        self.available = requests is not None

    @staticmethod
    def resolve_slug(team_name: str) -> str:
        low = team_name.strip().lower()
        if low in UNDERSTAT_TEAM_ALIASES:
            return UNDERSTAT_TEAM_ALIASES[low]
        cleaned = re.sub(r"\b(fc|afc|cf|sc)\b", "", low).strip()
        if cleaned in UNDERSTAT_TEAM_ALIASES:
            return UNDERSTAT_TEAM_ALIASES[cleaned]
        return "_".join(w.capitalize() for w in cleaned.split())

    def get_team_xg_profile(self, team_name: str, last_n: int = 10) -> Dict[str, Any]:
        if not self.available:
            return {"available": False}
        slug = self.resolve_slug(team_name)
        cache_key = f"understat:deep:{slug}:{last_n}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        now_year = datetime.now().year
        seasons = [str(now_year), str(now_year - 1), str(now_year - 2)]
        sess = get_pooled_session()
        if sess is None:
            return {}

        for season in seasons:
            url = self.TEAM_URL.format(team=slug, season=season)
            try:
                def _do():
                    return sess.get(url, headers=_random_headers(), timeout=10)
                resp = _cb_understat.call(_do)
                if resp.status_code != 200:
                    continue
                m = self._SCRIPT_VAR_RE.search(resp.text)
                if not m:
                    continue
                raw = m.group(1)
                try:
                    decoded = raw.encode("utf-8").decode("unicode_escape").encode("latin1").decode("utf-8")
                    matches = json.loads(decoded)
                except Exception:
                    matches = json.loads(raw)

                finished = [x for x in (matches or []) if x.get("isResult")]
                if not finished:
                    continue
                recent = finished[-last_n:]
                xg_for_l, xg_ag_l, gf_l, ga_l, xpts_l = [], [], [], [], []
                for item in recent:
                    side = "h" if item.get("side") == "h" else "a"
                    opp = "a" if side == "h" else "h"
                    xgf = float((item.get("xG") or {}).get(side, 0) or 0)
                    xga = float((item.get("xG") or {}).get(opp, 0) or 0)
                    gf = int((item.get("goals") or {}).get(side, 0) or 0)
                    ga = int((item.get("goals") or {}).get(opp, 0) or 0)
                    xg_for_l.append(xgf)
                    xg_ag_l.append(xga)
                    gf_l.append(gf)
                    ga_l.append(ga)
                    # Approximate xPTS from Poisson difference
                    diff = xgf - xga
                    p_win = 1.0 / (1.0 + math.exp(-1.2 * diff))
                    p_draw = 0.26 * math.exp(-0.5 * diff * diff)
                    xpts_l.append(3.0 * p_win * (1.0 - 0.5 * p_draw) + 1.0 * p_draw)

                n = len(recent)
                avg_xg = sum(xg_for_l) / n
                avg_xga = sum(xg_ag_l) / n
                delta = sum(gf_l) - sum(xg_for_l)
                def_delta = sum(ga_l) - sum(xg_ag_l)
                profile = {
                    "available": True,
                    "source": "understat",
                    "season": season,
                    "matches": n,
                    "avg_xg_for": round(avg_xg, 3),
                    "avg_xg_against": round(avg_xga, 3),
                    "avg_goals_for": round(sum(gf_l) / n, 3),
                    "avg_goals_against": round(sum(ga_l) / n, 3),
                    "finishing_delta": round(delta, 2),
                    "defensive_delta": round(def_delta, 2),
                    "avg_xpts": round(sum(xpts_l) / n, 2),
                    "regression_flag": (
                        "RUNNING HOT (regression risk)" if delta > 2.5
                        else "RUNNING COLD (positive bounceback)" if delta < -2.5
                        else "ALIGNED WITH xG"
                    ),
                }
                _cache.set(cache_key, profile, ttl=21600)
                return profile
            except (CircuitBreakerOpenError, Exception):
                continue

        return {"available": False}


# ---------------------------------------------------------------------------
# 5. Open-Meteo Keyless Stadium Weather & Pitch Impact
# ---------------------------------------------------------------------------

class OpenMeteoWeatherClient:
    """Free keyless stadium/city weather scraper using Open-Meteo APIs."""

    GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self):
        self.available = requests is not None

    def get_pitch_weather(self, location_query: str) -> Dict[str, Any]:
        if not self.available or not location_query:
            return {"available": False}
        clean_loc = re.sub(r"\(.*?\)", "", location_query).split(",")[0].strip()
        cache_key = f"openmeteo:{clean_loc.lower()}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        sess = get_pooled_session()
        if sess is None:
            return {"available": False}
        try:
            def _geo():
                return sess.get(self.GEO_URL, params={"name": clean_loc, "count": 1, "format": "json"}, timeout=6)
            gr = _cb_openmeteo.call(_geo)
            if gr.status_code != 200:
                return {"available": False}
            results = (gr.json() or {}).get("results") or []
            if not results:
                return {"available": False}
            lat = results[0]["latitude"]
            lon = results[0]["longitude"]
            city_name = results[0].get("name", clean_loc)

            fr = sess.get(
                self.FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,wind_gusts_10m",
                },
                timeout=6,
            )
            if fr.status_code != 200:
                return {"available": False}
            cur = (fr.json() or {}).get("current", {}) or {}
            temp = cur.get("temperature_2m")
            wind = cur.get("wind_speed_10m", 0.0) or 0.0
            rain = cur.get("rain", 0.0) or 0.0

            scoring_factor = 1.0
            adverse = []
            if wind >= 35:
                scoring_factor *= 0.93
                adverse.append(f"High wind ({wind:.0f} km/h)")
            if rain >= 2.0:
                scoring_factor *= 0.94
                adverse.append(f"Heavy rain ({rain:.1f} mm)")
            if temp is not None and temp <= 1.0:
                scoring_factor *= 0.96
                adverse.append(f"Freezing ({temp:.1f}°C)")

            res = {
                "available": True,
                "source": "open-meteo",
                "location": city_name,
                "temperature_c": temp,
                "humidity_pct": cur.get("relative_humidity_2m"),
                "rain_mm": rain,
                "wind_kmh": wind,
                "wind_gusts_kmh": cur.get("wind_gusts_10m"),
                "scoring_factor": round(scoring_factor, 3),
                "pitch_impact": ", ".join(adverse) if adverse else "Favorable conditions",
            }
            _cache.set(cache_key, res, ttl=1800)
            return res
        except (CircuitBreakerOpenError, Exception):
            return {"available": False}


# ---------------------------------------------------------------------------
# 6. Multi-Feed Football News & Injury Risk Scorer
# ---------------------------------------------------------------------------

class AggressiveNewsScraper:
    """Concurrently scrapes BBC, Sky Sports, ESPN FC, and Guardian Football RSS
    feeds and computes an injury/suspension/turmoil risk score per team."""

    FEEDS = {
        "bbc": "https://feeds.bbci.co.uk/sport/football/rss.xml",
        "sky": "https://www.skysports.com/rss/12040",
        "espn": "https://www.espn.com/espn/rss/soccer/news",
        "guardian": "https://www.theguardian.com/football/rss",
    }
    HIGH_RISK_WORDS = ("ruled out", "surgery", "torn", "acl", "fracture", "suspended", "red card", "ban", "sacked")
    MOD_RISK_WORDS = ("injury", "injured", "doubt", "fitness test", "set to miss", "knock", "hamstring", "rotation")

    def __init__(self):
        self.available = requests is not None

    def _fetch_feed(self, name: str, url: str) -> List[Dict[str, str]]:
        cache_key = f"aggr_news:{name}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        sess = get_pooled_session()
        if sess is None:
            return []
        entries: List[Dict[str, str]] = []
        try:
            def _get():
                return sess.get(url, headers=_random_headers(), timeout=8)
            resp = _cb_news.call(_get)
            if resp.status_code != 200:
                return []
            if feedparser is not None:
                parsed = feedparser.parse(resp.content)
                for e in parsed.entries[:80]:
                    entries.append({
                        "title": e.get("title", ""),
                        "link": e.get("link", ""),
                        "published": e.get("published", ""),
                        "source": name,
                    })
            elif BeautifulSoup is not None:
                soup = BeautifulSoup(resp.text, "xml")
                for item in soup.find_all("item")[:80]:
                    t = item.find("title")
                    l = item.find("link")
                    p = item.find("pubDate")
                    entries.append({
                        "title": t.get_text(strip=True) if t else "",
                        "link": l.get_text(strip=True) if l else "",
                        "published": p.get_text(strip=True) if p else "",
                        "source": name,
                    })
            _cache.set(cache_key, entries, ttl=900)
            return entries
        except (CircuitBreakerOpenError, Exception):
            return []

    def fetch_all_headlines(self) -> List[Dict[str, str]]:
        if not self.available:
            return []
        all_items: List[Dict[str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(self._fetch_feed, k, u) for k, u in self.FEEDS.items()]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    all_items.extend(fut.result(timeout=10) or [])
                except Exception:
                    pass
        return all_items

    def analyze_team(self, team_name: str, headlines: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        items = headlines if headlines is not None else self.fetch_all_headlines()
        key = _normalize_team_key(team_name)
        matched = []
        severity_pts = 0
        for it in items:
            title = it.get("title", "")
            tl = title.lower()
            if team_name.lower() in tl or (key and len(key) >= 4 and key in _normalize_team_key(title)):
                high = any(w in tl for w in self.HIGH_RISK_WORDS)
                mod = any(w in tl for w in self.MOD_RISK_WORDS)
                if high:
                    severity_pts += 2
                elif mod:
                    severity_pts += 1
                matched.append({**it, "injury_flag": high or mod, "severity": "HIGH" if high else ("MEDIUM" if mod else "INFO")})

        risk_level = "HIGH" if severity_pts >= 3 else ("MODERATE" if severity_pts >= 1 else "LOW")
        return {
            "team": team_name,
            "headlines_count": len(matched),
            "injury_alerts": [m for m in matched if m["injury_flag"]][:5],
            "all_headlines": matched[:8],
            "risk_level": risk_level,
            "severity_points": severity_pts,
        }


# ---------------------------------------------------------------------------
# 7. Structured Bookmaker Odds Extractor & Cross-Book Arbitrage Detector
# ---------------------------------------------------------------------------

def extract_structured_odds_from_html(html: str, team_query: Optional[str] = None) -> Dict[str, float]:
    """Extract real 1X2 odds from HTML using JSON-LD, __NEXT_DATA__, state blobs,
    and targeted odds CSS/data-attribute triplets, validating overround in [0.95, 1.35]."""
    if not html:
        return {}

    def _valid_1x2(h: float, d: float, a: float) -> bool:
        if not all(1.02 <= x <= 40.0 for x in (h, d, a)):
            return False
        implied_sum = (1.0 / h) + (1.0 / d) + (1.0 / a)
        return 0.95 <= implied_sum <= 1.35

    # Layer 1: Look for JSON blobs containing home/draw/away or 1/X/2 odds
    json_blobs: List[str] = []
    if BeautifulSoup is not None:
        try:
            soup = BeautifulSoup(html, "html.parser")
            for sc in soup.find_all("script"):
                sc_id = str(sc.get("id") or "").lower()
                sc_type = str(sc.get("type") or "").lower()
                txt = sc.string or sc.get_text() or ""
                if not txt or len(txt) < 20:
                    continue
                if sc_id == "__next_data__" or "ld+json" in sc_type or "odds" in txt.lower():
                    json_blobs.append(txt[:200000])
        except Exception:
            pass
    else:
        json_blobs.append(html[:200000])

    # Search structured JSON key patterns
    triplet_re = re.compile(
        r'"(?:home|1|homeOdds|home_odd)"\s*:\s*"?(\d+\.\d{1,3})"?.*?'
        r'"(?:draw|x|drawOdds|draw_odd)"\s*:\s*"?(\d+\.\d{1,3})"?.*?'
        r'"(?:away|2|awayOdds|away_odd)"\s*:\s*"?(\d+\.\d{1,3})"?',
        re.I | re.S,
    )
    for blob in json_blobs:
        if team_query and team_query.lower() not in blob.lower():
            pass
        for m in triplet_re.finditer(blob):
            try:
                h, d, a = float(m.group(1)), float(m.group(2)), float(m.group(3))
                if _valid_1x2(h, d, a):
                    return {"home": round(h, 3), "draw": round(d, 3), "away": round(a, 3)}
            except ValueError:
                continue

    # Layer 2: Targeted DOM elements with odds/price classes or data attributes
    if BeautifulSoup is not None:
        try:
            soup = BeautifulSoup(html, "html.parser")
            selectors = [
                "[data-odds]", "[data-price]", "[data-odd]",
                "[class*='odd']", "[class*='price']", "[class*='coeff']",
            ]
            vals: List[float] = []
            for sel in selectors:
                for el in soup.select(sel)[:60]:
                    raw = el.get("data-odds") or el.get("data-price") or el.get("data-odd") or el.get_text(" ", strip=True)
                    parsed = JSONSiteDataCleaner.clean_odds_val(raw)
                    if parsed and 1.02 <= parsed <= 30.0:
                        vals.append(parsed)
                if len(vals) >= 3:
                    for i in range(len(vals) - 2):
                        if _valid_1x2(vals[i], vals[i + 1], vals[i + 2]):
                            return {"home": vals[i], "draw": vals[i + 1], "away": vals[i + 2]}
        except Exception:
            pass

    return {}


def detect_arbitrage_1x2(quotes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Given a list of {'site': str, 'home': float, 'draw': float, 'away': float},
    compute best line-shopping prices, best synthetic hold, and arbitrage profit %."""
    best_h = max((q for q in quotes if (q.get("home") or 0) > 1.0), key=lambda x: x["home"], default=None)
    best_d = max((q for q in quotes if (q.get("draw") or 0) > 1.0), key=lambda x: x["draw"], default=None)
    best_a = max((q for q in quotes if (q.get("away") or 0) > 1.0), key=lambda x: x["away"], default=None)
    if not (best_h and best_d and best_a):
        return {"available": False}

    imp_sum = (1.0 / best_h["home"]) + (1.0 / best_d["draw"]) + (1.0 / best_a["away"])
    is_arb = imp_sum < 1.0
    roi_pct = ((1.0 / imp_sum) - 1.0) * 100.0 if imp_sum > 0 else 0.0
    return {
        "available": True,
        "is_arbitrage": is_arb,
        "synthetic_overround_pct": round((imp_sum - 1.0) * 100.0, 2),
        "arbitrage_roi_pct": round(roi_pct, 2) if is_arb else 0.0,
        "best_home": {"odd": best_h["home"], "site": best_h.get("site", "Unknown")},
        "best_draw": {"odd": best_d["draw"], "site": best_d.get("site", "Unknown")},
        "best_away": {"odd": best_a["away"], "site": best_a.get("site", "Unknown")},
        "stake_split_pct": {
            "home": round((1.0 / best_h["home"]) / imp_sum * 100.0, 2),
            "draw": round((1.0 / best_d["draw"]) / imp_sum * 100.0, 2),
            "away": round((1.0 / best_a["away"]) / imp_sum * 100.0, 2),
        },
    }


def detect_arbitrage_2way(
    quotes: List[Dict[str, Any]],
    side_a: str = "over",
    side_b: str = "under",
) -> Dict[str, Any]:
    """Given 2-way market quotes [{'site': str, side_a: float, side_b: float}],
    compute best line-shopping odds, synthetic hold, and arbitrage ROI %."""
    best_a = max((q for q in quotes if (q.get(side_a) or 0) > 1.0), key=lambda x: x[side_a], default=None)
    best_b = max((q for q in quotes if (q.get(side_b) or 0) > 1.0), key=lambda x: x[side_b], default=None)
    if not (best_a and best_b):
        return {"available": False}
    imp_sum = (1.0 / best_a[side_a]) + (1.0 / best_b[side_b])
    is_arb = imp_sum < 1.0
    roi_pct = ((1.0 / imp_sum) - 1.0) * 100.0 if imp_sum > 0 else 0.0
    return {
        "available": True,
        "is_arbitrage": is_arb,
        "synthetic_overround_pct": round((imp_sum - 1.0) * 100.0, 2),
        "arbitrage_roi_pct": round(roi_pct, 2) if is_arb else 0.0,
        f"best_{side_a}": {"odd": best_a[side_a], "site": best_a.get("site", "Unknown")},
        f"best_{side_b}": {"odd": best_b[side_b], "site": best_b.get("site", "Unknown")},
        "stake_split_pct": {
            side_a: round((1.0 / best_a[side_a]) / imp_sum * 100.0, 2),
            side_b: round((1.0 / best_b[side_b]) / imp_sum * 100.0, 2),
        },
    }


def scan_arbitrage_opportunities(
    match_quotes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Scan a list of {'match_label': str, 'league': str, 'quotes': [{'site', 'home', 'draw', 'away'}]}
    and return ranked best-line shopping & arbitrage opportunities (lowest overround first)."""
    results: List[Dict[str, Any]] = []
    for item in match_quotes:
        quotes = item.get("quotes") or []
        if len(quotes) < 2:
            continue
        arb = detect_arbitrage_1x2(quotes)
        if arb.get("available"):
            results.append({
                "match_label": item.get("match_label", "Unknown vs Unknown"),
                "league": item.get("league", ""),
                "n_books": len(quotes),
                **arb,
            })
    results.sort(key=lambda r: r.get("synthetic_overround_pct", 999.0))
    return results


class MultiBookmakerOddsAggregator:
    """Concurrently aggregates 1X2 & secondary market odds from Betika, ESPN/DraftKings,
    Sofascore, and optionally The Odds API (if THE_ODDS_API_KEY is set). Computes
    best-line shopping, arbitrage check, and Shin-devigged consensus fair probabilities."""

    def __init__(self):
        self.betika = BetikaClient()
        self.sofascore = SofascoreScraper()
        self.espn_scanner = ESPNGlobalScanner()

    def _fetch_betika_quote(self, home_team: str, away_team: str) -> Optional[Dict[str, Any]]:
        try:
            fixtures = self.betika.get_upcoming_fixtures(page=1, limit=60) or []
            hk = _normalize_team_key(home_team)
            ak = _normalize_team_key(away_team)
            for raw in fixtures:
                rh = _normalize_team_key(raw.get("home_team", ""))
                ra = _normalize_team_key(raw.get("away_team", ""))
                if (hk in rh or rh in hk) and (ak in ra or ra in ak):
                    mkts = extract_betika_all_markets(raw)
                    m1 = mkts.get("1x2")
                    if m1:
                        return {"site": "Betika", **m1, "all_markets": mkts}
        except Exception:
            pass
        return None

    def _fetch_espn_quote(self, home_team: str, away_team: str, league_slug: str) -> Optional[Dict[str, Any]]:
        try:
            fixtures = self.espn_scanner.scan_all_leagues([league_slug]) or []
            hk = _normalize_team_key(home_team)
            ak = _normalize_team_key(away_team)
            for fx in fixtures:
                rh = _normalize_team_key(fx.get("home_team", ""))
                ra = _normalize_team_key(fx.get("away_team", ""))
                if (hk in rh or rh in hk) and (ak in ra or ra in ak):
                    if fx.get("odds_home") and fx.get("odds_draw") and fx.get("odds_away"):
                        return {
                            "site": "DraftKings/ESPN",
                            "home": float(fx["odds_home"]),
                            "draw": float(fx["odds_draw"]),
                            "away": float(fx["odds_away"]),
                        }
        except Exception:
            pass
        return None

    def aggregate(
        self,
        home_team: str,
        away_team: str,
        league_slug: str = "eng.1",
        sofa_res: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        quotes: List[Dict[str, Any]] = []
        extra_markets: Dict[str, Any] = {}

        if isinstance(sofa_res, dict) and sofa_res.get("1x2"):
            s1 = sofa_res["1x2"]
            quotes.append({"site": "Sofascore", "home": s1["home"], "draw": s1["draw"], "away": s1["away"]})

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_bet = ex.submit(self._fetch_betika_quote, home_team, away_team)
            f_espn = ex.submit(self._fetch_espn_quote, home_team, away_team, league_slug)
            f_sofa = None if sofa_res is not None else ex.submit(self.sofascore.get_match_odds_and_intel, home_team, away_team)

            for fut in (f_bet, f_espn):
                try:
                    q = fut.result(timeout=8)
                    if q:
                        if "all_markets" in q:
                            extra_markets = q.pop("all_markets")
                        quotes.append(q)
                except Exception:
                    pass
            if f_sofa is not None:
                try:
                    sr = f_sofa.result(timeout=8)
                    if isinstance(sr, dict) and sr.get("1x2"):
                        s1 = sr["1x2"]
                        quotes.append({"site": "Sofascore", "home": s1["home"], "draw": s1["draw"], "away": s1["away"]})
                except Exception:
                    pass

        if not quotes:
            return {"available": False, "quotes": []}

        # Compute Shin-devigged consensus across all scraped books
        p_h, p_d, p_a = [], [], []
        for q in quotes:
            probs = devig_shin_1x2(q["home"], q["draw"], q["away"])
            p_h.append(probs[0])
            p_d.append(probs[1])
            p_a.append(probs[2])
        n = len(quotes)
        ch, cd, ca = sum(p_h) / n, sum(p_d) / n, sum(p_a) / n
        arb = detect_arbitrage_1x2(quotes) if n >= 2 else {"available": False}
        return {
            "available": True,
            "n_books": n,
            "quotes": quotes,
            "consensus_probs": {"home": round(ch, 4), "draw": round(cd, 4), "away": round(ca, 4)},
            "consensus_fair_odds": {
                "home": round(1.0 / ch, 2) if ch > 0 else None,
                "draw": round(1.0 / cd, 2) if cd > 0 else None,
                "away": round(1.0 / ca, 2) if ca > 0 else None,
            },
            "arbitrage": arb,
            "extra_markets": extra_markets,
        }


# ---------------------------------------------------------------------------
# 7B. Sofascore, FotMob & Odds Line Movement / Steam Detector
# ---------------------------------------------------------------------------

_cb_sofascore = CircuitBreaker("sofascore", failure_threshold=4, reset_timeout=90.0)
_cb_fotmob = CircuitBreaker("fotmob", failure_threshold=4, reset_timeout=90.0)


def _fractional_to_decimal(val: Any) -> Optional[float]:
    """Convert Sofascore fractional odds ('11/10') or decimal to float >= 1.01."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return round(f, 3) if f > 1.01 else None
    s = str(val).strip()
    if "/" in s:
        try:
            num, den = s.split("/", 1)
            f = 1.0 + float(num) / float(den)
            return round(f, 3) if f > 1.01 else None
        except Exception:
            return None
    try:
        f = float(s)
        return round(f, 3) if f > 1.01 else None
    except Exception:
        return None


class SofascoreScraper:
    """Scrapes public Sofascore JSON endpoints for pre-match odds, scheduled
    fixtures, and team/event search with circuit-breaker + cache protection."""

    BASE_URL = "https://api.sofascore.com/api/v1"

    def _get_json(self, path: str, ttl: int = 300) -> Optional[Dict[str, Any]]:
        if requests is None:
            return None
        cache_key = f"sofascore:{path}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        def _do():
            sess = get_pooled_session()
            if sess is None:
                raise RuntimeError("HTTP session unavailable")
            headers = _random_headers({"Referer": "https://www.sofascore.com/", "Origin": "https://www.sofascore.com"})
            resp = sess.get(f"{self.BASE_URL}{path}", headers=headers, timeout=8)
            resp.raise_for_status()
            return resp.json()

        try:
            data = _cb_sofascore.call(_do)
            if isinstance(data, dict):
                _cache.set(cache_key, data, ttl=ttl)
                return data
        except Exception as exc:
            _logger.debug("Sofascore request %s failed: %s", path, exc)
        return None

    def find_match_event(self, home_team: str, away_team: str, date_str: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Find matching scheduled event on Sofascore by fuzzy team names."""
        d_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        data = self._get_json(f"/sport/football/scheduled-events/{d_str}", ttl=300)
        if not data:
            return None
        h_key = _normalize_team_key(home_team)
        a_key = _normalize_team_key(away_team)
        for ev in data.get("events", []):
            ht = _normalize_team_key((ev.get("homeTeam") or {}).get("name", ""))
            at = _normalize_team_key((ev.get("awayTeam") or {}).get("name", ""))
            if (h_key in ht or ht in h_key) and (a_key in at or at in a_key):
                return ev
        return None

    def get_match_odds_and_intel(self, home_team: str, away_team: str) -> Dict[str, Any]:
        """Fetch Sofascore 1X2 odds & event metadata if available."""
        ev = self.find_match_event(home_team, away_team)
        if not ev:
            return {"available": False, "source": "sofascore"}
        eid = ev.get("id")
        out: Dict[str, Any] = {
            "available": True,
            "source": "sofascore",
            "event_id": eid,
            "tournament": (ev.get("tournament") or {}).get("name", ""),
        }
        odds_data = self._get_json(f"/event/{eid}/odds/1/all", ttl=180)
        if odds_data:
            for mkt in odds_data.get("markets", []):
                if str(mkt.get("marketName", "")).lower() in ("full time", "1x2"):
                    choices = mkt.get("choices", [])
                    parsed = {}
                    for ch in choices:
                        nm = str(ch.get("name", "")).strip().upper()
                        dec = _fractional_to_decimal(ch.get("fractionalValue") or ch.get("decimalValue"))
                        if dec:
                            if nm in ("1", "HOME"):
                                parsed["home"] = dec
                            elif nm in ("X", "DRAW"):
                                parsed["draw"] = dec
                            elif nm in ("2", "AWAY"):
                                parsed["away"] = dec
                    if len(parsed) == 3:
                        out["1x2"] = parsed
                        break
        return out


class FotMobScraper:
    """Scrapes public FotMob JSON endpoints for fixture schedules, match info,
    and injury/lineup context."""

    BASE_URL = "https://www.fotmob.com/api"

    def _get_json(self, path: str, ttl: int = 300) -> Optional[Dict[str, Any]]:
        if requests is None:
            return None
        cache_key = f"fotmob:{path}"
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

        def _do():
            sess = get_pooled_session()
            if sess is None:
                raise RuntimeError("HTTP session unavailable")
            headers = _random_headers({"Referer": "https://www.fotmob.com/"})
            resp = sess.get(f"{self.BASE_URL}{path}", headers=headers, timeout=8)
            resp.raise_for_status()
            return resp.json()

        try:
            data = _cb_fotmob.call(_do)
            if isinstance(data, dict):
                _cache.set(cache_key, data, ttl=ttl)
                return data
        except Exception as exc:
            _logger.debug("FotMob request %s failed: %s", path, exc)
        return None

    def get_match_intel(self, home_team: str, away_team: str, date_str: Optional[str] = None) -> Dict[str, Any]:
        d_str = (date_str or datetime.now(timezone.utc).strftime("%Y%m%d")).replace("-", "")
        data = self._get_json(f"/matches?date={d_str}", ttl=300)
        if not data:
            return {"available": False, "source": "fotmob"}
        h_key = _normalize_team_key(home_team)
        a_key = _normalize_team_key(away_team)
        for league in data.get("leagues", []):
            for m in league.get("matches", []):
                ht = _normalize_team_key((m.get("home") or {}).get("name", ""))
                at = _normalize_team_key((m.get("away") or {}).get("name", ""))
                if (h_key in ht or ht in h_key) and (a_key in at or at in a_key):
                    return {
                        "available": True,
                        "source": "fotmob",
                        "match_id": m.get("id"),
                        "league": league.get("name", ""),
                        "status": (m.get("status") or {}).get("reason", {}).get("short", ""),
                    }
        return {"available": False, "source": "fotmob"}


class OddsLineMovementEngine:
    """SQLite-backed odds snapshot & line-movement tracker.
    Detects steam moves (>=3.5% implied prob jump) and computes Closing Line Value (CLV)."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or getattr(_cache, "db_path", ".scraper_cache.db")
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=10)
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS odds_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_key TEXT NOT NULL,
                        home_team TEXT NOT NULL,
                        away_team TEXT NOT NULL,
                        bookmaker TEXT NOT NULL,
                        home_odd REAL NOT NULL,
                        draw_odd REAL NOT NULL,
                        away_odd REAL NOT NULL,
                        recorded_at REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_odds_snap_key ON odds_snapshots(match_key, recorded_at)")
                conn.commit()
            finally:
                conn.close()
        bootstrap_database_indexes(self.db_path)

    @staticmethod
    def _match_key(home_team: str, away_team: str) -> str:
        return f"{_normalize_team_key(home_team)}__vs__{_normalize_team_key(away_team)}"

    def record_snapshot(
        self,
        home_team: str,
        away_team: str,
        home_odd: float,
        draw_odd: float,
        away_odd: float,
        bookmaker: str = "Betika",
        timestamp: Optional[float] = None,
    ) -> None:
        if min(home_odd, draw_odd, away_odd) <= 1.01:
            return
        mkey = self._match_key(home_team, away_team)
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=10)
            try:
                conn.execute(
                    "INSERT INTO odds_snapshots (match_key, home_team, away_team, bookmaker, home_odd, draw_odd, away_odd, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (mkey, home_team, away_team, bookmaker, float(home_odd), float(draw_odd), float(away_odd), float(ts)),
                )
                conn.commit()
            finally:
                conn.close()

    def get_movement(self, home_team: str, away_team: str, bookmaker: Optional[str] = None) -> Dict[str, Any]:
        mkey = self._match_key(home_team, away_team)
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=10)
            try:
                if bookmaker:
                    rows = conn.execute(
                        "SELECT bookmaker, home_odd, draw_odd, away_odd, recorded_at FROM odds_snapshots WHERE match_key=? AND bookmaker=? ORDER BY recorded_at ASC",
                        (mkey, bookmaker),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT bookmaker, home_odd, draw_odd, away_odd, recorded_at FROM odds_snapshots WHERE match_key=? ORDER BY recorded_at ASC",
                        (mkey,),
                    ).fetchall()
            finally:
                conn.close()

        if not rows:
            return {"available": False, "n_snapshots": 0, "steam_moves": []}

        open_row = rows[0]
        curr_row = rows[-1]
        open_probs = devig_shin_1x2(open_row[1], open_row[2], open_row[3])
        curr_probs = devig_shin_1x2(curr_row[1], curr_row[2], curr_row[3])

        deltas = {
            "home_prob_delta_pct": round((curr_probs[0] - open_probs[0]) * 100.0, 2),
            "draw_prob_delta_pct": round((curr_probs[1] - open_probs[1]) * 100.0, 2),
            "away_prob_delta_pct": round((curr_probs[2] - open_probs[2]) * 100.0, 2),
        }

        steam_moves: List[Dict[str, Any]] = []
        for side, key, o_odd, c_odd in [
            ("HOME", "home_prob_delta_pct", open_row[1], curr_row[1]),
            ("DRAW", "draw_prob_delta_pct", open_row[2], curr_row[2]),
            ("AWAY", "away_prob_delta_pct", open_row[3], curr_row[3]),
        ]:
            if deltas[key] >= 3.5:
                steam_moves.append({
                    "side": side,
                    "prob_shift_pct": deltas[key],
                    "opening_odd": round(o_odd, 2),
                    "current_odd": round(c_odd, 2),
                    "signal": "STEAM_MOVE",
                })

        return {
            "available": True,
            "n_snapshots": len(rows),
            "opening": {"bookmaker": open_row[0], "home": open_row[1], "draw": open_row[2], "away": open_row[3], "ts": open_row[4]},
            "current": {"bookmaker": curr_row[0], "home": curr_row[1], "draw": curr_row[2], "away": curr_row[3], "ts": curr_row[4]},
            "deltas": deltas,
            "steam_moves": steam_moves,
            "has_steam": len(steam_moves) > 0,
        }

    @staticmethod
    def compute_clv(taken_odds: float, closing_home: float, closing_draw: float, closing_away: float, side: str) -> Dict[str, Any]:
        """Compute Closing Line Value (CLV %) vs Shin-devigged closing fair odds."""
        if taken_odds <= 1.01 or min(closing_home, closing_draw, closing_away) <= 1.01:
            return {"available": False}
        fair_probs = devig_shin_1x2(closing_home, closing_draw, closing_away)
        idx = {"H": 0, "HOME": 0, "D": 1, "DRAW": 1, "A": 2, "AWAY": 2}.get(side.upper())
        if idx is None or fair_probs[idx] <= 0:
            return {"available": False}
        closing_fair_odds = 1.0 / fair_probs[idx]
        clv_pct = (taken_odds / closing_fair_odds - 1.0) * 100.0
        return {
            "available": True,
            "taken_odds": round(taken_odds, 3),
            "closing_fair_odds": round(closing_fair_odds, 3),
            "clv_pct": round(clv_pct, 2),
            "beat_closing_line": clv_pct > 0,
        }


# ---------------------------------------------------------------------------
# 8. Unified Parallel Aggressive Match Intelligence Collector
# ---------------------------------------------------------------------------

@dataclass
class AggressiveMatchBundle:
    home_team: str
    away_team: str
    league_slug: str
    venue_split_home: Optional[VenueSplitForm] = None
    venue_split_away: Optional[VenueSplitForm] = None
    league_avg_home: float = 1.45
    league_avg_away: float = 1.15
    xg_home: Dict[str, Any] = field(default_factory=dict)
    xg_away: Dict[str, Any] = field(default_factory=dict)
    shots_home: Dict[str, Any] = field(default_factory=dict)
    shots_away: Dict[str, Any] = field(default_factory=dict)
    elo_home: Optional[float] = None
    elo_away: Optional[float] = None
    h2h_matches: List[Dict[str, Any]] = field(default_factory=list)
    h2h_summary: Dict[str, Any] = field(default_factory=dict)
    news_home: Dict[str, Any] = field(default_factory=dict)
    news_away: Dict[str, Any] = field(default_factory=dict)
    weather: Dict[str, Any] = field(default_factory=dict)
    wiki_home: Optional[Dict[str, Any]] = None
    wiki_away: Optional[Dict[str, Any]] = None
    match_summary: Dict[str, Any] = field(default_factory=dict)
    line_movement: Dict[str, Any] = field(default_factory=dict)
    referee_profile: Dict[str, Any] = field(default_factory=dict)
    multi_book_odds: Dict[str, Any] = field(default_factory=dict)
    extra_sources: Dict[str, Any] = field(default_factory=dict)
    source_telemetry: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_latency_ms: float = 0.0


class AggressiveMatchIntelCollector:
    """Runs an aggressive 12-worker parallel scrape across ESPN, Understat,
    football-data.co.uk, ClubELO, Wikipedia, Open-Meteo, and RSS feeds."""

    _LEAGUE_TO_FDUK = {v[1]: k for k, v in FOOTBALL_DATA_UK_DIVISIONS.items()}

    def __init__(self):
        self.espn_scanner = ESPNGlobalScanner()
        self.espn = ESPNScraperClient()
        self.fduk = FootballDataUKScraper()
        self.understat = UnderstatDeepScraper()
        self.weather = OpenMeteoWeatherClient()
        self.news = AggressiveNewsScraper()
        self.elo = EloRatingScraper()
        self.wiki = WikipediaTeamScraper()
        self.h2h = HeadToHeadFetcher()
        self.sofascore = SofascoreScraper()
        self.fotmob = FotMobScraper()
        self.line_tracker = OddsLineMovementEngine()
        self.odds_aggregator = MultiBookmakerOddsAggregator()

    def collect(
        self,
        home_team: str,
        away_team: str,
        league_slug: str = "eng.1",
        espn_event_id: str = "",
        venue_hint: str = "",
    ) -> AggressiveMatchBundle:
        try:
            from .performance import GAME_ANALYSIS_CACHE
        except ImportError:
            from performance import GAME_ANALYSIS_CACHE
        cache_key = (
            f"aggressive:{home_team.lower().strip()}|{away_team.lower().strip()}|"
            f"{league_slug}|{espn_event_id}|{venue_hint}"
        )
        cached = GAME_ANALYSIS_CACHE.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.time()
        bundle = AggressiveMatchBundle(
            home_team=home_team,
            away_team=away_team,
            league_slug=league_slug,
        )
        telemetry: Dict[str, Dict[str, Any]] = {}

        def _timed(name: str, fn, *args, **kwargs):
            s = time.time()
            try:
                res = fn(*args, **kwargs)
                telemetry[name] = {"ok": bool(res), "latency_ms": round((time.time() - s) * 1000, 1)}
                return res
            except Exception as exc:
                telemetry[name] = {"ok": False, "latency_ms": round((time.time() - s) * 1000, 1), "error": str(exc)[:80]}
                return None

        # Step A: Resolve ESPN IDs first (fast cached lookup)
        h_res = _timed("espn_search_home", self.espn.search_team, home_team) or []
        a_res = _timed("espn_search_away", self.espn.search_team, away_team) or []
        h_id = h_res[0]["id"] if h_res else ""
        a_id = a_res[0]["id"] if a_res else ""
        resolved_slug = (h_res[0].get("league") if h_res else None) or (a_res[0].get("league") if a_res else None) or league_slug
        bundle.league_slug = resolved_slug
        fduk_div = self._LEAGUE_TO_FDUK.get(resolved_slug, "E0")

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs: Dict[str, concurrent.futures.Future] = {}
            if h_id:
                futs["split_home"] = ex.submit(_timed, "espn_form_home", self.espn_scanner.fetch_venue_split_form, h_id, resolved_slug)
            if a_id:
                futs["split_away"] = ex.submit(_timed, "espn_form_away", self.espn_scanner.fetch_venue_split_form, a_id, resolved_slug)
            futs["league_avg"] = ex.submit(_timed, "espn_league_avg", self.espn.fetch_league_averages, resolved_slug)
            futs["xg_home"] = ex.submit(_timed, "understat_home", self.understat.get_team_xg_profile, home_team)
            futs["xg_away"] = ex.submit(_timed, "understat_away", self.understat.get_team_xg_profile, away_team)
            futs["shots_home"] = ex.submit(_timed, "fduk_shots_home", self.fduk.get_team_shot_metrics, home_team, fduk_div)
            futs["shots_away"] = ex.submit(_timed, "fduk_shots_away", self.fduk.get_team_shot_metrics, away_team, fduk_div)
            futs["elo_home"] = ex.submit(_timed, "clubelo_home", self.elo.get_club_elo, home_team)
            futs["elo_away"] = ex.submit(_timed, "clubelo_away", self.elo.get_club_elo, away_team)
            futs["wiki_home"] = ex.submit(_timed, "wiki_home", self.wiki.get_team_info, home_team)
            futs["wiki_away"] = ex.submit(_timed, "wiki_away", self.wiki.get_team_info, away_team)
            futs["headlines"] = ex.submit(_timed, "rss_headlines", self.news.fetch_all_headlines)
            if h_id and a_id:
                futs["h2h"] = ex.submit(_timed, "espn_h2h", self.h2h.get_h2h, h_id, a_id, resolved_slug)
                futs["h2h_sum"] = ex.submit(_timed, "espn_h2h_summary", self.h2h.h2h_summary, h_id, a_id, home_team, away_team, resolved_slug)
            if espn_event_id:
                futs["summary"] = ex.submit(_timed, "espn_summary", self.espn_scanner.fetch_match_summary, espn_event_id, resolved_slug)
            futs["sofascore"] = ex.submit(_timed, "sofascore_intel", self.sofascore.get_match_odds_and_intel, home_team, away_team)
            futs["fotmob"] = ex.submit(_timed, "fotmob_intel", self.fotmob.get_match_intel, home_team, away_team)

            def _get(k: str, default: Any = None):
                fut = futs.get(k)
                if not fut:
                    return default
                try:
                    val = fut.result(timeout=15)
                    return default if val is None else val
                except Exception:
                    return default

            bundle.venue_split_home = _get("split_home")
            bundle.venue_split_away = _get("split_away")
            la = _get("league_avg")
            if isinstance(la, tuple) and len(la) == 2:
                bundle.league_avg_home, bundle.league_avg_away = la
            bundle.xg_home = _get("xg_home", {"available": False})
            bundle.xg_away = _get("xg_away", {"available": False})
            bundle.shots_home = _get("shots_home", {"available": False})
            bundle.shots_away = _get("shots_away", {"available": False})
            bundle.elo_home = _get("elo_home")
            bundle.elo_away = _get("elo_away")
            bundle.wiki_home = _get("wiki_home")
            bundle.wiki_away = _get("wiki_away")
            bundle.h2h_matches = _get("h2h", [])
            bundle.h2h_summary = _get("h2h_sum", {})
            bundle.match_summary = _get("summary", {})
            headlines = _get("headlines", [])
            sofa_res = _get("sofascore", {"available": False})
            fotmob_res = _get("fotmob", {"available": False})

        bundle.extra_sources = {"sofascore": sofa_res, "fotmob": fotmob_res}
        bundle.multi_book_odds = _timed(
            "multi_book_odds",
            self.odds_aggregator.aggregate,
            home_team,
            away_team,
            resolved_slug,
            sofa_res=sofa_res,
        ) or {"available": False}
        for q in bundle.multi_book_odds.get("quotes", []):
            self.line_tracker.record_snapshot(
                home_team, away_team, q["home"], q["draw"], q["away"], bookmaker=q.get("site", "Unknown")
            )
        bundle.line_movement = self.line_tracker.get_movement(home_team, away_team)

        ref_name = (bundle.match_summary or {}).get("referee")
        if ref_name:
            bundle.referee_profile = _timed("fduk_referee", self.fduk.get_referee_profile, ref_name, fduk_div) or {"available": False}

        bundle.news_home = self.news.analyze_team(home_team, headlines)
        bundle.news_away = self.news.analyze_team(away_team, headlines)

        loc = venue_hint or (bundle.match_summary or {}).get("venue") or (bundle.wiki_home or {}).get("stadium") or ""
        if loc:
            bundle.weather = _timed("open_meteo_weather", self.weather.get_pitch_weather, loc) or {"available": False}

        bundle.source_telemetry = telemetry
        bundle.total_latency_ms = round((time.time() - t0) * 1000, 1)
        GAME_ANALYSIS_CACHE.cache(cache_key, bundle, ttl=90.0)
        return bundle

    def batch_collect(
        self,
        matches: List[Dict[str, Any]],
        max_workers: int = 4,
    ) -> List[AggressiveMatchBundle]:
        """Collect AggressiveMatchBundle for multiple matches concurrently."""
        if not matches:
            return []
        bundles: List[AggressiveMatchBundle] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(matches)))) as ex:
            futs = [
                ex.submit(
                    self.collect,
                    m["home_team"],
                    m["away_team"],
                    m.get("league_slug", "eng.1"),
                    m.get("espn_event_id", ""),
                    m.get("venue", ""),
                )
                for m in matches
                if m.get("home_team") and m.get("away_team")
            ]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    bundles.append(fut.result(timeout=35))
                except Exception as exc:
                    _logger.warning("batch_collect match failed: %s", exc)
        return bundles
