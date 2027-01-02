"""Automatic exact-source ingestion for half-time, goals, corners, and cards."""
from __future__ import annotations

import concurrent.futures
import os
import threading
from collections import Counter
from typing import Any
from urllib.parse import urlencode

from dotenv import load_dotenv

load_dotenv()

try:
    import requests
except ImportError:
    requests = None


BASE_URL = os.environ.get("API_FOOTBALL_BASE_URL", "https://v3.football.api-sports.io")


class ExactSourceIngestionError(RuntimeError):
    pass


class APIFootballExactSourceClient:
    """API-Football v3 exact event/statistics ingestion."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = api_key or os.environ.get("API_FOOTBALL_KEY", "")
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self._lock = threading.Lock()

    def available(self) -> bool:
        return bool(self.api_key and requests is not None)

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            raise ExactSourceIngestionError(
                "API_FOOTBALL_KEY is required and requests must be installed."
            )
        url = f"{self.base_url}{path}?{urlencode(params)}"
        response = requests.get(
            url,
            headers={
                "x-apisports-key": self.api_key,
                "Accept": "application/json",
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        errors = data.get("errors") or {}
        if errors:
            raise ExactSourceIngestionError(f"API-Football errors: {errors}")
        return data

    def resolve_team_id(self, team_name: str) -> int:
        data = self._get("/teams", {"search": team_name})
        target = team_name.strip().lower()
        for team in data.get("response", []):
            team_data = team.get("team") or {}
            names = [
                str(team_data.get("name", "")).lower(),
                str(team_data.get("code", "")).lower(),
            ]
            if target in names or target in str(team_data.get("name", "")).lower():
                return int(team_data["id"])
        raise ExactSourceIngestionError(f"Could not resolve API-Football team: {team_name}")

    def historical_fixtures(self, team_id: int, season: int, last: int) -> list[dict[str, Any]]:
        data = self._get("/fixtures", {
            "team": team_id,
            "season": season,
            "last": max(1, min(last, 20)),
            "status": "FT",
        })
        return data.get("response", [])

    def fixture_events(self, fixture_id: int) -> list[dict[str, Any]]:
        data = self._get("/fixtures/events", {"fixture": fixture_id})
        return data.get("response", [])

    def fixture_statistics(self, fixture_id: int) -> list[dict[str, Any]]:
        data = self._get("/fixtures/statistics", {"fixture": fixture_id})
        return data.get("response", [])


def _outcome(home_goals: int, away_goals: int) -> str:
    return "1" if home_goals > away_goals else ("2" if away_goals > home_goals else "X")


def _event_team(event: dict[str, Any]) -> str:
    team = event.get("team") or {}
    return str(team.get("id", ""))


def _stat_value(stats: list[dict[str, Any]], name: str) -> int | None:
    for item in stats:
        if str(item.get("type", "")).lower() == name.lower():
            value = item.get("value")
            if value is None:
                continue
            try:
                return int(float(value))
            except (TypeError, ValueError):
                continue
    return None


def _empirical_probabilities(counts: Counter[str]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def _threshold_probabilities(values: list[int], prefix: str = "") -> dict[str, float]:
    result = {}
    total = len(values)
    if total <= 0:
        return result
    for threshold in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5):
        under_count = sum(1 for value in values if value <= int(threshold - 0.5))
        result[f"{prefix}O{str(threshold).replace('.', '_')}"] = 1 - under_count / total
        result[f"{prefix}U{str(threshold).replace('.', '_')}"] = under_count / total
    return result


def _build_half_probabilities(fixtures: list[dict[str, Any]]) -> dict[str, float]:
    htft = Counter()
    first_half_counts = {threshold: Counter() for threshold in (0.5, 1.5, 2.5, 3.5)}
    second_half_counts = {threshold: Counter() for threshold in (0.5, 1.5, 2.5, 3.5)}
    first_btts = Counter()
    second_btts = Counter()
    first_more_count = 0
    second_more_count = 0
    total_half_comparison = 0
    for fixture in fixtures:
        score = fixture.get("score") or {}
        halftime = (score.get("halftime") or {})
        fulltime = (score.get("fulltime") or {})
        ht_h = halftime.get("home")
        ht_a = halftime.get("away")
        ft_h = fulltime.get("home")
        ft_a = fulltime.get("away")
        if None in (ht_h, ht_a, ft_h, ft_a):
            continue
        ht_h, ht_a, ft_h, ft_a = int(ht_h), int(ht_a), int(ft_h), int(ft_a)
        htft[f"{_outcome(ht_h, ht_a)}_{_outcome(ft_h, ft_a)}"] += 1
        first_goals = ht_h + ht_a
        second_goals = (ft_h - ht_h) + (ft_a - ht_a)
        for threshold in (0.5, 1.5, 2.5, 3.5):
            first_half_counts[threshold][f"1H_O{str(threshold).replace('.', '_')}"] += first_goals >= int(threshold + 0.5)
            first_half_counts[threshold][f"1H_U{str(threshold).replace('.', '_')}"] += first_goals <= int(threshold - 0.5)
            second_half_counts[threshold][f"2H_O{str(threshold).replace('.', '_')}"] += second_goals >= int(threshold + 0.5)
            second_half_counts[threshold][f"2H_U{str(threshold).replace('.', '_')}"] += second_goals <= int(threshold - 0.5)
        first_btts[f"1H_BTTS_Y"] += ht_h >= 1 and ht_a >= 1
        first_btts[f"1H_BTTS_N"] += ht_h == 0 or ht_a == 0
        second_btts[f"2H_BTTS_Y"] += (ft_h - ht_h) >= 1 and (ft_a - ht_a) >= 1
        second_btts[f"2H_BTTS_N"] += (ft_h - ht_h) == 0 or (ft_a - ht_a) == 0
        total_half_comparison += 1
        first_more_count += first_goals > second_goals
        second_more_count += second_goals > first_goals
    probabilities = {}
    for key, value in _empirical_probabilities(htft).items():
        probabilities[f"HTFT_{key}"] = value
    for threshold in (0.5, 1.5, 2.5, 3.5):
        probabilities.update(_empirical_probabilities(first_half_counts[threshold]))
        probabilities.update(_empirical_probabilities(second_half_counts[threshold]))
    probabilities.update(_empirical_probabilities(first_btts))
    probabilities.update(_empirical_probabilities(second_btts))
    if total_half_comparison:
        probabilities["MOST_GOALS_1H"] = first_more_count / total_half_comparison
        probabilities["HIGHEST_HALF_1H"] = first_more_count / total_half_comparison
        probabilities["MOST_GOALS_2H"] = second_more_count / total_half_comparison
        probabilities["HIGHEST_HALF_2H"] = second_more_count / total_half_comparison
    return probabilities


def _build_goal_sequence_probabilities(events_by_fixture: list[list[dict[str, Any]]],
                                       home_team_id: int, away_team_id: int) -> dict[str, float]:
    first = Counter()
    last = Counter()
    for events in events_by_fixture:
        goals = [event for event in events
                 if str((event.get("type") or "").lower()) == "goal"
                 and str((event.get("detail") or "").lower()) in ("normal goal", "penalty")]
        if not goals:
            continue
        goals.sort(key=lambda event: (event.get("time") or {}).get("elapsed") or 999)
        first_team = _event_team(goals[0])
        last_team = _event_team(goals[-1])
        if first_team == str(home_team_id):
            first["HOME_FIRST"] += 1
        elif first_team == str(away_team_id):
            first["AWAY_FIRST"] += 1
        if last_team == str(home_team_id):
            last["HOME_LAST"] += 1
        elif last_team == str(away_team_id):
            last["AWAY_LAST"] += 1
    result = _empirical_probabilities(first)
    result.update(_empirical_probabilities(last))
    return result


def _build_corner_card_probabilities(statistics_by_fixture: list[list[dict[str, Any]]],
                                     home_team_id: int, away_team_id: int) -> tuple[dict[str, float], dict[str, float]]:
    home_corners = []
    away_corners = []
    home_cards = []
    away_cards = []
    home_red = []
    away_red = []
    corner_home_most = 0
    corner_away_most = 0
    card_home_most = 0
    card_away_most = 0
    corner_comparison_total = 0
    card_comparison_total = 0
    red_yes = Counter()
    for teams in statistics_by_fixture:
        by_id = {}
        for team_stats in teams:
            team_id = str((team_stats.get("team") or {}).get("id", ""))
            by_id[team_id] = team_stats.get("statistics") or []
        home_stats = by_id.get(str(home_team_id))
        away_stats = by_id.get(str(away_team_id))
        if home_stats:
            value = _stat_value(home_stats, "Corner Kicks")
            if value is not None:
                home_corners.append(value)
            home_cards.append((_stat_value(home_stats, "Yellow Cards") or 0) +
                              (_stat_value(home_stats, "Red Cards") or 0))
            home_red.append(_stat_value(home_stats, "Red Cards") or 0)
        if away_stats:
            value = _stat_value(away_stats, "Corner Kicks")
            if value is not None:
                away_corners.append(value)
            away_cards.append((_stat_value(away_stats, "Yellow Cards") or 0) +
                              (_stat_value(away_stats, "Red Cards") or 0))
            away_red.append(_stat_value(away_stats, "Red Cards") or 0)
    total_corners = [h + a for h in home_corners for a in away_corners]
    total_cards = [h + a for h in home_cards for a in away_cards]
    for h in home_corners:
        for a in away_corners:
            corner_comparison_total += 1
            corner_home_most += h > a
            corner_away_most += a > h
    for h in home_cards:
        for a in away_cards:
            card_comparison_total += 1
            card_home_most += h > a
            card_away_most += a > h
    for h in home_red:
        for a in away_red:
            red_yes["RED_Y"] += h + a > 0
            red_yes["RED_N"] += h + a == 0
    corners = _threshold_probabilities(total_corners, "CORNERS_")
    if corner_comparison_total:
        corners["CORNERS_HOME_MOST"] = corner_home_most / corner_comparison_total
        corners["CORNERS_AWAY_MOST"] = corner_away_most / corner_comparison_total
    cards = _threshold_probabilities(total_cards, "CARDS_")
    if card_comparison_total:
        cards["CARDS_HOME_MOST"] = card_home_most / card_comparison_total
        cards["CARDS_AWAY_MOST"] = card_away_most / card_comparison_total
    cards.update(_empirical_probabilities(red_yes))
    return corners, cards


def ingest_exact_sources(home_team: str, away_team: str, season: int,
                         last: int = 10, api_key: str | None = None) -> dict[str, Any]:
    client = APIFootballExactSourceClient(api_key=api_key)
    home_id = client.resolve_team_id(home_team)
    away_id = client.resolve_team_id(away_team)
    fixtures = client.historical_fixtures(home_id, season, last)
    away_fixtures = client.historical_fixtures(away_id, season, last)
    fixture_map = {}
    for fixture in fixtures + away_fixtures:
        fixture_id = (fixture.get("fixture") or {}).get("id")
        if fixture_id:
            fixture_map[int(fixture_id)] = fixture
    all_fixtures = list(fixture_map.values())
    fixture_ids = list(fixture_map)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        events = list(executor.map(client.fixture_events, fixture_ids))
        statistics = list(executor.map(client.fixture_statistics, fixture_ids))
    half_probabilities = _build_half_probabilities(all_fixtures)
    goal_probabilities = _build_goal_sequence_probabilities(events, home_id, away_id)
    corner_probabilities, card_probabilities = _build_corner_card_probabilities(
        statistics, home_id, away_id
    )
    provenance = f"api-football-v3:{season}:last-{last}:fixtures-{len(all_fixtures)}"
    return {
        "status": "success",
        "source": "api-football-v3",
        "source_provenance": provenance,
        "home_team": home_team,
        "away_team": away_team,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "fixtures_ingested": len(all_fixtures),
        "exact_source_data": {
            "exact_half_data": {
                "source_provenance": provenance,
                "probabilities": half_probabilities,
            },
            "exact_goal_sequence": {
                "source_provenance": provenance,
                "probabilities": goal_probabilities,
            },
            "exact_corners": {
                "source_provenance": provenance,
                "probabilities": corner_probabilities,
            },
            "exact_cards": {
                "source_provenance": provenance,
                "probabilities": card_probabilities,
            },
        },
    }
