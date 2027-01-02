"""No-key public exact-source ingestion via Sofascore, ESPN, FotMob, and public HTML."""
from __future__ import annotations

import concurrent.futures
import os
import threading
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

try:
    import requests
except ImportError:
    requests = None

try:
    from .public_force import collect_public_url
except ImportError:
    from public_force import collect_public_url


SOFASCORE_BASE = "https://api.sofascore.com/api/v1"
FOTMOB_BASE = "https://www.fotmob.com/api"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
USER_AGENT = "PredictBetPublicExact/1.0 (+public-event-research)"


class PublicExactSourceError(RuntimeError):
    pass


def _get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    if requests is None:
        raise PublicExactSourceError("requests unavailable")
    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": USER_AGENT, "Referer": "https://www.sofascore.com/"},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise PublicExactSourceError("Public source returned non-object JSON")
    return data


def _normalize(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _resolve_sofascore_team(team_name: str) -> int:
    data = _get_json(f"{SOFASCORE_BASE}/search/all", {"q": team_name})
    target = _normalize(team_name)
    for item in data.get("results", []):
        entity = item.get("entity") or {}
        if item.get("type") == "team" or entity.get("type") == "team":
            name = _normalize(str(entity.get("name", "")))
            if target in name or name in target:
                return int(entity["id"])
    raise PublicExactSourceError(f"Sofascore could not resolve team: {team_name}")


def _sofascore_team_events(team_id: int, pages: int = 10) -> list[dict[str, Any]]:
    events = []
    for page in range(max(1, pages)):
        data = _get_json(f"{SOFASCORE_BASE}/team/{team_id}/events/last/{page}")
        events.extend(data.get("events", []))
    return events


def _sofascore_event_exact(event_id: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    event = _get_json(f"{SOFASCORE_BASE}/event/{event_id}")
    incidents = _get_json(f"{SOFASCORE_BASE}/event/{event_id}/incidents").get("incidents", [])
    statistics = _get_json(f"{SOFASCORE_BASE}/event/{event_id}/statistics").get("statistics", [])
    return event, incidents, statistics


def _stat_value(statistics: list[dict[str, Any]], name: str) -> int | None:
    for group in statistics:
        for item in group.get("statisticsItems", []) or group.get("items", []):
            if str(item.get("name", "")).lower() == name.lower():
                value = item.get("homeValue", item.get("value"))
                if value is None:
                    continue
                try:
                    return int(float(value))
                except (TypeError, ValueError):
                    continue
    return None


def _thresholds(values: list[int], prefix: str) -> dict[str, float]:
    total = len(values)
    result = {}
    if total <= 0:
        return result
    for threshold in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5):
        under = sum(1 for value in values if value <= int(threshold - 0.5)) / total
        result[f"{prefix}O{str(threshold).replace('.', '_')}"] = 1 - under
        result[f"{prefix}U{str(threshold).replace('.', '_')}"] = under
    return result


def _empirical(counter: Counter[str]) -> dict[str, float]:
    total = sum(counter.values())
    return {key: value / total for key, value in counter.items()} if total else {}


def _outcome(home: int, away: int) -> str:
    return "1" if home > away else ("2" if away > home else "X")


def _build_sofascore_exact(events: list[dict[str, Any]],
                           exact_by_event: dict[int, tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]],
                           home_team_id: int, away_team_id: int) -> dict[str, Any]:
    htft = Counter()
    first_goals = Counter()
    second_goals = Counter()
    first_btts = Counter()
    second_btts = Counter()
    first_more = 0
    second_more = 0
    half_total = 0
    goal_first = Counter()
    goal_last = Counter()
    corner_values = []
    card_values = []
    corner_home_most = 0
    corner_away_most = 0
    card_home_most = 0
    card_away_most = 0
    corner_total = 0
    card_total = 0
    red = Counter()

    for event in events:
        event_id = int(event.get("id", 0))
        if event_id not in exact_by_event:
            continue
        full, incidents, statistics = exact_by_event[event_id]
        home_score = (full.get("event") or {}).get("homeScore") or event.get("homeScore") or {}
        away_score = (full.get("event") or {}).get("awayScore") or event.get("awayScore") or {}
        ft_h = home_score.get("current")
        ft_a = away_score.get("current")
        ht_h = home_score.get("period1")
        ht_a = away_score.get("period1")
        if None in (ft_h, ft_a, ht_h, ht_a):
            continue
        ft_h, ft_a, ht_h, ht_a = int(ft_h), int(ft_a), int(ht_h), int(ht_a)
        htft[f"{_outcome(ht_h, ht_a)}_{_outcome(ft_h, ft_a)}"] += 1
        first_total = ht_h + ht_a
        second_total = (ft_h - ht_h) + (ft_a - ht_a)
        for threshold in (0.5, 1.5, 2.5, 3.5):
            first_goals[f"1H_O{str(threshold).replace('.', '_')}"] += first_total >= int(threshold + 0.5)
            first_goals[f"1H_U{str(threshold).replace('.', '_')}"] += first_total <= int(threshold - 0.5)
            second_goals[f"2H_O{str(threshold).replace('.', '_')}"] += second_total >= int(threshold + 0.5)
            second_goals[f"2H_U{str(threshold).replace('.', '_')}"] += second_total <= int(threshold - 0.5)
        first_btts["1H_BTTS_Y"] += ht_h >= 1 and ht_a >= 1
        first_btts["1H_BTTS_N"] += ht_h == 0 or ht_a == 0
        second_btts["2H_BTTS_Y"] += (ft_h - ht_h) >= 1 and (ft_a - ht_a) >= 1
        second_btts["2H_BTTS_N"] += (ft_h - ht_h) == 0 or (ft_a - ht_a) == 0
        half_total += 1
        first_more += first_total > second_total
        second_more += second_total > first_total

        goals = [i for i in incidents if str(i.get("incidentType", "")).lower() == "goal"]
        goals.sort(key=lambda i: i.get("time", 999))
        if goals:
            first_team = str(
                (goals[0].get("team") or {}).get("id")
                or (goals[0].get("player") or {}).get("team", {}).get("id", "")
            )
            last_team = str(
                (goals[-1].get("team") or {}).get("id")
                or (goals[-1].get("player") or {}).get("team", {}).get("id", "")
            )
            if first_team == str(home_team_id):
                goal_first["HOME_FIRST"] += 1
            elif first_team == str(away_team_id):
                goal_first["AWAY_FIRST"] += 1
            if last_team == str(home_team_id):
                goal_last["HOME_LAST"] += 1
            elif last_team == str(away_team_id):
                goal_last["AWAY_LAST"] += 1

        home_stats = []
        away_stats = []
        for group in statistics:
            items = group.get("statisticsItems", []) or []
            for item in items:
                if item.get("home"):
                    home_stats.append({"name": item.get("name"), "value": item.get("home")})
                if item.get("away"):
                    away_stats.append({"name": item.get("name"), "value": item.get("away")})
        h_c = _stat_value([{"statisticsItems": home_stats}], "Corner Kicks")
        a_c = _stat_value([{"statisticsItems": away_stats}], "Corner Kicks")
        h_y = _stat_value([{"statisticsItems": home_stats}], "Yellow Cards") or 0
        a_y = _stat_value([{"statisticsItems": away_stats}], "Yellow Cards") or 0
        h_r = _stat_value([{"statisticsItems": home_stats}], "Red Cards") or 0
        a_r = _stat_value([{"statisticsItems": away_stats}], "Red Cards") or 0
        if h_c is not None and a_c is not None:
            corner_values.append(h_c + a_c)
            corner_total += 1
            corner_home_most += h_c > a_c
            corner_away_most += a_c > h_c
        card_values.append(h_y + h_r + a_y + a_r)
        card_total += 1
        card_home_most += h_y + h_r > a_y + a_r
        card_away_most += a_y + a_r > h_y + h_r
        red["RED_Y"] += h_r + a_r > 0
        red["RED_N"] += h_r + a_r == 0

    probabilities = {}
    probabilities.update({f"HTFT_{key}": value for key, value in _empirical(htft).items()})
    probabilities.update(_empirical(first_goals))
    probabilities.update(_empirical(second_goals))
    probabilities.update(_empirical(first_btts))
    probabilities.update(_empirical(second_btts))
    probabilities.update(_empirical(goal_first))
    probabilities.update(_empirical(goal_last))
    probabilities.update(_thresholds(corner_values, "CORNERS_"))
    probabilities.update(_thresholds(card_values, "CARDS_"))
    probabilities.update(_empirical(red))
    if half_total:
        probabilities["MOST_GOALS_1H"] = first_more / half_total
        probabilities["HIGHEST_HALF_1H"] = first_more / half_total
        probabilities["MOST_GOALS_2H"] = second_more / half_total
        probabilities["HIGHEST_HALF_2H"] = second_more / half_total
    if corner_total:
        probabilities["CORNERS_HOME_MOST"] = corner_home_most / corner_total
        probabilities["CORNERS_AWAY_MOST"] = corner_away_most / corner_total
    if card_total:
        probabilities["CARDS_HOME_MOST"] = card_home_most / card_total
        probabilities["CARDS_AWAY_MOST"] = card_away_most / card_total
    return probabilities


def ingest_sofascore_public(home_team: str, away_team: str, season: int,
                            last_pages: int = 10) -> dict[str, Any]:
    home_id = _resolve_sofascore_team(home_team)
    away_id = _resolve_sofascore_team(away_team)
    events = _sofascore_team_events(home_id, last_pages) + _sofascore_team_events(away_id, last_pages)
    event_map = {int(e["id"]): e for e in events if e.get("id")}
    season_start = datetime(season, 8, 1, tzinfo=timezone.utc).timestamp()
    season_end = datetime(season + 1, 7, 31, tzinfo=timezone.utc).timestamp()
    selected = [
        event for event in event_map.values()
        if season_start <= int(event.get("startTimestamp", 0)) <= season_end
        and str((event.get("status") or {}).get("type", "")).lower() == "finished"
    ]
    ids = [int(e["id"]) for e in selected]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        exact = list(executor.map(_sofascore_event_exact, ids))
    exact_by_event = {event_id: value for event_id, value in zip(ids, exact)}
    probabilities = _build_sofascore_exact(selected, exact_by_event, home_id, away_id)
    provenance = f"sofascore-public-json:{season}:events-{len(selected)}"
    return {
        "status": "success",
        "source": "sofascore-public-json",
        "source_provenance": provenance,
        "fixtures_ingested": len(selected),
        "exact_source_data": {
            "exact_half_data": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_goal_sequence": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_corners": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_cards": {"source_provenance": provenance, "probabilities": probabilities},
        },
    }


def ingest_fotmob_public(match_ids: list[int]) -> dict[str, Any]:
    if not match_ids:
        raise PublicExactSourceError("FotMob exact fallback requires match_ids")
    goal_first = Counter()
    goal_last = Counter()
    home_team_id = ""
    away_team_id = ""
    corner_values = []
    card_values = []
    red = Counter()
    for match_id in match_ids:
        data = _get_json(f"{FOTMOB_BASE}/matchDetails", {"matchId": match_id})
        header = data.get("header") or {}
        teams = header.get("teams") or []
        if len(teams) >= 2 and not home_team_id:
            home_team_id = str(teams[0].get("id", ""))
            away_team_id = str(teams[1].get("id", ""))
        events = (((data.get("content") or {}).get("matchFacts") or {}).get("events") or {}).get("events", [])
        goals = [event for event in events if str(event.get("type", "")).lower() == "goal"]
        goals.sort(key=lambda event: event.get("eventTime", 999))
        if goals:
            first_team = str(goals[0].get("eventTeamId", ""))
            last_team = str(goals[-1].get("eventTeamId", ""))
            if first_team == home_team_id:
                goal_first["HOME_FIRST"] += 1
            elif first_team == away_team_id:
                goal_first["AWAY_FIRST"] += 1
            if last_team == home_team_id:
                goal_last["HOME_LAST"] += 1
            elif last_team == away_team_id:
                goal_last["AWAY_LAST"] += 1
        stats = (((data.get("content") or {}).get("stats") or {}).get("Analysis") or {}).get("stats", [])
        for stat in stats:
            name = str(stat.get("title", "")).lower()
            if "corner" in name and isinstance(stat.get("stats"), list):
                values = [item.get("value") for item in stat["stats"] if item.get("value") is not None]
                if len(values) >= 2:
                    corner_values.append(int(float(values[0])) + int(float(values[1])))
            if "card" in name and isinstance(stat.get("stats"), list):
                values = [item.get("value") for item in stat["stats"] if item.get("value") is not None]
                if len(values) >= 2:
                    card_values.append(int(float(values[0])) + int(float(values[1])))
    probabilities = _empirical(goal_first)
    probabilities.update(_empirical(goal_last))
    probabilities.update(_thresholds(corner_values, "CORNERS_"))
    probabilities.update(_thresholds(card_values, "CARDS_"))
    if not probabilities:
        raise PublicExactSourceError("FotMob public JSON had no exact event/statistics records")
    provenance = f"fotmob-public-json:matchIds-{','.join(map(str, match_ids))}"
    return {
        "status": "success",
        "source": "fotmob-public-json",
        "source_provenance": provenance,
        "fixtures_ingested": len(match_ids),
        "exact_source_data": {
            "exact_goal_sequence": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_corners": {"source_provenance": provenance, "probabilities": probabilities},
        },
    }


def ingest_public_exact_sources(home_team: str, away_team: str, season: int,
                                last_pages: int = 10, match_ids: list[int] | None = None,
                                urls: list[str] | None = None) -> dict[str, Any]:
    """Source chain: Sofascore -> FotMob -> ESPN/public HTML unavailable."""
    errors = []
    try:
        return ingest_sofascore_public(home_team, away_team, season, last_pages)
    except Exception as exc:
        errors.append(f"sofascore:{exc}")
    try:
        if match_ids:
            return ingest_fotmob_public(match_ids)
    except Exception as exc:
        errors.append(f"fotmob:{exc}")
    try:
        return ingest_espn_public(home_team, away_team, season)
    except Exception as exc:
        errors.append(f"espn:{exc}")
    html_results = []
    for url in urls or []:
        html_results.append(collect_public_url(url))
    return {
        "status": "unavailable",
        "source": "no-key-public-chain",
        "source_provenance": "none",
        "errors": errors,
        "public_html_results": html_results,
        "reason": "No exact no-key source produced exact event/statistics data.",
    }


def _retry(fn, attempts: int = 3):
    last_error = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.35 * (attempt + 1))
    raise last_error or PublicExactSourceError("Retry exhausted")


def _merge_exact_sources(results: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {"exact_half_data": {}, "exact_goal_sequence": {},
              "exact_corners": {}, "exact_cards": {}}
    for result in results:
        source_data = result.get("exact_source_data", {})
        for source in merged:
            record = source_data.get(source)
            if not isinstance(record, dict):
                continue
            merged[source].setdefault("source_provenance", record.get("source_provenance", ""))
            merged[source].setdefault("probabilities", {})
            merged[source]["probabilities"].update(record.get("probabilities", {}))
    return merged


def _url_source(url: str) -> str:
    lowered = url.lower()
    if "sofascore.com" in lowered:
        return "sofascore"
    if "fotmob.com" in lowered:
        return "fotmob"
    if "espn.com" in lowered:
        return "espn"
    return "generic"


def _url_id(url: str, patterns: list[str]) -> str:
    for pattern in patterns:
        match = re.search(pattern, url, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return ""


def _extract_url_exact(url: str) -> dict[str, Any]:
    source = _url_source(url)
    if source == "sofascore":
        event_id = _url_id(url, [r"/event/(\d+)", r"/(\d+)(?:[/?#]|$)"])
        if not event_id:
            raise PublicExactSourceError("Sofascore URL has no event ID")
        full, incidents, statistics = _sofascore_event_exact(int(event_id))
        event = full.get("event") or {}
        home_id = str((event.get("homeTeam") or {}).get("id", ""))
        away_id = str((event.get("awayTeam") or {}).get("id", ""))
        event_record = {
            "id": int(event_id),
            "homeScore": event.get("homeScore", {}),
            "awayScore": event.get("awayScore", {}),
        }
        probabilities = _build_sofascore_exact(
            [event_record],
            {int(event_id): (full, incidents, statistics)},
            int(home_id or 0),
            int(away_id or 0),
        )
        provenance = f"sofascore-public-url:event-{event_id}"
        return {
            "status": "success",
            "source": "sofascore-public-url",
            "source_provenance": provenance,
            "fixtures_ingested": 1,
            "exact_source_data": {
                "exact_half_data": {"source_provenance": provenance, "probabilities": probabilities},
                "exact_goal_sequence": {"source_provenance": provenance, "probabilities": probabilities},
                "exact_corners": {"source_provenance": provenance, "probabilities": probabilities},
                "exact_cards": {"source_provenance": provenance, "probabilities": probabilities},
            },
        }
    if source == "fotmob":
        match_id = _url_id(url, [r"[?&]matchId=(\d+)", r"/matchDetails/(\d+)", r"/matches?/(\d+)"])
        if not match_id:
            raise PublicExactSourceError("FotMob URL has no match ID")
        return ingest_fotmob_public([int(match_id)])
    if source == "espn":
        event_id = _url_id(url, [r"[?&]event=(\d+)", r"/game/_/gameId/(\d+)", r"/summary.*?(\d{8,})"])
        if not event_id:
            raise PublicExactSourceError("ESPN URL has no event ID")
        raise PublicExactSourceError("ESPN URL exact summary extraction requires a source-specific summary parser")
    return {
        "status": "unavailable",
        "source": "generic-public-html",
        "source_provenance": "none",
        "reason": "Generic HTML cannot reliably provide exact half-time, goal sequence, corners, or cards.",
        "public_html": collect_public_url(url),
    }


def force_public_exact_sources(home_team: str, away_team: str, season: int,
                               last_pages: int = 10, match_ids: list[int] | None = None,
                               urls: list[str] | None = None,
                               include_json_urls: bool = True) -> dict[str, Any]:
    """Force every authorized no-key public source and retry failures."""
    successes = []
    failures = []
    attempts = [
        ("sofascore", lambda: _retry(
            lambda: ingest_sofascore_public(home_team, away_team, season, last_pages),
            attempts=3,
        )),
        ("espn", lambda: _retry(
            lambda: ingest_espn_public(home_team, away_team, season),
            attempts=3,
        )),
    ]
    if match_ids:
        attempts.append(("fotmob", lambda: _retry(
            lambda: ingest_fotmob_public(match_ids),
            attempts=3,
        )))
    for url in urls or []:
        attempts.append((f"url:{url}", lambda url=url: _retry(
            lambda: _extract_url_exact(url),
            attempts=3,
        )))
    for name, fn in attempts:
        try:
            result = fn()
            if result.get("status") == "success":
                successes.append(result)
            else:
                failures.append({"source": name, "error": result.get("reason", "unavailable")})
        except Exception as exc:
            failures.append({"source": name, "error": str(exc)[:500]})
    exact_source_data = _merge_exact_sources(successes)
    json_team_info = {"status": "disabled"}
    if include_json_urls:
        try:
            from .json_url_team_ingestion import collect_json_team_info
        except ImportError:
            from json_url_team_ingestion import collect_json_team_info
        json_team_info = collect_json_team_info(home_team, away_team)
    return {
        "status": "success" if successes else "unavailable",
        "source": "forced-no-key-public-chain",
        "source_provenance": "multiple-public-sources",
        "sources_succeeded": [result.get("source", "") for result in successes],
        "sources_failed": failures,
        "fixtures_ingested": sum(int(result.get("fixtures_ingested", 0)) for result in successes),
        "exact_source_data": exact_source_data,
        "json_team_info": json_team_info,
        "policy": "Authorized public sources only; no auth/paywall/captcha bypass.",
    }


def _resolve_espn_team(team_name: str) -> tuple[str, str]:
    data = _get_json("https://site.web.api.espn.com/apis/search/v2", {
        "query": team_name,
        "limit": 20,
        "type": "team",
    })
    target = _normalize(team_name)
    for result_type in data.get("results", []):
        for content in result_type.get("contents", []):
            if content.get("sport") != "soccer":
                continue
            name = _normalize(str(content.get("displayName", "")))
            if target in name or name in target:
                uid = str(content.get("uid", ""))
                team_id = uid.split("~t:", 1)[-1].split("~", 1)[0] if "~t:" in uid else str(content.get("id", ""))
                league_slug = str(content.get("defaultLeagueSlug", ""))
                if team_id and league_slug:
                    return team_id, league_slug
    raise PublicExactSourceError(f"ESPN could not resolve team: {team_name}")


def _espn_schedule(team_id: str, league_slug: str, season: int) -> list[dict[str, Any]]:
    data = _get_json(f"{ESPN_BASE}/{league_slug}/teams/{team_id}/schedule", {"season": season})
    return data.get("events", [])


def _espn_summary(event_id: str, league_slug: str) -> dict[str, Any]:
    return _get_json(f"{ESPN_BASE}/{league_slug}/summary", {"event": event_id})


def _espn_stat_value(statistics: list[dict[str, Any]], name: str) -> int | None:
    for item in statistics:
        if str(item.get("name", "")).lower() == name.lower():
            value = item.get("value")
            try:
                return int(float(value))
            except (TypeError, ValueError):
                continue
    return None


def _espn_score_value(score: Any) -> int:
    if isinstance(score, dict):
        score = score.get("value", score.get("displayValue", 0))
    return int(float(score or 0))


def _espn_clock_minutes(clock: Any) -> float:
    if not isinstance(clock, dict):
        return 999.0
    value = clock.get("value")
    try:
        numeric = float(value)
        if numeric > 90:
            return numeric / 60.0
        return numeric
    except (TypeError, ValueError):
        pass
    display = str(clock.get("displayValue", ""))
    digits = "".join(ch for ch in display if ch.isdigit())
    try:
        return float(digits) if digits else 999.0
    except ValueError:
        return 999.0


def ingest_espn_public(home_team: str, away_team: str, season: int) -> dict[str, Any]:
    home_id, home_league = _resolve_espn_team(home_team)
    away_id, away_league = _resolve_espn_team(away_team)
    league_slug = home_league or away_league
    events = _espn_schedule(home_id, league_slug, season) + _espn_schedule(away_id, league_slug, season)
    event_map = {str(e.get("id")): e for e in events if e.get("id")}
    selected = []
    for event in event_map.values():
        status = ((event.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
        if status.get("completed") or status.get("state") == "post":
            selected.append(event)
    summaries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        summaries = list(executor.map(
            lambda event: _espn_summary(str(event.get("id")), league_slug),
            selected,
        ))
    htft = Counter()
    first_goals = Counter()
    second_goals = Counter()
    goal_first = Counter()
    goal_last = Counter()
    corner_values = []
    card_values = []
    red = Counter()
    for event, summary in zip(selected, summaries):
        competition = ((summary.get("header") or {}).get("competitions") or [{}])[0]
        competitors = competition.get("competitors") or []
        if len(competitors) < 2:
            continue
        home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
        away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
        ft_h = _espn_score_value(home_comp.get("score", 0))
        ft_a = _espn_score_value(away_comp.get("score", 0))
        details = competition.get("details") or []
        goals = [d for d in details if str((d.get("type") or {}).get("text", "")).lower() == "goal"]
        goals.sort(key=lambda d: _espn_clock_minutes(d.get("clock")))
        ht_h = sum(1 for d in goals if _espn_clock_minutes(d.get("clock")) <= 45 and str(d.get("team", {}).get("id")) == str(home_comp.get("id")))
        ht_a = sum(1 for d in goals if _espn_clock_minutes(d.get("clock")) <= 45 and str(d.get("team", {}).get("id")) == str(away_comp.get("id")))
        if goals:
            htft[f"{_outcome(ht_h, ht_a)}_{_outcome(ft_h, ft_a)}"] += 1
            first_total = ht_h + ht_a
            second_total = (ft_h - ht_h) + (ft_a - ht_a)
            for threshold in (0.5, 1.5, 2.5, 3.5):
                first_goals[f"1H_O{str(threshold).replace('.', '_')}"] += first_total >= int(threshold + 0.5)
                first_goals[f"1H_U{str(threshold).replace('.', '_')}"] += first_total <= int(threshold - 0.5)
                second_goals[f"2H_O{str(threshold).replace('.', '_')}"] += second_total >= int(threshold + 0.5)
                second_goals[f"2H_U{str(threshold).replace('.', '_')}"] += second_total <= int(threshold - 0.5)
            first_team = str(goals[0].get("team", {}).get("id", ""))
            last_team = str(goals[-1].get("team", {}).get("id", ""))
            goal_first[first_team] += 1
            goal_last[last_team] += 1
        teams = ((summary.get("boxscore") or {}).get("teams") or [])
        h_stats = []
        a_stats = []
        for team in teams:
            team_id = str((team.get("team") or {}).get("id", ""))
            statistics = team.get("statistics") or []
            if team_id == str(home_comp.get("id")):
                h_stats = statistics
            elif team_id == str(away_comp.get("id")):
                a_stats = statistics
        h_c = _espn_stat_value(h_stats, "cornerKicks")
        a_c = _espn_stat_value(a_stats, "cornerKicks")
        h_y = _espn_stat_value(h_stats, "yellowCards") or 0
        a_y = _espn_stat_value(a_stats, "yellowCards") or 0
        h_r = _espn_stat_value(h_stats, "redCards") or 0
        a_r = _espn_stat_value(a_stats, "redCards") or 0
        if h_c is not None and a_c is not None:
            corner_values.append(h_c + a_c)
        card_values.append(h_y + h_r + a_y + a_r)
        red["RED_Y"] += h_r + a_r > 0
        red["RED_N"] += h_r + a_r == 0
    probabilities = {}
    probabilities.update({f"HTFT_{key}": value for key, value in _empirical(htft).items()})
    probabilities.update(_empirical(first_goals))
    probabilities.update(_empirical(second_goals))
    probabilities.update(_empirical(goal_first))
    probabilities.update(_empirical(goal_last))
    probabilities.update(_thresholds(corner_values, "CORNERS_"))
    probabilities.update(_thresholds(card_values, "CARDS_"))
    probabilities.update(_empirical(red))
    if not probabilities:
        raise PublicExactSourceError("ESPN public summary had no exact event/statistics records")
    provenance = f"espn-public-summary:{season}:events-{len(selected)}"
    return {
        "status": "success",
        "source": "espn-public-summary",
        "source_provenance": provenance,
        "fixtures_ingested": len(selected),
        "exact_source_data": {
            "exact_half_data": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_goal_sequence": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_corners": {"source_provenance": provenance, "probabilities": probabilities},
            "exact_cards": {"source_provenance": provenance, "probabilities": probabilities},
        },
    }
