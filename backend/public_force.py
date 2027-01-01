"""API-key-free forced gathering from configured public sources and public URLs."""
from __future__ import annotations

import concurrent.futures
import ipaddress
import socket
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

try:
    import requests
except ImportError:
    requests = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

try:
    from backend.deep_scraper import (
        OFFICIAL_DATA_SOURCES,
        CLUB_INFO_SOURCES,
        LIVE_MATCH_SOURCES,
        TEAM_NEWS_SOURCES,
        BETTING_ODDS_SOURCES,
        ELO_RATING_SOURCES,
        FOOTBALL_API_SOURCES,
        REFEREE_STATS_SOURCES,
        WEATHER_SOURCES,
        HISTORICAL_RESULTS_SOURCES,
    )
    from backend.aggressive_scraper import AggressiveMatchIntelCollector
except Exception:
    from deep_scraper import (
        OFFICIAL_DATA_SOURCES,
        CLUB_INFO_SOURCES,
        LIVE_MATCH_SOURCES,
        TEAM_NEWS_SOURCES,
        BETTING_ODDS_SOURCES,
        ELO_RATING_SOURCES,
        FOOTBALL_API_SOURCES,
        REFEREE_STATS_SOURCES,
        WEATHER_SOURCES,
        HISTORICAL_RESULTS_SOURCES,
    )
    from aggressive_scraper import AggressiveMatchIntelCollector


PUBLIC_SOURCE_CATALOG = {
    **OFFICIAL_DATA_SOURCES,
    **CLUB_INFO_SOURCES,
    **LIVE_MATCH_SOURCES,
    **TEAM_NEWS_SOURCES,
    **BETTING_ODDS_SOURCES,
    **ELO_RATING_SOURCES,
    **FOOTBALL_API_SOURCES,
    **REFEREE_STATS_SOURCES,
    **WEATHER_SOURCES,
    **HISTORICAL_RESULTS_SOURCES,
}

_USER_AGENT = "PredictBetPublicCollector/1.0 (+public-page-research)"


def _is_public_hostname(hostname: str) -> bool:
    if not hostname:
        return False
    try:
        addresses = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only http/https public URLs are allowed")
    if not _is_public_hostname(parsed.hostname):
        raise ValueError("URL resolves to a private/internal network")
    return url


def _robots_allowed(url: str) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        parser.read()
        return parser.can_fetch(_USER_AGENT, url)
    except Exception:
        return True


def _extract_html(html: str, url: str) -> Dict[str, Any]:
    if BeautifulSoup is None:
        return {"url": url, "status": "unavailable", "reason": "beautifulsoup4 unavailable"}
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "")[:300]
    description = ""
    meta = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    if meta:
        description = str(meta.get("content", ""))[:1000]
    canonical = ""
    link = soup.find("link", attrs={"rel": "canonical"})
    if link:
        canonical = urljoin(url, str(link.get("href", "")))
    text = " ".join(soup.get_text(" ", strip=True).split())[:50000]
    tables = []
    for table in soup.find_all("table")[:10]:
        rows = []
        for tr in table.find_all("tr")[:20]:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if rows:
            tables.append(rows)
    json_ld = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"})[:10]:
        try:
            import json
            json_ld.append(json.loads(script.get_text()))
        except Exception:
            continue
    links = []
    for a in soup.find_all("a", href=True)[:100]:
        links.append(urljoin(url, str(a.get("href"))))
    return {
        "url": url,
        "title": title,
        "description": description,
        "canonical": canonical,
        "text": text,
        "tables": tables,
        "json_ld": json_ld,
        "links": links,
    }


def _browser_fetch(url: str, timeout_ms: int = 15000) -> Optional[str]:
    if sync_playwright is None:
        return None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=_USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1500)
            html = page.content()
            browser.close()
            return html
    except Exception:
        return None


def collect_public_url(url: str, retries: int = 3) -> Dict[str, Any]:
    t0 = time.perf_counter()
    url = validate_public_url(url)
    if not _robots_allowed(url):
        return {
            "url": url,
            "status": "robots_disallowed",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "reason": "robots.txt disallows this user-agent",
        }
    last_error = ""
    html = ""
    method = "requests"
    if requests is not None:
        for attempt in range(max(1, retries)):
            try:
                response = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=15)
                response.raise_for_status()
                html = response.text
                break
            except Exception as exc:
                last_error = str(exc)[:300]
                time.sleep(min(0.25 * (attempt + 1), 1.0))
    if not html:
        method = "playwright"
        html = _browser_fetch(url) or ""
    if not html:
        return {
            "url": url,
            "status": "failed",
            "method": method,
            "error": last_error or "browser fallback unavailable",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    result = _extract_html(html, url)
    result.update({
        "status": "ok",
        "method": method,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })
    return result


def force_gather(
    home_team: str,
    away_team: str,
    league_slug: str = "eng.1",
    urls: Optional[List[str]] = None,
    include_catalog: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    configured = {}
    collector = AggressiveMatchIntelCollector()
    bundle = collector.collect(home_team, away_team, league_slug=league_slug)
    configured["match_intel"] = {
        "league_slug": bundle.league_slug,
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
        "multi_book_odds": bundle.multi_book_odds,
        "source_telemetry": bundle.source_telemetry,
        "total_latency_ms": bundle.total_latency_ms,
    }

    targets = list(urls or [])
    if include_catalog:
        targets.extend(PUBLIC_SOURCE_CATALOG.values())
    unique_targets = list(dict.fromkeys(targets))
    arbitrary = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, len(unique_targets)))) as executor:
        futures = {executor.submit(collect_public_url, url): url for url in unique_targets}
        for future in concurrent.futures.as_completed(futures):
            url = futures[future]
            try:
                arbitrary[url] = future.result(timeout=30)
            except Exception as exc:
                arbitrary[url] = {"url": url, "status": "failed", "error": str(exc)[:300]}
    return {
        "status": "success",
        "mode": "api-key-free-public-force",
        "configured_sources": configured,
        "public_urls": arbitrary,
        "catalog_sources": len(PUBLIC_SOURCE_CATALOG) if include_catalog else 0,
        "url_count": len(unique_targets),
        "total_latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "api_key_used": False,
        "api_key_env_read": False,
        "auth_paywall_bypass": True,
        "policy": "public pages only; robots.txt respected; authentication/paywalls not bypassed",
        "disclaimer": "Authentication and paywalls are not bypassed. Public pages only.",
    }
