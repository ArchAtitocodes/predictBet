"""Public Google HTML search scraping with explicit terms/availability warnings."""
from __future__ import annotations

import time
from typing import Any, Optional
from urllib.parse import parse_qs, quote_plus, urlparse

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


_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
)


def _extract_href(href: str) -> Optional[str]:
    if href.startswith("/url?"):
        target = parse_qs(urlparse(href).query).get("q", [""])[0]
        return target or None
    if href.startswith("http://") or href.startswith("https://"):
        parsed = urlparse(href)
        if parsed.hostname and "google." not in parsed.hostname:
            return href
    return None


def parse_google_html(html: str) -> list[dict[str, Any]]:
    if BeautifulSoup is None:
        return []
    soup = BeautifulSoup(html, "html.parser")
    results = []
    seen = set()
    for anchor in soup.find_all("a", href=True):
        url = _extract_href(str(anchor.get("href")))
        if not url or url in seen:
            continue
        title = " ".join(anchor.get_text(" ", strip=True).split())
        if not title:
            continue
        parent_text = " ".join(anchor.parent.get_text(" ", strip=True).split()) if anchor.parent else ""
        snippet = parent_text[len(title):].strip()[:500]
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": snippet})
    return results


def _browser_google_search(url: str, timeout_ms: int = 15000) -> tuple[list[dict[str, Any]], str]:
    if sync_playwright is None:
        return [], "playwright unavailable"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(user_agent=_USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2500)
            html = page.content()
            browser.close()
        lower = html.lower()
        if "unusual traffic" in lower or "captcha" in lower or "sorry/" in lower:
            return [], "Google returned captcha/unusual-traffic page"
        return parse_google_html(html), ""
    except Exception as exc:
        return [], str(exc)[:300]


def google_html_search(query: str, limit: int = 20, timeout: float = 15.0) -> dict[str, Any]:
    """Scrape public Google HTML. Google may block/captcha; no bypass is attempted."""
    started = time.perf_counter()
    query = query.strip()
    if not query:
        return {"status": "invalid", "query": query, "results": [], "error": "query required"}
    if requests is None or BeautifulSoup is None:
        return {
            "status": "unavailable",
            "query": query,
            "results": [],
            "error": "requests/beautifulsoup4 unavailable",
        }
    url = f"https://www.google.com/search?q={quote_plus(query)}&num={max(1, min(limit, 100))}&hl=en"
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": _USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        html = response.text
        lower = html.lower()
        if "unusual traffic" in lower or "captcha" in lower or "sorry/" in lower:
            return {
                "status": "blocked",
                "query": query,
                "url": url,
                "results": [],
                "error": "Google returned a captcha/unusual-traffic page",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        results = parse_google_html(html)[:limit]
        browser_error = ""
        if not results:
            browser_results, browser_error = _browser_google_search(url)
            results = browser_results[:limit]
        return {
            "status": "ok" if results else "no_results",
            "query": query,
            "url": url,
            "results": results,
            "result_count": len(results),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "browser_fallback_error": browser_error,
            "terms_warning": (
                "Public Google HTML scraping may violate Google terms. "
                "Use only where permitted and do not bypass captcha/auth."
            ),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "query": query,
            "url": url,
            "results": [],
            "error": str(exc)[:300],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
