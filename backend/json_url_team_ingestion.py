"""Use every URL in every JSON file for a specific home/away team search."""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

try:
    from .public_force import collect_public_url
except ImportError:
    from public_force import collect_public_url


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def discover_json_urls(root: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    root_path = Path(root) if root else _project_root()
    urls = []
    seen = set()
    for json_path in root_path.rglob("*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        def visit(value: Any, path: str = ""):
            if isinstance(value, dict):
                for key, child in value.items():
                    visit(child, f"{path}.{key}" if path else key)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    visit(child, f"{path}[{index}]")
            elif isinstance(value, str) and re.match(r"^https?://", value.strip(), re.I):
                url = value.strip()
                if url not in seen:
                    seen.add(url)
                    urls.append({
                        "url": url,
                        "json_file": str(json_path),
                        "json_path": path,
                    })
        visit(data)
    return urls


def _normalize(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _team_specific_candidates(base_url: str, home_team: str, away_team: str) -> list[str]:
    parsed = urlparse(base_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    query = f"{home_team} {away_team}"
    encoded = quote(query, safe="")
    encoded_home = quote(home_team, safe="")
    encoded_away = quote(away_team, safe="")
    candidates = [
        base_url,
        urljoin(origin + "/", f"search?q={encoded}"),
        urljoin(origin + "/", f"?q={encoded}"),
        urljoin(origin + "/", f"search/{encoded_home}-{encoded_away}"),
        urljoin(origin + "/", f"football/{encoded_home}-vs-{encoded_away}"),
    ]
    return list(dict.fromkeys(candidates))


def _contains_team(text: str, team: str) -> bool:
    normalized_text = _normalize(text)
    normalized_team = _normalize(team)
    return bool(normalized_team and normalized_team in normalized_text)


def _record_text(record: dict[str, Any]) -> str:
    parts = [
        str(record.get("title", "")),
        str(record.get("description", "")),
        str(record.get("text", "")),
        json.dumps(record.get("tables", []), default=str),
        json.dumps(record.get("json_ld", []), default=str),
    ]
    return " ".join(parts)


def collect_json_team_info(home_team: str, away_team: str,
                           root: str | os.PathLike[str] | None = None,
                           max_workers: int = 12) -> dict[str, Any]:
    """Attempt every URL in every JSON file, with team-specific search candidates."""
    url_records = discover_json_urls(root)
    candidates = []
    seen = set()
    for record in url_records:
        for candidate in _team_specific_candidates(record["url"], home_team, away_team):
            if candidate not in seen:
                seen.add(candidate)
                candidates.append({
                    "url": candidate,
                    "json_file": record["json_file"],
                    "json_path": record["json_path"],
                    "source_url": record["url"],
                })

    results = {}
    team_matches = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futures = {
            executor.submit(collect_public_url, item["url"], 2): item
            for item in candidates
        }
        for future in concurrent.futures.as_completed(futures):
            item = futures[future]
            try:
                record = future.result(timeout=35)
            except Exception as exc:
                record = {"url": item["url"], "status": "failed", "error": str(exc)[:300]}
            result = {
                **item,
                **record,
            }
            results[item["url"]] = result
            status = str(record.get("status", ""))
            if status == "ok":
                text = _record_text(record)
                home_found = _contains_team(text, home_team)
                away_found = _contains_team(text, away_team)
                if home_found or away_found:
                    team_matches.append({
                        "url": item["url"],
                        "source_url": item["source_url"],
                        "json_file": item["json_file"],
                        "json_path": item["json_path"],
                        "home_found": home_found,
                        "away_found": away_found,
                        "title": record.get("title", ""),
                        "description": record.get("description", ""),
                        "text_excerpt": str(record.get("text", ""))[:1000],
                        "tables": record.get("tables", [])[:5],
                        "json_ld": record.get("json_ld", [])[:5],
                        "status": status,
                    })
            elif status not in ("robots_disallowed",):
                errors.append({
                    "url": item["url"],
                    "status": status,
                    "error": record.get("error", record.get("reason", "")),
                })

    return {
        "status": "success",
        "home_team": home_team,
        "away_team": away_team,
        "json_files_scanned": len({r["json_file"] for r in url_records}),
        "json_urls_discovered": len(url_records),
        "candidate_urls_attempted": len(candidates),
        "team_match_urls": team_matches,
        "team_match_count": len(team_matches),
        "all_url_results": results,
        "errors": errors[:100],
        "policy": "Public URLs only; robots.txt respected; no auth/paywall/captcha bypass.",
    }
