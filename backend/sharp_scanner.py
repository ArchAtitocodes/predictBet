"""
PredictBet AI — Sharp Value, Arbitrage & Consensus Scanner
==========================================================

High-throughput multi-source scanner that turns raw bookmaker feeds into
actionable, risk-adjusted betting intelligence:

  1. Cross-bookmaker 1X2 and 2-way (O/U, BTTS, DNB) arbitrage / surebet detector
     with exact proportional stake allocations and guaranteed ROI%.
  2. Steam-move & sharp-money anomaly detector comparing opening vs current odds
     using de-vigged implied probability shifts.
  3. Portfolio-level simultaneous Kelly scaling so multiple +EV bets placed at
     once never exceed the configured bankroll exposure ceiling.
  4. Correlation-safe parlay / accumulator EV optimizer.
  5. Full per-source telemetry and explicit warning collection (no silent
     exception swallowing).
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .aiBetModel.market import devig_shin, expected_value
    from .deep_scraper import devig_1x2, devig_shin_1x2
    from .quant_engine import build_optimal_parlay
else:
    from aiBetModel.market import devig_shin, expected_value
    from deep_scraper import devig_1x2, devig_shin_1x2
    from quant_engine import build_optimal_parlay

_logger = logging.getLogger("predictbet.sharp_scanner")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ArbitrageOpportunity:
    match_label: str
    market: str
    best_odds: Dict[str, float]
    bookmakers: Dict[str, str]
    implied_sum: float
    arb_margin_pct: float  # > 0 means guaranteed profit regardless of outcome
    stake_splits_pct: Dict[str, float]  # sums to 100.0
    is_surebet: bool


@dataclass
class SteamMoveSignal:
    match_label: str
    outcome: str
    opening_odds: float
    current_odds: float
    opening_prob: float
    current_prob: float
    prob_shift_pts: float  # percentage points (+ = shortened / sharp backing)
    clv_pct: float
    severity: str  # "EXTREME", "STRONG", "MODERATE", "NOISE"
    direction: str  # "STEAM" (money in) or "DRIFT" (money out)


@dataclass
class SharpPick:
    match_label: str
    market: str
    outcome: str
    model_prob: float
    market_odds: float
    fair_odds: float
    shin_prob: float
    edge_pts: float
    ev_pct: float
    raw_kelly_fraction: float
    scaled_kelly_fraction: float
    recommended_stake_pct: float
    tier: str
    sources_used: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Cross-bookmaker arbitrage / surebet detector
# ---------------------------------------------------------------------------

def detect_multi_book_arbitrage_1x2(
    match_label: str,
    bookmaker_odds: Dict[str, Dict[str, float]],
) -> Optional[ArbitrageOpportunity]:
    """
    Find the best available decimal odds across multiple bookmakers for H/D/A
    and compute whether a risk-free arbitrage (surebet) exists.

    bookmaker_odds format:
        {"Betika": {"home": 2.15, "draw": 3.40, "away": 3.50}, ...}
    """
    if not bookmaker_odds:
        return None

    best_odds: Dict[str, float] = {}
    best_books: Dict[str, str] = {}

    for outcome in ("home", "draw", "away"):
        top_odd = 0.0
        top_book = ""
        for book, quotes in bookmaker_odds.items():
            try:
                val = float(quotes.get(outcome, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if val > 1.0 and val > top_odd:
                top_odd = val
                top_book = book
        if top_odd <= 1.0:
            return None
        best_odds[outcome] = round(top_odd, 4)
        best_books[outcome] = top_book

    inv = {k: 1.0 / v for k, v in best_odds.items()}
    implied_sum = sum(inv.values())
    arb_margin_pct = (1.0 - implied_sum) * 100.0
    stake_splits = {k: round((v / implied_sum) * 100.0, 2) for k, v in inv.items()}

    return ArbitrageOpportunity(
        match_label=match_label,
        market="1X2",
        best_odds=best_odds,
        bookmakers=best_books,
        implied_sum=round(implied_sum, 5),
        arb_margin_pct=round(arb_margin_pct, 3),
        stake_splits_pct=stake_splits,
        is_surebet=implied_sum < 1.0,
    )


def detect_multi_book_arbitrage_2way(
    match_label: str,
    market_name: str,
    bookmaker_odds: Dict[str, Dict[str, float]],
    side_a: str = "over",
    side_b: str = "under",
) -> Optional[ArbitrageOpportunity]:
    """Cross-bookmaker 2-way arbitrage detector (e.g. O/U 2.5, BTTS, DNB)."""
    if not bookmaker_odds:
        return None

    best_odds: Dict[str, float] = {}
    best_books: Dict[str, str] = {}

    for outcome in (side_a, side_b):
        top_odd = 0.0
        top_book = ""
        for book, quotes in bookmaker_odds.items():
            try:
                val = float(quotes.get(outcome, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if val > 1.0 and val > top_odd:
                top_odd = val
                top_book = book
        if top_odd <= 1.0:
            return None
        best_odds[outcome] = round(top_odd, 4)
        best_books[outcome] = top_book

    inv = {k: 1.0 / v for k, v in best_odds.items()}
    implied_sum = sum(inv.values())
    arb_margin_pct = (1.0 - implied_sum) * 100.0
    stake_splits = {k: round((v / implied_sum) * 100.0, 2) for k, v in inv.items()}

    return ArbitrageOpportunity(
        match_label=match_label,
        market=market_name,
        best_odds=best_odds,
        bookmakers=best_books,
        implied_sum=round(implied_sum, 5),
        arb_margin_pct=round(arb_margin_pct, 3),
        stake_splits_pct=stake_splits,
        is_surebet=implied_sum < 1.0,
    )


# ---------------------------------------------------------------------------
# 2. Steam-move & CLV anomaly detector
# ---------------------------------------------------------------------------

def detect_steam_move(
    match_label: str,
    outcome: str,
    opening_odds: float,
    current_odds: float,
) -> Optional[SteamMoveSignal]:
    """
    Compare opening vs current decimal odds to detect sharp money movement.
    Returns None if inputs are invalid.
    """
    try:
        o_open = float(opening_odds)
        o_curr = float(current_odds)
    except (TypeError, ValueError):
        return None
    if o_open <= 1.0 or o_curr <= 1.0:
        return None

    p_open = 1.0 / o_open
    p_curr = 1.0 / o_curr
    shift_pts = (p_curr - p_open) * 100.0
    # Closing Line Value if you backed at opening_odds vs current sharp odds
    clv_pct = ((o_open / o_curr) - 1.0) * 100.0

    abs_shift = abs(shift_pts)
    if abs_shift >= 8.0:
        severity = "EXTREME"
    elif abs_shift >= 4.0:
        severity = "STRONG"
    elif abs_shift >= 1.5:
        severity = "MODERATE"
    else:
        severity = "NOISE"

    direction = "STEAM" if shift_pts >= 0 else "DRIFT"

    return SteamMoveSignal(
        match_label=match_label,
        outcome=outcome,
        opening_odds=round(o_open, 4),
        current_odds=round(o_curr, 4),
        opening_prob=round(p_open, 4),
        current_prob=round(p_curr, 4),
        prob_shift_pts=round(shift_pts, 2),
        clv_pct=round(clv_pct, 2),
        severity=severity,
        direction=direction,
    )


# ---------------------------------------------------------------------------
# 3. Portfolio-level simultaneous Kelly scaling
# ---------------------------------------------------------------------------

def compute_kelly_fraction(true_prob: float, decimal_odds: float, multiplier: float = 0.25) -> float:
    """Fractional Kelly criterion floored at 0."""
    if decimal_odds <= 1.0 or not (0.0 < true_prob < 1.0):
        return 0.0
    b = decimal_odds - 1.0
    q = 1.0 - true_prob
    raw = (b * true_prob - q) / b
    return max(0.0, raw * max(0.0, multiplier))


def scale_portfolio_kelly(
    picks: List[Dict[str, Any]],
    max_total_exposure: float = 0.20,
    max_single_stake: float = 0.05,
    kelly_multiplier: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Apply single-bet cap and proportional portfolio scaling so simultaneous
    recommended stakes never exceed `max_total_exposure` of the bankroll.
    """
    enriched: List[Dict[str, Any]] = []
    total_raw = 0.0

    for pick in picks:
        item = dict(pick)
        prob = float(item.get("model_prob", 0.0) or 0.0)
        odds = float(item.get("market_odds", 0.0) or 0.0)
        raw_k = min(max_single_stake, compute_kelly_fraction(prob, odds, kelly_multiplier))
        item["raw_kelly_fraction"] = round(raw_k, 5)
        total_raw += raw_k
        enriched.append(item)

    scale = 1.0 if total_raw <= max_total_exposure or total_raw <= 0.0 else (max_total_exposure / total_raw)

    for item in enriched:
        scaled = item["raw_kelly_fraction"] * scale
        item["scaled_kelly_fraction"] = round(scaled, 5)
        item["recommended_stake_pct"] = round(scaled * 100.0, 2)
        item["portfolio_scale_factor"] = round(scale, 4)

    enriched.sort(key=lambda x: float(x.get("ev_pct", -999.0)), reverse=True)
    return enriched


# ---------------------------------------------------------------------------
# 4. Consensus sharp scanner (parallel across fixtures)
# ---------------------------------------------------------------------------

def run_sharp_scan(
    fixtures: List[Dict[str, Any]],
    min_edge_pct: float = 1.5,
    max_total_exposure: float = 0.20,
    kelly_multiplier: float = 0.25,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """
    Scan a batch of enriched fixture payloads in parallel for:
      - +EV bets (Shin de-vigged)
      - Cross-bookmaker surebets
      - Steam-move signals
      - Optimal parlay suggestion
    Collects explicit warnings instead of silently swallowing errors.
    """
    t0 = time.perf_counter()
    warnings: List[str] = []
    raw_picks: List[Dict[str, Any]] = []
    arbitrage_hits: List[Dict[str, Any]] = []
    steam_signals: List[Dict[str, Any]] = []

    def _process_fixture(fx: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        local_picks: List[Dict[str, Any]] = []
        local_arbs: List[Dict[str, Any]] = []
        local_steam: List[Dict[str, Any]] = []
        local_warns: List[str] = []
        label = str(fx.get("match_label") or f"{fx.get('home_team', '?')} vs {fx.get('away_team', '?')}")

        try:
            # 1. Cross-bookmaker arbitrage
            books = fx.get("bookmaker_odds") or {}
            if isinstance(books, dict) and len(books) >= 2:
                arb = detect_multi_book_arbitrage_1x2(label, books)
                if arb and arb.is_surebet:
                    local_arbs.append(arb.__dict__)

            # 2. Steam moves
            opening = fx.get("opening_odds") or {}
            current = fx.get("odds") or {}
            for outcome in ("home", "draw", "away"):
                if opening.get(outcome) and current.get(outcome):
                    sig = detect_steam_move(label, outcome, opening[outcome], current[outcome])
                    if sig and sig.severity in ("EXTREME", "STRONG", "MODERATE"):
                        local_steam.append(sig.__dict__)

            # 3. Shin-edge +EV evaluation if model probabilities are present
            probs = fx.get("model_probs") or {}
            if all(current.get(k) for k in ("home", "draw", "away")) and all(probs.get(k) is not None for k in ("home", "draw", "away")):
                oh, od, oa = float(current["home"]), float(current["draw"]), float(current["away"])
                shin_probs = devig_shin_1x2(oh, od, oa)
                outcome_map = [("home", oh, shin_probs[0]), ("draw", od, shin_probs[1]), ("away", oa, shin_probs[2])]
                for outcome, odd, shin_p in outcome_map:
                    mp = float(probs[outcome])
                    edge_pts = (mp - shin_p) * 100.0
                    ev_pct = expected_value(mp, odd) * 100.0
                    if edge_pts >= min_edge_pct and ev_pct > 0.0:
                        tier = "LOCK" if edge_pts >= 10 else ("STRONG" if edge_pts >= 6 else ("VALUE" if edge_pts >= 3 else "LEAN"))
                        local_picks.append({
                            "match_label": label,
                            "market": "1X2",
                            "outcome": outcome,
                            "model_prob": round(mp, 4),
                            "market_odds": round(odd, 4),
                            "fair_odds": round(1.0 / mp, 4) if mp > 0 else 0.0,
                            "shin_prob": round(shin_p, 4),
                            "edge_pts": round(edge_pts, 2),
                            "ev_pct": round(ev_pct, 2),
                            "tier": tier,
                        })
        except Exception as exc:
            local_warns.append(f"{label}: {type(exc).__name__}: {exc}")

        return local_picks, local_arbs, local_steam, local_warns

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, 16))) as pool:
        for lp, la, ls, lw in pool.map(_process_fixture, fixtures):
            raw_picks.extend(lp)
            arbitrage_hits.extend(la)
            steam_signals.extend(ls)
            warnings.extend(lw)

    scaled_picks = scale_portfolio_kelly(
        raw_picks,
        max_total_exposure=max_total_exposure,
        kelly_multiplier=kelly_multiplier,
    )
    arbitrage_hits.sort(key=lambda x: x["arb_margin_pct"], reverse=True)
    steam_signals.sort(key=lambda x: abs(x["prob_shift_pts"]), reverse=True)

    parlay_legs = [
        {
            "match_label": p["match_label"],
            "market": p["market"],
            "outcome": p["outcome"],
            "model_prob": p["model_prob"],
            "market_odds": p["market_odds"],
            "ev_pct": p["ev_pct"],
        }
        for p in scaled_picks[:6]
    ]
    optimal_parlay = build_optimal_parlay(parlay_legs, max_legs=4) if len(parlay_legs) >= 2 else None

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "fixtures_scanned": len(fixtures),
        "value_picks_count": len(scaled_picks),
        "arbitrage_count": len(arbitrage_hits),
        "steam_signals_count": len(steam_signals),
        "value_picks": scaled_picks,
        "arbitrage_opportunities": arbitrage_hits,
        "steam_moves": steam_signals,
        "optimal_parlay": optimal_parlay,
        "warnings": warnings,
        "elapsed_ms": elapsed_ms,
    }
