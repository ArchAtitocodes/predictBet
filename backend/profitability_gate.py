"""Honest profitability proof gate for real, chronological, out-of-sample evidence."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional


ALL_MARKETS = (
    "1X2",
    "Over/Under",
    "BTTS",
    "Asian handicap",
    "Correct score",
    "Parlays",
)


@dataclass
class ProfitabilityRecord:
    date: str
    market: str
    odds_taken: float
    closing_odds: float
    model_prob: float
    actual_win: bool
    source: str
    source_verified: bool
    out_of_sample: bool
    synthetic: bool = False


def _parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _as_record(raw: Any) -> ProfitabilityRecord:
    if isinstance(raw, ProfitabilityRecord):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("profitability evidence must be dicts or ProfitabilityRecord objects")
    return ProfitabilityRecord(
        date=str(raw["date"]),
        market=str(raw["market"]),
        odds_taken=float(raw["odds_taken"]),
        closing_odds=float(raw["closing_odds"]),
        model_prob=float(raw["model_prob"]),
        actual_win=bool(raw["actual_win"]),
        source=str(raw["source"]),
        source_verified=bool(raw["source_verified"]),
        out_of_sample=bool(raw["out_of_sample"]),
        synthetic=bool(raw.get("synthetic", False)),
    )


def _profit(record: ProfitabilityRecord) -> float:
    return record.odds_taken - 1.0 if record.actual_win else -1.0


def _bootstrap_roi(profits: list[float], samples: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(profits)
    values = []
    for _ in range(samples):
        total = 0.0
        for _ in range(n):
            total += profits[rng.randrange(n)]
        values.append(total / n * 100.0)
    values.sort()
    lower = values[max(0, int(0.025 * samples) - 1)]
    upper = values[min(samples - 1, int(0.975 * samples) - 1)]
    p_value = (sum(1 for value in values if value <= 0.0) + 1) / (samples + 1)
    return lower, upper, p_value


def _max_drawdown(profits: list[float]) -> float:
    bankroll = 0.0
    peak = 0.0
    maximum = 0.0
    for profit in profits:
        bankroll += profit
        peak = max(peak, bankroll)
        if peak > 0:
            maximum = max(maximum, (peak - bankroll) / peak * 100.0)
    return maximum


def evaluate_profitability(
    evidence: Iterable[Any],
    target_markets: tuple[str, ...] = ALL_MARKETS,
    min_bets_per_market: int = 500,
    min_roi_pct: float = 2.0,
    min_clv_pct: float = 0.0,
    max_drawdown_pct: float = 30.0,
    bootstrap_samples: int = 5000,
) -> dict[str, Any]:
    """Evaluate real evidence. A blocked result is not a failure of the app;
    it is an explicit refusal to make a proven-profit claim without evidence."""
    records = [_as_record(raw) for raw in evidence]
    errors: list[str] = []
    by_market: dict[str, list[ProfitabilityRecord]] = {
        market: [] for market in target_markets
    }
    for record in records:
        if record.market not in by_market:
            continue
        if record.synthetic:
            errors.append(f"{record.market}: synthetic evidence is not allowed")
        if not record.source_verified:
            errors.append(f"{record.market}: source not verified")
        if not record.out_of_sample:
            errors.append(f"{record.market}: evidence is not marked out-of-sample")
        if not record.source:
            errors.append(f"{record.market}: source is missing")
        if record.odds_taken <= 1.0 or record.closing_odds <= 1.0:
            errors.append(f"{record.market}: odds must be decimal odds above 1")
        if not 0.0 < record.model_prob < 1.0:
            errors.append(f"{record.market}: model probability must be between 0 and 1")
        try:
            _parse_date(record.date)
        except Exception:
            errors.append(f"{record.market}: invalid ISO date")
        by_market[record.market].append(record)

    market_results: dict[str, Any] = {}
    for market in target_markets:
        market_records = sorted(by_market[market], key=lambda r: _parse_date(r.date))
        n = len(market_records)
        result: dict[str, Any] = {"n": n}
        if n < min_bets_per_market:
            result["status"] = "blocked"
            result["reason"] = f"need at least {min_bets_per_market} verified bets"
            market_results[market] = result
            continue
        profits = [_profit(record) for record in market_records]
        roi_pct = sum(profits) / n * 100.0
        clv_pcts = [
            (record.odds_taken / record.closing_odds - 1.0) * 100.0
            for record in market_records
        ]
        avg_clv_pct = sum(clv_pcts) / n
        drawdown_pct = _max_drawdown(profits)
        lower, upper, p_value = _bootstrap_roi(
            profits, bootstrap_samples, seed=20270101 + sum(ord(c) for c in market)
        )
        passed = (
            roi_pct >= min_roi_pct
            and lower > 0.0
            and p_value <= 0.05
            and avg_clv_pct >= min_clv_pct
            and drawdown_pct <= max_drawdown_pct
        )
        result.update({
            "status": "passed" if passed else "blocked",
            "roi_pct": round(roi_pct, 3),
            "bootstrap_ci_95": [round(lower, 3), round(upper, 3)],
            "bootstrap_p_value": round(p_value, 5),
            "avg_clv_pct": round(avg_clv_pct, 3),
            "max_drawdown_pct": round(drawdown_pct, 3),
            "thresholds": {
                "min_roi_pct": min_roi_pct,
                "min_clv_pct": min_clv_pct,
                "max_drawdown_pct": max_drawdown_pct,
            },
        })
        market_results[market] = result

    proven = not errors and all(
        result.get("status") == "passed" for result in market_results.values()
    )
    return {
        "status": "proven" if proven else "blocked",
        "claim": "PROVEN PROFITABLE" if proven else "NOT PROVEN PROFITABLE",
        "target_markets": list(target_markets),
        "market_results": market_results,
        "errors": errors,
        "disclaimer": (
            "Past out-of-sample evidence does not guarantee future profits. "
            "A proven claim is evidence-based, not a guarantee."
        ),
    }
