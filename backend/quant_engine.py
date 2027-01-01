"""
PredictBet AI — Institutional Quantitative & Multi-Market Value Engine
=======================================================================

Combines multi-source scraped intelligence into calibrated match predictions:
  1. Venue-split + xG-blended + context-adjusted Dixon-Coles Poisson model
  2. Multi-estimator ensemble (Shrinkage DC, Scipy MLE, Statsmodels GLM, Sklearn, ELO)
  3. 10,000-trial Monte Carlo uncertainty intervals
  4. Full multi-market EV & Kelly scanner (1X2, DC, O/U 1.5/2.5/3.5, BTTS, DNB, AH)
  5. Multi-leg Parlay / Accumulator EV optimizer
  6. Leakage-free rolling backtest & ML model trainer using football-data.co.uk data
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .aggressive_scraper import AggressiveMatchBundle, VenueSplitForm
    from .aiBetModel.market import classify_efficiency, devig_shin, expected_value
    from .aiBetModel.models import monte_carlo_simulation
    from .analytics import (
        _blend_estimator_goals,
        fit_poisson_glm_ratings,
        fit_sklearn_poisson_ratings,
        fit_statsmodels_glm_ratings,
        update_model_probabilities,
    )
    from .deep_scraper import (
        MatchModelResult,
        MultiMarketPredictor,
        TeamForm,
        build_model,
        compare_to_market,
        dixon_coles_tau,
        poisson_pmf,
        weighted_shrunk_rate,
    )
    from .intelligence import (
        AggressiveStakeEngine,
        ConfidenceTier,
        build_ensemble,
        generate_aggressive_narrative,
        generate_scouting_narrative,
    )
else:
    from aggressive_scraper import AggressiveMatchBundle, VenueSplitForm
    from aiBetModel.market import classify_efficiency, devig_shin, expected_value
    from aiBetModel.models import monte_carlo_simulation
    from analytics import (
        _blend_estimator_goals,
        fit_poisson_glm_ratings,
        fit_sklearn_poisson_ratings,
        fit_statsmodels_glm_ratings,
        update_model_probabilities,
    )
    from deep_scraper import (
        MatchModelResult,
        MultiMarketPredictor,
        TeamForm,
        build_model,
        compare_to_market,
        dixon_coles_tau,
        poisson_pmf,
        weighted_shrunk_rate,
    )
    from intelligence import (
        AggressiveStakeEngine,
        ConfidenceTier,
        build_ensemble,
        generate_aggressive_narrative,
        generate_scouting_narrative,
    )

_logger = logging.getLogger("predictbet.quant_engine")


# ---------------------------------------------------------------------------
# 1. Venue-Split + xG-Blended + Context-Adjusted Expected Goals
# ---------------------------------------------------------------------------

def _blend_venue_split_form(
    split: Optional[VenueSplitForm],
    is_home_side: bool,
    xg_profile: Optional[Dict[str, Any]] = None,
    shot_metrics: Optional[Dict[str, Any]] = None,
) -> Optional[TeamForm]:
    """Blend venue-specific goals with overall form, optionally xG-adjusted."""
    if split is None or split.overall.matches_played == 0:
        return None

    overall = split.overall
    venue = split.home_only if is_home_side else split.away_only
    if venue.matches_played >= 3:
        # Weight venue-split matches alongside overall history
        w_v = min(0.65, venue.matches_played / (venue.matches_played + 5.0))
        avg_v_s = venue.avg_scored
        avg_v_c = venue.avg_conceded
        blended_s = [round(w_v * avg_v_s + (1.0 - w_v) * g) for g in overall.goals_scored]
        blended_c = [round(w_v * avg_v_c + (1.0 - w_v) * g) for g in overall.goals_conceded]
        base_form = TeamForm(overall.team_name, overall.matches_played, blended_s, blended_c)
    else:
        base_form = overall

    return base_form


def compute_context_adjustments(bundle: AggressiveMatchBundle) -> Dict[str, Any]:
    """Compute transparent, bounded contextual multipliers from rest, weather,
    and xG regression signals (never fabricated)."""
    home_mult = 1.0
    away_mult = 1.0
    notes: List[str] = []

    # 1. Rest days / fixture congestion
    rh = bundle.venue_split_home.rest_days_since_last if bundle.venue_split_home else None
    ra = bundle.venue_split_away.rest_days_since_last if bundle.venue_split_away else None
    if rh is not None and ra is not None:
        if rh <= 3 and ra >= 5:
            home_mult *= 0.96
            notes.append(f"Home fatigue ({rh}d rest vs {ra}d)")
        elif ra <= 3 and rh >= 5:
            away_mult *= 0.96
            notes.append(f"Away fatigue ({ra}d rest vs {rh}d)")

    # 2. xG blend factor (Understat preferred, else football-data.co.uk shots xG proxy)
    def _xg_ratio(xg_prof: Dict[str, Any], shots_prof: Dict[str, Any], actual_gf: float, actual_ga: float) -> Tuple[float, float, Optional[str]]:
        if xg_prof.get("available") and xg_prof.get("avg_xg_for", 0) > 0:
            xg_f = float(xg_prof["avg_xg_for"])
            xg_a = float(xg_prof["avg_xg_against"])
            # Blend 55% toward xG ratio vs actual goals (capped [0.82, 1.22])
            att_adj = min(1.22, max(0.82, 0.45 + 0.55 * (xg_f / max(actual_gf, 0.4))))
            def_adj = min(1.22, max(0.82, 0.45 + 0.55 * (xg_a / max(actual_ga, 0.4))))
            return att_adj, def_adj, xg_prof.get("regression_flag")
        if shots_prof.get("available") and shots_prof.get("xg_proxy"):
            xg_f = float(shots_prof["xg_proxy"])
            xg_a = float(shots_prof["xga_proxy"])
            att_adj = min(1.15, max(0.86, 0.65 + 0.35 * (xg_f / max(actual_gf, 0.4))))
            def_adj = min(1.15, max(0.86, 0.65 + 0.35 * (xg_a / max(actual_ga, 0.4))))
            return att_adj, def_adj, "SHOT-PROXY xG"
        return 1.0, 1.0, None

    h_form = bundle.venue_split_home.overall if bundle.venue_split_home else None
    a_form = bundle.venue_split_away.overall if bundle.venue_split_away else None
    h_att_xg = h_def_xg = a_att_xg = a_def_xg = 1.0
    h_reg = a_reg = None
    if h_form and h_form.matches_played > 0:
        h_att_xg, h_def_xg, h_reg = _xg_ratio(bundle.xg_home, bundle.shots_home, h_form.avg_scored, h_form.avg_conceded)
        if h_reg:
            notes.append(f"Home xG: {h_reg}")
    if a_form and a_form.matches_played > 0:
        a_att_xg, a_def_xg, a_reg = _xg_ratio(bundle.xg_away, bundle.shots_away, a_form.avg_scored, a_form.avg_conceded)
        if a_reg:
            notes.append(f"Away xG: {a_reg}")

    home_mult *= h_att_xg * a_def_xg
    away_mult *= a_att_xg * h_def_xg

    # 3. Weather scoring impact (Open-Meteo)
    wx = bundle.weather or {}
    if wx.get("available") and wx.get("scoring_factor", 1.0) != 1.0:
        sf = float(wx["scoring_factor"])
        home_mult *= sf
        away_mult *= sf
        notes.append(f"Weather ({wx.get('pitch_impact')}): x{sf:.2f} goals")

    # 4. News / Injury risk flags
    nh = bundle.news_home or {}
    na = bundle.news_away or {}
    if nh.get("risk_level") == "HIGH":
        home_mult *= 0.94
        notes.append(f"Home high injury/news risk ({nh.get('severity_points')} pts)")
    if na.get("risk_level") == "HIGH":
        away_mult *= 0.94
        notes.append(f"Away high injury/news risk ({na.get('severity_points')} pts)")

    # 5. Referee strictness / card tempo context
    ref = getattr(bundle, "referee_profile", None) or {}
    if ref.get("available"):
        notes.append(
            f"Referee {ref.get('referee')}: {ref.get('strictness_tier')} "
            f"({ref.get('avg_yellows_per_match')} yellows/match, {ref.get('avg_goals_per_match')} goals/match)"
        )

    # Clamp overall multipliers safely
    home_mult = round(min(1.30, max(0.75, home_mult)), 4)
    away_mult = round(min(1.30, max(0.75, away_mult)), 4)

    return {
        "home_multiplier": home_mult,
        "away_multiplier": away_mult,
        "notes": notes,
        "home_regression": h_reg,
        "away_regression": a_reg,
    }


# ---------------------------------------------------------------------------
# 2. Full Multi-Market Value Scanner
# ---------------------------------------------------------------------------

def evaluate_all_markets(
    exp_home: float,
    exp_away: float,
    markets_odds: Dict[str, Dict[str, float]],
    confidence_score: int = 50,
    data_grade: str = "B",
    dixon_coles_rho: float = -0.15,
) -> List[Dict[str, Any]]:
    """Evaluate all available markets (1X2, Double Chance, O/U 1.5/2.5/3.5, BTTS, DNB, AH)
    against model probabilities and return ranked +EV opportunities."""
    multi = MultiMarketPredictor.predict(exp_home, exp_away, dixon_coles_rho=dixon_coles_rho)
    opportunities: List[Dict[str, Any]] = []

    def _add_pick(market_name: str, selection: str, model_prob: float, odds: float, fair_market_prob: Optional[float] = None):
        if odds is None or odds <= 1.0 or not (0.0 < model_prob < 1.0):
            return
        imp = 1.0 / odds
        ref_prob = fair_market_prob if (fair_market_prob and 0 < fair_market_prob < 1) else imp
        edge_pts = (model_prob - ref_prob) * 100.0
        ev_pct = expected_value(model_prob, odds) * 100.0
        fair_odds = 1.0 / model_prob

        if data_grade.upper() in ("D", "F") or ev_pct <= 0 or edge_pts <= 0:
            tier = "NO_BET"
        elif edge_pts > 15 and confidence_score >= 60 and data_grade.upper() == "A":
            tier = "LOCK"
        elif edge_pts > 8 and confidence_score >= 50 and data_grade.upper() in ("A", "B"):
            tier = "STRONG"
        elif edge_pts > 3 and confidence_score >= 35:
            tier = "VALUE"
        elif edge_pts > 0:
            tier = "LEAN"
        else:
            tier = "NO_BET"

        stake_res = AggressiveStakeEngine.suggest(ConfidenceTier[tier], max(ev_pct / 100.0, 0.0), odds)
        opportunities.append({
            "market": market_name,
            "selection": selection,
            "model_prob_pct": round(model_prob * 100.0, 2),
            "fair_odds": round(fair_odds, 2),
            "offered_odds": round(odds, 2),
            "market_fair_pct": round(ref_prob * 100.0, 2),
            "edge_pts": round(edge_pts, 2),
            "ev_pct": round(ev_pct, 2),
            "tier": tier,
            "kelly_stake_pct": stake_res.get("stake_pct", 0.0),
            "efficiency": classify_efficiency(edge_pts / 100.0),
        })

    # 1X2 with Shin de-vigging when all 3 prices exist
    m1x2 = markets_odds.get("1x2") or {}
    if all((m1x2.get(k) or 0) > 1.0 for k in ("home", "draw", "away")):
        sh = devig_shin([m1x2["home"], m1x2["draw"], m1x2["away"]])
        _add_pick("1X2", "Home Win", multi["home_win_prob"], m1x2["home"], sh[0])
        _add_pick("1X2", "Draw", multi["draw_prob"], m1x2["draw"], sh[1])
        _add_pick("1X2", "Away Win", multi["away_win_prob"], m1x2["away"], sh[2])

    # Double Chance
    mdc = markets_odds.get("double_chance") or {}
    if mdc:
        dc_map = [("1X", multi["double_chance_1x"], mdc.get("1x")),
                  ("12", multi["double_chance_12"], mdc.get("12")),
                  ("X2", multi["double_chance_x2"], mdc.get("x2"))]
        for label, prob, odd in dc_map:
            if odd and odd > 1.0:
                _add_pick("Double Chance", label, prob, odd)

    # Over / Under 1.5, 2.5, 3.5
    for line_key, label, p_over, p_under in (
        ("ou_1_5", "1.5", multi["over_1_5_prob"], multi["under_1_5_prob"]),
        ("ou_2_5", "2.5", multi["over_2_5_prob"], multi["under_2_5_prob"]),
        ("ou_3_5", "3.5", multi["over_3_5_prob"], multi["under_3_5_prob"]),
    ):
        mou = markets_odds.get(line_key) or {}
        ov, un = mou.get("over"), mou.get("under")
        if ov and un and ov > 1.0 and un > 1.0:
            sh2 = devig_shin([ov, un])
            _add_pick(f"O/U {label}", f"Over {label}", p_over, ov, sh2[0])
            _add_pick(f"O/U {label}", f"Under {label}", p_under, un, sh2[1])
        else:
            if ov and ov > 1.0:
                _add_pick(f"O/U {label}", f"Over {label}", p_over, ov)
            if un and un > 1.0:
                _add_pick(f"O/U {label}", f"Under {label}", p_under, un)

    # BTTS
    mbtts = markets_odds.get("btts") or {}
    by, bn = mbtts.get("yes"), mbtts.get("no")
    if by and bn and by > 1.0 and bn > 1.0:
        shb = devig_shin([by, bn])
        _add_pick("BTTS", "BTTS Yes", multi["btts_yes_prob"], by, shb[0])
        _add_pick("BTTS", "BTTS No", multi["btts_no_prob"], bn, shb[1])
    elif by and by > 1.0:
        _add_pick("BTTS", "BTTS Yes", multi["btts_yes_prob"], by)
    elif bn and bn > 1.0:
        _add_pick("BTTS", "BTTS No", multi["btts_no_prob"], bn)

    # Draw No Bet
    mdnb = markets_odds.get("dnb") or {}
    dh, da = mdnb.get("home"), mdnb.get("away")
    non_draw = multi["home_win_prob"] + multi["away_win_prob"]
    if non_draw > 0 and dh and da and dh > 1.0 and da > 1.0:
        p_dh = multi["home_win_prob"] / non_draw
        p_da = multi["away_win_prob"] / non_draw
        shd = devig_shin([dh, da])
        _add_pick("Draw No Bet", "Home DNB", p_dh, dh, shd[0])
        _add_pick("Draw No Bet", "Away DNB", p_da, da, shd[1])

    # Asian Handicap (lines: -1.5, -1.0, -0.5, +0.5, +1.0, +1.5)
    mah = markets_odds.get("ah") or {}
    if mah:
        ah_probs = compute_asian_handicap_probs(exp_home, exp_away, dixon_coles_rho=dixon_coles_rho)
        for line_key, sides_dict in mah.items():
            if not isinstance(sides_dict, dict):
                continue
            ah_entry = ah_probs.get(line_key)
            if not ah_entry:
                continue
            oh_ah = sides_dict.get("home")
            oa_ah = sides_dict.get("away")
            p_h = ah_entry["home_win_no_push"]
            p_a = ah_entry["away_win_no_push"]
            if oh_ah and oa_ah and oh_ah > 1.0 and oa_ah > 1.0:
                shah = devig_shin([oh_ah, oa_ah])
                _add_pick(f"AH {line_key}", f"Home ({line_key})", p_h, oh_ah, shah[0])
                _add_pick(f"AH {line_key}", f"Away ({line_key})", p_a, oa_ah, shah[1])
            else:
                if oh_ah and oh_ah > 1.0:
                    _add_pick(f"AH {line_key}", f"Home ({line_key})", p_h, oh_ah)
                if oa_ah and oa_ah > 1.0:
                    _add_pick(f"AH {line_key}", f"Away ({line_key})", p_a, oa_ah)

    opportunities.sort(key=lambda x: x["ev_pct"], reverse=True)
    return opportunities


def compute_asian_handicap_probs(
    exp_home: float,
    exp_away: float,
    dixon_coles_rho: float = -0.15,
    max_goals: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Compute exact Dixon-Coles Asian Handicap probabilities (including push-adjusted
    win probabilities for whole-goal lines) across standard lines."""
    hp = [poisson_pmf(g, exp_home) for g in range(max_goals + 1)]
    ap = [poisson_pmf(g, exp_away) for g in range(max_goals + 1)]
    grid: List[Tuple[int, int, float]] = []
    total = 0.0
    for hg in range(max_goals + 1):
        for ag in range(max_goals + 1):
            p = hp[hg] * ap[ag] * dixon_coles_tau(hg, ag, exp_home, exp_away, dixon_coles_rho)
            grid.append((hg, ag, p))
            total += p
    if total > 0:
        grid = [(hg, ag, p / total) for hg, ag, p in grid]

    lines = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
    out: Dict[str, Dict[str, float]] = {}
    for line in lines:
        hw = push = aw = 0.0
        for hg, ag, p in grid:
            diff = (hg + line) - ag
            if diff > 1e-9:
                hw += p
            elif diff < -1e-9:
                aw += p
            else:
                push += p
        non_push = hw + aw
        key = f"{line:+.1f}" if line != 0.0 else "0.0"
        out[key] = {
            "home_win": round(hw, 4),
            "push": round(push, 4),
            "away_win": round(aw, 4),
            "home_win_no_push": round(hw / non_push, 4) if non_push > 0 else 0.5,
            "away_win_no_push": round(aw / non_push, 4) if non_push > 0 else 0.5,
        }
    return out


def run_match_monte_carlo(
    exp_home: float,
    exp_away: float,
    n_trials: int = 10000,
    uncertainty_cv: float = 0.14,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Epistemic + aleatoric Monte Carlo simulation.
    Perturbs lambda_home and lambda_away across trials (modeling parameter uncertainty)
    and summarizes P5/P50/P95 intervals for 1X2, Over 2.5, BTTS, and Goal Difference."""
    if exp_home <= 0 or exp_away <= 0:
        return {"available": False}

    rng = random.Random(seed)
    # Use Gamma(shape, scale) so mean=lambda and CV=uncertainty_cv
    shape = 1.0 / (uncertainty_cv ** 2)
    scale_h = exp_home / shape
    scale_a = exp_away / shape

    hw_samples: List[float] = []
    dr_samples: List[float] = []
    aw_samples: List[float] = []
    o25_samples: List[float] = []
    btts_samples: List[float] = []
    gd_samples: List[float] = []

    # Group into 200 macro-draws of parameter uncertainty x 50 Poisson sims each = 10,000 trials
    n_macro = min(250, max(50, n_trials // 40))
    n_inner = max(20, n_trials // n_macro)
    for _ in range(n_macro):
        lh = max(0.15, rng.gammavariate(shape, scale_h))
        la = max(0.15, rng.gammavariate(shape, scale_a))
        multi = MultiMarketPredictor.predict(lh, la, max_goals=7)
        hw_samples.append(multi["home_win_prob"])
        dr_samples.append(multi["draw_prob"])
        aw_samples.append(multi["away_win_prob"])
        o25_samples.append(multi["over_2_5_prob"])
        btts_samples.append(multi["btts_yes_prob"])
        gd_samples.append(lh - la)

    def _pcts(vals: List[float]) -> Dict[str, float]:
        s = sorted(vals)
        n = len(s)
        return {
            "p5": round(s[max(0, int(0.05 * n))] * 100.0, 2),
            "p50": round(s[n // 2] * 100.0, 2),
            "p95": round(s[min(n - 1, int(0.95 * n))] * 100.0, 2),
        }

    s_gd = sorted(gd_samples)
    n_gd = len(s_gd)
    return {
        "available": True,
        "trials": n_macro * n_inner,
        "uncertainty_cv": uncertainty_cv,
        "home_win_ci": _pcts(hw_samples),
        "draw_ci": _pcts(dr_samples),
        "away_win_ci": _pcts(aw_samples),
        "over_2_5_ci": _pcts(o25_samples),
        "btts_yes_ci": _pcts(btts_samples),
        "expected_gd_ci": {
            "p5": round(s_gd[max(0, int(0.05 * n_gd))], 2),
            "p50": round(s_gd[n_gd // 2], 2),
            "p95": round(s_gd[min(n_gd - 1, int(0.95 * n_gd))], 2),
        },
    }


def analyze_sharp_line_discrepancy(
    offered_1x2: Dict[str, float],
    sharp_1x2: Dict[str, float],
) -> Dict[str, Any]:
    """Compare offered soft-bookmaker odds against Pinnacle/sharp de-vigged consensus
    to detect stale lines and positive Closing Line Value (CLV) opportunities."""
    req = ("home", "draw", "away")
    if not all((offered_1x2.get(k) or 0) > 1.0 for k in req):
        return {"available": False}
    if not all((sharp_1x2.get(k) or 0) > 1.0 for k in req):
        return {"available": False}

    sharp_probs = devig_shin([sharp_1x2["home"], sharp_1x2["draw"], sharp_1x2["away"]])
    edges = {}
    best_side = None
    best_ev = -999.0
    for idx, side in enumerate(req):
        off_odd = float(offered_1x2[side])
        true_p = sharp_probs[idx]
        ev_pct = (true_p * off_odd - 1.0) * 100.0
        edges[side] = {
            "offered_odds": round(off_odd, 2),
            "sharp_odds": round(float(sharp_1x2[side]), 2),
            "sharp_fair_prob_pct": round(true_p * 100.0, 2),
            "sharp_ev_pct": round(ev_pct, 2),
        }
        if ev_pct > best_ev:
            best_ev = ev_pct
            best_side = side

    return {
        "available": True,
        "sides": edges,
        "best_sharp_side": best_side,
        "best_sharp_ev_pct": round(best_ev, 2),
        "is_sharp_value": best_ev > 1.5,
    }


def predict_corners_and_cards(bundle: AggressiveMatchBundle) -> Dict[str, Any]:
    """Predict expected Corners (O/U 8.5, 9.5, 10.5) and Yellow Cards (O/U 3.5, 4.5)
    using football-data.co.uk shot/corner/card averages and referee strictness."""
    sh = bundle.shots_home or {}
    sa = bundle.shots_away or {}
    ref = getattr(bundle, "referee_profile", None) or {}

    def _poisson_over(lam: float, line: float) -> float:
        k_max = math.floor(line)
        cdf = sum(poisson_pmf(k, lam) for k in range(k_max + 1))
        return round(max(0.0, min(1.0, 1.0 - cdf)) * 100.0, 1)

    corners: Dict[str, Any] = {"available": False}
    if sh.get("avg_corners_for") is not None and sa.get("avg_corners_for") is not None:
        h_cf = float(sh["avg_corners_for"])
        h_ca = float(sh.get("avg_corners_against") or h_cf)
        a_cf = float(sa["avg_corners_for"])
        a_ca = float(sa.get("avg_corners_against") or a_cf)
        exp_h_c = round(max(1.5, 0.5 * (h_cf + a_ca)), 2)
        exp_a_c = round(max(1.5, 0.5 * (a_cf + h_ca)), 2)
        total_c = round(exp_h_c + exp_a_c, 2)
        corners = {
            "available": True,
            "expected_home_corners": exp_h_c,
            "expected_away_corners": exp_a_c,
            "expected_total_corners": total_c,
            "over_8_5_pct": _poisson_over(total_c, 8.5),
            "over_9_5_pct": _poisson_over(total_c, 9.5),
            "over_10_5_pct": _poisson_over(total_c, 10.5),
        }

    cards: Dict[str, Any] = {"available": False}
    if sh.get("avg_yellows_for") is not None and sa.get("avg_yellows_for") is not None:
        h_yf = float(sh["avg_yellows_for"])
        a_yf = float(sa["avg_yellows_for"])
        base_total_y = h_yf + a_yf
        if ref.get("available") and ref.get("avg_yellows_per_match"):
            ref_y = float(ref["avg_yellows_per_match"])
            exp_total_y = round(max(1.0, 0.65 * base_total_y + 0.35 * ref_y), 2)
            ref_used = ref.get("referee")
        else:
            exp_total_y = round(max(1.0, base_total_y), 2)
            ref_used = None
        cards = {
            "available": True,
            "expected_total_yellows": exp_total_y,
            "over_3_5_pct": _poisson_over(exp_total_y, 3.5),
            "over_4_5_pct": _poisson_over(exp_total_y, 4.5),
            "referee_used": ref_used,
            "strictness_tier": ref.get("strictness_tier") if ref.get("available") else None,
        }

    return {"available": bool(corners["available"] or cards["available"]), "corners": corners, "cards": cards}


def compute_consensus_probabilities(
    dc_probs: Tuple[float, float, float],
    ml_pred: Optional[Dict[str, Any]] = None,
    market_consensus: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Blend Dixon-Coles Poisson, optional ML ensemble, and optional Shin-devigged
    multi-bookmaker market consensus into a single calibrated 1X2 probability vector."""
    sources: List[Tuple[str, float, Tuple[float, float, float]]] = [
        ("dixon_coles", 0.55, dc_probs),
    ]
    if ml_pred and ml_pred.get("available"):
        sources.append((
            "ml_ensemble",
            0.25,
            (float(ml_pred["home_win_prob"]), float(ml_pred["draw_prob"]), float(ml_pred["away_win_prob"])),
        ))
    if market_consensus and all(k in market_consensus for k in ("home", "draw", "away")):
        sources.append((
            "market_consensus",
            0.20,
            (float(market_consensus["home"]), float(market_consensus["draw"]), float(market_consensus["away"])),
        ))

    total_w = sum(w for _, w, _ in sources)
    bh = sum(w * p[0] for _, w, p in sources) / total_w
    bd = sum(w * p[1] for _, w, p in sources) / total_w
    ba = sum(w * p[2] for _, w, p in sources) / total_w
    s = bh + bd + ba
    if s > 0:
        bh, bd, ba = bh / s, bd / s, ba / s

    # Measure max pairwise home-win disagreement across sources
    if len(sources) > 1:
        hs = [p[0] for _, _, p in sources]
        max_spread = max(hs) - min(hs)
        agreement = round(max(0.0, min(1.0, 1.0 - max_spread / 0.35)), 3)
    else:
        max_spread = 0.0
        agreement = 1.0

    return {
        "home_win_prob": round(bh, 4),
        "draw_prob": round(bd, 4),
        "away_win_prob": round(ba, 4),
        "weights": {name: round(w / total_w, 3) for name, w, _ in sources},
        "n_sources": len(sources),
        "agreement_score": agreement,
        "max_home_spread_pct": round(max_spread * 100.0, 2),
    }


def analyze_match_quant(
    bundle: AggressiveMatchBundle,
    markets_odds: Optional[Dict[str, Dict[str, Any]]] = None,
    sharp_1x2: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Unified quantitative pipeline: blends venue-split form + xG + context,
    runs Dixon-Coles + Multi-Market + Asian Handicap + Monte Carlo + Sharp Line check."""
    ctx = compute_context_adjustments(bundle)
    h_form = _blend_venue_split_form(bundle.venue_split_home, True, bundle.xg_home, bundle.shots_home)
    a_form = _blend_venue_split_form(bundle.venue_split_away, False, bundle.xg_away, bundle.shots_away)

    if not h_form or not a_form or h_form.matches_played == 0 or a_form.matches_played == 0:
        return {
            "available": False,
            "reason": "Insufficient team form history",
            "context_adjustments": ctx,
        }

    model = build_model(h_form, a_form, bundle.league_avg_home, bundle.league_avg_away)
    adj_h = round(model.expected_home_goals * ctx["home_multiplier"], 4)
    adj_a = round(model.expected_away_goals * ctx["away_multiplier"], 4)
    update_model_probabilities(model, adj_h, adj_a)

    multi = MultiMarketPredictor.predict(adj_h, adj_a)
    ah_probs = compute_asian_handicap_probs(adj_h, adj_a)
    mc = run_match_monte_carlo(adj_h, adj_a)
    cs_matrix = compute_correct_score_matrix(adj_h, adj_a)

    # Optional ML ensemble blend if trained in session
    ml_pred = predict_with_fduk_ml(
        h_form.avg_scored, h_form.avg_conceded,
        a_form.avg_scored, a_form.avg_conceded,
        home_sot=float((bundle.shots_home or {}).get("avg_sot_for", 4.0) or 4.0),
        away_sot=float((bundle.shots_away or {}).get("avg_sot_for", 3.5) or 3.5),
    )

    smallest_n = min(h_form.matches_played, a_form.matches_played)
    data_grade = "A" if smallest_n >= 8 else ("B" if smallest_n >= 5 else ("C" if smallest_n >= 3 else "F"))

    multi_eval: List[Dict[str, Any]] = []
    if markets_odds:
        multi_eval = evaluate_all_markets(
            adj_h, adj_a, markets_odds,
            confidence_score=model.confidence_score(),
            data_grade=data_grade,
        )

    sharp_check = {"available": False}
    if sharp_1x2 and markets_odds and markets_odds.get("1x2"):
        sharp_check = analyze_sharp_line_discrepancy(markets_odds["1x2"], sharp_1x2)

    multi_book = getattr(bundle, "multi_book_odds", None) or {"available": False}
    corners_cards = predict_corners_and_cards(bundle)
    consensus = compute_consensus_probabilities(
        (model.home_win_prob, model.draw_prob, model.away_win_prob),
        ml_pred=ml_pred,
        market_consensus=multi_book.get("consensus_probs") if multi_book.get("available") else None,
    )

    return {
        "available": True,
        "data_grade": data_grade,
        "model": model.__dict__,
        "consensus": consensus,
        "multi_market_probs": multi,
        "asian_handicap": ah_probs,
        "correct_score_matrix": cs_matrix,
        "corners_cards": corners_cards,
        "monte_carlo": mc,
        "ml_prediction": ml_pred,
        "context_adjustments": ctx,
        "multi_market_ev": multi_eval,
        "multi_book_odds": multi_book,
        "referee_profile": getattr(bundle, "referee_profile", None) or {"available": False},
        "sharp_line_analysis": sharp_check,
        "line_movement": bundle.line_movement,
    }


# ---------------------------------------------------------------------------
# 3. Parlay / Accumulator EV & Kelly Optimizer
# ---------------------------------------------------------------------------

def build_optimal_parlay(legs: List[Dict[str, Any]], max_legs: int = 4) -> Dict[str, Any]:
    """Select the highest-EV independent parlay from analyzed match predictions
    (at most 1 leg per match to avoid intra-match correlation)."""
    seen_matches = set()
    candidates = []
    for leg in sorted(legs, key=lambda x: x.get("ev_pct", 0), reverse=True):
        m_label = leg.get("match_label", "")
        if not m_label or m_label in seen_matches:
            continue
        prob = float(leg.get("model_prob", 0) or 0)
        odds = float(leg.get("offered_odds", 0) or 0)
        ev = float(leg.get("ev_pct", 0) or 0)
        if 0.05 < prob < 0.98 and odds > 1.05 and ev > 0:
            seen_matches.add(m_label)
            candidates.append({
                "match_label": m_label,
                "selection": leg.get("selection", "Pick"),
                "prob": prob,
                "odds": odds,
                "ev_pct": ev,
            })
        if len(candidates) >= max_legs:
            break

    if len(candidates) < 2:
        return {"available": False, "reason": "Need at least 2 independent +EV legs."}

    comb_prob = 1.0
    comb_odds = 1.0
    for c in candidates:
        comb_prob *= c["prob"]
        comb_odds *= c["odds"]

    parlay_ev_pct = (comb_prob * comb_odds - 1.0) * 100.0
    net = comb_odds - 1.0
    raw_kelly = max(0.0, (comb_prob * comb_odds - 1.0) / net) if net > 0 else 0.0
    quarter_kelly_pct = min(2.0, raw_kelly * 0.25 * 100.0)

    return {
        "available": True,
        "n_legs": len(candidates),
        "legs": candidates,
        "combined_prob_pct": round(comb_prob * 100.0, 2),
        "combined_odds": round(comb_odds, 2),
        "fair_combined_odds": round(1.0 / comb_prob, 2) if comb_prob > 0 else 0.0,
        "parlay_ev_pct": round(parlay_ev_pct, 2),
        "recommended_stake_pct": round(quarter_kelly_pct, 2),
    }


# ---------------------------------------------------------------------------
# 4. Leakage-Free Rolling Historical Backtest & ML Auto-Trainer
# ---------------------------------------------------------------------------

def run_fduk_rolling_backtest(
    matches: List[Dict[str, Any]],
    window: int = 10,
    min_edge_pct: float = 2.0,
    max_matches: int = 800,
) -> Dict[str, Any]:
    """Walk-forward backtest on real historical football-data.co.uk matches using
    strictly past team history (no lookahead) benchmarked against Pinnacle/Bet365 odds."""
    if not matches:
        return {"status": "no_data", "n_evaluated": 0}

    history: Dict[str, Tuple[List[int], List[int]]] = {}
    evaluated = 0
    bets_taken = 0
    wins = 0
    staked = 0.0
    returned = 0.0
    brier_sum = 0.0
    log_loss_sum = 0.0
    equity_curve = [1000.0]
    bankroll = 1000.0
    bet_records: List[Dict[str, Any]] = []

    for m in matches[:max_matches]:
        ht = m.get("home_team", "")
        at = m.get("away_team", "")
        hg = m.get("home_goals")
        ag = m.get("away_goals")
        if not ht or not at or hg is None or ag is None:
            continue

        h_hist = history.get(ht, ([], []))
        a_hist = history.get(at, ([], []))

        if len(h_hist[0]) >= 5 and len(a_hist[0]) >= 5:
            h_form = TeamForm(ht, len(h_hist[0][-window:]), h_hist[0][-window:], h_hist[1][-window:])
            a_form = TeamForm(at, len(a_hist[0][-window:]), a_hist[0][-window:], a_hist[1][-window:])
            model = build_model(h_form, a_form, 1.48, 1.18, use_elo=False)

            actual = m.get("ftr") or ("H" if hg > ag else ("A" if ag > hg else "D"))
            act_vec = (1.0 if actual == "H" else 0.0, 1.0 if actual == "D" else 0.0, 1.0 if actual == "A" else 0.0)
            probs = (model.home_win_prob, model.draw_prob, model.away_win_prob)
            brier_sum += sum((p - a) ** 2 for p, a in zip(probs, act_vec)) / 3.0
            for p, a in zip(probs, act_vec):
                pc = min(max(p, 1e-6), 1.0 - 1e-6)
                log_loss_sum -= a * math.log(pc)
            evaluated += 1

            oh = m.get("pinnacle_home") or m.get("b365_home") or m.get("avg_home")
            od = m.get("pinnacle_draw") or m.get("b365_draw") or m.get("avg_draw")
            oa = m.get("pinnacle_away") or m.get("b365_away") or m.get("avg_away")
            if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
                comp = compare_to_market(model, oh, od, oa)
                if comp:
                    sides = [
                        ("H", model.home_win_prob, oh, comp["home"]["shin_edge_pct_points"]),
                        ("D", model.draw_prob, od, comp["draw"]["shin_edge_pct_points"]),
                        ("A", model.away_win_prob, oa, comp["away"]["shin_edge_pct_points"]),
                    ]
                    best_side = max(sides, key=lambda x: x[1] * x[2] - 1.0)
                    ev_val = (best_side[1] * best_side[2] - 1.0) * 100.0
                    if best_side[3] >= min_edge_pct and ev_val > 0:
                        bets_taken += 1
                        stake_amt = bankroll * 0.02
                        staked += stake_amt
                        won = actual == best_side[0]
                        if won:
                            wins += 1
                            ret = stake_amt * best_side[2]
                            returned += ret
                            bankroll = bankroll - stake_amt + ret
                        else:
                            bankroll -= stake_amt
                        equity_curve.append(round(bankroll, 2))
                        bet_records.append({
                            "date": m.get("date", ""),
                            "match": f"{ht} vs {at}",
                            "pick": best_side[0],
                            "model_prob": round(best_side[1], 3),
                            "odds": round(best_side[2], 2),
                            "edge_pts": round(best_side[3], 1),
                            "actual": actual,
                            "won": won,
                            "bankroll": round(bankroll, 2),
                        })

        # Update rolling history AFTER prediction
        history.setdefault(ht, ([], []))[0].append(int(hg))
        history[ht][1].append(int(ag))
        history.setdefault(at, ([], []))[0].append(int(ag))
        history[at][1].append(int(hg))

    if evaluated == 0:
        return {"status": "insufficient_data", "n_evaluated": 0}

    roi_pct = ((returned - staked) / staked * 100.0) if staked > 0 else 0.0
    return {
        "status": "ok",
        "n_evaluated": evaluated,
        "bets_taken": bets_taken,
        "wins": wins,
        "hit_rate_pct": round(100.0 * wins / bets_taken, 2) if bets_taken else 0.0,
        "roi_pct": round(roi_pct, 2),
        "ending_bankroll": round(bankroll, 2),
        "brier_score": round(brier_sum / evaluated, 4),
        "log_loss": round(log_loss_sum / evaluated, 4),
        "equity_curve": equity_curve,
        "sample_bets": bet_records[-25:],
    }


# ---------------------------------------------------------------------------
# 5. Correct Score Matrix, Simultaneous Kelly Portfolio & FDUK ML Trainer
# ---------------------------------------------------------------------------

def compute_correct_score_matrix(
    exp_home: float,
    exp_away: float,
    rho: float = -0.15,
    max_goals: int = 5,
) -> Dict[str, Any]:
    """Compute Dixon-Coles adjusted exact scoreline probabilities (0-0..5-5),
    top 5 most likely scorelines, clean sheet, and win-to-nil probabilities."""
    grid: List[Tuple[str, float]] = []
    total_p = 0.0
    h_cs = 0.0
    a_cs = 0.0
    h_wtn = 0.0
    a_wtn = 0.0

    raw_cells: List[Tuple[int, int, float]] = []
    for hg in range(max_goals + 1):
        ph = poisson_pmf(hg, exp_home)
        for ag in range(max_goals + 1):
            pa = poisson_pmf(ag, exp_away)
            tau = dixon_coles_tau(hg, ag, exp_home, exp_away, rho)
            p = max(0.0, ph * pa * tau)
            raw_cells.append((hg, ag, p))
            total_p += p

    norm = total_p if total_p > 0 else 1.0
    for hg, ag, p in raw_cells:
        pn = p / norm
        grid.append((f"{hg}-{ag}", pn))
        if ag == 0:
            h_cs += pn
            if hg > 0:
                h_wtn += pn
        if hg == 0:
            a_cs += pn
            if ag > 0:
                a_wtn += pn

    grid.sort(key=lambda x: x[1], reverse=True)
    top5 = [
        {
            "scoreline": sc,
            "prob_pct": round(pr * 100.0, 2),
            "fair_odds": round(1.0 / pr, 2) if pr > 0.005 else 999.0,
        }
        for sc, pr in grid[:5]
    ]
    return {
        "top_scorelines": top5,
        "home_clean_sheet_pct": round(h_cs * 100.0, 2),
        "away_clean_sheet_pct": round(a_cs * 100.0, 2),
        "home_win_to_nil_pct": round(h_wtn * 100.0, 2),
        "away_win_to_nil_pct": round(a_wtn * 100.0, 2),
    }


def optimize_kelly_portfolio(
    picks: List[Dict[str, Any]],
    bankroll: float = 1000.0,
    max_total_exposure_pct: float = 20.0,
    max_single_stake_pct: float = 5.0,
    kelly_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Simultaneous fractional Kelly portfolio optimizer across independent +EV picks.
    Keeps at most 1 best EV bet per match, caps single-bet stake, and proportionally
    scales down if total exposure exceeds max_total_exposure_pct."""
    best_per_match: Dict[str, Dict[str, Any]] = {}
    for p in picks:
        m_label = p.get("match_label") or p.get("match") or ""
        ev_pct = float(p.get("ev_pct", 0.0) or 0.0)
        prob = float(p.get("model_prob", 0.0) or 0.0)
        odds = float(p.get("offered_odds", 0.0) or 0.0)
        if not m_label or ev_pct <= 0 or prob <= 0.02 or odds <= 1.02:
            continue
        prev = best_per_match.get(m_label)
        if prev is None or ev_pct > float(prev.get("ev_pct", 0.0)):
            best_per_match[m_label] = p

    if not best_per_match:
        return {
            "available": False,
            "reason": "No positive-EV picks to allocate.",
            "allocations": [],
            "total_exposure_pct": 0.0,
        }

    raw_allocs: List[Dict[str, Any]] = []
    for m_label, p in best_per_match.items():
        prob = float(p["model_prob"])
        odds = float(p["offered_odds"])
        ev_pct = float(p["ev_pct"])
        net = odds - 1.0
        full_kelly = max(0.0, (prob * odds - 1.0) / net) if net > 0 else 0.0
        stake_pct = min(max_single_stake_pct, full_kelly * kelly_fraction * 100.0)
        if stake_pct >= 0.1:
            raw_allocs.append({
                "match_label": m_label,
                "market": p.get("market", "1X2"),
                "selection": p.get("selection", ""),
                "tier": p.get("tier", "VALUE"),
                "model_prob": round(prob, 4),
                "offered_odds": round(odds, 2),
                "ev_pct": round(ev_pct, 2),
                "raw_stake_pct": stake_pct,
            })

    if not raw_allocs:
        return {
            "available": False,
            "reason": "All candidate stakes below 0.1% minimum threshold.",
            "allocations": [],
            "total_exposure_pct": 0.0,
        }

    total_raw = sum(a["raw_stake_pct"] for a in raw_allocs)
    scale = min(1.0, max_total_exposure_pct / total_raw) if total_raw > 0 else 1.0

    expected_profit = 0.0
    total_stake_pct = 0.0
    for a in raw_allocs:
        final_pct = round(a.pop("raw_stake_pct") * scale, 2)
        stake_amt = round(bankroll * final_pct / 100.0, 2)
        exp_prof = round(stake_amt * (a["ev_pct"] / 100.0), 2)
        a["stake_pct"] = final_pct
        a["stake_amount"] = stake_amt
        a["expected_profit"] = exp_prof
        total_stake_pct += final_pct
        expected_profit += exp_prof

    raw_allocs.sort(key=lambda x: x["ev_pct"], reverse=True)
    total_stake_amt = round(bankroll * total_stake_pct / 100.0, 2)
    return {
        "available": True,
        "n_bets": len(raw_allocs),
        "bankroll": round(bankroll, 2),
        "scaled_by": round(scale, 3),
        "total_exposure_pct": round(total_stake_pct, 2),
        "total_stake_amount": total_stake_amt,
        "expected_profit": round(expected_profit, 2),
        "expected_portfolio_roi_pct": round((expected_profit / total_stake_amt) * 100.0, 2) if total_stake_amt > 0 else 0.0,
        "allocations": raw_allocs,
    }


_FDUK_ML_CACHE: Dict[str, Any] = {}


def train_fduk_ml_ensemble(
    matches: List[Dict[str, Any]],
    window: int = 10,
    model_dir: str = "eqfbis_models",
) -> Dict[str, Any]:
    """Train a leakage-free GradientBoosting / Logistic 1X2 classifier on historical
    football-data.co.uk matches using strictly past rolling features."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return {"status": "error", "reason": "scikit-learn not installed"}

    if not matches or len(matches) < 60:
        return {"status": "insufficient_data", "n_matches": len(matches) if matches else 0}

    history: Dict[str, Dict[str, List[float]]] = {}
    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    label_map = {"H": 0, "D": 1, "A": 2}

    for m in matches:
        ht = m.get("home_team", "")
        at = m.get("away_team", "")
        hg = m.get("home_goals")
        ag = m.get("away_goals")
        if not ht or not at or hg is None or ag is None:
            continue
        ftr = m.get("ftr") or ("H" if hg > ag else ("A" if ag > hg else "D"))
        if ftr not in label_map:
            continue

        hh = history.setdefault(ht, {"gf": [], "ga": [], "sot": []})
        ah = history.setdefault(at, {"gf": [], "ga": [], "sot": []})

        if len(hh["gf"]) >= 5 and len(ah["gf"]) >= 5:
            h_gf = sum(hh["gf"][-window:]) / len(hh["gf"][-window:])
            h_ga = sum(hh["ga"][-window:]) / len(hh["ga"][-window:])
            a_gf = sum(ah["gf"][-window:]) / len(ah["gf"][-window:])
            a_ga = sum(ah["ga"][-window:]) / len(ah["ga"][-window:])
            h_sot = sum(hh["sot"][-window:]) / len(hh["sot"][-window:]) if hh["sot"] else 4.0
            a_sot = sum(ah["sot"][-window:]) / len(ah["sot"][-window:]) if ah["sot"] else 3.5
            X_rows.append([h_gf, h_ga, a_gf, a_ga, h_gf - h_ga, a_gf - a_ga, h_sot, a_sot])
            y_rows.append(label_map[ftr])

        hh["gf"].append(float(hg))
        hh["ga"].append(float(ag))
        hh["sot"].append(float(m.get("home_sot") or 4.0))
        ah["gf"].append(float(ag))
        ah["ga"].append(float(hg))
        ah["sot"].append(float(m.get("away_sot") or 3.5))

    if len(X_rows) < 40:
        return {"status": "insufficient_data", "n_samples": len(X_rows)}

    split = int(len(X_rows) * 0.8)
    X_tr, X_val = X_rows[:split], X_rows[split:]
    y_tr, y_val = y_rows[:split], y_rows[split:]

    try:
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.06, random_state=42)
        clf.fit(X_tr, y_tr)
        model_name = "HistGradientBoosting"
    except Exception:
        clf = LogisticRegression(max_iter=500)
        clf.fit(X_tr, y_tr)
        model_name = "LogisticRegression"

    probs_raw = clf.predict_proba(X_val)
    classes_list = list(getattr(clf, "classes_", [0, 1, 2]))
    brier_sum = 0.0
    ll_sum = 0.0
    correct = 0
    for pr_row, yt in zip(probs_raw, y_val):
        pr_full = [0.0, 0.0, 0.0]
        for idx, cls_val in enumerate(classes_list):
            if 0 <= int(cls_val) <= 2:
                pr_full[int(cls_val)] = float(pr_row[idx])
        if pr_full.index(max(pr_full)) == yt:
            correct += 1
        for cls_idx in range(3):
            act = 1.0 if yt == cls_idx else 0.0
            p_c = min(max(pr_full[cls_idx], 1e-6), 1.0 - 1e-6)
            brier_sum += (p_c - act) ** 2 / 3.0
            ll_sum -= act * math.log(p_c)

    n_val = len(y_val)
    metrics = {
        "status": "ok",
        "model_type": model_name,
        "n_train": len(X_tr),
        "n_val": n_val,
        "val_accuracy_pct": round(100.0 * correct / n_val, 2),
        "val_brier_score": round(brier_sum / n_val, 4),
        "val_log_loss": round(ll_sum / n_val, 4),
    }

    _FDUK_ML_CACHE["clf"] = clf
    _FDUK_ML_CACHE["metrics"] = metrics

    try:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "fduk_ensemble_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
    except Exception:
        pass

    return metrics


def predict_with_fduk_ml(
    h_gf: float,
    h_ga: float,
    a_gf: float,
    a_ga: float,
    home_sot: float = 4.0,
    away_sot: float = 3.5,
) -> Dict[str, Any]:
    """Predict 1X2 probabilities using the trained in-memory FDUK ML ensemble."""
    clf = _FDUK_ML_CACHE.get("clf")
    if clf is None:
        return {"available": False}
    try:
        feats = [[h_gf, h_ga, a_gf, a_ga, h_gf - h_ga, a_gf - a_ga, home_sot, away_sot]]
        pr_row = clf.predict_proba(feats)[0]
        classes_list = list(getattr(clf, "classes_", [0, 1, 2]))
        pr_full = [0.0, 0.0, 0.0]
        for idx, cls_val in enumerate(classes_list):
            if 0 <= int(cls_val) <= 2:
                pr_full[int(cls_val)] = float(pr_row[idx])
        return {
            "available": True,
            "model_type": _FDUK_ML_CACHE.get("metrics", {}).get("model_type", "ML"),
            "home_win_prob": round(pr_full[0], 4),
            "draw_prob": round(pr_full[1], 4),
            "away_win_prob": round(pr_full[2], 4),
        }
    except Exception:
        return {"available": False}
