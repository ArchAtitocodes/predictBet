"""Source-gated football market probability and recommendation engine."""
from __future__ import annotations

import math
from typing import Any

try:
    from .contracts import tier_for_edge, canonical_stake
except ImportError:
    from contracts import tier_for_edge, canonical_stake


def poisson_pmf(k: int, lam: float) -> float:
    if k < 0 or lam < 0:
        return 0.0
    value = math.exp(-lam)
    for i in range(1, k + 1):
        value *= lam / i
    return value


def score_matrix(expected_home: float, expected_away: float, max_goals: int = 10) -> dict[str, float]:
    matrix = {}
    for hg in range(max_goals + 1):
        for ag in range(max_goals + 1):
            matrix[f"{hg}-{ag}"] = poisson_pmf(hg, expected_home) * poisson_pmf(ag, expected_away)
    total = sum(matrix.values())
    if total > 0:
        matrix = {k: v / total for k, v in matrix.items()}
    return matrix


def _matrix_prob(matrix: dict[str, float], predicate) -> float:
    return sum(prob for score, prob in matrix.items() if predicate(*map(int, score.split("-"))))


def full_time_probabilities(matrix: dict[str, float]) -> dict[str, float]:
    home = _matrix_prob(matrix, lambda h, a: h > a)
    draw = _matrix_prob(matrix, lambda h, a: h == a)
    away = _matrix_prob(matrix, lambda h, a: h < a)
    btts = _matrix_prob(matrix, lambda h, a: h >= 1 and a >= 1)
    result = {
        "1": home, "X": draw, "2": away,
        "1X": home + draw, "X2": draw + away, "12": home + away,
        "DNB1": home,
        "DNB2": away,
        "BTTS_Y": btts, "BTTS_N": 1 - btts,
        "BTTS_O25": _matrix_prob(matrix, lambda h, a: h >= 1 and a >= 1 and h + a >= 3),
        "BTTS_U25": _matrix_prob(matrix, lambda h, a: h >= 1 and a >= 1 and h + a <= 2),
        "BTTS_HOME": _matrix_prob(matrix, lambda h, a: h >= 1 and a >= 1 and h > a),
        "BTTS_AWAY": _matrix_prob(matrix, lambda h, a: h >= 1 and a >= 1 and h < a),
        "NO_GOAL": matrix.get("0-0", 0.0),
        "ODD_GOALS": _matrix_prob(matrix, lambda h, a: (h + a) % 2 == 1),
        "EVEN_GOALS": _matrix_prob(matrix, lambda h, a: (h + a) % 2 == 0),
    }
    for threshold in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
        under = _matrix_prob(matrix, lambda h, a, t=threshold: h + a <= int(t - 0.5))
        result[f"O{str(threshold).replace('.', '_')}"] = 1 - under
        result[f"U{str(threshold).replace('.', '_')}"] = under
    for side, index in (("HOME", 0), ("AWAY", 1)):
        for threshold in (0.5, 1.5, 2.5, 3.5):
            over = _matrix_prob(matrix, lambda h, a, i=index, t=threshold: (h if i == 0 else a) >= int(t + 0.5))
            result[f"{side}_O{str(threshold).replace('.', '_')}"] = over
            result[f"{side}_U{str(threshold).replace('.', '_')}"] = 1 - over
        result[f"{side}_WIN_NIL"] = _matrix_prob(matrix, lambda h, a, i=index: (h > a and a == 0) if i == 0 else (a > h and h == 0))
        result[f"{side}_CLEAN"] = _matrix_prob(matrix, lambda h, a, i=index: a == 0 if i == 0 else h == 0)
    for home_goals in range(11):
        for away_goals in range(11):
            score = f"{home_goals}-{away_goals}"
            result[f"CS_{score.replace('-', '_')}"] = matrix.get(score, 0.0)
    for handicap in (-2.5, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
        label = f"{handicap:+g}"
        suffix = label.replace("+", "P").replace("-", "M").replace(".", "_")
        result[f"AH_HOME_{suffix}"] = asian_handicap_probabilities(matrix, handicap, "HOME")
        result[f"AH_AWAY_{suffix}"] = asian_handicap_probabilities(matrix, handicap, "AWAY")
    for adjustment in (-2, -1, 1, 2):
        result[f"EH_HOME_{adjustment}"] = european_handicap_probabilities(matrix, adjustment, "HOME")
        result[f"EH_AWAY_{adjustment}"] = european_handicap_probabilities(matrix, adjustment, "AWAY")
    result["EH_DRAW_M1"] = european_handicap_probabilities(matrix, -1, "DRAW")
    return result


def asian_handicap_probabilities(matrix: dict[str, float], handicap: float, side: str) -> float:
    sign = 1 if side == "HOME" else -1
    quarter = abs(handicap * 2 - round(handicap * 2)) > 1e-9
    if quarter:
        lower = math.floor(handicap * 2) / 2
        upper = math.ceil(handicap * 2) / 2
        return 0.5 * asian_handicap_probabilities(matrix, lower, side) + 0.5 * asian_handicap_probabilities(matrix, upper, side)
    adjusted = lambda h, a: (h - a) + sign * handicap
    win = _matrix_prob(matrix, lambda h, a: adjusted(h, a) > 0)
    push = _matrix_prob(matrix, lambda h, a: adjusted(h, a) == 0)
    return win + push * 0.5


def european_handicap_probabilities(matrix: dict[str, float], adjustment: int, selection: str) -> float:
    def adjusted(h, a):
        if selection == "HOME":
            return h + adjustment - a
        if selection == "AWAY":
            return h - (a + adjustment)
        return h + adjustment - a
    if selection == "HOME":
        return _matrix_prob(matrix, lambda h, a: adjusted(h, a) > 0)
    if selection == "AWAY":
        return _matrix_prob(matrix, lambda h, a: adjusted(h, a) < 0)
    return _matrix_prob(matrix, lambda h, a: adjusted(h, a) == 0)


def exact_source_probabilities(exact_source_data: dict[str, Any], source: str) -> dict[str, float]:
    required = exact_source_data.get(source)
    if not isinstance(required, dict):
        raise ValueError(f"Exact source data required: {source}")
    probabilities = required.get("probabilities")
    if not isinstance(probabilities, dict):
        raise ValueError(f"Exact source data {source} missing probabilities")
    return {str(k): float(v) for k, v in probabilities.items()}


def market_probabilities(expected_home: float, expected_away: float,
                         exact_source_data: dict[str, Any] | None = None,
                         max_goals: int = 10) -> dict[str, Any]:
    matrix = score_matrix(expected_home, expected_away, max_goals)
    probabilities = full_time_probabilities(matrix)
    exact_source_data = exact_source_data or {}
    unavailable = {}
    for source in ("exact_half_data", "exact_goal_sequence", "exact_corners", "exact_cards"):
        try:
            exact = exact_source_probabilities(exact_source_data, source)
            probabilities.update(exact)
        except ValueError as exc:
            unavailable[source] = str(exc)
    return {
        "status": "ok" if not unavailable else "partial",
        "probabilities": probabilities,
        "unavailable": unavailable,
        "source_policy": "Exact source data required; no proxies or fabricated probabilities.",
        "score_matrix": matrix,
    }


def recommend_market(probability: float, odds: float, confidence: int = 50,
                     data_grade: str = "B") -> dict[str, Any]:
    if probability <= 0 or probability >= 1 or odds <= 1:
        return {"status": "NO_BET", "edge": 0.0, "ev": 0.0, "tier": "NO_BET",
                "stake_pct": 0.0, "reason": "Probability or decimal odds invalid."}
    fair_probability = 1 / odds
    edge = probability - fair_probability
    ev = probability * odds - 1
    edge_pct = edge * 100
    tier = tier_for_edge(edge_pct, confidence, data_grade)
    stake = canonical_stake(tier, max(edge, 0.0), odds)
    return {
        "status": "BET" if tier != "NO_BET" and stake["stake_pct"] > 0 else "NO_BET",
        "edge": edge, "edge_pct": edge_pct, "ev": ev, "ev_pct": ev * 100,
        "tier": tier, "stake_pct": stake["stake_pct"], "stake_note": stake["note"],
        "fair_probability": fair_probability,
    }
