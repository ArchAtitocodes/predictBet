"""Canonical prediction, calibration, market, and staking contracts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from backend.calibration import CalibrationManager
    from backend.intelligence import AggressiveStakeEngine, ConfidenceTier
    from backend.aiBetModel.market import devig_shin, expected_value
except Exception:
    from calibration import CalibrationManager
    from intelligence import AggressiveStakeEngine, ConfidenceTier
    from aiBetModel.market import devig_shin, expected_value


@dataclass(frozen=True)
class CanonicalPrediction:
    probabilities: Dict[str, float]
    fair_probabilities: Dict[str, float]
    edge: Dict[str, float]
    ev: Dict[str, float]
    best_outcome: str
    tier: str
    stake_pct: float
    stake_note: str
    disclaimer: str
    calibration: Dict[str, Any]


def normalize_probabilities(probs: Dict[str, float]) -> Dict[str, float]:
    values = {
        "H": max(0.0, float(probs.get("H", probs.get("home", 0.0)) or 0.0)),
        "D": max(0.0, float(probs.get("D", probs.get("draw", 0.0)) or 0.0)),
        "A": max(0.0, float(probs.get("A", probs.get("away", 0.0)) or 0.0)),
    }
    total = sum(values.values())
    if total <= 0:
        return {"H": 1 / 3, "D": 1 / 3, "A": 1 / 3}
    return {k: v / total for k, v in values.items()}


def calibrated_probabilities(model_name: str, probs: Dict[str, float]) -> Dict[str, float]:
    calibrated, _ = calibrated_probabilities_with_state(model_name, probs)
    return calibrated


def calibrated_probabilities_with_state(model_name: str, probs: Dict[str, float]) -> tuple[Dict[str, float], Dict[str, Any]]:
    normalized = normalize_probabilities(probs)
    try:
        manager = CalibrationManager()
        calibrated, state = manager.apply_all_with_status(model_name, normalized)
        return normalize_probabilities(calibrated), state
    except Exception as exc:
        return normalized, {"status": "error", "error": str(exc), "model_name": model_name}


def tier_for_edge(edge_pct: float, confidence: int = 50, data_grade: str = "B") -> str:
    grade = data_grade.upper()
    if grade in ("D", "F") or edge_pct <= 0:
        return "NO_BET"
    if edge_pct > 15 and confidence >= 60 and grade == "A":
        return "LOCK"
    if edge_pct > 8 and confidence >= 50 and grade in ("A", "B"):
        return "STRONG"
    if edge_pct > 3 and confidence >= 35:
        return "VALUE"
    return "LEAN"


def canonical_stake(tier: str, edge_probability: float, odds: float) -> Dict[str, Any]:
    try:
        enum_tier = ConfidenceTier[tier]
    except KeyError:
        enum_tier = ConfidenceTier.NO_BET
    result = AggressiveStakeEngine.suggest(enum_tier, max(float(edge_probability), 0.0), float(odds))
    return {
        "stake_pct": float(result.get("stake_pct", 0.0)),
        "kelly_raw": float(result.get("kelly_raw", 0.0)),
        "tier_cap_pct": float(result.get("tier_cap_pct", 0.0)),
        "note": result.get("note", "No bet recommended."),
    }


def canonical_prediction(
    raw_probabilities: Dict[str, float],
    odds: Dict[str, float],
    *,
    model_name: str = "predictbet-canonical",
    confidence: int = 50,
    data_grade: str = "B",
    apply_calibration: bool = True,
) -> CanonicalPrediction:
    if apply_calibration:
        probs, calibration_state = calibrated_probabilities_with_state(model_name, raw_probabilities)
    else:
        probs = normalize_probabilities(raw_probabilities)
        calibration_state = {"status": "disabled", "model_name": model_name}
    odds_list = [float(odds.get(k, 0) or 0) for k in ("H", "D", "A")]
    if all(o > 1.0 for o in odds_list):
        fair = devig_shin(odds_list)
        fair_probs = {"H": fair[0], "D": fair[1], "A": fair[2]}
        edge = {k: probs[k] - fair_probs[k] for k in ("H", "D", "A")}
        ev = {k: expected_value(probs[k], odds_list[i]) for i, k in enumerate(("H", "D", "A"))}
        best = max(("H", "D", "A"), key=lambda k: edge[k])
        edge_pct = edge[best] * 100
    else:
        fair_probs = {"H": 0.0, "D": 0.0, "A": 0.0}
        edge = {"H": 0.0, "D": 0.0, "A": 0.0}
        ev = {"H": 0.0, "D": 0.0, "A": 0.0}
        best = "NONE"
        edge_pct = 0.0
    tier = tier_for_edge(edge_pct, confidence, data_grade)
    stake = canonical_stake(tier, edge.get(best, 0.0), odds.get(best, 0.0)) if best != "NONE" else {
        "stake_pct": 0.0, "kelly_raw": 0.0, "tier_cap_pct": 0.0,
        "note": "No verified market odds.",
    }
    return CanonicalPrediction(
        probabilities=probs,
        fair_probabilities=fair_probs,
        edge=edge,
        ev=ev,
        best_outcome=best,
        tier=tier,
        stake_pct=stake["stake_pct"],
        stake_note=stake["note"],
        disclaimer="Statistical estimates are not guarantees. Never stake money you cannot afford to lose.",
        calibration=calibration_state,
    )


def canonical_prediction_dict(**kwargs) -> Dict[str, Any]:
    result = canonical_prediction(**kwargs)
    return {
        "probabilities": result.probabilities,
        "fair_probabilities": result.fair_probabilities,
        "edge": result.edge,
        "ev": result.ev,
        "best_outcome": result.best_outcome,
        "tier": result.tier,
        "stake_pct": result.stake_pct,
        "stake_note": result.stake_note,
        "disclaimer": result.disclaimer,
        "calibration": result.calibration,
    }
