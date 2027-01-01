"""Leakage-free chronological walk-forward validation."""
from __future__ import annotations

import math
from typing import Any, Dict, List

try:
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
except ImportError:
    np = None
    IsotonicRegression = None


def walk_forward_validation(records: List[Dict[str, Any]], folds: int = 5) -> Dict[str, Any]:
    if np is None or IsotonicRegression is None:
        return {"status": "unavailable", "reason": "numpy/sklearn unavailable"}
    ordered = sorted(records, key=lambda r: str(r.get("date", "")))
    if len(ordered) < folds * 4:
        return {"status": "insufficient_data", "n": len(ordered), "minimum": folds * 4}
    fold_size = len(ordered) // (folds + 1)
    results = []
    for i in range(1, folds + 1):
        train = ordered[: i * fold_size]
        test = ordered[i * fold_size:(i + 1) * fold_size]
        if not test:
            continue
        calibrators = {}
        for outcome in ("H", "D", "A"):
            labels = [1.0 if r["actual"] == outcome else 0.0 for r in train]
            scores = [float(r["probabilities"].get(outcome, 0.0)) for r in train]
            cal = IsotonicRegression(out_of_bounds="clip")
            cal.fit(scores, labels)
            calibrators[outcome] = cal
        brier = 0.0
        log_loss = 0.0
        for r in test:
            target = {"H": (1, 0, 0), "D": (0, 1, 0), "A": (0, 0, 1)}[r["actual"]]
            probs = [float(calibrators[k].predict([float(r["probabilities"].get(k, 0.0))])[0]) for k in ("H", "D", "A")]
            total = sum(probs) or 1.0
            probs = [p / total for p in probs]
            brier += sum((probs[j] - target[j]) ** 2 for j in range(3)) / 3
            p = max(min(probs[{"H": 0, "D": 1, "A": 2}[r["actual"]]], 1 - 1e-6), 1e-6)
            log_loss += -math.log(p)
        n = len(test)
        results.append({"fold": i, "train_n": len(train), "test_n": n,
                        "brier_score": round(brier / n, 4),
                        "log_loss": round(log_loss / n, 4)})
    return {
        "status": "ok",
        "folds": results,
        "mean_brier": round(sum(r["brier_score"] for r in results) / len(results), 4),
        "mean_log_loss": round(sum(r["log_loss"] for r in results) / len(results), 4),
        "note": "Chronological train/test folds; no future data enters calibration.",
    }
