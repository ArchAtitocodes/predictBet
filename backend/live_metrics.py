"""Live Brier/log-loss tracking with immutable prediction records."""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from typing import Any, Dict

try:
    from .performance import TTLCache, bootstrap_database_indexes
except ImportError:
    from performance import TTLCache, bootstrap_database_indexes

_logger = logging.getLogger(__name__)


class LiveMetricsStore:
    def __init__(self, db_path: str = "eqfbis_live_metrics.sqlite3",
                 calibration_db_path: str | None = None):
        self.db_path = db_path
        self.calibration_db_path = calibration_db_path
        self._lock = threading.Lock()
        self._metrics_cache = TTLCache(max_size=64, default_ttl=2.0)
        with sqlite3.connect(db_path, timeout=15.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    probabilities TEXT NOT NULL,
                    actual_result TEXT,
                    settled_at REAL
                )
            """)
        bootstrap_database_indexes(db_path)

    def record(self, model_name: str, probabilities: Dict[str, float]) -> int:
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                cur = conn.execute(
                    "INSERT INTO live_predictions(created_at,model_name,probabilities) VALUES(?,?,?)",
                    (time.time(), model_name, json.dumps(probabilities, sort_keys=True)),
                )
                self._metrics_cache.clear()
                return cur.lastrowid or 0

    def settle(self, prediction_id: int, actual_result: str):
        if actual_result not in ("H", "D", "A"):
            raise ValueError("actual_result must be H, D, or A")
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                row = conn.execute(
                    "SELECT model_name,probabilities FROM live_predictions WHERE id=?",
                    (prediction_id,),
                ).fetchone()
                cur = conn.execute(
                    "UPDATE live_predictions SET actual_result=?,settled_at=? WHERE id=? AND actual_result IS NULL",
                    (actual_result, time.time(), prediction_id),
                )
                if cur.rowcount != 1:
                    raise ValueError("prediction not pending or does not exist")
        self._metrics_cache.clear()
        calibration_result = {"calibration_recorded": False, "calibration_error": None}
        if self.calibration_db_path and row:
            try:
                from .calibration import CalibrationManager, CalibrationSample
            except ImportError:
                from calibration import CalibrationManager, CalibrationSample
            try:
                model_name, raw_probabilities = row
                probabilities = json.loads(raw_probabilities)
                manager = CalibrationManager(db_path=self.calibration_db_path)
                for outcome in ("H", "D", "A"):
                    manager.store.add_sample(CalibrationSample(
                        model_prob=float(probabilities.get(outcome, 0.0)),
                        actual=1 if actual_result == outcome else 0,
                        outcome=outcome,
                        model_name=model_name,
                    ))
                calibration_result["calibration_recorded"] = True
            except Exception as exc:
                calibration_result["calibration_error"] = str(exc)
                _logger.error("Calibration recording failed after live settlement: %s", exc)
        return calibration_result

    def metrics(self, model_name: str | None = None) -> Dict[str, Any]:
        cache_key = f"metrics:{model_name or '*'}"
        cached = self._metrics_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        sql = "SELECT probabilities,actual_result FROM live_predictions WHERE actual_result IS NOT NULL"
        params = ()
        if model_name:
            sql += " AND model_name=?"
            params = (model_name,)
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                rows = conn.execute(sql, params).fetchall()
        if not rows:
            return {"status": "no_data", "n": 0, "brier_score": None, "log_loss": None}
        brier = 0.0
        log_loss = 0.0
        for raw, actual in rows:
            probs = json.loads(raw)
            target = {"H": (1, 0, 0), "D": (0, 1, 0), "A": (0, 0, 1)}[actual]
            values = [float(probs.get(k, 0.0)) for k in ("H", "D", "A")]
            brier += sum((values[i] - target[i]) ** 2 for i in range(3)) / 3
            p = max(min(values[{"H": 0, "D": 1, "A": 2}[actual]], 1 - 1e-6), 1e-6)
            log_loss += -math.log(p)
        n = len(rows)
        result = {
            "status": "ok" if n >= 20 else "insufficient_data",
            "n": n,
            "brier_score": round(brier / n, 4),
            "log_loss": round(log_loss / n, 4),
        }
        self._metrics_cache.set(cache_key, result)
        return result
