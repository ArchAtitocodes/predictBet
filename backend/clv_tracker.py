"""
PredictBet AI — Closing Line Value (CLV) & Edge Attribution Tracker
===================================================================

Tracks taken odds vs closing odds, settlement results, ROI, Brier score,
and performance breakdowns by market, confidence tier, and league.
Uses safe SQLite connections wrapped with `contextlib.closing` so file
handles are always released promptly on Windows and Linux.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from contextlib import closing
from typing import Any, Dict, List, Optional

try:
    from .performance import bootstrap_database_indexes
except ImportError:
    from performance import bootstrap_database_indexes


class CLVTracker:
    """Thread-safe SQLite store for CLV and realized betting performance."""

    def __init__(self, db_path: str = "eqfbis_clv.sqlite3"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=15.0)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS clv_bets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at REAL NOT NULL,
                        match_label TEXT NOT NULL,
                        league TEXT DEFAULT '',
                        market TEXT DEFAULT '1X2',
                        outcome TEXT NOT NULL,
                        tier TEXT DEFAULT 'VALUE',
                        model_prob REAL NOT NULL,
                        taken_odds REAL NOT NULL,
                        closing_odds REAL,
                        stake REAL NOT NULL,
                        clv_pct REAL,
                        result TEXT,          -- 'WIN', 'LOSS', 'PUSH', or NULL
                        pnl REAL,
                        settled_at REAL
                    )
                    """
                )
                conn.commit()
        bootstrap_database_indexes(self.db_path)

    @staticmethod
    def compute_clv_pct(taken_odds: float, closing_odds: float) -> float:
        """Percentage edge of taken decimal odds relative to closing line."""
        if taken_odds <= 1.0 or closing_odds <= 1.0:
            return 0.0
        return round(((taken_odds / closing_odds) - 1.0) * 100.0, 3)

    def record_bet(
        self,
        match_label: str,
        outcome: str,
        model_prob: float,
        taken_odds: float,
        stake: float,
        closing_odds: Optional[float] = None,
        league: str = "",
        market: str = "1X2",
        tier: str = "VALUE",
    ) -> int:
        clv = self.compute_clv_pct(taken_odds, closing_odds) if closing_odds else None
        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=15.0)) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO clv_bets (
                        created_at, match_label, league, market, outcome, tier,
                        model_prob, taken_odds, closing_odds, stake, clv_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(),
                        match_label,
                        league,
                        market,
                        outcome,
                        tier,
                        float(model_prob),
                        float(taken_odds),
                        float(closing_odds) if closing_odds is not None else None,
                        float(stake),
                        clv,
                    ),
                )
                conn.commit()
                return int(cur.lastrowid)

    def settle_bet(
        self,
        bet_id: int,
        result: str,
        closing_odds: Optional[float] = None,
    ) -> bool:
        norm = result.strip().upper()
        if norm not in ("WIN", "LOSS", "PUSH"):
            raise ValueError("result must be 'WIN', 'LOSS', or 'PUSH'")

        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=15.0)) as conn:
                row = conn.execute(
                    "SELECT taken_odds, stake, closing_odds FROM clv_bets WHERE id = ?",
                    (bet_id,),
                ).fetchone()
                if not row:
                    return False
                taken_odds, stake, existing_close = float(row[0]), float(row[1]), row[2]
                final_close = float(closing_odds) if closing_odds is not None else existing_close
                clv = self.compute_clv_pct(taken_odds, final_close) if final_close else None

                if norm == "WIN":
                    pnl = round(stake * (taken_odds - 1.0), 4)
                elif norm == "LOSS":
                    pnl = round(-stake, 4)
                else:
                    pnl = 0.0

                conn.execute(
                    """
                    UPDATE clv_bets
                    SET result = ?, pnl = ?, closing_odds = ?, clv_pct = ?, settled_at = ?
                    WHERE id = ?
                    """,
                    (norm, pnl, final_close, clv, time.time(), bet_id),
                )
                conn.commit()
                return True

    def report(self) -> Dict[str, Any]:
        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=15.0)) as conn:
                conn.row_factory = sqlite3.Row
                rows = [dict(r) for r in conn.execute("SELECT * FROM clv_bets ORDER BY id DESC").fetchall()]

        total_bets = len(rows)
        settled = [r for r in rows if r["result"] is not None]
        with_clv = [r for r in rows if r["clv_pct"] is not None]

        total_staked = sum(float(r["stake"]) for r in settled)
        total_pnl = sum(float(r["pnl"] or 0.0) for r in settled)
        wins = sum(1 for r in settled if r["result"] == "WIN")
        losses = sum(1 for r in settled if r["result"] == "LOSS")
        decided = wins + losses

        avg_clv = round(sum(float(r["clv_pct"]) for r in with_clv) / len(with_clv), 3) if with_clv else 0.0
        beat_close_pct = (
            round(sum(1 for r in with_clv if float(r["clv_pct"]) > 0.0) / len(with_clv) * 100.0, 2)
            if with_clv
            else 0.0
        )

        # Brier score across decided bets
        brier_terms = [
            (float(r["model_prob"]) - (1.0 if r["result"] == "WIN" else 0.0)) ** 2
            for r in settled
            if r["result"] in ("WIN", "LOSS")
        ]
        brier = round(sum(brier_terms) / len(brier_terms), 4) if brier_terms else None

        by_tier: Dict[str, Dict[str, Any]] = {}
        for r in settled:
            t = r["tier"] or "UNKNOWN"
            bucket = by_tier.setdefault(t, {"bets": 0, "staked": 0.0, "pnl": 0.0, "wins": 0})
            bucket["bets"] += 1
            bucket["staked"] += float(r["stake"])
            bucket["pnl"] += float(r["pnl"] or 0.0)
            if r["result"] == "WIN":
                bucket["wins"] += 1

        for bucket in by_tier.values():
            bucket["roi_pct"] = round((bucket["pnl"] / bucket["staked"]) * 100.0, 2) if bucket["staked"] > 0 else 0.0
            bucket["pnl"] = round(bucket["pnl"], 4)
            bucket["staked"] = round(bucket["staked"], 4)

        return {
            "total_bets": total_bets,
            "settled_bets": len(settled),
            "pending_bets": total_bets - len(settled),
            "wins": wins,
            "losses": losses,
            "hit_rate_pct": round((wins / decided) * 100.0, 2) if decided > 0 else 0.0,
            "total_staked": round(total_staked, 4),
            "total_pnl": round(total_pnl, 4),
            "roi_pct": round((total_pnl / total_staked) * 100.0, 2) if total_staked > 0 else 0.0,
            "avg_clv_pct": avg_clv,
            "beat_closing_line_pct": beat_close_pct,
            "brier_score": brier,
            "by_tier": by_tier,
        }
