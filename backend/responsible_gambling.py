"""Responsible gambling controls: limits, cooling-off, and explicit refusal."""
from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any, Dict

try:
    from .performance import bootstrap_database_indexes
except ImportError:
    from performance import bootstrap_database_indexes


class ResponsibleGamblingStore:
    def __init__(self, db_path: str = "eqfbis_responsible.sqlite3"):
        self.db_path = db_path
        self._lock = threading.Lock()
        with sqlite3.connect(db_path, timeout=15.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS controls (
                    user_id TEXT PRIMARY KEY,
                    session_limit_minutes INTEGER NOT NULL DEFAULT 0,
                    loss_limit_amount REAL NOT NULL DEFAULT 0,
                    cooling_off_until REAL NOT NULL DEFAULT 0,
                    session_started_at REAL NOT NULL DEFAULT 0,
                    current_loss REAL NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
            """)
        bootstrap_database_indexes(db_path)

    def set_limits(self, user_id: str, session_limit_minutes: int = 0, loss_limit_amount: float = 0):
        if session_limit_minutes < 0 or loss_limit_amount < 0:
            raise ValueError("limits cannot be negative")
        now = time.time()
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute("""
                    INSERT INTO controls(user_id,session_limit_minutes,loss_limit_amount,session_started_at,updated_at)
                    VALUES(?,?,?,?,?)
                    ON CONFLICT(user_id) DO UPDATE SET session_limit_minutes=?,loss_limit_amount=?,session_started_at=?,updated_at=?
                """, (user_id, session_limit_minutes, loss_limit_amount, now, now,
                      session_limit_minutes, loss_limit_amount, now, now))

    def cool_off(self, user_id: str, hours: float):
        if hours <= 0:
            raise ValueError("cool-off hours must be positive")
        until = time.time() + hours * 3600
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute("""
                    INSERT INTO controls(user_id,cooling_off_until,updated_at) VALUES(?,?,?)
                    ON CONFLICT(user_id) DO UPDATE SET cooling_off_until=?,updated_at=?
                """, (user_id, until, time.time(), until, time.time()))

    def record_loss(self, user_id: str, amount: float):
        if amount < 0:
            raise ValueError("loss cannot be negative")
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute("""
                    INSERT INTO controls(user_id,current_loss,updated_at) VALUES(?,?,?)
                    ON CONFLICT(user_id) DO UPDATE SET current_loss=current_loss+?,updated_at=?
                """, (user_id, amount, time.time(), amount, time.time()))

    def check(self, user_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                row = conn.execute(
                    "SELECT session_limit_minutes,loss_limit_amount,cooling_off_until,session_started_at,current_loss FROM controls WHERE user_id=?",
                    (user_id,),
                ).fetchone()
        if not row:
            return {"allowed": True, "reasons": [], "disclaimer": "Statistical estimates are not guarantees."}
        session_limit, loss_limit, cool_until, session_start, loss = row
        reasons = []
        if cool_until > now:
            reasons.append("cool_off_active")
        if session_limit and session_start and (now - session_start) / 60 >= session_limit:
            reasons.append("session_limit_reached")
        if loss_limit and loss >= loss_limit:
            reasons.append("loss_limit_reached")
        return {"allowed": not reasons, "reasons": reasons,
                "cooling_off_until": cool_until,
                "session_limit_minutes": session_limit,
                "loss_limit_amount": loss_limit,
                "current_loss": loss,
                "disclaimer": "Statistical estimates are not guarantees. Never stake money you cannot afford to lose."}
