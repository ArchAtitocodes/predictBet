"""Per-source freshness, latency, failure, and recovery tracking."""
from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any, Dict, Optional


class SourceStatusStore:
    def __init__(self, db_path: str = "eqfbis_source_status.sqlite3"):
        self.db_path = db_path
        self._lock = threading.Lock()
        with sqlite3.connect(db_path, timeout=15.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS source_status (
                    source TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    last_success REAL,
                    last_failure REAL,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    last_latency_ms REAL,
                    last_error TEXT,
                    updated_at REAL NOT NOT NULL
                )
            """)

    def record_success(self, source: str, latency_ms: Optional[float] = None):
        now = time.time()
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute("""
                    INSERT INTO source_status(source,status,last_success,last_failure,failure_count,last_latency_ms,last_error,updated_at)
                    VALUES(?, 'healthy', ?, NULL, 0, ?, NULL, ?)
                    ON CONFLICT(source) DO UPDATE SET status='healthy', last_success=?,
                    last_latency_ms=COALESCE(?, source_status.last_latency_ms),
                    last_error=NULL, updated_at=?, failure_count=0
                """, (source, now, latency_ms, now, now, latency_ms, now))

    def record_failure(self, source: str, error: Exception | str, latency_ms: Optional[float] = None):
        now = time.time()
        message = str(error)[:500]
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute("""
                    INSERT INTO source_status(source,status,last_success,last_failure,failure_count,last_latency_ms,last_error,updated_at)
                    VALUES(?, 'failed', NULL, ?, 1, ?, ?, ?)
                    ON CONFLICT(source) DO UPDATE SET status='failed', last_failure=?,
                    failure_count=source_status.failure_count+1,
                    last_latency_ms=COALESCE(?, source_status.last_latency_ms),
                    last_error=?, updated_at=?
                """, (source, now, latency_ms, message, now, now, latency_ms, message, now))

    def report(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                rows = conn.execute("SELECT source,status,last_success,last_failure,failure_count,last_latency_ms,last_error,updated_at FROM source_status").fetchall()
        result = {}
        for r in rows:
            age = None if r[2] is None else round(now - r[2], 1)
            result[r[0]] = {
                "status": r[1], "last_success": r[2], "last_failure": r[3],
                "failure_count": r[4], "last_latency_ms": r[5],
                "last_error": r[6], "updated_at": r[7],
                "freshness_seconds": age,
            }
        return result


SOURCE_STATUS = SourceStatusStore()
