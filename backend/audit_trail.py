"""Append-only hash-chained prediction/version audit trail."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any, Dict

try:
    from .performance import TTLCache, bootstrap_database_indexes
except ImportError:
    from performance import TTLCache, bootstrap_database_indexes


class AuditTrail:
    def __init__(self, db_path: str = "eqfbis_audit.sqlite3"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._verify_cache = TTLCache(max_size=8, default_ttl=5.0)
        with sqlite3.connect(db_path, timeout=15.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE
                )
            """)
            conn.execute("CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_events BEGIN SELECT RAISE(ABORT,'audit immutable'); END;")
            conn.execute("CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_events BEGIN SELECT RAISE(ABORT,'audit immutable'); END;")
        bootstrap_database_indexes(db_path)

    def record(self, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                row = conn.execute("SELECT event_hash FROM audit_events ORDER BY id DESC LIMIT 1").fetchone()
                previous = row[0] if row else "GENESIS"
                base = f"{previous}|{event_type}|{payload_json}"
                event_hash = hashlib.sha256(base.encode()).hexdigest()
                cur = conn.execute(
                    "INSERT INTO audit_events(created_at,event_type,payload,previous_hash,event_hash) VALUES(?,?,?,?,?)",
                    (time.time(), event_type, payload_json, previous, event_hash),
                )
                self._verify_cache.clear()
                return {"id": cur.lastrowid, "event_hash": event_hash, "previous_hash": previous}

    def verify(self) -> Dict[str, Any]:
        cached = self._verify_cache.get("verify")
        if cached is not None:
            return dict(cached)
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=15.0) as conn:
                rows = conn.execute("SELECT id,event_type,payload,previous_hash,event_hash FROM audit_events ORDER BY id").fetchall()
        previous = "GENESIS"
        valid = True
        for _, event_type, payload, stored_previous, stored_hash in rows:
            expected = hashlib.sha256(f"{previous}|{event_type}|{payload}".encode()).hexdigest()
            if stored_previous != previous or stored_hash != expected:
                valid = False
                break
            previous = stored_hash
        result = {"status": "valid" if valid else "tampered", "events": len(rows), "head": previous}
        self._verify_cache.set("verify", result)
        return result
