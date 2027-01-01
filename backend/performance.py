"""High-speed array/tree lookup, cache, and SQLite index helpers."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from copy import deepcopy
from collections import OrderedDict
from contextlib import closing
from typing import Any, Iterable, Optional


class ArrayIndex:
    """Array-backed ordered index with O(1) key lookup."""

    def __init__(self) -> None:
        self._values: list[Any] = []
        self._positions: dict[Any, int] = {}

    def append(self, key: Any, value: Any) -> int:
        if key in self._positions:
            return self._positions[key]
        position = len(self._values)
        self._values.append(value)
        self._positions[key] = position
        return position

    def get(self, key: Any, default: Any = None) -> Any:
        position = self._positions.get(key)
        return default if position is None else self._values[position]

    def set(self, key: Any, value: Any) -> int:
        position = self._positions.get(key)
        if position is None:
            return self.append(key, value)
        self._values[position] = value
        return position

    def ordered(self) -> list[Any]:
        return list(self._values)

    def __len__(self) -> int:
        return len(self._values)


class PrefixTree:
    """Array-node prefix tree for fast team/source/url prefix lookup."""

    def __init__(self) -> None:
        self._children: list[dict[str, int]] = [{}]
        self._terminal: list[bool] = [False]
        self._values: list[Any] = [None]

    def insert(self, text: str, value: Any) -> None:
        node = 0
        for char in text:
            child = self._children[node].get(char)
            if child is None:
                child = len(self._children)
                self._children[node][char] = child
                self._children.append({})
                self._terminal.append(False)
                self._values.append(None)
            node = child
        self._terminal[node] = True
        self._values[node] = value

    def get(self, text: str) -> Any:
        node = self._find(text)
        return self._values[node] if node is not None and self._terminal[node] else None

    def starts_with(self, prefix: str) -> bool:
        return self._find(prefix) is not None

    def values_with_prefix(self, prefix: str) -> list[Any]:
        node = self._find(prefix)
        if node is None:
            return []
        values: list[Any] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if self._terminal[current]:
                values.append(self._values[current])
            stack.extend(self._children[current].values())
        return values

    def _find(self, text: str) -> Optional[int]:
        node = 0
        for char in text:
            node = self._children[node].get(char)
            if node is None:
                return None
        return node


class RingBuffer:
    """Fixed-size array-backed ring buffer."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._data: list[Any] = [None] * capacity
        self._head = 0
        self._size = 0

    def append(self, value: Any) -> None:
        position = (self._head + self._size) % len(self._data)
        self._data[position] = value
        if self._size < len(self._data):
            self._size += 1
        else:
            self._head = (self._head + 1) % len(self._data)

    def values(self) -> list[Any]:
        return [self._data[(self._head + i) % len(self._data)] for i in range(self._size)]

    def __len__(self) -> int:
        return self._size


class TTLCache:
    """Thread-safe LRU cache with per-entry TTL."""

    def __init__(self, max_size: int = 2048, default_ttl: float = 300.0) -> None:
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._data: OrderedDict[Any, tuple[Any, float]] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return default
            value, expires_at = item
            if expires_at <= time.monotonic():
                del self._data[key]
                return default
            self._data.move_to_end(key)
            return value

    def set(self, key: Any, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            effective_ttl = self.default_ttl if ttl is None else ttl
            self._data[key] = (value, time.monotonic() + effective_ttl)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def delete(self, key: Any) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class AnalysisLookup:
    """Array-backed exact lookup + prefix tree + recent ring for game/scrape data."""

    def __init__(self, max_size: int = 4096, default_ttl: float = 90.0) -> None:
        self._exact = ArrayIndex()
        self._prefix = PrefixTree()
        self._recent = RingBuffer(max_size)
        self._expiry = TTLCache(max_size=max_size, default_ttl=default_ttl)
        self._default_ttl = default_ttl

    def cache(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        self._exact.set(key, deepcopy(value))
        self._expiry.set(key, True, ttl=ttl if ttl is not None else self._default_ttl)
        self._recent.append(key)

    def get(self, key: str) -> Any:
        if self._expiry.get(key) is None:
            return None
        value = self._exact.get(key)
        return deepcopy(value) if value is not None else None

    def index_team(self, team_name: str, value: Any) -> None:
        normalized = team_name.lower().strip()
        if normalized:
            self._exact.set(f"team:{normalized}", value)
            self._prefix.insert(normalized, value)

    def team_lookup(self, query: str) -> Any:
        normalized = query.lower().strip()
        exact = self._exact.get(f"team:{normalized}")
        if exact is not None:
            return deepcopy(exact)
        values = self._prefix.values_with_prefix(normalized)
        return deepcopy(values) if values else None

    def recent(self) -> list[Any]:
        return self._recent.values()


SCRAPING_LOOKUP = AnalysisLookup(max_size=8192, default_ttl=300.0)
GAME_ANALYSIS_CACHE = AnalysisLookup(max_size=4096, default_ttl=90.0)


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def create_sqlite_indexes(
    db_path: str,
    specs: Iterable[tuple[str, str, tuple[str, ...]]],
) -> list[str]:
    """Create validated indexes only when target table/columns exist."""
    created: list[str] = []
    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        for index_name, table, columns in specs:
            if not _IDENTIFIER.fullmatch(index_name) or not _IDENTIFIER.fullmatch(table):
                raise ValueError("invalid SQLite index/table identifier")
            if not columns or any(not _IDENTIFIER.fullmatch(c) for c in columns):
                raise ValueError("invalid SQLite column identifier")
            table_row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if table_row is None:
                continue
            existing_columns = {
                row[1] for row in conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            }
            if not set(columns).issubset(existing_columns):
                continue
            column_sql = ", ".join(columns)
            conn.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON {table} ({column_sql})")
            created.append(index_name)
        conn.commit()
        conn.execute("PRAGMA optimize")
    return created


_KNOWN_INDEX_SPECS = {
    "cache": (("idx_cache_expiry", ("fetched_at", "ttl")),),
    "match_logs": (("idx_match_logs_teams_time", ("home_team", "away_team", "timestamp")),),
    "source_status": (("idx_source_status_state_time", ("status", "updated_at")),),
    "live_predictions": (
        ("idx_live_model_result", ("model_name", "actual_result")),
        ("idx_live_settled", ("settled_at",)),
    ),
    "audit_events": (
        ("idx_audit_type_time", ("event_type", "created_at")),
        ("idx_audit_hash", ("event_hash",)),
    ),
    "calibration_samples": (
        ("idx_calibration_sample_query", ("outcome", "model_name", "created_at")),
        ("idx_calibration_sample_model", ("model_name", "created_at")),
    ),
    "calibration_models": (
        ("idx_calibration_model_query", ("model_name", "outcome", "created_at")),
    ),
    "predictions": (
        ("idx_predictions_result", ("actual_result",)),
        ("idx_predictions_version_result", ("model_version", "actual_result")),
        ("idx_predictions_created", ("created_at",)),
        ("idx_predictions_fixture", ("home_team", "away_team", "created_at")),
    ),
    "odds_snapshots": (
        ("idx_odds_snapshot_key_time", ("match_key", "recorded_at")),
        ("idx_odds_snapshot_fixture_time", ("fixture_key", "recorded_at")),
        ("idx_odds_snapshot_legacy_time", ("fixture_key", "snapshot_time")),
    ),
    "alerts": (
        ("idx_alerts_time_severity", ("created_at", "severity")),
        ("idx_alerts_legacy_time_severity", ("timestamp", "severity")),
    ),
    "controls": (("idx_controls_user", ("user_id",)),),
    "clv_bets": (
        ("idx_clv_user_time", ("user_id", "created_at")),
        ("idx_clv_status_settled", ("status", "settled_at")),
    ),
}


def bootstrap_database_indexes(db_path: str) -> list[str]:
    """Create known indexes for any existing tables in a SQLite database."""
    specs: list[tuple[str, str, tuple[str, ...]]] = []
    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    for table, table_specs in _KNOWN_INDEX_SPECS.items():
        if table in tables:
            for index_name, columns in table_specs:
                specs.append((index_name, table, columns))
    return create_sqlite_indexes(db_path, specs)
