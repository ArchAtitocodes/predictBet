from __future__ import annotations

import sqlite3
import time

from performance import (
    ArrayIndex,
    PrefixTree,
    RingBuffer,
    TTLCache,
    bootstrap_database_indexes,
)


def test_array_index_and_prefix_tree():
    index = ArrayIndex()
    assert index.append("ars", "Arsenal") == 0
    assert index.append("ars", "replacement") == 0
    assert index.get("ars") == "Arsenal"
    assert index.ordered() == ["Arsenal"]
    assert index.set("ars", "Arsenal FC") == 0
    assert index.get("ars") == "Arsenal FC"

    tree = PrefixTree()
    tree.insert("ars", "Arsenal")
    tree.insert("arsenal", "Arsenal FC")
    assert tree.get("ars") == "Arsenal"
    assert tree.starts_with("arse")
    assert tree.values_with_prefix("ars") == ["Arsenal", "Arsenal FC"]


def test_ring_buffer_and_ttl_cache():
    ring = RingBuffer(2)
    ring.append("a")
    ring.append("b")
    ring.append("c")
    assert ring.values() == ["b", "c"]

    cache = TTLCache(max_size=2, default_ttl=0.01)
    cache.set("a", 1)
    assert cache.get("a") == 1
    time.sleep(0.02)
    assert cache.get("a") is None


def test_bootstrap_database_indexes(tmp_path):
    db_path = tmp_path / "perf.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE source_status (source TEXT PRIMARY KEY, status TEXT, updated_at REAL)"
        )
        conn.execute(
            "CREATE TABLE live_predictions (id INTEGER PRIMARY KEY, model_name TEXT, actual_result TEXT, settled_at REAL)"
        )
    created = bootstrap_database_indexes(str(db_path))
    assert "idx_source_status_state_time" in created
    assert "idx_live_model_result" in created
    assert "idx_live_settled" in created


def test_analysis_lookup_cache_refresh():
    from performance import AnalysisLookup

    lookup = AnalysisLookup(max_size=8, default_ttl=1.0)
    lookup.cache("fixture:a", {"prob": 0.4})
    assert lookup.get("fixture:a") == {"prob": 0.4}
    lookup.cache("fixture:a", {"prob": 0.6})
    assert lookup.get("fixture:a") == {"prob": 0.6}
