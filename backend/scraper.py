"""
PredictBet — Scraper Module Compatibility Layer
==============================================

This module re-exports all public symbols, classes, clients, and functions
from `deep_scraper.py` for backward compatibility across the codebase.
`deep_scraper.py` is the canonical source containing fault-tolerant wrappers,
deep H2H history searching, cross-source data comparison, and deep match analysis.
"""
from __future__ import annotations

try:
    from .deep_scraper import *
    from .deep_scraper import _cache, _ft_cache
except ImportError:
    import deep_scraper as _ds
    for _k, _v in _ds.__dict__.items():
        if not _k.startswith("__"):
            globals()[_k] = _v
    del _ds, _k, _v
