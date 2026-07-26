"""
PredictBet — Scraper Module Compatibility Layer
==============================================

This module re-exports all public symbols, classes, clients, and functions
from `deep_scraper.py` for backward compatibility across the codebase.
`deep_scraper.py` is the canonical source containing fault-tolerant wrappers,
deep H2H history searching, cross-source data comparison, and deep match analysis.
"""
from __future__ import annotations

from deep_scraper import *
