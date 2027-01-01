# PredictBet — Deep Codebase Analysis Report

**Generated:** 2026-12-31
**Root:** `C:\Users\USER\Desktop\BETT\predictBet`
**Primary language:** Python (Streamlit + FastAPI backend, vanilla HTML/CSS/JS frontend)

---

## Current Working-Tree Addendum

This addendum records findings from the 2027-01-01 current-tree review. The
repository contains substantial user-authored modifications and untracked
modules, so the original report's architecture overview should be read as a
baseline rather than a claim that every file is pristine.

- **Critical data-integrity bug fixed in this pass:** `backend/server.py`
  previously replaced malformed or empty ESPN forms with invented five-match
  histories. That fabricated evidence could produce a model and market edge
  that looked statistically valid despite no real form data. The API now
  rejects empty/malformed forms with HTTP 422.
- **League resolution hardened:** the Betika scrape endpoint previously
  fell back to `"eng.1"` when neither team resolved a league. The endpoint now
  requires a verified league slug and rejects the request instead.
- **API-key leak prevented:** the optional API-key middleware accepted
  `?api_key=` query parameters. Query strings are routinely logged and
  copied; API keys now must be sent in the `X-API-Key` header.
- **Responsible staking:** the parallel `AggressiveStakeEngine` and
  `config.STAKE_CEILINGS` previously allowed 10%/5%/3% stakes on LOCK,
  STRONG, and VALUE tiers. The app now hard-caps those tiers at 2% and LEAN
  at 1%. This preserves the existing conservative 2% ceiling while removing
  the dangerous "aggressive" high-ceiling path.
- **Current test baseline:** the targeted server/pipeline/improvements suite
  passed 33 tests. The full suite completed 263 tests successfully, but the
  process remained alive because background/network work did not exit; the
  process was stopped after the successful result.

---

## 1. Executive Summary

PredictBet is a **full-stack quantitative football betting intelligence system**. It ingests live fixture/odds data (primarily Betika), enriches matches with team form from ESPN, builds Poisson GLM / Dixon-Coles expected-goals models, compares model probabilities against de-vigged bookmaker markets, computes edge/EV/Kelly stake sizes, grades confidence (LOCK → STRONG → VALUE → LEAN → NO_BET), and exposes results through **two UIs**: a Python/Streamlit dashboard (`streamlit_app.py`) and a vanilla HTML/CSS/JS frontend served by a FastAPI server (`backend/server.py`).

**Core philosophy stated in code/docs:** never fabricate data; recommend bets only on positive EV; conservative bankroll (fractional Kelly with hard caps); insufficient evidence → NO BET; model disagreement is a signal that widens uncertainty rather than being hidden.

---

## 2. Architecture Overview

```
streamlit_app.py          — Streamlit UI (7 pages: Dashboard, Analyzer, Fixtures, Intel, History, Sites, Health)
backend/server.py         — FastAPI ASGI server (alternative API layer, CORS, static frontend)
backend/deep_scraper.py   — Data ingestion: Betika, ESPN, football-data.org; caching; TeamForm/MatchModelResult; Poisson model; de-vig; compare_to_market
backend/analytics.py      — GLM fits (scipy/statsmodels/sklearn), scoreline heatmaps, legacy HTTP handler
backend/intelligence.py   — Ensemble engine, PredictionLedger (SQLite), staking, narratives, ConfidenceTier, AggressiveStakeEngine, MLEnhancedEnsemble, PredictionPipelineV2
backend/pipeline.py       — 9-step automated orchestrator (FixtureIngestor → FixtureEnricher → MarketEvaluator → BetRefusalEngine → report)
backend/calibration.py    — Probability calibration: Platt, Isotonic, Bayesian binning, Temperature scaling (SQLite store)
backend/monitoring.py     — Observability: sliding-window metrics, alerts, AlertLog (SQLite), PaperTradingTracker
backend/config.py         — Stake ceilings, Kelly multipliers, env config
backend/quant_engine.py   — Multi-market EV scanner (1X2, DC, O/U 1.5/2.5/3.5, BTTS, DNB, AH), parlay optimizer, leakage-free rolling backtest
backend/aiBetModel/       — Spec-driven sub-package: market, quality, integration, models, staking, comparison, report, promptBet
backend/engine/           — Re-export of aiBetModel.staking
backend/aggressive_scraper.py — AggressiveMatchIntelCollector, ESPNGlobalScanner, FootballDataUKScraper
frontend/                 — Vanilla HTML/CSS/JS dashboard (index.html, app.js, style.css)
eqfbis_models/            — Trained ML artifacts: lightgbm_v1784759322.pkl, lightgbm_v1784759963.pkl, xgboost_v1784759963.pkl
eqfbis_ledger.sqlite3     — Prediction ledger DB
eqfbis_alerts.sqlite3     — Alert log DB
.scraper_cache.db         — HTTP response cache (TTL)
```

**Two parallel execution paths co-exist:**
1. The **Streamlit app** calls `_build_match_model()` directly (in `streamlit_app.py`) — a rich single-match builder that aggregates ESPN form, Wikipedia, yfinance, ClubELO, AggressiveMatchIntelCollector, ensemble, market comparison, multi-market EV, calibration-grade data-quality grading, and ledger logging.
2. The **FastAPI server** exposes REST endpoints (`/api/scrape`, `/api/betika/scrape`, `/api/predictions`, `/api/calibration/fit`, `/api/deep-analysis`, etc.) that largely re-implement the same modeling stack but via `analytics.py` / `deep_scraper.py` helpers.

There is meaningful **duplication** between these paths (e.g. `_blend_estimator_goals`, `compare_to_market`, `build_model`, heatmap generation appear in both `analytics.py` and `deep_scraper.py`).

---

## 3. Module-by-Module Breakdown

### 3.1 `streamlit_app.py` (Primary UI)

- **Theme system:** dark/light CSS variables injected via `st.markdown(unsafe_allow_html=True)`.
- **Session state:** predictions list, scan_running, refresh_interval, filters, auto_analyze toggle, theme.
- **Key helper `_tier_for_edge(edge_pct, confidence, data_grade)`:** LOCK >15% edge & conf>=60 & grade A; STRONG >8% & conf>=50 & grade A/B; VALUE >3% & conf>=35; LEAN >0; else NO_BET. Grades D/F force NO_BET.
- **`_insufficient_data_record(...)`:** Honest NO_BET record — never fabricates; falls back to Shin de-vigged market probabilities when odds exist, zeros elsewhere, data_grade "F".
- **`_build_match_model(...)`:** The crown jewel. ~430 lines. Steps:
  1. Resolves teams via ESPN (`_search_espn_team_variants` handles FC/BK/AC/AFC/SC/CF/United/Utd aliases).
  2. Falls back to football-data.org if ESPN returns no matches.
  3. Fetches team intel (ELO, Wikipedia manager/stadium, yfinance market cap).
  4. Returns NO_BET if either team has zero match history.
  5. Builds shrinkage/Dixon-Coles model via `build_model()`.
  6. Fits 3 independent GLMs (scipy MLE, statsmodels, sklearn Poisson) → estimator_breakdown.
  7. `build_ensemble()` blends them + ELO prior; agreement score computed.
  8. `AggressiveMatchIntelCollector` context enrichment (xG, shots, weather, news) → `compute_context_adjustments()` multipliers (clamped 0.75–1.30).
  9. `MultiMarketPredictor.predict()` for goals markets; `FormMomentumCalculator` for momentum; `HeadToHeadFetcher` for H2H.
  10. Data quality grade via `build_data_quality_checklist()` / `grade_data_quality()`.
  11. Selects best +EV 1X2 outcome using Shin edge; `AggressiveStakeEngine.suggest()` for stake.
  12. Risk score = `100 - confidence - edge*2`, bumped for small sample (<10) and low agreement (<0.6).
  13. Builds `PredictionCard` dataclass, logs to `PredictionLedger`, runs `PredictionPipelineV2`.
- **`_scan_fixture_worker()`:** Thread-safe per-fixture worker used by batch scans; catches exceptions per fixture (silent swallowing fixed per README).
- **Auto-refresh:** `_check_auto_refresh()` triggers `st.rerun()` when interval elapsed.
- **Rendering:** `_render_top_value_bets_table()` (HTML table via `to_html(escape=False)`), `_render_match_detail()` (7-column metrics + Plotly bar/gauge + 7 tabs: Markets, Market Edge, Team Comparison, Momentum & Form, Model Agreement, Narrative, Full Report).

### 3.2 `backend/server.py` (FastAPI)

- **App:** `FastAPI(title="PredictBet Engine", version="1.0.0")`, CORS `allow_origins=["*"]`.
- **Endpoints:**
  - `GET /api/health` — health + frontend_ready check.
  - `GET /api/betika/fixtures` (page, limit), `/api/betika/live`, `/api/betika/search`, `/api/betika/competitions`.
  - `GET /api/search` — ESPN + Betika team search, deduped.
  - `GET /api/team/info`, `/api/team/search` — Wikipedia.
  - `GET /api/scrape` — build model by team IDs (ESPN form + GLM blend + heatmap + validation + financials + market comparison).
  - `GET /api/betika/scrape` — resolve teams via ESPN, fetch Betika odds by match_id.
  - `GET /api/predictions` — auto-prediction feed: up to 6 Betika fixtures with odds, builds models, ranks by edge, assigns tier, stake, narrative, heatmap.
  - `GET /api/results/sync` — `ResultsSyncer` + `VersionedPredictionLedger` (football-data.org finished matches).
  - `GET /api/monitoring` — `SystemMonitor` report + alerts.
  - `GET /api/calibration/fit` — `CalibrationManager.fit(model, outcome, method)`.
  - `GET /` — serve `frontend/index.html`.
  - `GET /api/chart` — serve heatmap PNG.
  - `GET /api/deep-analysis`, `/api/h2h-deep`, `/api/cross-source`, `/api/scrape-all-sites`, `/api/espn/fixtures`, `/api/aggressive-intel`, `/api/fduk/backtest`.

**Notable issue:** several endpoint handlers import from `backend.` then fall back to top-level imports (try/except), indicating path fragility when run as `uvicorn backend.server:app` vs as a package.

### 3.3 `backend/deep_scraper.py` (Data Ingestion Core)

- **Source catalog constants:** OFFICIAL_DATA_SOURCES, CLUB_INFO_SOURCES, LIVE_MATCH_SOURCES, TEAM_NEWS_SOURCES, BETTING_ODDS_SOURCES, ELO_RATING_SOURCES, FOOTBALL_API_SOURCES, REFEREE_STATS_SOURCES, WEATHER_SOURCES, HISTORICAL_RESULTS_SOURCES (mostly documentary; not all wired).
- **Fault tolerance:** imports `backend.fault_tolerance` (retry, CircuitBreaker, TTLCache, DataSourceManager, validators). Pre-configured breakers per source (betika 5 fail/60s, espn 5/45s, football_data 3/90s, clubelo 5/120s, wikipedia 5/60s, weather 3/120s). Global `_ft_cache` TTLCache.
- **`BettingSiteRegistry` / `betting_site_registry`:** loads `football_betting_sites.json`, search by name/url.
- **`ScraperCache` / `_cache`:** SQLite TTL cache (`.scraper_cache.db`) with `cache` and `match_logs` tables; thread-safe; `log_match()` persists predictions for ML training.
- **`TeamForm`** dataclass: team_name, matches_played, goals_scored, goals_conceded; `avg_scored`, `avg_conceded` properties.
- **`validate_and_clean_match_data()`:** pandas/polars/pandera/great_expectations/pyjanitor cleaning (graceful if libs missing).
- **`MatchModelResult`** dataclass: probabilities, xG, sample sizes, ELO, dixon_coles_applied; `data_quality_note()`, `confidence_score()` = `round(75 * (1 - exp(-smallest/8)))`.
- **`BetikaClient`:** `_get()` with retry + circuit breaker; `get_upcoming_fixtures()`, `get_all_fixtures()` (pagination), `get_live_matches()`, `search_teams()` (difflib fuzzy ≥0.5), `get_match_odds()`, `get_competitions()`; `_normalize_match()` extracts 1X2 from `odds` array.
- **`ESPNScraperClient`:** `search_team()` (site.web.api.espn.com), `fetch_recent_matches()` (3 seasons, TeamForm), `fetch_league_averages()` (standings; returns home=avg*0.56, away=avg*0.44; fallback 1.45/1.15), `fetch_market_odds()` (DraftKings moneyline, American→decimal conversion).
- **`FootballDataClient`:** football-data.org v4, requires `FOOTBALL_DATA_API_KEY`; `find_team_id`, `recent_results`, `get_finished_matches` (used by ResultsSyncer).
- **`poisson_pmf()`, `weighted_shrunk_rate(values, league_avg, decay=0.92, shrinkage_k=6.0)`:** recency-weighted exponential decay + Bayesian shrinkage toward league average.
- **`dixon_coles_tau()`:** low-score draw correction (jax-accelerated if available, else pure math).
- **`build_model(...)`:** builds `MatchModelResult` from attack/defense ratings × league averages × home_advantage × ELO adjustment (exp(diff/400 * 0.35)), Dixon-Coles tau grid, normalizes 1X2/O2.5/BTTS. Logs match to `_cache.log_match()`. Raises `ValueError` on zero-match samples.
- **`devig_1x2()` / `devig_shin_1x2()`:** proportional and Shin de-vigging (Shin solves insider parameter z via bisection, 60 iters).
- **`compare_to_market(model, oh, od, oa)`:** returns overround + per-outcome model vs market vs shin implied, edge in pct points, both proportional and Shin variants.
- **`fetch_team_stock_data(team_name)`:** yfinance lookup via `TEAM_TICKERS` map (MANU, BVB.DE, JUVE.MI, AJAX.AS, ASR.MI, SSL.MI, CCP.L).
- **Remaining classes (from grep/imports):** `EloRatingScraper`, `HeadToHeadFetcher`, `FormMomentumCalculator`, `MultiMarketPredictor`, `WikipediaTeamScraper`, `RefereeStatsScraper`, `WeatherScraper`, `DeepMatchAnalyzer`, `DeepHistorySearcher`, `CrossSourceDataComparator`, `RigorousSiteScraper`, `FaultTolerantScrapingOrchestrator`, `extract_betika_all_markets`, `detect_arbitrage_1x2`.

### 3.4 `backend/analytics.py` (Legacy Modeling + HTTP Handler)

- **`get_pipeline()`:** thread-safe singleton; auto-runs `run_full_pipeline(fixture_limit=50)` on first access.
- **`PredictionService`:** facade over `FixtureEnricher`, `MarketEvaluator`, `BetRefusalEngine`.
- **`fit_poisson_glm_ratings()`:** scipy MLE attack/defense (L-BFGS-B, bounds [0.1,5]).
- **`fit_statsmodels_glm_ratings()`:** statsmodels Poisson GLM with log offset.
- **`fit_sklearn_poisson_ratings()`:** `PoissonRegressor(alpha=0.5, fit_intercept=False)`.
- **`_blend_estimator_goals()`:** simple average of valid (home, away) estimates.
- **`kelly_simultaneous_scale()`:** proportional scaling if total exposure > max (default 0.25).
- **`simulate_bankroll_paths()`:** Monte Carlo bankroll simulator (n_sims=5000), returns percentiles, prob of profit, drawdown, Sharpe.
- **`generate_scoreline_heatmap()`:** matplotlib 6×6 Poisson grid → PNG in `frontend/`, dark theme, annotated cell percentages.
- **`update_model_probabilities(model, exp_home, exp_away, dixon_coles_rho=-0.15)`:** recomputes 1X2/O2.5/BTTS from Poisson grid with Dixon-Coles tau, normalizes.
- **`AnalyticsHTTPHandler(http.server.BaseHTTPRequestHandler)`:** legacy synchronous HTTP server replicating most FastAPI endpoints (/api/health, /chart, /sites, /betika/*, /search, /team/*, /scrape, /scrape_by_name, /report). Includes path-traversal guard for static files.

### 3.5 `backend/intelligence.py` (Ensemble, Ledger, Staking, Narratives)

- **`EnsembleResult` / `EstimatorOutput`:** blend of Shrinkage+DC, scipy MLE, ELO prior weighted by confidence; `agreement_score = 1 - spread/scale`; `uncertainty_widened` if <0.6.
- **`build_ensemble(...)`:** confidence = `min(0.9, min(matches)/15)`; single estimator → agreement 0.5 (moderate, not high).
- **`PredictionLedger`:** SQLite (`eqfbis_ledger.sqlite3`), WAL mode, thread-safe. `log(model, agreement_score)`, `record_result(id, actual_result)`, `calibration_report(bucket_size=0.1)` (Brier, log-loss, calibration table; needs ≥20 scored), `list_predictions()`, `export_json()`, `backup_path()`, `poisson_score()`, `ledger_summary()`.
- **`generate_scouting_narrative(...)`:** plain-English summary; surfaces estimator disagreement as a signal; appends `RISK_NOTE`.
- **`suggest_stake(...)`:** `StakeSuggestion` dataclass. `MAX_STAKE_FRACTION=0.02`, `KELLY_FRACTION=0.25`. `confidence_multiplier` clamped [0,1] and only scales DOWN. Full Kelly numerator `(p*(b+1))-1`, fractional = raw * 0.25 * mult, capped at 0.02. Appends RISK_NOTE.
- **`ConfidenceTier` enum:** LOCK, STRONG, VALUE, LEAN, NO_BET.
- **`AggressiveStakeEngine`:** Kelly sizing with hard responsible limits. `TIER_CAPS`: LOCK 0.02, STRONG 0.02, VALUE 0.02, LEAN 0.01, NO_BET 0.0. `suggest(tier, edge_raw, odds)` → Kelly = edge/net_odds, capped at tier cap, returned as pct.
- **`PredictionCard` dataclass:** match_label, date, competition, recommended_bet, confidence_tier, probabilities, edge_pct, stake_pct, signals, multi_market_predictions, scouting_narrative, model_data.
- **`generate_aggressive_narrative(...)`:** bold decisive copy ("This is a LOCK.", "RELENTLESS attack", "LEAKY defense").
- **`AutoPredictionPipeline`:** async batch scanner delegating to `AutomatedPredictionPipeline`.
- **`MLEnhancedEnsemble`:** wraps ensemble + optional ML pipeline + calibration manager; `enrich()` returns `ml_prediction`, `calibrated_probabilities`, `blend_weights` (statistical vs ML).
- **`PredictionPipelineV2`:** next-gen pipeline: `FeatureExtractor` → `MLPipeline` → `CalibrationManager` → `MLEnhancedEnsemble` → `SystemMonitor` (latency metric) → `PaperTradingTracker`. `predict(...)` returns dict with `pipeline_version: "v2.0"` and `latency_ms`.

### 3.6 `backend/pipeline.py` (9-Step Automated Orchestrator)

- **`FixtureEnrichment`** dataclass: fixture, forms, league averages, xG data, ELO, squad value, manager, stadium, formations, lineups, injuries, suspensions, rotation risk, referee, weather, pitch, travel, rest days, motivation, H2H, odds movement, bookmaker odds, betting percentages, news, conflicting_sources.
- **`PipelineResult`** dataclass: prediction_card, enrichment, version, timestamp, latency, status, error.
- **`FixtureIngestor.fetch_today_fixtures()`:** Betika `get_all_fixtures()` + football-data.org finished matches (needs API key); dedup by match_id.
- **`FixtureEnricher.enrich()`:** ESPN search → resolve → league slug (via `resolve_league_slug`, may return None → reject) → form + league averages → `build_model()` + `MultiMarketPredictor.predict()` → ELO, yfinance, Wikipedia, momentum streaks (H/H vs L/L sets motivation), H2H, `OddsMovementTracker`, `TeamNewsClient` (injuries), `XGDataClient`, `RefereeStatsScraper`, `WeatherScraper`. Returns None if teams unresolved or league slug missing.
- **`MarketEvaluator.evaluate()`:** edges per outcome, best outcome, EV via `aiBetModel.market.expected_value`, `AggressiveStakeEngine` stake, risk score (confidence, edge, sample size <10, conflicts, injuries, unconfirmed lineups, odds volatility >20), fair odds, `build_market_assessments`, `build_stake_recommendations`. `_tier_for_edge()` mirrors streamlit's but without data_grade. `_risk_score()` = `100 - confidence - edge*2` + bumpers.
- **`BetRefusalEngine.should_reject()`:** 12 refusal reasons (FRIENDLY_MATCH, NO_VALUE, CONFIDENCE_BELOW_THRESHOLD <25, LARGE_UNCERTAINTY risk>85, DATA_GRADE_TOO_LOW D/F, INJURY_CRISIS ≥3, SUSPENSION_CRISIS ≥2, HEAVY_ROTATION, UNKNOWN_LINEUPS, CONFLICTING_MODELS, ODDS_MOVEMENT_ANOMALY volatility>50, POOR_DATA_QUALITY sample<4).
- **`InstitutionalReportGenerator`:** `generate_value_bets_table()` (Markdown table ranked by EV), `generate_match_analysis_report()` (executive summary, team comparison, recommended bets, reasons for/against, data quality, disclaimer).
- **`AutomatedPredictionPipeline.run_full_pipeline(fixture_limit=100)`:** Step 1 ingest (filter to fixtures with all 3 odds), Steps 2-3 enrich in `ThreadPoolExecutor(max_workers=4)` with 30s timeout, Steps 4-8 process each enrichment (build_model + 3 GLMs + blend + ensemble + market_comp + evaluate + evidence grade + narrative + ML enrich + ledger.log), Step 9 auto-reject via `BetRefusalEngine`, sort by EV desc. Returns `List[PipelineResult]`.
- **`start_auto_refresh(pipeline, interval_seconds=300)`:** daemon background thread loop.

### 3.7 `backend/calibration.py` (Probability Calibration)

- **`CalibrationSample` / `CalibrationStore`:** SQLite (`eqfbis_calibration.sqlite3`), tables `calibration_samples` and `calibration_models` (params pickled). Thread-safe. `add_sample`, `get_samples(outcome, model_name)`, `export_json()`, `save_model`, `load_model`. `ensure_path_exists()` (makes dirs, returns existence — note: misnamed, doesn't actually ensure for the DB itself).
- **`BaseCalibrator`:** `reliability_curve(n_bins=10)` → bins, mean_predicted, fraction_positives, counts.
- **`PlattScaling`:** logistic `1/(1+exp(-(A*score+B)))` via `scipy.optimize.minimize` L-BFGS-B; identity fallback on failure.
- **`IsotonicRegressionCalibrator`:** sklearn `IsotonicRegression(out_of_bounds="clip")`.
- **`BayesianBinning(n_bins=10, alpha_prior=2, beta_prior=2)`:** Beta posterior per bin; `predict()` returns `a/(a+b)`; `predictive_uncertainty()` returns binomial std.
- **`TemperatureScaling`:** multiclass softmax `logits/T`; optimizes T in [1e-3, 10].
- **`CalibrationManager`:** per (model, outcome) calibrators; `fit(model, outcome, method, min_samples=30)` → brier_before/after, reliability curve, improvement_pct, saves to store; `apply(model, outcome, prob)` loads saved (isotonic then platt) if not in memory; `apply_all(model, probs)` maps home/draw/away → H/D/A and renormalizes to sum 1.
- **CLI smoke test:** synthetic beta/binomial data, fits H/D/A isotonic, applies to {H:0.72, D:0.18, A:0.10}.

### 3.8 `backend/monitoring.py` (Observability & Alerting)

- **`MetricSnapshot` / `Alert`** dataclasses; `Alert.severity()` compares value vs thresholds.
- **`SlidingWindowMetric`:** deque of (ts, value), evicts older than window, tracks running sum/count, `snapshot()` → average.
- **`SystemMonitor`:** registers defaults (prediction_latency_ms warn500/crit2000ms; espn/betika_latency; cache_hit_rate warn30/crit10 pct; brier_score_rolling warn0.30/crit0.40; ledger_fill_rate_pct; predictions_per_minute; paper_pnl_pct warn-5/crit-15). `record()`, `record_latency(source, ms)`, `evaluate()` → alerts (also persisted to `AlertLog` and dispatched to handlers), `report()`.
- **`AlertLog` / `eqfbis_alerts.sqlite3`:** persists alerts, `recent(hours=24, limit)`.
- **`PaperTrade` / `PaperTradingTracker(starting_bankroll=1000)`:** `record_bet()`, `settle(match_label, actual_result)` (won if outcome matches result; payout = stake*odds), `summary()` (roi_pct, hit_rate, max_drawdown, n_pending).
- **`_encode_monitoring_metrics()`:** dead-code helper applying `math.sqrt` to values.

### 3.9 `backend/quant_engine.py` (Quant & Multi-Market Engine)

- **`compute_context_adjustments(bundle)`:** bounded multipliers (0.75–1.30) from rest days (fatigue ×0.96), xG blend (Understat 55% weight, capped [0.82,1.22]; shots proxy [0.86,1.15]), weather scoring_factor, HIGH injury/news risk ×0.94. Returns notes + regression flags.
- **`evaluate_all_markets(exp_home, exp_away, markets_odds, confidence_score, data_grade)`:** scans 1X2 (Shin de-vigged), Double Chance, O/U 1.5/2.5/3.5 (Shin for 2-way), BTTS, Draw No Bet. `_add_pick()` computes edge_pts, ev_pct, fair_odds, tier (LOCK/STRONG/VALUE/LEAN/NO_BET), `AggressiveStakeEngine` stake, `classify_efficiency`. Sorted by ev_pct desc.
- **`build_optimal_parlay(legs, max_legs=4)`:** ≥2 independent +EV legs (prob 0.05–0.98, odds>1.05, ev>0), one leg per match; combined prob/odds, parlay EV, quarter-Kelly stake capped at 2%.
- **`run_fduk_rolling_backtest(matches, window=10, min_edge_pct=2.0, max_matches=800)`:** walk-forward, no-lookahead history per team; `build_model(use_elo=False)`; Brier/log-loss per evaluated match; bets when shin_edge ≥ min_edge and EV>0; stake = 2% bankroll; returns roi_pct, hit_rate, brier, log_loss, equity_curve, sample_bets.

### 3.10 `backend/aiBetModel/` (Spec-Driven Sub-package)

- **`market.py`:** `implied_probability`, `overround`, `devig_proportional`, `devig_shin` (Shin bisection), `expected_value(true_prob, odds)`, `classify_efficiency(edge)` (thresholds from config: 0.05 significant, 0.02 slight), `MarketAssessment` dataclass, `assess_market()`.
- **`quality.py`:** `EvidenceChecklist` (lineups, injuries, odds, xG, team_strength, h2h, conflicting, small_sample, notes); `grade_data_quality()` → A-F. Rules: no odds_verified → F; conflict or tier1≤1 → D; no xG and no strength → C; small_sample or no h2h → B; all tier1 + xG + strength, no conflict/sample → A; else B.
- **`staking.py`:** `LossChasingRefused`, `request_loss_chasing_stake()` (explicit refusal). `kelly_fraction(p, odds) = (b*p - q)/b`, floored at 0. `grade_meets_minimum()`. `StakeRecommendation` dataclass. `determine_tier(edge, confidence, data_grade, disagreement_pts)`: NO_BET if grade<C; LEAN if edge≤0; LOCK if edge≥0.08 & high & A & no disagreement; STRONG if edge≥0.04 & (high/medium) & (A/B) & no disagreement; VALUE if edge>0 & no disagreement; else LEAN. `recommend_stake()` applies `KELLY_MULTIPLIER[tier]`, caps at `STAKE_CEILINGS[tier]`. `STANDARD_DISCLAIMER`.
- **`integration.py`:** `build_market_assessments()`, `build_stake_recommendations()`, `build_data_quality_checklist()` (wraps quality), `build_comparison_from_model()`, `render_match_report()` (full report aggregator), private converters.
- **`models.py`:** `poisson_pmf`, `PoissonMarketProbabilities` dataclass, `poisson_model(home_xg, away_xg, max_goals=10)` (closed-form score matrix), `monte_carlo_simulation(n_sims=100_000, seed)` (Knuth Poisson sampling, no numpy), `elo_win_probability(home_elo, away_elo, home_advantage=100)`, `bayesian_blend(estimates, weights)`, `model_disagreement(estimates, key)` (max pairwise spread).
- **`comparison.py`, `report.py`, `promptBet.py`:** referenced by integration; report rendering.
- **`__init__.py`:** package marker.

### 3.11 `backend/engine/` — Re-export

- `staking.py` re-exports `aiBetModel.staking` (per README).

### 3.12 `backend/aggressive_scraper.py`

- `AggressiveMatchIntelCollector`, `ESPNGlobalScanner`, `FootballDataUKScraper`, `GLOBAL_ESPN_LEAGUES`, `FOOTBALL_DATA_UK_DIVISIONS`, `extract_betika_all_markets`, `detect_arbitrage_1x2`, `AggressiveMatchBundle`, `VenueSplitForm`. Used by `streamlit_app._build_match_model` context enrichment and server `/api/aggressive-intel`, `/api/fduk/backtest`.

### 3.13 `backend/` Supporting Modules (referenced, contents not fully read)

- `market_pipeline.py` / `.bak`: `ResultsSyncer`, `VersionedPredictionLedger`, `OddsMovementTracker`, `TeamNewsClient`, `XGDataClient`.
- `features.py` / `.bak`: `FeatureExtractor`, `MatchFeatureVector`.
- `ml_pipeline.py` / `.bak`: `MLPipeline` (XGBoost/LightGBM).
- `backtest.py` / `.bak`: ROI, Brier, CLV, significance tests.
- `migrations.py`: `MigrationRunner`.
- `fault_tolerance.py`: retry, CircuitBreaker, TTLCache, validators.
- `config.py`: STAKE_CEILINGS, KELLY_MULTIPLIER, MIN_GRADE_FOR_STAKE="C", GRADE_ORDER, DEFAULT_LEAGUE_SLUG=None, PORT/HOST/FOOTBALL_DATA_API_KEY/BETIKA_BASE_URL/CACHE_TTL.
- `.bak` files: stale backups of analytics, intelligence, features, market_pipeline, ml_pipeline, pipeline (dead weight, potential confusion).

### 3.14 Frontend (`frontend/`)

- **`index.html`:** single-page app, two main tabs (Predictions Feed, Match Analyzer), Betika fixtures modal, Team Info modal (Wikipedia), Add Match modal (Auto Scrape / Manual Entry), import/export JSON, theme toggle, toast system.
- **`app.js` (~1200+ lines):** mirrors `analytics.py` formulas exactly in JS (`weightedShrunkRate`, `poissonPmf`, `buildModel`, `devig1x2`, `compareToMarket`). Server status polling (`/api/search?query=test`), Betika fixtures browser (`/api/betika/fixtures`, `/api/betika/live`), `buildModelFromBetika()` (`/api/betika/scrape`), autocomplete via `/api/search`, team info via `/api/team/search` + `/api/team/info`, manual form validation, import/export, mobile master/detail, keyboard shortcuts.
- **`style.css`:** ~1540 lines, CSS variables dark/light theme, responsive grid (12-col), gauges (SVG), xG bars, heatmap card, financial cards, toasts, skeleton loading, risk banner.
- **Heatmap PNGs:** `scoreline_heatmap_Arsenal_vs_Arsenal.png`, `scoreline_heatmap_Arsenal_vs_Chelsea.png` (samples).

---

## 4. Data Flow (End-to-End Prediction)

```
1. Fixture ingestion
   ├─ BetikaClient.get_upcoming_fixtures() / get_all_fixtures()  [live odds]
   └─ football-data.org (optional, needs API key)

2. Enrichment (per fixture, parallelized via ThreadPoolExecutor)
   ├─ ESPNScraperClient.search_team() → team id + league slug
   ├─ ESPNScraperClient.fetch_recent_matches() → TeamForm (last 10, 3 seasons)
   ├─ ESPNScraperClient.fetch_league_averages() → league_home/away goals
   ├─ ClubELO / Wikipedia / yfinance → ELO, manager, stadium, market cap
   ├─ HeadToHeadFetcher → H2H history
   ├─ AggressiveMatchIntelCollector → xG, shots, weather, news
   └─ FormMomentumCalculator → form streak / momentum

3. Modeling
   ├─ build_model(): shrinkage + decay + Dixon-Coles → MatchModelResult (expected goals, 1X2, O2.5, BTTS)
   ├─ 3× independent GLM fits (scipy MLE, statsmodels, sklearn Poisson)
   ├─ build_ensemble(): weighted blend + ELO prior → agreement_score
   └─ compute_context_adjustments(): rest/weather/xG/injury multipliers (bounded)

4. Market comparison
   ├─ devig_1x2() (proportional) + devig_shin_1x2() (Shin favorite-longshot)
   ├─ compare_to_market(): edge in percentage points vs de-vigged market
   ├─ overround = sum(1/odds) - 1 (bookmaker margin)

5. Evaluation & staking
   ├─ best +EV 1X2 outcome (Shin edge > 0 and EV > 0)
   ├─ ConfidenceTier: LOCK/STRONG/VALUE/LEAN/NO_BET (edge × confidence × data grade)
   ├─ AggressiveStakeEngine: Kelly capped by tier ceiling (LOCK/STRONG/VALUE 2%, LEAN 1%, NO_BET 0%)
   ├─ OR suggest_stake(): quarter-Kelly, hard 2% cap (conservative path)
   ├─ Risk score = 100 − confidence − edge×2, bumped for small sample / disagreement
   └─ Data quality grade A–F (EvidenceChecklist)

6. Output
   ├─ PredictionCard + full result dict (probabilities, markets, narrative, reasons for/against, estimator breakdown)
   ├─ PredictionLedger.log() → SQLite (for Brier/calibration scoring later)
   ├─ PredictionPipelineV2 → optional ML + calibrated probabilities + latency monitoring
   ├─ Streamlit UI (tables, Plotly charts, 7-tab detail) OR FastAPI JSON / frontend HTML/JS
   └─ Heatmap PNG via generate_scoreline_heatmap()
```

---

## 5. Strengths

1. **Honest uncertainty handling.** Repeated emphasis ("never fabricate data", "disagreement is a signal", NO_BET default, data-quality grades A–F). `_insufficient_data_record` returns zeros rather than inventing form.
2. **Defensive staking.** Two independent stake engines: conservative `suggest_stake` (quarter-Kelly, hard 2% cap, confidence only scales down) and `AggressiveStakeEngine` (2% hard cap for LOCK/STRONG/VALUE, 1% for LEAN). `request_loss_chasing_stake()` explicitly refuses martingale/double-up.
3. **Multi-method de-vigging.** Both proportional and Shin (favorite-longshot corrected) de-vigging; overround reported per market.
4. **Observability built in.** `SystemMonitor` (sliding-window metrics, alert thresholds, AlertLog SQLite), `PaperTradingTracker` (hypothetical bankroll, drawdown), `PredictionLedger` + `calibration_report` (Brier/log-loss/reliability table).
5. **Dual UI.** Streamlit dashboard for power users + lightweight HTML/JS frontend consumable by the FastAPI server.
6. **Fault tolerance.** Circuit breakers per source, retry configs, TTL cache, graceful degradation when optional libs (pandas, scipy, jax, yfinance, playwright) are missing.
7. **Leakage-aware backtest.** `run_fduk_rolling_backtest` updates team history only *after* predicting (no lookahead), benchmarks against Pinnacle/Bet365 odds.

---

## 6. Weaknesses & Risks

1. **Code duplication & divergence.** The Streamlit `_build_match_model()` (~430 lines) duplicates much of `analytics.py`, `pipeline.py`, and `server.py` logic (e.g. `_blend_estimator_goals`, `compare_to_market`, heatmap). Three `.bak` files add confusion. Risk of inconsistent behavior between UIs.
2. **External dependency fragility.** Core data (Betika API, ESPN, ClubELO, Wikipedia) is scraped/public and unauthenticated — no API keys, rate limits, or breaking-change protection. Circuit breakers help but a source outage → NO_BET for affected matches.
3. **Silent exception swallowing.** `streamlit_app._build_match_model` wraps `AggressiveMatchIntelCollector`, H2H, ledger, and PipelineV2 in bare `except: pass` — failures degrade quality without surfacing to the user (README notes "silent exception swallowing — errors now reported per fixture" but `except: pass` blocks remain).
4. **Hardcoded fallbacks.** `fetch_league_averages()` returns 1.45/1.15 when ESPN fails; `DEFAULT_LEAGUE_SLUG=None` (good) but many callers default `"eng.1"` — Premier League priors applied to non-English leagues (Kenya, Nigeria, CAF) with no recalibration.
5. **No authentication/authorization.** FastAPI CORS `allow_origins=["*"]`, no rate limiting, no auth on any endpoint. Not suitable for public exposure as-is.
6. **Path/import fragility.** `server.py` and `analytics.py` use try/except `backend.X` vs top-level `X` imports; works only depending on CWD/how invoked.
7. **Model assumptions unvalidated in production.** Poisson independence, Dixon-Coles rho fixed at -0.15, ELO goal adjustment exp(diff/400*0.35) — all heuristic. Calibration requires ≥20 scored outcomes per (model, outcome) before meaningful; ledger starts empty.
8. **ML artifacts present but loosely wired.** `eqfbis_models/*.pkl` (LightGBM/XGBoost) exist but `ml_pipeline.py` integration is optional and gracefully skipped — unclear if models are actually trained/versioned in this checkout.
9. **Security: pickle deserialization.** `CalibrationStore.load_model()` does `pickle.loads()` from SQLite — RCE risk if DB is tampered with.
10. **No tests directory found.** `requirements.txt` lists pytest but no `tests/` package present in root; only `backend/test/` and `backend/test_json_scraper.py` referenced.

---

## 7. Configuration & Environment

| Variable | Purpose | Default |
|---|---|---|
| `FOOTBALL_DATA_API_KEY` | football-data.org v4 access | `""` (disabled) |
| `BETIKA_BASE_URL` | Betika endpoint override | `https://api.betika.com` |
| `PORT` / `HOST` | FastAPI bind | 8080 / 0.0.0.0 |
| `CACHE_TTL_SECONDS` | scraper cache TTL | 3600 |

Stake config (`backend/config.py`):
- `STAKE_CEILINGS`: LOCK 0.02, STRONG 0.02, VALUE 0.02, LEAN 0.01, NO_BET 0.0
- `KELLY_MULTIPLIER`: LOCK 1.0, STRONG 0.5, VALUE 0.25, LEAN 0.0, NO_BET 0.0
- `MIN_GRADE_FOR_STAKE = "C"`

Quick start:
- `pip install -r requirements.txt` then `streamlit run streamlit_app.py`
- or `python -m uvicorn backend.server:app --host 0.0.0.0 --port 8080`
- Docker: `Dockerfile` + `docker-compose.yml` present

---

## 8. Databases & Artifacts

| File | Purpose |
|---|---|
| `eqfbis_ledger.sqlite3` | Prediction ledger (PredictionsLedger) |
| `eqfbis_alerts.sqlite3` | Alert log (AlertLog) |
| `eqfbis_calibration.sqlite3` | Calibration samples + models (created by calibration.py, not seen in listing but referenced) |
| `.scraper_cache.db` | HTTP response TTL cache + match_logs |
| `eqfbis_models/lightgbm_v*.pkl` | Trained LightGBM models |
| `eqfbis_models/xgboost_v1784759963.pkl` | Trained XGBoost model |

---

## 9. Recommendations

1. **Deduplicate modeling logic.** Extract a single `core/model.py` (build_model, ensemble, compare_to_market, de-vig, heatmap) imported by streamlit, server, analytics, and pipeline. Remove `.bak` files.
2. **Surface swallowed errors.** Replace bare `except: pass` in `_build_match_model` with per-step error collection exposed in the UI (`warnings` field) so users know which data sources failed.
3. **Add auth + rate limiting** to FastAPI if exposed beyond localhost.
4. **Calibrate league priors.** Replace hardcoded 1.45/1.15 and `"eng.1"` defaults with per-league or dynamic averages; flag non-European leagues as lower confidence.
5. **Add tests.** `pytest` is in requirements but no test suite exists; add unit tests for `weighted_shrunk_rate`, `devig_shin_1x2`, `kelly_fraction`, `grade_data_quality`, `determine_tier`.
6. **Pin pickle risk.** Consider JSON/Joblib instead of `pickle` for stored calibrator params, or sign/verify the DB.
7. **Clarify ML story.** Document whether `eqfbis_models/*.pkl` are trained in this repo or external artifacts; wire `MLPipeline` into the default path or remove optional references.
8. **Separate the two staking philosophies.** `AggressiveStakeEngine` (tier-capped Kelly) vs `suggest_stake` (quarter-Kelly, 2% cap) coexist with different defaults — document which is authoritative per UI path.

---

## 10. Conclusion

PredictBet is a **substantially built, thoughtfully designed quantitative betting engine** with a real modeling stack (Poisson GLM + Dixon-Coles + ensemble + ELO + de-vigged market comparison), disciplined staking (fractional Kelly, hard caps, anti-martingale), observability (Brier/calibration ledger, sliding-window alerts, paper trading), and dual UIs (Streamlit + FastAPI/HTML-JS). Its strongest attribute is intellectual honesty: defaults to NO_BET, grades evidence A–F, treats estimator disagreement as a risk signal, and refuses loss-chasing staking by design.

Its main liabilities are **code duplication across parallel code paths**, **reliance on unauthenticated public scraping endpoints**, **silent degradation of optional enrichment steps**, and **absence of tests/auth**. Addressing those would move it from a capable research tool toward a production-grade system.
