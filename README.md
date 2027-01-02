# PredictBet — Elite Quantitative Football Betting Intelligence System

A professional football betting analytics engine that scrapes real-time team data from multiple sources, builds Poisson GLM models with attack/defense ratings, evaluates multi-market odds, and provides responsible staking recommendations via the Confidence Tier Engine.

---

## Features

- **Responsible Prediction Engine** — Kelly staking hard-capped at 2% for `LOCK`/`STRONG`/`VALUE`, 1% for `LEAN`, and 0% for `NO_BET`.
- **Multi-Market Analysis** — Over/Under 1.5/3.5, Double Chance, Team Totals, Correct Score matrices.
- **Live Data Scraping** — Betika API, ESPN API (team form, league averages, head-to-head), football-data.org
- **Poisson GLM Modeling** — scipy MLE attack/defense optimizer, recency-weighted decay, Bayesian shrinkage
- **Ensemble Diversity** — Blends Shrinkage + Dixon-Coles, MLE GLM, and dynamic ELO priors.
- **Scoreline Heatmap** — matplotlib probability grid (0–5 × 0–5 scoreline matrix)
- **Market Edge Analysis** — de-vigged 1X2 comparison, overround calculation, edge quantification
- **Interactive Dashboard** — dark-mode web UI with Predictions Feed and Match Analyzer.
- **CLI Tools** — headless model building, JSON export, fixture listing
- **Automated Pipeline** — 9-step orchestrator from fixture ingestion to prediction output
- **Confidence Sorting** — All predictions ranked LOCK → STRONG → VALUE → LEAN → NO_BET
- **PDF Analysis Reports** — White-background single-match PDF and full-dashboard PDF downloads
- **Google/Web Research** — Public Google HTML search plus public URL gathering for team/player/news and general research
- **Betika Resilience** — ESPN fixture fallback and stale-cache fallback when Betika is blocked or its circuit opens
- **Profitability Proof Gate** — Honest out-of-sample evidence gate; never claims proven profit without real odds/results
- **Production Release Gate** — Signed CI/operations evidence gate; blocked until every release control passes
- **Automation Orchestrator** — Deterministic ingest/model/odds/decision/execution/settlement/calibration/proof/release/monitoring/backup/recovery stages
- **Signed Live-Execution Policy** — Real bet placement remains blocked until a separately approved authenticated bookmaker placement contract exists

---

## Recent Changes

### Automation & UI
- **Google Search page** — General web and team/player/news public Google HTML search with captcha/block warnings and CSV download
- **PDF placement instructions** — Every match row has a complete Betika-web placement sequence; NO_BET uses best market/outcome, 0% stake, and manual review only
- **White PDF background** — Match and dashboard reports use clear white pages, dark text, light-gray headers, and alternating rows
- **Betika circuit fallback** — ESPN fallback, stale-cache fallback, and explicit source provenance
- **Profitability/release gates** — Server endpoints evaluate real evidence and signed release evidence
- **Automation endpoint** — Dry-run orchestration plus signed external execution-policy validation
- **Auto-analyze toggle** in sidebar — automatically analyzes every fixture when the Fixtures page loads
- **Auto-refresh interval** — configurable 0–1800s slider for continuous automated updates
- **Auto-Scan All Fixtures** button — one-click analysis of all visible fixtures
- **Confidence-sorted feed** — all predictions ranked by confidence tier with edge % tiebreaker
- **Match Analyzer integration** — analyzed fixtures auto-populate the Match Analyzer dropdown

### Bug Fixes
- Fixed `PredictionCard` as proper `@dataclass` — was previously an uninstantiable annotated class
- Fixed `_build_match_model` dead code — full pipeline now executes end-to-end
- Fixed undefined `fixture` variable — added safe `Optional[dict]` parameter
- Fixed `PredictionLedger` import in `streamlit_app.py`
- Fixed missing `backend/requirements.txt` for Docker builds
- Fixed `streamlit_option_menu` dependency
- Fixed `Tuple` import in `backend/analytics.py`
- Fixed `bucket_size` scope bug in `backend/intelligence.py`
- Fixed `fair_odds` undefined in `backend/pipeline.py`
- Fixed `h2h_available` unexpected keyword in `backend/pipeline.py`
- Fixed `home_info`/`away_info` undefined in `backend/pipeline.py`
- Fixed `EvidenceChecklist` import in `backend/pipeline.py`
- Fixed `Optional`/`Any` imports in `backend/scraper.py`
- Removed invalid `hashlib>=4.0.0` from requirements (blocked deployment)
- Removed duplicate requirements sections
- Fixed silent exception swallowing — errors now reported per fixture

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Start the dashboard server
streamlit run streamlit_app.py

# Or start the FastAPI server
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8080
```

---

## Data Sources

| Source | Coverage | Auth |
|--------|----------|------|
| Betika API | East Africa fixtures, odds, live | None (public) |
| ESPN API | Global team search, schedules, results | None (public) |
| ClubELO | Live ELO ratings with empirical fallback | None (public) |
| football-data.org | European leagues, historical data | Free API key |
| yfinance | Public club stock prices | None |
| BeautifulSoup | HTML fallback scraping | None |
| Google public HTML | General web/team/player/news research | None; may block/captcha |

Set `FOOTBALL_DATA_API_KEY=your_key_here` to enable football-data.org.
Set `API_FOOTBALL_KEY=your_key_here` to enable automatic exact-source ingestion
for half-time, goal-sequence, corner, and card market data from API-Football.
The `/api/markets/ingest-exact` endpoint resolves teams, fetches historical
finished fixtures, events, and statistics, and returns exact-source JSON with
source provenance. It requires API-Football v3 access.
The no-key `/api/markets/ingest-public-exact` endpoint uses Sofascore public JSON
first, FotMob public match details when match IDs are supplied, and ESPN public
summary/schedule fallback. Public HTML URLs are collected only for source-specific
exact extraction; generic HTML is not used to fabricate exact event/statistics.

---

## Modelling Stack

### Data Collection
`requests`, `httpx`, `BeautifulSoup`, `soccerdata`, `statsbombpy`, `understat`, `yfinance`

### Data Cleaning & Validation
`pandas`, `polars`, `numpy`, `pyjanitor`, `great_expectations`, `pandera`

### Statistical Modelling
`scipy` (Poisson GLM MLE), `statsmodels`, `scikit-learn`, `xgboost`, `lightgbm`

### Football Analytics
`mplsoccer`, `kloppy`, `socceraction`

### Visualization
`matplotlib` (scoreline heatmap), `plotly`

---

## Architecture

```text
streamlit_app.py          — Primary UI (Dashboard, Analyzer, Fixtures, Intel, History, Sites, Health)
backend/server.py         — FastAPI server (alternative API layer with CORS)
backend/google_scraper.py — Public Google HTML search with captcha/block detection
backend/automation.py     — Automation stages, signed execution policy, backup/recovery
backend/profitability_gate.py — Honest real-evidence profitability proof gate
backend/production_gate.py — Signed production release gate
backend/pdf_report.py     — White-background match/dashboard PDF reports
backend/analytics.py      — Core engine: GLM fits, heatmaps, validation
backend/scraper.py        — Data ingestion: Betika, ESPN, Wikipedia, Understat, etc.
backend/intelligence.py   — Ensemble engine, PredictionLedger, staking, narratives
backend/pipeline.py       — 9-step automated orchestrator (Fixture → Prediction)
backend/market_pipeline.py — xG ingestion, odds tracking, results syncing, model versioning
backend/features.py       — Feature engineering (10 feature groups)
backend/ml_pipeline.py    — XGBoost/LightGBM gradient-boosted models
backend/backtest.py       — Historical ROI, Brier score, CLV, significance tests
backend/calibration.py    — Probability calibration (Platt, Isotonic, Bayesian binning)
backend/monitoring.py     — System observability, sliding-window metrics, alerting
backend/config.py         — Staking ceilings, Kelly multipliers, environment config
backend/aiBetModel/       — Spec-driven sub-package (models, market, staking, quality, reports)
backend/engine/           — Re-export of aiBetModel.staking
backend/frontend/         — Vanilla HTML/CSS/JS dashboard
```

**API Endpoints**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/api/predictions` | Auto-prediction feed |
| GET | `/api/h2h` | Head-to-head historical data |
| GET | `/api/form` | Form momentum and PPG trajectory |
| GET | `/api/scrape` | Build model by team IDs |
| GET | `/api/scrape_by_name` | Build model by team names |
| GET | `/api/betika/scrape` | Build model from Betika fixture |
| GET | `/api/betika/fixtures` | Upcoming Betika fixtures |
| GET | `/api/betika/live` | Live Betika matches |
| GET | `/api/search` | Search teams across ESPN + Betika |
| GET | `/api/chart` | Serve scoreline heatmap PNG |
| GET | `/api/google/search?q=...` | Public Google HTML search |
| POST | `/api/profitability-gate` | Evaluate real chronological out-of-sample evidence |
| POST | `/api/release-gate` | Evaluate signed release evidence |
| POST | `/api/automation/run` | Run deterministic automation stages; dry-run by default |
| POST | `/api/automation/execution-policy` | Validate signed external live-execution approval |

---

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `FOOTBALL_DATA_API_KEY` | football-data.org API key | None |
| `API_FOOTBALL_KEY` | API-Football v3 key for exact-source ingestion | None |
| `BETIKA_BASE_URL` | Override Betika endpoint | `https://api.betika.com` |
| `PREDICTBET_API_KEY` | Optional shared API-key middleware | None |
| `PREDICTBET_RELEASE_SIGNING_KEY` | HMAC key for signed release evidence | None |
| `PREDICTBET_EXECUTION_SIGNING_KEY` | HMAC key for signed live-execution approval | None |
| `PREDICTBET_BETTING_API_KEY` | Reserved provider credential | None |

---

## Requirements

Python 3.9+ and the packages in `requirements.txt`. Key packages:

```text
requests httpx beautifulsoup4
pandas polars numpy scipy statsmodels scikit-learn
xgboost lightgbm mplsoccer kloppy yfinance matplotlib
pandera great_expectations pyjanitor soccerdata
streamlit streamlit-option-menu streamlit-aggrid
```

---

## Project Structure

```text
PredictBet/
├── streamlit_app.py      — Primary Streamlit UI
├── requirements.txt       — Python dependencies
├── Dockerfile             — Container build
├── docker-compose.yml     — Compose config
├── .env                   — Environment variables
├── backend/
│   ├── server.py          — FastAPI server
│   ├── analytics.py       — Core engine: GLM fits, heatmaps
│   ├── scraper.py         — Data collection, GLM modeling
│   ├── intelligence.py    — Staking logic, confidence grading, PredictionLedger
│   ├── pipeline.py        — 9-step automated orchestrator
│   ├── market_pipeline.py — Ledger tracking, odds movement
│   ├── backtest.py        — ROI evaluation
│   ├── calibration.py     — Probability calibration
│   ├── monitoring.py      — System observability
│   ├── config.py          — Staking ceilings, Kelly multipliers
│   ├── aiBetModel/        — Models, market, staking, quality, reports
│   ├── engine/            — Re-export of aiBetModel.staking
│   └── frontend/          — Vanilla HTML/CSS/JS dashboard
```

---

## Streamlit Pages

1. **Dashboard** — Top value bets ranked by EV, filters for league/day/tier
2. **Match Analyzer** — Deep-dive per match: markets, edges, momentum, model agreement, narrative, full report
3. **Today's Fixtures** — Betika upcoming/live matches with batch analyze
4. **Team Intel** — ELO, form, Wikipedia, yfinance per team
5. **Google Search** — Public Google HTML general web/team/player/news research
6. **Historical Performance** — Backtesting, Brier score, calibration ledger
7. **Betting Sites** — Line shopping across scraped sites, best odds comparison
8. **System Health** — Metrics, data source status, automation controls

---

## Automation

The app supports:

1. **Auto-analyze toggle** (sidebar) — When enabled, every fixture is automatically analyzed when the Fixtures page loads
2. **Auto-refresh interval** (sidebar) — Set 0–1800 seconds; app reruns automatically and re-fetches fixtures
3. **Auto-Scan All button** — One-click analysis of all fixtures in the current filtered view
4. **Automation orchestrator** — Deterministic ingest/model/odds/decision/execution/settlement/calibration/proof/release/monitoring/backup/recovery stages
5. **Scheduled GitHub workflow** — Tests and signed release-key check on push/schedule
6. **Dry-run execution** — Live placement is blocked unless a separately approved authenticated provider contract exists

Results are automatically sorted by confidence tier (LOCK → STRONG → VALUE → LEAN → NO_BET) and appear in the Match Analyzer dropdown.

---

## Key Design Principles

- **Never fabricate data** — reduce confidence when unavailable
- **Recommend bets only when positive EV exists**
- **Conservative bankroll management** (fractional Kelly with hard caps)
- **Insufficient evidence → NO BET**
- **Explicit uncertainty** — model disagreement widens reported uncertainty rather than hiding it
- **Auditable** — every prediction is logged with outcomes for Brier/calibration scoring
- **Automated infrastructure** — ingestion, modeling, odds, calibration, proof, release, monitoring, backup, and recovery adapters
- **Honest proof** — proven-profit and production-ready claims remain blocked until real evidence and external controls pass
- **Manual bet placement** — PDF placement instructions are guidance only; the app does not place real bets with the current public Betika client

## License

Research/prototype platform. Production-ready and proven-profit claims require the signed release/profitability gates to pass. Real Betika placement requires a separately approved authenticated placement contract.
