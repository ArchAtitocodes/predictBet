# PredictBet — Deep Reanalysis Report

**Generated:** 2027-01-01  
**Scope:** Current working tree, current staged/unstaged changes, current runtime modules, current tests  
**Primary stack:** Python / Streamlit / FastAPI / vanilla HTML-CSS-JS / SQLite

---

## 1. Executive Assessment

PredictBet is now a broad quantitative football-betting intelligence platform rather than a single model. It contains:

- A Streamlit dashboard
- A FastAPI server
- A vanilla frontend
- Poisson / Dixon-Coles / GLM / ensemble modeling
- Market de-vigging and EV analysis
- Multi-market predictions
- Historical backtesting
- Calibration
- Paper trading
- SQLite ledgers and audit logs
- Public-source scraping
- Arbitrary public URL force gathering
- Responsible-gambling controls
- Immutable hash-chained audit events
- Source-status and deployment-health endpoints

The app has moved significantly beyond the original baseline. The most important current strengths are:

- No fabricated match history in the FastAPI scrape endpoints
- Responsible staking caps at 2% for LOCK/STRONG/VALUE, 1% for LEAN
- Canonical prediction contract for normalization, calibration, edge, EV, tier, and stake
- Server-side manual modeling for the vanilla frontend
- API-key-free public force gathering
- Source-status tracking
- Live Brier/log-loss storage
- Chronological walk-forward validation
- Immutable audit hash chain
- Responsible-gambling limits/cooling-off
- Cross-bookmaker odds aggregation
- Deployment readiness endpoint

The app is still not a complete “world-class” production system. Major remaining risks:

- The repository is a heavily modified working tree with staged, unstaged, untracked, and runtime database files.
- Legacy model implementations and duplicated formulas remain.
- Many old exception handlers silently swallow failures.
- The canonical contract is not yet used by every UI/path.
- The current audit trail is local SQLite, not external immutable storage.
- Responsible-gambling controls are local and user-ID based, not authenticated account enforcement.
- Force gathering cannot bypass authentication/paywalls.
- Arbitrary public URL gathering respects robots.txt and private-network protections.
- The app does not prove profitability; it only estimates probabilities and edges.

---

## 2. Current Architecture

### 2.1 UI surfaces

| Surface | Role |
|---|---|
| `streamlit_app.py` | Primary dashboard, match analyzer, fixtures, backtesting, team intel, bankroll, health |
| `frontend/index.html`, `frontend/app.js`, `frontend/style.css` | Vanilla browser frontend served by FastAPI |
| `backend/server.py` | FastAPI API, static frontend serving, health, force gather, source status, audit, responsible gambling |

### 2.2 Core modeling

| Module | Role |
|---|---|
| `backend/deep_scraper.py` | TeamForm, Poisson/Dixon-Coles build_model, de-vigging, market comparison |
| `backend/analytics.py` | GLM fitting, heatmaps, legacy HTTP handler |
| `backend/intelligence.py` | Ensemble, ledger, staking, narratives, pipeline V2 |
| `backend/contracts.py` | Canonical prediction contract |
| `backend/core_model.py` | Re-export facade for canonical imports |
| `backend/quant_engine.py` | Multi-market EV, Monte Carlo, Asian handicap, portfolios |
| `backend/ml_pipeline.py` | ML pipeline and persisted model support |
| `backend/calibration.py` | Platt, isotonic, Bayesian binning, temperature scaling |

### 2.3 Data ingestion

| Module | Role |
|---|---|
| `backend/deep_scraper.py` | Betika, ESPN, football-data.org, Wikipedia, weather, referee, H2H |
| `backend/aggressive_scraper.py` | ESPN global scanner, football-data.co.uk, Sofascore, FotMob, odds, 12-worker match intelligence |
| `backend/market_pipeline.py` | xG, news, odds movement, multi-bookmaker aggregation, versioned ledger |
| `backend/public_force.py` | API-key-free public source and arbitrary public URL force gathering |
| `backend/fault_tolerance.py` | Retry, circuit breaker, cache, source manager |

### 2.4 Operations and trust

| Module | Role |
|---|---|
| `backend/source_status.py` | Per-source status/freshness/latency/failure |
| `backend/live_metrics.py` | Live Brier/log-loss storage |
| `backend/walk_forward.py` | Chronological walk-forward validation |
| `backend/audit_trail.py` | Hash-chained append-only audit events |
| `backend/responsible_gambling.py` | Session/loss limits/cooling-off |
| `backend/deployment_health.py` | Readiness/deployment health |
| `backend/monitoring.py` | Sliding-window metrics, alerts, paper trading |
| `backend/migrations.py` | SQLite schema migrations |

---

## 3. Current Strengths

### 3.1 Data integrity

FastAPI `/api/scrape` and `/api/betika/scrape` now reject malformed or empty forms instead of replacing them with invented five-match histories.

The API also:

- Requires a verified league slug for Betika scrape
- Returns HTTP 422 for missing verified history
- Does not silently fall back to `"eng.1"` in the Betika scrape path

### 3.2 Responsible staking

`STAKE_CEILINGS` and `AggressiveStakeEngine.TIER_CAPS` now use:

- LOCK 2%
- STRONG 2%
- VALUE 2%
- LEAN 1%
- NO_BET 0%

The old 10%/5%/3% high-ceiling path has been removed.

### 3.3 Canonical contract

`backend/contracts.py` now provides:

- Probability normalization
- Calibration application
- Shin de-vigging
- Edge calculation
- EV calculation
- Tier determination
- Responsible stake sizing
- Standard disclaimer

Streamlit, FastAPI predictions, and pipeline staking now use this contract in key paths.

### 3.4 Frontend consistency

The vanilla frontend no longer performs its own Poisson/de-vigging formulas for manual entries. Manual entry now calls:

```text
POST /api/manual/predict
```

The server performs the model calculation and returns the canonical contract.

### 3.5 Force gathering

`backend/public_force.py` now supports:

- Configured public source catalog gathering
- Arbitrary public URL gathering
- Requests retry
- Playwright browser fallback
- HTML text/table/JSON-LD/link extraction
- Public URL validation
- Private/internal IP blocking
- robots.txt handling
- Source latency/status
- Explicit no-key report flags

Force gather report flags:

```json
{
  "api_key_used": false,
  "api_key_env_read": false,
  "auth_paywall_bypass": false
}
```

The force collector does not read API-key environment variables. It does not bypass authentication or paywalls.

### 3.6 Trust and observability

Current trust modules include:

- Source status
- Live metrics
- Walk-forward validation
- Immutable hash-chain audit
- Responsible-gambling controls
- Deployment readiness
- System monitor and alert log

---

## 4. Current Critical Risks

### 4.1 Working-tree instability

The repository has extensive staged/unstaged/untracked changes, runtime SQLite WAL/SHM files, untracked modules, and generated images.

This creates:

- Merge conflicts
- Accidental deletion/replacement risk
- Difficult reproducibility
- Database files that may contain runtime state
- Unknown provenance for untracked modules

The repository should be committed into coherent feature commits or a release branch before production deployment.

### 4.2 Canonical contract is not universal

The contract exists, but several paths still calculate their own:

- Tier
- Edge
- Stake
- Calibration
- Probability normalization

Remaining direct `AggressiveStakeEngine.suggest()` usage exists in:

- `backend/quant_engine.py`
- `backend/analytics.py`
- tests

The server predictions now use the contract, but other endpoints and legacy paths still contain their own formulas.

### 4.3 Legacy silent failure handling

The current tree still contains many old handlers:

- `except Exception: pass`
- `except Exception: continue`
- Optional enrichment failures hidden
- Scraper failures that return empty/default data
- `deep_scraper.py` has 75 broad exception matches
- `pipeline.py` has 34 broad exception matches
- `aggressive_scraper.py` has 30 broad exception matches

This means a UI can display a result that looks complete while one or more sources failed.

### 4.4 Source-status is not yet universal

`SourceStatusStore` is centralized, but:

- Legacy scraper paths do not consistently record failures
- Some source failures are only logged
- Some failures are converted to empty lists/dicts
- Some optional enrichment failures never reach source-status

The UI may show source-status for a source that was never contacted.

### 4.5 Calibration contract is weak

`CalibrationManager.apply_all()` can apply saved calibrators, but:

- Calibration application is not guaranteed in every path
- Saved calibrator selection is not versioned with model version
- Calibration drift is not automatically compared against live metrics
- Calibration fit requires enough samples but model/version provenance is weak

### 4.6 Walk-forward validation is a foundation, not a proof

`walk_forward.py`:

- Uses chronological folds
- Applies isotonic calibration inside each training fold
- Does not test production model parameters
- Does not evaluate financial ROI
- Does not calculate significance
- Does not handle market odds/closing-line value
- Does not compare model generations statistically

It is useful validation infrastructure, but not a complete historical proof.

### 4.7 Live metrics are not immutable

`LiveMetricsStore`:

- Stores probabilities and actual result
- Calculates Brier/log-loss
- Is local SQLite
- Does not hash-chain records
- Does not store model/version provenance strongly
- Does not prevent update/delete at the database level

The audit trail is separate and hash-chained, but live metrics are not automatically linked to audit events.

### 4.8 Audit trail is local-only

`AuditTrail`:

- Uses SQLite
- Hash-chains events
- Uses update/delete triggers
- Can still be modified by deleting the database file
- Is not externally anchored
- Is not replicated
- Is not signed
- Does not prove the event existed before a specific external timestamp

It is tamper-evident locally, not externally immutable.

### 4.9 Responsible-gambling controls are not enforcement

`ResponsibleGamblingStore`:

- Uses a local user ID
- Is not authenticated
- Is not account-bound
- Is not enforced by the betting workflow
- Does not prevent a user from changing a user ID
- Does not stop external betting
- Does not enforce a universal site/session limit

It is a local control foundation, not an account-level responsible-gambling system.

### 4.10 Force gathering cannot bypass authentication/paywalls

The force collector:

- Uses public HTTP/HTTPS only
- Respects robots.txt
- Blocks private/internal IPs
- Does not bypass login
- Does not bypass paywall
- Does not bypass Cloudflare/auth challenges
- Does not use API keys
- Does not inject cookies or credentials

This is correct for authorized access. The user requested bypassing authentication/paywalls, but bypassing them would be unauthorized access to protected content and cannot be implemented safely.

### 4.11 Arbitrary URL gathering is SSRF-resistant but not perfect

The URL validator:

- Resolves DNS
- Rejects private/internal IP ranges
- Allows public IPs

Remaining risks:

- DNS rebinding between validation and request
- Redirects to private/internal addresses
- CDN/public IP behavior
- IPv6 edge cases
- Public URL with malicious content
- HTML/text extraction may consume very large pages
- Browser fallback may execute hostile JavaScript

The current implementation should revalidate every redirect target and apply content-size limits.

### 4.12 Docker health check is shallow

The Dockerfile health check only checks `/api/health`.

The current `/api/health` includes readiness, but:

- It does not prove external sources are reachable
- It does not prove model generation works
- It does not prove database migration status
- It does not prove audit chain validity
- It does not prove live metrics storage works

`/api/deployment-health` is richer but not yet used by Docker health checks.

### 4.13 Production error monitoring is not external

Current monitoring:

- SQLite alert log
- Application logger
- System monitor

Missing:

- Sentry/OpenTelemetry
- External log shipping
- Error grouping
- Alert escalation
- On-call routing
- Uptime monitoring
- External synthetic health checks

---

## 5. Current Test/Validation State

The current full-suite reanalysis run produced:

- 271 passed
- 1 failed

The single failure was the force-gather endpoint test monkeypatch:

- Test imported top-level `public_force`
- Server endpoint loaded package `backend.public_force`
- Monkeypatch targeted the wrong module instance

The test was corrected to patch `backend.public_force`.

The targeted force/server test run after correction produced:

- 20 passed

The prior complete suite before the test-only monkeypatch issue produced:

- 272 passed

The current test suite should be rerun after the test correction to confirm 272 passed.

### 5.1 Tests that exist

Current test modules cover:

- Server endpoints
- Pipeline
- Intelligence/staking
- Config
- Calibration
- Backtest
- Market pipeline
- Scraper
- ML pipeline
- Monitoring
- Analytics
- Aggressive/quant
- Improvements
- Roadmap modules
- CLV
- Sharp scanner

### 5.2 Missing tests

Missing or incomplete:

- End-to-end force gather with arbitrary URL
- Redirect-to-private SSRF test
- DNS rebinding test
- robots.txt disallowed test
- Auth/paywall failure test
- Canonical contract consistency across every UI/path
- Cross-bookmaker odds consensus test
- Audit tamper test
- Audit external verification test
- Responsible-gambling enforcement test
- Deployment health with missing DB
- Full production readiness test
- Live metrics settlement immutability test
- Walk-forward leakage test with future-data trap

---

## 6. Current API Surface

Important current endpoints:

| Endpoint | Purpose |
|---|---|
| `/api/health` | Basic health + readiness/disclaimer |
| `/api/deployment-health` | Deployment readiness |
| `/api/source-status` | Source freshness/failure/latency |
| `/api/live-metrics` | Live Brier/log-loss |
| `/api/walk-forward` | Chronological validation |
| `/api/audit/verify` | Verify hash chain |
| `/api/audit/record` | Append audit event |
| `/api/force-gather` | API-key-free public force gathering |
| `/api/odds/aggregate` | Cross-bookmaker best prices/consensus |
| `/api/responsible-gambling/status` | Current control status |
| `/api/responsible-gambling/set-limits` | Set limits |
| `/api/responsible-gambling/cool-off` | Start cooling-off |
| `/api/responsible-gambling/record-loss` | Record loss |
| `/api/manual/predict` | Server-side manual model |
| `/api/scrape` | ESPN ID model |
| `/api/betika/scrape` | Betika team scrape |
| `/api/predictions` | Auto prediction feed |
| `/api/aggressive-intel` | 12-worker match intelligence |
| `/api/aggressive-scan` | Global aggressive scan |
| `/api/espn/fixtures` | Global ESPN fixtures |
| `/api/fduk/backtest` | Football-data.co.uk walk-forward backtest |
| `/api/ml/status` | ML status |
| `/api/sharp-scan` | Sharp scanner |

---

## 7. Revised Prioritized Roadmap

### Priority 1 — Canonicalize every path

- Replace direct `AggressiveStakeEngine.suggest()` usage with `canonical_stake`.
- Replace direct tier formulas with `tier_for_edge`.
- Replace direct edge/EV formulas with canonical contract.
- Use the contract in:
  - `quant_engine.py`
  - `analytics.py`
  - server predictions
  - pipeline
  - Streamlit
  - vanilla frontend
- Add contract consistency tests.

### Priority 2 — Complete source failure surfacing

- Replace broad `pass` handlers in:
  - `deep_scraper.py`
  - `pipeline.py`
  - `aggressive_scraper.py`
  - `analytics.py`
- Record source status for every source attempt.
- Return structured source failures to UI.
- Distinguish:
  - unavailable
  - timeout
  - invalid response
  - auth required
  - paywall
  - robots disallowed
  - private/internal blocked
- Add source freshness badges to every prediction.

### Priority 3 — Model/version provenance

- Create a model version manifest:
  - code hash
  - parameters
  - calibration model
  - feature set
  - source list
- Store model version with every prediction.
- Link prediction to:
  - source freshness
  - source failures
  - calibration version
  - audit event
- Add model promotion/rollback.

### Priority 4 — Validation and financial proof

- Extend walk-forward validation:
  - production model parameters
  - market odds
  - closing odds
  - CLV
  - ROI
  - significance
  - drawdown
  - maximum exposure
- Add multiple model-generation comparison.
- Add calibration drift alerts.
- Add live Brier/log-loss by model/version.

### Priority 5 — Audit and external immutability

- Add external append-only storage:
  - object lock/WORM
  - signed audit events
  - timestamp anchoring
- Replicate SQLite audit database.
- Link live metrics to audit events.
- Add audit export/verification CLI.
- Add tamper tests.

### Priority 6 — Responsible-gambling enforcement

- Authenticated account/user ID
- Server-side account enforcement
- Session limits
- Loss limits
- Cooling-off
- Deposit limits
- Reality checks
- Lockout self-exclusion
- Explicit no-guarantee messaging
- No external betting enforcement claim

### Priority 7 — Force gather hardening

- Revalidate redirect targets
- Apply content-size limits
- Apply total crawl limits
- Apply per-domain rate limits
- Add DNS rebinding protection
- Add IPv6 private-range checks
- Add robots-cache
- Add auth/paywall classification
- Add browser fallback policy
- Add per-domain source status
- Add crawl export and audit

### Priority 8 — Production monitoring

- Add OpenTelemetry
- Add Sentry or equivalent
- Add external log shipping
- Add uptime checks
- Add synthetic model-generation checks
- Use `/api/deployment-health` in Docker health check
- Add alert escalation
- Add per-source SLA thresholds

### Priority 9 — Legacy cleanup

- Remove duplicate `.bak` files already removed
- Remove legacy parallel implementations
- Consolidate:
  - `deep_scraper.build_model`
  - `analytics` formulas
  - `core_model` facade
  - `server` formulas
  - `streamlit` formulas
- Remove legacy `AnalyticsHTTPHandler` after CLI migration
- Add deprecation warnings

### Priority 10 — Deployment/reproducibility

- Commit coherent feature changes
- Add release tags
- Add migration runner startup
- Add database backup/restore
- Add secrets management
- Add production CORS policy
- Add API-key auth test
- Add container non-root verification
- Add CI test matrix
- Add full suite reproducibility

---

## 8. Final Verdict

PredictBet is now a serious quantitative football-betting research platform with a strong breadth of features. It has made meaningful progress in:

- Data integrity
- Responsible staking
- Canonical contracts
- Source observability
- Calibration infrastructure
- Walk-forward validation
- Audit
- Responsible-gambling controls
- Public force gathering
- Deployment readiness

It is not yet a complete world-class production system.

The next highest-value work is:

1. Canonicalize every path.
2. Surface every source failure.
3. Add model/version provenance.
4. Add financial walk-forward proof.
5. Externalize audit and monitoring.
6. Enforce responsible-gambling controls through authenticated accounts.
7. Harden force gathering against redirects/DNS rebinding.

The app should remain explicitly framed as a statistical research/decision-support system, not a guarantee of profit.
