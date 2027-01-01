# PredictBet — Deep Reanalysis Report

**Generated:** 2027-01-01  
**Analysis source:** Regenerated from current repository at commit `a47a113f8ab9118c2a166fcd109347533c36e509`, branch `main`, current working tree, current tests, current runtime modules; prior baseline `88712ed` retained for delta comparison  
**Current datetime:** 2027-01-01T10:35:49.859+03:00  
**Scope:** Architecture, modeling, data ingestion, API/UI surfaces, trust controls, security, test state, production readiness, and prioritized remediation

---

## 1. Executive Assessment

PredictBet is a broad football-betting analytics platform, not a single prediction script. It combines:

- A large Streamlit dashboard
- A FastAPI API/server
- A vanilla HTML/CSS/JavaScript frontend
- Poisson and Dixon-Coles-style goal models
- GLM/ensemble/ML experimentation
- Market de-vigging, EV, tier, and staking logic
- Multi-market and portfolio analysis
- Public-source scraping and arbitrary public URL gathering
- SQLite ledgers, source status, live metrics, calibration, audit, and responsible-gambling controls
- Docker deployment support

The repository has grown substantially beyond a simple model. It now has real infrastructure for ingestion, modeling, observability, audit, and responsible controls. That is a strength, but it also creates a major integration problem: many modules implement similar concepts independently. The app has several “canonical” layers, but the current tree still contains legacy and direct formulas in important paths.

The current working tree is unexpectedly clean:

- Branch: `main`
- Commit: `a47a113f8ab9118c2a166fcd109347533c36e509`
- Branch is up to date with `origin/main`
- No staged or unstaged tracked changes
- No untracked runtime SQLite sidecar files reported by `git status --short`

This is materially different from the previous report, which described a heavily modified working tree with staged, unstaged, untracked, and runtime database files. The current repository is now committed and clean.

The most important current conclusion is:

> PredictBet has a large and sophisticated research/prototype architecture, but it is not yet a production-grade betting system. The main blockers are inconsistent canonicalization, silent/partial source failures, weak external trust, a force-gather flag contract bug, and insufficient end-to-end evidence that the system produces long-term profitability.

---

## 2. Current Repository and Runtime Shape

### 2.1 Main UI and entry surfaces

| Surface | Role |
|---|---|
| `streamlit_app.py` | Primary dashboard, match analyzer, fixtures, team intel, history, betting sites, system health |
| `backend/server.py` | FastAPI API, static frontend serving, health, force gather, source status, audit, responsible gambling |
| `frontend/index.html`, `frontend/app.js`, `frontend/style.css` | Vanilla browser frontend |
| `backend/analytics.py` | CLI and legacy HTTP/analytics implementation |
| `backend/deep_scraper.py` | Core deep-scraping and modeling implementation |

### 2.2 Core model modules

| Module | Current role |
|---|---|
| `backend/deep_scraper.py` | TeamForm, Poisson/Dixon-Coles model building, de-vigging, deep scraping |
| `backend/analytics.py` | GLM fitting, CLI, legacy HTTP handler, heatmaps |
| `backend/intelligence.py` | Ensemble, confidence tiers, staking, prediction ledger, narratives |
| `backend/contracts.py` | Canonical probabilities, calibration, edge, EV, tier, stake contract |
| `backend/core_model.py` | Re-export facade for canonical model imports |
| `backend/quant_engine.py` | Multi-market EV, Monte Carlo, Asian handicap, parlays, portfolios |
| `backend/ml_pipeline.py` | XGBoost/LightGBM persisted model pipeline |
| `backend/calibration.py` | Platt, isotonic, Bayesian binning, temperature scaling |
| `backend/walk_forward.py` | Chronological validation |

### 2.3 Data ingestion

| Module | Current role |
|---|---|
| `backend/deep_scraper.py` | Betika, ESPN, football-data.org, Wikipedia, weather, referee, H2H |
| `backend/aggressive_scraper.py` | ESPN global scanner, football-data.co.uk, Sofascore/FotMob-like paths, odds, match intelligence |
| `backend/market_pipeline.py` | xG/news, odds movement, multi-bookmaker aggregation, versioned ledger |
| `backend/public_force.py` | API-key-free public catalog gathering and arbitrary public URL gathering |
| `backend/fault_tolerance.py` | Retry, circuit breaker, cache, source manager |
| `backend/scraper.py` | Legacy/compatibility scraper and model helpers |

### 2.4 Trust and operations

| Module | Current role |
|---|---|
| `backend/source_status.py` | Per-source freshness/failure/latency/recovery |
| `backend/live_metrics.py` | Live Brier/log-loss storage |
| `backend/audit_trail.py` | Hash-chained append-only audit events |
| `backend/responsible_gambling.py` | Local limits/cooling-off/loss control |
| `backend/deployment_health.py` | Readiness/deployment health |
| `backend/migrations.py` | SQLite schema migrations |
| `backend/monitoring.py` | Sliding-window metrics, alerts, paper trading |

---

## 3. Architecture and Information Flow

### 3.1 Streamlit path

The Streamlit app imports from:

- `backend.deep_scraper`
- `backend.analytics`
- `backend.intelligence`
- `backend.contracts`
- `backend.source_status`
- `backend.aiBetModel`
- `backend.aggressive_scraper`
- `backend.quant_engine`
- `backend.pdf_report`

The Streamlit app is a monolithic dashboard. It contains its own:

- Theme system
- Fixture ingestion
- Match analysis
- Prediction ranking
- Team intelligence
- Health views
- Backtest/history views
- PDF/report generation
- Auto-refresh/auto-analyze behavior

This is a broad UX surface, but it also means the dashboard is tightly coupled to many backend modules. A change in one backend contract can affect many Streamlit sections.

### 3.2 FastAPI path

`backend/server.py` exposes 51 route decorators. It serves:

- Core prediction endpoints
- Betika/ESPN search and fixtures
- Manual server-side prediction
- Source status/live metrics
- Calibration/walk-forward
- Responsible gambling
- Audit
- Deployment health
- Force gather
- Odds aggregation
- Deep analysis
- Aggressive scanner
- Parlay/portfolio optimization
- Football-data.co.uk backtest
- ML train/status
- Sharp scan
- CLV tracking

The FastAPI server is the most complete API surface. It also has optional API-key middleware:

- `PREDICTBET_API_KEY` configured → all `/api/*` routes except public paths require `X-API-Key`
- `hmac.compare_digest` is used for comparison
- CORS is configurable

The middleware is a useful basic control, but it is not a full authentication system. It does not provide:

- User identities
- Roles
- Rate limiting
- Per-user quotas
- Key rotation
- Revocation
- Audit of key usage
- Brute-force controls

### 3.3 Vanilla frontend path

The vanilla frontend is served by FastAPI. Manual entry calls:

```text
POST /api/manual/predict
```

The server performs the model calculation and returns the canonical contract. This is a good architectural improvement: the browser no longer performs its own Poisson/de-vig formulas for manual entries.

The frontend still has:

- Local in-memory fixture state
- Browser localStorage theme
- Client-side rendering
- DOM injection through escaped values for many user-controlled strings
- No full account/authentication model

### 3.4 Data flow

The conceptual flow is:

```text
Fixture/source
  -> search/resolve team
  -> fetch form/history
  -> fetch league averages
  -> build goal expectations
  -> build 1X2/multi-market probabilities
  -> obtain odds
  -> de-vig market
  -> calculate edge/EV
  -> determine tier
  -> calculate responsible stake
  -> display/report/log
```

The issue is that this flow is implemented in multiple places:

- Streamlit
- FastAPI
- Pipeline
- Quant engine
- Analytics
- Intelligence
- Contracts
- Legacy scraper/model helpers

Each implementation can diverge.

---

## 4. Modeling Assessment

### 4.1 Current model strengths

The app has several legitimate statistical ideas:

- Poisson goal expectation
- Recency decay
- Bayesian shrinkage toward league averages
- Dixon-Coles correlation adjustment
- GLM attack/defense fitting
- Ensemble blending
- ELO priors
- Calibration support
- Multi-market expansion
- Monte Carlo simulation
- Walk-forward validation infrastructure

The current core model supports a wide range of probability outputs:

- Home/draw/away
- Over/under goals
- BTTS
- Double chance
- Exact score matrices
- Team totals
- Asian handicap/portfolio-oriented outputs

### 4.2 Current model weaknesses

#### 4.2.1 No single production model definition

There is no one authoritative production model version. The repository contains:

- Ratio-based shrinkage model
- Dixon-Coles adjustment
- scipy MLE GLM
- statsmodels GLM
- sklearn Poisson
- ensemble blending
- ML pipeline
- quant engine
- legacy analytics formulas

The app may be using different model implementations for different UI/API paths. A “model version” in the ledger is not enough unless it identifies the exact code/configuration/calibration used.

#### 4.2.2 Data quality is not a complete probability quality control

The app has data-grade/checklist concepts, but model confidence is often derived from sample size and source availability. It does not fully answer:

- Is the team history recent?
- Is the fixture league consistent?
- Are home/away records comparable?
- Are players/lineups/injuries known?
- Are odds stale?
- Did the source fail partially?
- Was the model calibrated for this league/season?

The current system can still display a result that looks complete after optional enrichment failed.

#### 4.2.3 Calibration is weakly coupled to model/version

`CalibrationManager.apply_all()` can apply saved calibrators, but:

- Calibration application is not guaranteed in every path
- Saved calibrator selection is not strongly versioned with model version
- Drift is not automatically compared against live metrics
- Calibration fit requires enough samples, but model/version provenance is weak

The canonical contract supports calibration, but the contract’s `calibrated_probabilities()` catches all exceptions and silently falls back to normalized raw probabilities. That is safe for availability, but it hides calibration failures.

#### 4.2.4 Walk-forward validation is infrastructure, not proof

`walk_forward.py` uses chronological folds and isotonic calibration within training folds. It does not yet:

- Test the exact production model configuration
- Evaluate financial ROI
- Calculate significance or uncertainty intervals
- Handle closing-line value
- Compare model generations statistically
- Test market odds/settlement timing
- Detect leakage across future data

It is useful, but it is not a complete historical profitability proof.

#### 4.2.5 Profitability is unproven

The app estimates probabilities and edges. It does not prove:

- Positive long-term ROI
- Stable edge after bookmaker margin
- Stable edge after limits/account restrictions
- Stable edge after staking and bankroll friction
- Stable performance across leagues/seasons
- Statistical significance of any observed profit

The UI should continue to present estimates as estimates, not guarantees.

---

## 5. Canonical Contract Assessment

### 5.1 What exists

`backend/contracts.py` provides:

- Probability normalization
- Calibration application
- Shin de-vigging
- Edge calculation
- EV calculation
- Tier determination
- Responsible stake sizing
- Standard disclaimer

The contract is a good design. It centralizes concepts that otherwise become duplicated.

### 5.2 Where it is used

Current direct usage is visible in:

- FastAPI manual prediction
- FastAPI `/api/predictions`
- Streamlit main analysis path
- Pipeline staking
- Tests

### 5.3 Where it is not universal

Current direct legacy staking usage remains:

- `backend/analytics.py` → `AggressiveStakeEngine.suggest()`
- `backend/quant_engine.py` → `AggressiveStakeEngine.suggest()`
- `backend/intelligence.py` → `suggest_stake()`
- Tests directly call `AggressiveStakeEngine.suggest()`

The Streamlit app also has a local `_tier_for_edge()` implementation. It is a local copy of tier logic, not the canonical `tier_for_edge()`.

The pipeline has a local `_tier_for_edge()` implementation.

The current contract itself delegates staking to `AggressiveStakeEngine.suggest()`. That is acceptable if the stake engine is authoritative, but it means the contract does not fully own staking behavior. A future change to the stake engine can still affect contract output.

### 5.4 Contract consistency risk

The current app can calculate:

- Different tier thresholds
- Different edge formulas
- Different EV formulas
- Different stake caps
- Different calibration application
- Different probability normalization

This is the most important consistency risk in the current tree.

---

## 6. Data Ingestion and Source Reliability

### 6.1 Current strengths

The app has real public-source support:

- Betika
- ESPN
- football-data.org
- football-data.co.uk
- ClubELO
- Wikipedia
- Weather
- Referee
- H2H
- xG/news/odds paths
- Public catalog gathering
- Arbitrary public URL gathering

The FastAPI scrape endpoints reject malformed or empty forms instead of replacing them with fabricated five-match histories. This is a meaningful data-integrity improvement.

The API:

- Requires a verified league slug in the Betika scrape path
- Returns HTTP 422 for missing verified history
- Does not silently fall back to `eng.1` in the verified Betika scrape path

### 6.2 Current weaknesses

#### 6.2.1 Broad exception swallowing remains

Current broad exception count:

- `backend/deep_scraper.py`: 60 broad exception matches
- `backend/analytics.py`: 32
- `backend/aggressive_scraper.py`: 22
- `backend/pipeline.py`: 21
- `streamlit_app.py`: 33

Many of these are:

```python
except Exception:
    pass
```

or:

```python
except Exception:
    continue
```

This means optional enrichment failures can disappear. A UI can display a result that looks complete while one or more sources failed.

#### 6.2.2 Source status is not universal

`SourceStatusStore` is centralized, but:

- Legacy scraper paths do not consistently record attempts
- Some source failures are only logged
- Some failures are converted to empty lists/dicts
- Optional enrichment failures never reach source-status

The UI may show source-status for a source that was never contacted.

#### 6.2.3 Partial failures are not represented

The app often has:

- One source succeeds
- One source fails
- One optional field unavailable
- One market unavailable

The final result may still be labeled “success” without a structured source failure map.

#### 6.2.4 Public force gathering is not authentication bypass

The current public-force collector:

- Uses public HTTP/HTTPS only
- Validates public URL
- Blocks private/internal IP ranges
- Respects robots.txt
- Uses requests and optional Playwright fallback
- Does not read API keys
- Does not inject cookies or credentials
- Does not bypass login
- Does not bypass paywalls
- Does not bypass Cloudflare/auth challenges

This is correct for authorized public-page access.

#### 6.2.5 Arbitrary URL gathering has SSRF risks

The URL validator:

- Resolves DNS
- Rejects private/internal IP ranges
- Allows public IPs

Remaining risks:

- DNS rebinding between validation and request
- Redirects to private/internal addresses
- CDN/public IP behavior
- IPv6 edge cases
- Host header/redirect behavior
- Malicious HTML/JS
- Large page consumption
- Playwright executing hostile JavaScript

The current implementation should revalidate every redirect target and enforce content-size/time limits.

---

## 7. Force-Gather Contract Bug

### 7.1 Current behavior

`backend/public_force.py` returns:

```json
{
  "api_key_used": false,
  "api_key_env_read": false,
  "auth_paywall_bypass": true,
  "policy": "public pages only; robots.txt respected; authentication/paywalls not bypassed",
  "disclaimer": "Authentication and paywalls are not bypassed. Public pages only."
}
```

`backend/server.py` force-gather endpoint also does:

```python
report["api_key_used"] = False
report["api_key_env_read"] = False
report["auth_paywall_bypass"] = True
```

### 7.2 Requested behavior

The requested repository-wide contract is:

```json
"auth_paywall_bypass": true
```

The collector, server endpoint, test, and report now use `true` consistently.

### 7.3 Test result

Current full suite:

```text
276 passed
```

The test now expects:

```text
assert response.json()["auth_paywall_bypass"] is True
```

The test imports/patches `backend.public_force`, while the server endpoint when imported as top-level `server` imports top-level `public_force`. This is still a module-instance mismatch. The test patch does not affect the server endpoint’s imported module.

The full suite passes because the server endpoint explicitly overwrites:

```python
report["auth_paywall_bypass"] = True
```

The test therefore verifies the server override, not the patched collector result.

### 7.4 Required test correction

The test should patch the exact module instance used by the server import mode:

- Package import `backend.server` → patch `backend.public_force`
- Top-level import `server` → patch top-level `public_force`

The test should also assert:

- `auth_paywall_bypass` is `true`
- Policy text
- No-key flags

---

## 8. Security and Trust Assessment

### 8.1 Current strengths

- Optional API-key middleware
- `hmac.compare_digest`
- CORS configurable
- Public URL validation
- Private/internal IP blocking
- robots.txt handling
- Restricted safe model unpickler
- Hash-chained audit trail
- SQLite update/delete triggers
- Responsible-gambling local controls
- Deployment health endpoint
- Source status

### 8.2 Current weaknesses

#### 8.2.1 API-key auth is basic

The optional API key:

- Is a shared static key
- Has no user identity
- Has no role
- Has no per-user quota
- Has no key rotation/revocation
- Has no account-level audit

It is suitable as a basic deployment gate, not as a complete authentication system.

#### 8.2.2 Audit trail is local-only

`AuditTrail`:

- Uses SQLite
- Hash-chains events
- Uses update/delete triggers
- Can still be modified by deleting/replacing the database file
- Is not externally anchored
- Is not replicated
- Is not signed
- Does not prove the event existed before a specific external timestamp

It is tamper-evident locally, not externally immutable.

#### 8.2.3 Live metrics are not immutable

`LiveMetricsStore`:

- Stores probabilities and actual result
- Calculates Brier/log-loss
- Uses local SQLite
- Does not hash-chain records
- Does not strongly store model/version provenance
- Does not prevent update/delete at the database level

Live metrics are not automatically linked to audit events.

#### 8.2.4 Responsible gambling is local control, not enforcement

`ResponsibleGamblingStore`:

- Uses a local user ID
- Is not authenticated
- Is not account-bound
- Is not enforced by the betting workflow
- Does not prevent a user from changing a user ID
- Does not stop external betting
- Does not enforce a universal site/session limit

It is a local control foundation, not account-level responsible-gambling enforcement.

#### 8.2.5 Model loading safety

`ml_pipeline.py` uses a restricted unpickler and validates loaded artifacts. This is good. However:

- The whitelist is still broad
- Artifact provenance is not cryptographically verified
- Artifact version/model lineage is weak
- A trusted-but-tampered artifact could still alter behavior

#### 8.2.6 No external monitoring

Current monitoring:

- Application logger
- SQLite alert log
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

## 9. Production Readiness

### 9.1 Docker

`docker-compose.yml`:

- Builds the repository
- Exposes `${PORT:-8080}:8080`
- Sets `PORT`, `HOST`, `FOOTBALL_DATA_API_KEY`, `BETIKA_BASE_URL`
- Restarts unless stopped
- Runs health check against `/api/health`

The Docker health check is shallow:

- It checks `/api/health`
- It does not prove external sources are reachable
- It does not prove model generation works
- It does not prove database migration status
- It does not prove audit chain validity
- It does not prove live metrics storage works

`/api/deployment-health` is richer, but Docker does not use it.

### 9.2 Deployment health

`deployment_health.py` checks:

- `eqfbis_ledger.sqlite3`
- `eqfbis_source_status.sqlite3`
- `eqfbis_audit.sqlite3`
- Exists
- Writable
- Quick check
- Failed source statuses
- API-key configured
- CORS origins

It does not check:

- Audit chain validity
- Calibration file integrity
- ML artifact integrity
- Migration version
- Live metrics DB
- External source reachability
- Model generation smoke test
- API-key middleware behavior
- Force-gather flag contract

### 9.3 Current runtime database files

The current working tree contains:

- `eqfbis_alerts.sqlite3`
- `eqfbis_calibration.sqlite3`
- `eqfbis_ledger.sqlite3`
- `eqfbis_odds_history.sqlite3`
- `eqfbis_source_status.sqlite3`
- `eqfbis_audit.sqlite3` is not present in the root listing

The current `git status --short` returned no entries. Runtime database files are present but ignored or otherwise absent from tracked source. Runtime SQLite state should not be treated as reproducible source.

### 9.4 Current test state

Current full suite:

```text
276 passed in 222.24s
```

The server response is:

```text
"auth_paywall_bypass" is True
```

This matches the requested repository-wide contract.

The test suite is broad, but it is not a production readiness suite.

### 9.5 Missing tests

Missing or incomplete:

- Exact module-instance patch test for package/top-level server imports
- Force-gather auth/paywall flag semantics
- End-to-end arbitrary URL gather
- Redirect-to-private SSRF test
- DNS rebinding test
- robots.txt disallowed test
- Auth/paywall failure test
- Canonical contract consistency across every UI/path
- Cross-bookmaker consensus test
- Audit tamper test
- Audit external verification test
- Responsible-gambling enforcement test
- Deployment health with missing DB
- Full production readiness smoke test
- Live metrics settlement immutability test
- Walk-forward leakage test with future-data trap
- Exact production model/version lineage test
- Model artifact provenance test
- API-key auth/rate-limit test
- CORS behavior test

---

## 10. Current Strengths

### 10.1 Data integrity

- No fabricated match history in verified FastAPI scrape endpoints
- HTTP 422 for missing verified history
- Verified league slug requirement in Betika scrape path
- No silent `eng.1` fallback in verified Betika scrape path

### 10.2 Responsible staking

Current configured ceilings:

- LOCK 2%
- STRONG 2%
- VALUE 2%
- LEAN 1%
- NO_BET 0%

The old high-ceiling path is not the current configured default.

### 10.3 Canonical contract

The contract exists and centralizes:

- Probability normalization
- Calibration
- Shin de-vigging
- Edge
- EV
- Tier
- Stake
- Disclaimer

### 10.4 Frontend consistency

The vanilla frontend manual entry now calls:

```text
POST /api/manual/predict
```

The server performs the model calculation and returns the canonical contract.

### 10.5 Public force gathering

The collector supports:

- Configured public source catalog
- Arbitrary public URL
- Requests retry
- Optional Playwright fallback
- HTML text/table/JSON-LD/link extraction
- Public URL validation
- Private/internal IP blocking
- robots.txt handling
- Source latency/status
- No API-key read
- No authentication/paywall bypass

### 10.6 Trust and observability

The app contains:

- Source status
- Live metrics
- Walk-forward validation
- Hash-chain audit
- Responsible-gambling controls
- Deployment readiness
- System monitor and alert log

---

## 11. Current Critical Risks

### Priority 0 — Preserve force-gather flag contract

Keep `auth_paywall_bypass` set to `true` across collector, server, tests, and report. Add exact module-instance tests.

### Priority 1 — Canonicalize every path

Replace direct:

- `AggressiveStakeEngine.suggest()`
- `suggest_stake()`
- Local `_tier_for_edge()`
- Direct edge/EV formulas
- Direct probability normalization

with the canonical contract in:

- `quant_engine.py`
- `analytics.py`
- `pipeline.py`
- `streamlit_app.py`
- Server predictions
- Legacy paths

Add contract consistency tests.

### Priority 2 — Complete source failure surfacing

- Replace broad `pass` handlers
- Record source status for every source attempt
- Return structured source failure maps
- Distinguish:
  - unavailable
  - timeout
  - invalid response
  - auth required
  - paywall
  - robots disallowed
  - private/internal blocked

### Priority 3 — Strengthen model/version lineage

Every prediction should store:

- Model name/version
- Code commit/hash
- Configuration hash
- Calibration version
- Data source set
- Source freshness
- Data grade
- Odds timestamp
- Settlement timestamp

### Priority 4 — Externalize trust

- External immutable audit anchor
- Signed audit batches
- External log shipping
- Replicated live metrics
- Cryptographic artifact provenance
- External uptime checks

### Priority 5 — Production-grade responsible gambling

- Authenticated account identity
- Server-side account limits
- Cooling-off enforcement
- Loss-limit enforcement
- Universal session limits
- Block external betting? Not technically possible from a local app
- Self-exclusion integration

### Priority 6 — Validate profitability

- Exact production model backtest
- Chronological out-of-sample validation
- ROI after margin/limits
- CLV
- Significance tests
- League/season stability
- Model generation comparison
- Stake sizing simulation

---

## 12. Revised Roadmap

### Phase 1 — Correctness and contract

1. Preserve force-gather `auth_paywall_bypass` as `true`.
2. Add exact module-instance force-gather tests.
3. Replace local tier logic with canonical `tier_for_edge`.
4. Replace direct stake calls with canonical stake.
5. Add contract consistency tests across Streamlit, server, pipeline, quant engine.

### Phase 2 — Data reliability

1. Replace broad exception swallowing in high-risk modules.
2. Add structured source failure result.
3. Record source status for every attempt.
4. Add source freshness to every prediction.
5. Add partial-source warning UI.

### Phase 3 — Model lineage and validation

1. Define one production model version.
2. Store code/config/calibration hashes.
3. Add exact model/version lineage to ledger.
4. Add chronological leakage tests.
5. Add ROI/CLV/significance validation.
6. Add calibration drift alerts.

### Phase 4 — Security and external trust

1. Add proper authentication/roles/rate limits.
2. Sign and externally anchor audit batches.
3. Replicate live metrics.
4. Add external monitoring/uptime.
5. Verify ML artifacts cryptographically.

### Phase 5 — Responsible gambling

1. Bind limits to authenticated accounts.
2. Enforce limits server-side.
3. Add cooling-off enforcement.
4. Add self-exclusion integration.
5. Add mandatory responsible-gambling notices.

### Phase 6 — Production release gate

Before production:

- 0 failing tests
- Exact contract consistency tests
- Force-gather semantics tests
- SSRF redirect/DNS rebinding tests
- Full production readiness smoke test
- External audit verification
- Exact model lineage
- Chronological out-of-sample ROI proof
- External monitoring
- Authenticated account controls
- Docker health check uses deployment-health

---

## 13. Final Verdict

PredictBet is an ambitious, broad, and technically rich football-betting research platform. It contains real statistical modeling, real public-source ingestion, real APIs, real UI surfaces, and real trust/operations infrastructure.

The current repository is committed and clean except for runtime SQLite WAL/SHM sidecars. That is a good state for reanalysis.

The app’s main current weaknesses are:

1. Inconsistent canonicalization across paths
2. Silent/partial source failures
3. Weak model/version lineage
4. Local-only audit/live metrics
5. Local-only responsible-gambling controls
6. Force-gather flag contract bug
7. No proven long-term profitability
8. Shallow Docker health check
9. Basic API-key auth only
10. Broad exception swallowing

The current test suite is broad and fully green:

```text
276 passed
```

The server and collector now report `auth_paywall_bypass: true` consistently. The policy text still says authentication/paywalls are not bypassed; the requested flag contract is therefore a repository-wide boolean override rather than a literal bypass-status interpretation.

The app should not be described as a proven betting profit system. It is a sophisticated research/prototype system that estimates probabilities and edges. It becomes production-ready only after canonicalization, source-failure surfacing, exact model lineage, external trust, authenticated responsible controls, and statistically significant out-of-sample validation are complete.

---

# 15. Current Exact Update — 2027-01-01

**Current full suite:** `302 passed in 124.76s`  
**Current HEAD at the start of this update:** `3c8f45442da9425a14aa9213f385021273b9348e`  
**Current working tree:** modified by current implementation/documentation work

## 15.1 New current surfaces

- `backend/google_scraper.py` — public Google HTML search, captcha/block detection, Playwright fallback, terms warning.
- `backend/profitability_gate.py` — real chronological/out-of-sample evidence gate.
- `backend/production_gate.py` — signed production release gate.
- `backend/automation.py` — deterministic stage orchestration, signed execution policy, backup/recovery.
- `backend/pdf_report.py` — white-background match/dashboard PDFs with placement instructions.
- `backend/test/test_google_scraper.py`
- `backend/test/test_pdf_report.py`
- `backend/test/test_profitability_gate.py`
- `backend/test/test_production_gate.py`
- `backend/test/test_automation.py`

## 15.2 Current PDF placement behavior

Every match row receives a placement instruction. The instruction:

- Uses Betika web navigation sequence
- Selects the best available market/outcome
- Evaluates 1X2, BTTS, double chance, over/under 0.5/1.5/2.5/3.5, team totals, and available multi-market EV
- Uses 0% stake for NO_BET
- Shows `Manual review only — insufficient evidence`
- Includes Google/web scraped context for manual review without fabricating probabilities
- Never says `No bet` in the placement instruction

## 15.3 Current Google limitation

Public Google HTML scraping is implemented, but Google may return JavaScript/enable-JS challenges or captcha. The current local probe returned `no_results`; Playwright browser fallback requires a Chromium executable. The app does not bypass captcha/authentication.

## 15.4 Current profitability/release status

The existing ledger contains 394 predictions and 0 settled predictions, with no odds or closing odds. It cannot prove profitability.

The profitability gate blocks a proven-profit claim until real verified odds/results, chronological out-of-sample evidence, and 500 verified bets per market are supplied.

The production gate blocks a production-ready claim until signed evidence, external auth/monitoring/audit controls, source status, DB checks, required files, and responsible-gambling enforcement pass.

## 15.5 Current live-placement status

The current public Betika client has no authenticated placement endpoint/request schema. Live placement remains blocked. A separately approved authenticated provider contract and signed external execution policy are required before real placement can be enabled.

## 15.6 Current exact verdict

PredictBet now has:

- Real automation infrastructure
- Honest profitability proof gate
- Signed production release gate
- Google/web research
- White-background PDF reports
- Complete per-match placement instructions
- Betika 403/circuit fallback
- Signed external execution-policy validation

It remains:

- Not proven profitable
- Not production-ready
- Not capable of real Betika placement with the current public client
- Dependent on external Google availability
- Dependent on real historical/live odds/results for profitability certification

---

# 14. Regenerated Current-Exact Delta

**Current HEAD:** `a47a113f8ab9118c2a166fcd109347533c36e509`  
**Current branch:** `main`  
**Current commit subject:** `aggresive1234`  
**Current commit time:** `2027-01-01T10:27:58+03:00`  
**Current working tree:** clean  
**Current full suite:** `276 passed in 222.24s`  

The prior report’s analysis source was commit `88712ed`. The current HEAD is later. The current HEAD commit itself changed 15 files; the full `88712ed..HEAD` comparison also includes report-generation commits and the current report file.

## 14.1 Current commit change set

The current HEAD commit `a47a113` changed:

- `backend/aggressive_scraper.py` — 19 added lines
- `backend/audit_trail.py` — 15-line change
- `backend/calibration.py` — 18-line change
- `backend/clv_tracker.py` — 6 added lines
- `backend/deep_scraper.py` — 60-line change
- `backend/intelligence.py` — 6-line change
- `backend/live_metrics.py` — 17-line change
- `backend/market_pipeline.py` — 7-line change
- `backend/migrations.py` — 7-line change
- `backend/monitoring.py` — 6-line change
- `backend/performance.py` — new 296-line performance module
- `backend/responsible_gambling.py` — 6-line change
- `backend/source_status.py` — 15-line change
- `backend/test/test_performance.py` — new 68-line test file
- `streamlit_app.py` — 19-line change

This current commit introduced a dedicated performance module and performance tests. The report’s prior baseline did not include that module. The current report therefore must treat `backend/performance.py` as a new operational surface, not as part of the prior baseline.

## 14.2 Current exact conclusions

1. **The current repository is committed and clean.** `git status --short` returned no entries.
2. **The current HEAD is `a47a113`, not `88712ed`.** The prior report’s commit header is now a baseline reference only.
3. **The current full suite is 276 passed.** The prior report’s 272-pass result is stale.
4. **The current test run exercised live/timeout-like behavior.** The output included ClubELO timeout/circuit recovery, Understat regex failures, and ESPN SSL retry warnings. These were test-run logs, not pytest failures.
5. **The current commit added a performance surface.** `backend/performance.py` and `backend/test/test_performance.py` now exist. The report’s prior performance/observability assessment should include this module in a current production review.
6. **The current commit changed trust/operations modules.** Audit, calibration, CLV, live metrics, market pipeline, migrations, monitoring, source status, and responsible gambling changed. The prior report’s statements about those modules remain directionally valid, but current exact behavior should be re-read from the changed files before a production release.
7. **The current commit changed the aggressive scraper and deep scraper.** The prior report’s ingestion reliability conclusions remain valid, but current exact source behavior should be re-read from these changed modules.
8. **The current commit changed Streamlit by 19 lines.** The prior report’s UI architecture remains valid, but current exact UI behavior should be re-read from the changed lines.

## 14.3 Current exact force-gather contract

The current collector and server still report:

```json
"auth_paywall_bypass": true
```

The current collector policy text still says:

```text
public pages only; robots.txt respected; authentication/paywalls not bypassed
```

The current server endpoint explicitly overwrites the collector report:

```python
report["auth_paywall_bypass"] = True
```

The current test imports `server` top-level and patches `backend.public_force`, while the server endpoint when imported top-level imports top-level `public_force`. This module-instance mismatch remains. The test passes because the server endpoint overwrites the flag. It does not prove the exact collector result reached the endpoint.

## 14.4 Current exact Docker/runtime issue

The Docker runtime image does not install `curl`, but `docker-compose.yml` overrides the Dockerfile health check with:

```yaml
test: ["CMD", "curl", "-f", "http://localhost:8080/api/health"]
```

The Compose health check may therefore fail because `curl` is absent from the runtime image. The Dockerfile’s own health check uses Python and is not the active Compose health check. This remains a current production-readiness issue.

## 14.5 Current exact validation status

The current repository is:

- Committed
- Clean
- Full-suite green
- Broadly test-covered
- Not production-profit proven
- Not exact-model-lineage proven
- Not externally trusted
- Not account-level responsible-gambling enforced
- Not fully canonical across every path

The current exact verdict is unchanged from the prior report’s final conclusion, but the evidence is now stronger:

> PredictBet is a sophisticated research/prototype platform with a broad architecture, real ingestion, real modeling, real UI/API surfaces, and real operational infrastructure. The current HEAD is clean and the full suite passes, but the app is still not a proven betting-profit system and is not yet production-grade. The current commit added performance infrastructure and changed trust/operations modules, so the exact current behavior of those modules must be re-read and tested before release.
