# MIMIR-9 — Run & Test Guide

This guide covers installing, testing, backtesting, paper trading, and running the web
dashboard for MIMIR-9. All commands below are run from the repository root unless noted.

> **Safety:** MIMIR-9 is a research and paper-trading system. It never uses real funds.
> The standalone paper trader uses local SIM fills when no testnet keys are set, or
> Binance USDT-M **testnet** when `BINANCE_TESTNET_API_KEY` / `BINANCE_TESTNET_SECRET`
> are provided. The web dashboard uses public market data only and places no orders.

---

## 1. Requirements

- **Python 3.10** (the version used by CI and tested on this repo).
- Outbound HTTPS access to Binance public endpoints for live data, paper trading, and the
  dashboard. The test suite itself is offline.
- No API keys are required for backtests, research, tests, or the web dashboard.
- Testnet keys are optional and only needed for the standalone paper trader in TESTNET mode.

Dependencies are pinned exactly in `requirements.txt` and `requirements-dev.txt`.

### Recommended setup (fresh virtual environment)

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

**macOS / Linux**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

If you only need the runtime (not pytest):

```bash
pip install -r requirements.txt
```

First-time setup creates ignored runtime directories (`data/`, `models/`, `logs/`) via
`config/settings.py`.

---

## 2. Fast verification

Run these two checks first. They prove the environment is intact without waiting for a full
backtest.

```bash
# Import / smoke check: imports every module in the project
python scripts/run_all.py --smoke

# Offline test suite (temporary SQLite DBs, no network)
python -m pytest -q -p no:cacheprovider -W ignore
```

**Expected results**

- Smoke check ends with: `All modules import cleanly.`
- Test suite reports `77 passed` (runtime is typically 30–60 seconds).
- The `-W ignore` hides a harmless pytest-asyncio deprecation warning.

---

## 3. Testing

### Full suite

```bash
python -m pytest -q -p no:cacheprovider -W ignore
```

What is covered:

| Test file | Focus |
|---|---|
| `tests/test_execution_rules.py` | Shared daily regime, high-vol thresholds, 5M triggers, unified execution helpers |
| `tests/test_microstructure.py` | Causal macro alignment / no look-ahead in feature engineering |
| `tests/test_backtest_and_ml.py` | Walk-forward look-ahead, unified scale-out/trailing accounting, fixed-point portfolio constraints, purged chronological ML split |
| `tests/test_fetcher.py` | OHLCV pagination ≤ 1000 bars and explicit `since` cache-key behavior |
| `tests/test_live_market_data.py` | Closed-bar live signals, locked daily regime, stale-market-data guards |
| `tests/test_paper_tracker.py` | Tracker accounting, partial fills, tick-only exits, trailing persistence, correlation veto, halts |
| `tests/test_paper_trader.py` | Standalone SIM/TESTNET failure handling, unified exits, cooldown/limits, live SL retries |
| `tests/test_research_filters.py` | Phase 16 funding/liquidation filters, live guards, missing-ATR rejection |
| `tests/test_research_context.py` | Phase 15 public context parsing, failures, TTL cache, liquidation stream parsing |
| `tests/test_intelligence.py` | Read-only intelligence snapshot, evidence, explicit `unavailable` values |

The tests use temporary SQLite databases via `tmp_path` / `tempfile`, monkeypatch network
calls, and do not modify `tracking/mimir.db` or `data/*.csv`.

### Targeted tests

```bash
# Backtest / execution / tracker / trader
python -m pytest -q -p no:cacheprovider -W ignore tests/test_backtest_and_ml.py tests/test_execution_rules.py

# Live data, tracker, and paper trader
python -m pytest -q -p no:cacheprovider -W ignore tests/test_live_market_data.py tests/test_paper_tracker.py tests/test_paper_trader.py

# Phase 15/16 research and intelligence layers
python -m pytest -q -p no:cacheprovider -W ignore tests/test_research_context.py tests/test_research_filters.py tests/test_intelligence.py
```

### CI

`.github/workflows/tests.yml` runs on push and pull request:

1. Python 3.10
2. `pip install -r requirements-dev.txt`
3. `python scripts/run_all.py --smoke`
4. `python -m pytest -q -p no:cacheprovider -W ignore`

---

## 4. Market data and cache behavior

The data layer (`data/fetcher.py`) uses real public Binance data via `ccxt`; it never
fabricates prices.

- `fetch_ohlcv()` requests at most 1000 bars per call, paginates forward, and caches to
  `data/{SYMBOL}_{TIMEFRAME}_{LIMIT}.csv` for 6 hours.
- An explicit `since` window adds `_since{epoch_ms}` to the cache filename, so different
  historical windows never alias each other.
- `load_multi_timeframe(symbol)` returns `{"df": 5m candles, "macro": 1d candles}`.
- Runtime data lives in `data/*.csv`, which is gitignored.

### Refresh data for the trading universe

```bash
python scripts/fetch_phase11.py
```

This fetches 5m (54,000 bars) + 1d (450 bars) for SOL, XRP, ADA, and XLM, printing the
row counts and date range for each symbol. `scripts/fetch_phase10.py` is the legacy
Phase 10 fetch script using the same loader.

### Cache freshness

- A cache file younger than 6 hours is reused automatically.
- Older caches trigger a network refetch.
- To force a fresh download, delete the relevant `data/*.csv` files (or wait for the TTL).

---

## 5. Backtests and research runs

Always run script commands from the repository root.

### Phase 11 — raw baseline walk-forward (GROSS and NET)

```bash
python scripts/run_phase11.py            # full walk-forward, all folds
python scripts/run_phase11.py --smoke    # fast single short fold sanity check
```

This runs the Phase 11/14.2 baseline (raw Phase 11 signals + unified scale-out/trailing
execution + portfolio constraints) twice: zero fees (GROSS) and `settings.FEE_RATE` (NET).
The baseline script explicitly disables Phase 16 filters via
`BASELINE_FILTER = {"enabled": False}`, even when `PHASE16_ENABLED=True`.

Run the `--smoke` variant first when checking a new environment; the full run can take
several minutes depending on data size and CPU.

### Phase 16 — entry-filter walk-forward validation

```bash
# Full run: fetches/uses cached 5m+1d data, fetches real settled funding history,
# then compares baseline vs funding-alignment filtered strategy
python scripts/run_phase16.py

# Offline-cache run: reads existing data/*.csv as-is (no data refetch)
python scripts/run_phase16.py --offline-cache
```

`--offline-cache` requires the cached files produced by `scripts/fetch_phase11.py`:
`data/SOL_USDT_5m_54000.csv`, `data/SOL_USDT_1d_450.csv`, and equivalently for XRP, ADA,
and XLM.

> `--offline-cache` only pins OHLCV loading to those CSVs. Phase 16 still requests real
> settled funding-rate history from the public Binance endpoint (`/fapi/v1/fundingRate`)
> if no `funding_data` is supplied; if that endpoint is unreachable, funding history is
> skipped and the filter fails open for that symbol (the filtered run then matches
> baseline). To reproduce the reference comparison, allow outbound HTTPS access for the
> funding history fetch.

Reference result on the currently cached dataset (unified execution model, real funding
history, funding alignment filter enabled):

| Metric | Baseline | Phase 16 filtered |
|---|---|---|
| Trades | 32 | 28 |
| Total return | −2.14% | +1.34% |
| Max drawdown | −7.13% | −5.27% |
| Profit factor | 0.75 | 1.141 |
| Win rate | 46.88% | 46.43% |
| Expectancy R | 0.008 | 0.104 |
| SQN | 0.07 | 0.79 |

Blocked signal bars: SOL 668, XRP 532, ADA 439, XLM 538. Values can differ if you fetch
newer market data. The offline-cache run takes roughly 3–4 minutes on a typical machine.

### Full pipeline (`run_all.py`)

```bash
python scripts/run_all.py
```

This executes, in order: smoke imports → Phase 1 features/HMM check → Phase 2 raw
walk-forward backtest → Phase 3 SQLite tracking + accuracy → Phase 4 Oracle research +
raw NET backtest. It expects network access or fresh caches and can take ~6–8 minutes
with cached data. It writes runtime artifacts:

- `tracking/mimir.db` (tracked backtest trades)
- `models/oracle.pt` (legacy research Oracle checkpoint)

> The active live/backtest pipeline does not use the HMM, Council, or Oracle gates. The
> Oracle is a standalone research artifact and is safe to regenerate or delete.

### Individual legacy/research phases

```bash
python scripts/test_phase1.py    # HMM + real feature matrix check on first symbol
python scripts/run_phase2.py     # raw walk-forward backtest
python scripts/run_phase3.py     # persist trades to SQLite + accuracy report
python scripts/run_phase4.py     # train/evaluate Oracle + raw NET backtest
```

---

## 6. Standalone paper trader (`paper_trader.py`)

The standalone trader runs the Phase 11 strategy against Binance:

- **SIM mode** (default, no keys): market data from public Binance, local fills with
  both-side fees and adverse slippage. Place no exchange orders.
- **TESTNET mode** (both env vars set): Binance USDT-M testnet futures orders including
  reduce-only `STOP_MARKET` stops. Both keys are required; setting only one raises a
  startup error.

### Run in SIM mode

```bash
# Single tick and exit
python paper_trader.py --once

# Three ticks, sleeping PAPER_SCAN_SECONDS between ticks
python paper_trader.py --cycles 3

# Continuous loop (Ctrl+C to stop)
python paper_trader.py
```

### Run in TESTNET mode

**Windows PowerShell**

```powershell
$env:BINANCE_TESTNET_API_KEY = "your-testnet-key"
$env:BINANCE_TESTNET_SECRET = "your-testnet-secret"
python paper_trader.py --once
```

**macOS / Linux**

```bash
export BINANCE_TESTNET_API_KEY="your-testnet-key"
export BINANCE_TESTNET_SECRET="your-testnet-secret"
python paper_trader.py --once
```

Use `--once` first to verify connectivity and account/order behavior, then run continuously
if desired.

### What the paper trader does

- Refreshes closed 1D candles every 4 hours (`DAILY_REFRESH_SECONDS`) and scans closed 5m
  bars every 5 seconds (`PAPER_SCAN_SECONDS`).
- Signals require closed bars; ticks evaluate only the fresh `current_price`.
- Stale market data blocks new entries and exit management; missing/invalid Daily ATR
  rejects entries (no fallback value).
- Unified exits: initial stop at entry ∓ `sl_mult` × Daily ATR; 50% scale-out at the
  matching target with the runner stop moved to breakeven; runner trails
  `EXEC_TRAIL_DAILY_ATR` × Daily ATR after `EXEC_TRAIL_ACTIVATE_ATR` × Daily ATR
  favorable excursion; daily regime flip closes the remainder.
- Entry guards: one position per symbol, `MAX_CONCURRENT_POSITIONS`, side-aware 5m
  correlation veto (fetch errors fail closed), and 1-hour regime-flip cooldown.
- Circuit breaker at paper daily P&L ≤ −$50 flattens positions and blocks entries until
  the next UTC day.
- Phase 16 funding-alignment filter is active while `PHASE16_ENABLED=True`; missing
  funding data fails open.

### Legacy terminal dashboard

```bash
python -m archive.terminal_phase12_rich
```

---

## 7. Web dashboard (`web/main.py`)

The web dashboard is the current live paper deployment path. It uses public Binance data,
persists paper state to SQLite, and places no orders.

### Start the server

```bash
python -m uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
```

Or simply:

```bash
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
```

Open <http://localhost:8000>.

### Behavior

- Background task runs `_run_tick()` every 5 seconds: refresh market state → paper entry
  management → metrics → WebSocket broadcast.
- The daily regime is locked and recomputed at most hourly; failures keep the last known
  regime while marking daily data stale and blocking new entries.
- Market state includes `stale`, `daily_stale`, `stale_reason`, `last_market_data_at`,
  and `updated`; a failed refresh never advances freshness timestamps.
- Paper state survives restarts in `tracking/mimir.db` (`paper_positions`, `paper_trades`,
  `paper_meta`).
- Phase 15 intelligence is read-only and best-effort; missing public data is shown as
  explicitly unavailable, never fabricated.

### Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Dashboard HTML |
| `/api/state` | GET | Latest state, positions, metrics, signals, intelligence |
| `/api/intelligence` | GET | Read-only Phase 15 snapshot for all symbols |
| `/api/intelligence/{symbol}` | GET | Read-only intelligence card for a symbol |
| `/api/klines/{symbol}` | GET | 5M candles + indicators for the chart |
| `/api/partial/{symbol}` | POST | Manually bank 50% at the live price |
| `/api/close/{symbol}` | POST | Manually close the remaining position |
| `/ws` | WS | State push every 5 seconds |

Quick checks while the server runs:

```bash
curl http://localhost:8000/api/state
curl http://localhost:8000/api/intelligence
curl http://localhost:8000/api/klines/SOL
```

Manual `/api/partial/...` and `/api/close/...` calls reject stale market data. Use them
only for local development/testing.

### Resetting web/paper state

Stop the process using the dashboard first, then remove the runtime database and its
journal files if you want a clean session:

```bash
# Windows PowerShell
Remove-Item tracking\mimir.db, tracking\mimir.db-wal, tracking\mimir.db-shm, tracking\mimir.db-journal -ErrorAction SilentlyContinue

# macOS / Linux
rm -f tracking/mimir.db tracking/mimir.db-wal tracking/mimir.db-shm tracking/mimir.db-journal
```

`tracking/mimir.db` is gitignored and recreated/migrated automatically on next start.
Back it up first if you want to keep historical paper trades.

---

## 8. Key configuration (`config/settings.py`)

| Setting | Default | Meaning |
|---|---|---|
| `SYMBOLS` | SOL, XRP, ADA, XLM (`/USDT`) | Trading universe |
| `PHASE16_ENABLED` | `True` | Master switch for funding-alignment entry vetoes; set `False` for exact baseline behavior |
| `PHASE16_FUNDING_FILTER_ENABLED` | `True` | Funding-regime alignment veto |
| `PHASE16_LIQUIDATION_FILTER_ENABLED` | `False` | Live-only liquidation cascade veto (disabled/unvalidated) |
| `EXEC_SL_DAILY_ATR` | `1.5` | Base initial stop multiplier × Daily ATR |
| `EXEC_SL_DAILY_ATR_HIGHVOL` | `2.0` | High-vol initial stop multiplier |
| `EXEC_SCALE_OUT_FRACTION` | `0.5` | Fraction banked at first target |
| `EXEC_TRAIL_DAILY_ATR` | `2.0` | Runner trail distance × Daily ATR |
| `EXEC_TRAIL_ACTIVATE_ATR` | `2.0` | Favorable excursion needed before trailing |
| `MAX_CONCURRENT_POSITIONS` | `2` | Portfolio concurrency limit |
| `CORRELATION_VETO_THRESHOLD` | `0.7` | Side-aware correlation veto |
| `REGIME_FLIP_COOLDOWN` | `3600` | No re-entry seconds after regime-flip exit |
| `MARKET_DATA_STALE_SECONDS` | `60` | Live state considered stale after this |
| `MARKET_DATA_MAX_BAR_AGE_SECONDS` | `900` | Max age of the latest closed 5m bar |
| `PHASE16_FUNDING_LONG_MIN` / `SHORT_MAX` | `0.0` / `0.0` | Funding alignment thresholds |
| `BINANCE_TESTNET_API_KEY` / `SECRET` | env vars | Testnet credentials for standalone trader; both or neither |

Environment variables are read at import time, so start a fresh process after changing
them. The standalone trader's mode is chosen by whether both key variables are set.

---

## 9. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and install `pip install -r requirements-dev.txt` |
| Tests fail with SQLite errors | Ensure tests run from repo root with write access to the OS temp directory; tests do not use the production DB |
| `run_phase16.py --offline-cache` says a CSV is missing | Run `python scripts/fetch_phase11.py` first or omit `--offline-cache` to fetch data |
| Live status shows stale / entries blocked | Public Binance endpoints are unreachable, rate-limited, or returning stale closed bars. Restore network access; the system will not fabricate data or advance timestamps |
| Paper trader starts in SIM when keys were expected | Environment variables were not visible to that process; export them in the same shell/process and verify both key and secret are set |
| `Both BINANCE_TESTNET_API_KEY and SECRET must be set, or neither` | Only one testnet credential was provided; unset it for SIM or set both |
| Web dashboard chart/data fails | Outbound access to `api.binance.com` is required; `/api/klines/...` returns 502 on market-data failure |
| Port 8000 already in use | Choose another port, e.g. `--port 8001`, and open that URL |
| `pytest` shows a pytest-asyncio deprecation warning | Harmless; use `-W ignore` as shown above |
| Full pipeline or Phase 16 is slow | Expected: walk-forward feature computation and multiple folds take minutes. Use `--smoke` for a quick sanity check and `--offline-cache` to avoid refetching data |

---

## 10. Repository hygiene

- Do not commit `data/*.csv`, `models/*.pt`, `logs/`, or `tracking/mimir.db*`; all are
  gitignored runtime artifacts.
- `_tmp_target_check.py` and `_tmp_ui_check.py` at the repo root are local scratch files,
  not part of the application or test suite.
- Runtime state is recreated on demand; deleting ignored artifacts only removes cached
  data/models/paper history, not source code.
