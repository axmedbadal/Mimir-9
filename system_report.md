# MIMIR-9 — System Report

> Full documentation of the MIMIR-9 trading platform: real-data causal feature
> engineering, a research HMM/Council/Oracle stack, the Phase 11 daily-alpha /
> 5M-execution strategy, brutal walk-forward backtesting, persistent paper trading,
> a self-hosted live web dashboard, and the Phase 14.2 risk-hardening layer.

---

## 1. What MIMIR-9 Is

MIMIR-9 is an end-to-end quantitative **research and paper-trading** platform for crypto
markets. It was built in discrete phases (1 → 14.2), each adding a layer:

| Phase | Layer added |
|-------|-------------|
| 1  | Real OHLCV data + 25+ feature matrix + 2-state Gaussian HMM regime |
| 2  | Brutal walk-forward backtest engine (raw, unpadded results) |
| 3  | SQLite trade tracking + accuracy analytics engine |
| 4  | The Council (7 voting agents + synthesis) + Transformer Oracle |
| 8  | Derivatives-aware council agents (funding / OI / liquidation) |
| 9  | Breakout council + asymmetric trailing stops |
| 10 | Cross-asset impulse/lag council (BTC leader, alt follower) |
| 11 | **Final strategy**: Institutional Execution Model (Daily ALPHA / 5M EXEC) |
| 12 | Live paper deployment (no council) vs Binance USDT-M TESTNET or SIM |
| 13 | Web dashboard (FastAPI + WebSocket + self-hosted charts), paper persistence |
| 14 | Unified scale-out & trailing-stop execution: 50% partial close at entry ± `sl_mult` × Daily ATR, breakeven runner, 2× Daily ATR trail after 2× ATR favorable excursion |
| 14.1 | **Whipsaw fix**: locked daily regime + 1h flip cooldown |
| 14.2 | **Risk hardening**: portfolio limits (concurrency/correlation), vol-conditioned execution, drawdown halts, dead-code removal |
| 15 | **Market Intelligence & Research layer** (read-only, versioned evidence/context API + dashboard panel; no orders/mutations) |
| 16 | **Research-conditioned entry risk filters** (`risk/research_filters.py`, config-gated; funding-regime alignment walk-forward validated and enabled; optional live liquidation-cascade veto off by default; entry vetoes only, never signals/resizes/exits) |
| Hardening | Phase A/C6 closed-bar live signals + stale-data guards; unified execution model shared by backtest/tracker/paper trader; tick-only exits; fetcher page-size/cache-key and iterative portfolio-constraint fixes; chronological purged ML split; pinned dependencies + CI |

**Scope note:** the Phase 11/14.x live and backtest pipeline is the production path. The
Phase 1–10 HMM, Council, and Oracle components remain in the repository as research/legacy
libraries, but the active Phase 11 pipeline does **not** use HMM regime labels, Council
gating, or Oracle gating.

**The final, live strategy** (Phase 11 rules + Phase 14.2 conditioning):

- **ALPHA (1D chart):** last **closed** Daily close above Daily EMA(20) → `BULL` (long-only
  hunting ground); below → `BEAR` (short-only). Risk is sized on Daily ATR(14).
- **EXECUTION (5M chart):** `BULL` + 5M RSI(14) < 35 + 5M **low** touches/pierces 5M EMA(20)
  → **LONG**. `BEAR` + 5M RSI(14) > 65 + 5M **high** touches/pierces 5M EMA(20) → **SHORT**.
- **Vol-conditioned mode (Phase 14.2):** when Daily ATR% is in the top 20% of its rolling
  20-day distribution (computed on closed daily candles), RSI triggers widen to 30/70 and
  the stop multiplier widens from 1.5× to 2.0× Daily ATR.
- **Unified exit model (Phase 14):** no time stop; hold while the daily regime is intact.
  Initial hard SL = entry ∓ `sl_mult` × Daily ATR (1.5× base / 2.0× high-vol). When price first
  reaches entry ± `sl_mult` × Daily ATR, **50% is banked** (`EXEC_SCALE_OUT_FRACTION=0.5`) and the
  runner's stop moves to breakeven. The runner trails `EXEC_TRAIL_DAILY_ATR` (2.0) × Daily ATR
  behind its post-entry favorable extreme once excursion reaches `EXEC_TRAIL_ACTIVATE_ATR` (2.0) ×
  Daily ATR, never worse than the initial stop (or breakeven after the partial). A daily-regime
  flip closes the remainder.
- **Portfolio limits (Phase 14.2):** max 2 concurrent positions, side-aware correlation veto > 0.7
  (same-direction exposure), −5% daily halt, −15% peak-to-trough max-DD halt. The backtest enforces
  these in an iterative fixed-point simulation; live paths enforce them before entry using
  timestamp-aligned CLOSED 5m log-returns.
- **Live vs backtest semantics:** the backtest bar simulation uses intrabar high/low with
  stop-first conservative fill semantics; live tracker/paper trader evaluate ONLY fresh
  `current_price` ticks (updating extreme/trailing stop after exit checks for the next tick).
  Missing/invalid Daily ATR rejects entries (no synthetic fallback). Closed 5m/daily bars drive
  signals; refresh failures mark data stale, never advance freshness timestamps, and block entries.
- **Shared rules:** the daily regime, high-vol thresholds, and 5M trigger plus shared stop/target/
  trailing/correlation helpers live in `strategies/execution_rules.py` and are used by the
  backtest, web engine/tracker, and standalone paper trader.

---

## 2. Repository Layout

```
Mimir-9/
├── config/settings.py            # Central config (paths, params, fees, paper/risk settings)
├── requirements.txt              # exact pinned runtime dependencies
├── requirements-dev.txt          # + pinned pytest for the test suite
├── .github/workflows/tests.yml   # CI: pinned install + smoke + offline pytest
├── .gitignore                    # data caches, models, logs, runtime SQLite DB
├── paper_trader.py               # Phase 12 standalone paper trader (testnet/sim)
├── system_report.md              # this file
├── data/
│   ├── fetcher.py                # ccxt real-data layer, CSV cache, funding/OI
│   └── *_USDT_*.csv              # cached candles (5m/1h/1d)
├── features/
│   ├── indicators.py             # ema, sma, rsi, atr, bollinger, zscore, chandelier, OU
│   ├── regime.py                 # 2-state Gaussian HMM (legacy/research)
│   └── microstructure.py         # 30+ feature matrix, causal macro/TF alignment, labels
├── strategies/
│   ├── execution_rules.py        # Shared daily regime / high-vol / 5M trigger + unified execution helpers
│   └── daily_trend_5m_exec.py    # Phase 11 vectorized signal generator (alpha/exec split)
├── intelligence/
│   ├── market_intelligence.py    # Phase 15 pure read-only intelligence snapshot builder
│   └── research_context.py       # Phase 15 public read-only derivatives/orderbook context cache
├── council/
│   └── agents.py                 # MarketState + 20+ agents + Council + accuracy weights (legacy)
├── ml/
│   └── transformer_model.py      # Oracle Transformer encoder + training/inference (research)
├── backtest/
│   └── engine.py                 # Walk-forward engine, Trade, metrics, report
├── risk/
│   └── institutional.py          # Optimal F, dynamic stops, correlation, breakers
├── statarb/
│   └── kalman_spread.py          # Kalman dynamic beta + z-score + half-life pair arb
├── tracking/
│   ├── database.py               # SQLite trades table (backtest outcomes)
│   ├── accuracy.py               # win rate, PF, SQN, rolling accuracy analytics
│   └── mimir.db                  # SQLite runtime DB (tracked trades + paper_* tables; gitignored)
├── tests/
│   ├── conftest.py
│   ├── test_microstructure.py    # macro causality
│   ├── test_execution_rules.py   # shared rules/helpers + vectorized generator parity
│   ├── test_paper_tracker.py     # accounting, gaps, trailing persistence, halts
│   ├── test_paper_trader.py      # SIM/testnet failure handling, unified exits, limits
│   ├── test_backtest_and_ml.py   # lookahead, unified accounting, constraints, purged split
│   ├── test_fetcher.py           # page-size cap and since cache key
│   ├── test_research_filters.py  # Phase 16 filters, live guards, correlation fail-closed
│   ├── test_intelligence.py      # read-only boundaries, evidence, unavailable data, diffs
│   └── test_research_context.py  # public provider parsing, failures, cache TTL, snapshot feed
├── web/
│   ├── main.py                   # FastAPI app + WebSocket + endpoints
│   ├── core/
│   │   ├── engine.py             # Phase 14.1/14.2 locked daily regime engine (public Binance)
│   │   └── tracker.py            # Phase 14 paper tracker with scale-out, SQLite persistence
│   ├── templates/index.html
│   └── static/
│       ├── style.css             # dark Bloomberg theme
│       ├── dashboard.js          # chart + WS + positions + manual controls
│       └── lightweight-charts.standalone.production.js   # local, zero external services
├── scripts/
│   ├── fetch_phase10.py / fetch_phase11.py   # data fetch
│   ├── test_phase1.py            # Phase 1 proof (regime + features)
│   ├── run_phase2.py             # raw walk-forward backtest
│   ├── run_phase3.py             # persist + accuracy analytics
│   ├── run_phase4.py             # Oracle research + standalone evaluation
│   ├── run_phase11.py            # Phase 11 gross/net walk-forward (raw signals)
│   └── run_all.py                # master runner (full = phases 1–4; --smoke = import check)
├── models/
│   └── oracle.pt                 # legacy trained Oracle checkpoint (not used by live path)
├── archive/
│   └── terminal_phase12_rich.py  # Phase 12 Rich terminal dashboard (legacy)
└── dashboard/                    # legacy package (empty; terminal moved to archive)
```

---

## 3. Data Layer (`data/fetcher.py`)

- **Source:** real Binance OHLCV via `ccxt` — *no synthetic data anywhere*.
- `fetch_ohlcv()` paginates **forward** in requests of at most 1000 bars (`BINANCE_MAX_PAGE`) so
  it always lands the most recent N candles; caches to CSV for 6 hours
  (`data/{SYMBOL}_{TF}_{LIMIT}.csv`, plus `_since{epoch_ms}` when an explicit `since` is given).
  The cache is checked only after resolving `since`, and an explicit `since` window never reuses
  the rolling-window cache (or another `since` window's cache).
- `fetch_funding_rates()` / `fetch_open_interest()` hit the swap endpoint best-effort; return
  `None` when unavailable (feature matrix handles the gap).
- `load_multi_timeframe()` returns `{df: 5m primary, macro: 1d macro}`.

Key settings: `TOTAL_CANDLES = 54000` (5m, ~6.3 months), `MACRO_CANDLES = 450` (1d, ~15 months).

---

## 4. Feature Engineering (`features/microstructure.py`)

`compute_feature_matrix(primary, macro, funding, open_interest, hmm, hmm_regime)` builds a
DataFrame of **30+ causal `f_*` features** per 5M candle. Every computation is strictly causal
(rolling/expanding windows only look back).

**Causal macro alignment:** OHLCV bars are stamped with their **open** time. `_resample_macro()`
aggregates with `label="left", closed="left"` then shifts the macro index forward by one
`MACRO_TIMEFRAME` period, so a bucket's final OHLC/EMA/ATR becomes visible only at the time its
close is actually known. `_shift_macro_down()` forward-fills those completed values onto the 5M
grid. A 5M bar on day D therefore sees only day D−1's completed daily candle, matching the live
engine's closed-candle information set (previously it could see day D's final close — a 1-day
look-ahead).

Groups:
- **Returns:** `f_ret`, `f_logret`
- **Momentum:** `f_rsi_14`, `f_mom_7/21/50`
- **Bollinger/Z:** `f_bb_mid/up/lo`, `f_bb_width`, `f_bb_pctb`, `f_zscore`
- **Volatility:** `f_atr`, `f_atr_pct`, `f_tr_pct`, `f_vol_10`, `f_vol_30`, `f_vol_ratio`
- **Trend:** `f_ema_8/21/50/100/200`, `f_ema_gap_50_200`, `f_ema_gap_8_21`, `f_price_vs_ema50`, MACD stack
- **Order-flow proxy:** `f_vol_delta`, `f_cum_vol_delta`, `f_vol_delta_20`, `f_vol_delta_ratio`
- **Liquidity proxy:** `f_liq_std_20`, `f_liq_std_ratio`, `f_vol_z`, `f_vol_ma`
- **Multi-timeframe macro (1D → 5M, completed-bucket forward-fill):** `f_macro_ema50/200`,
  `f_macro_trend`, `f_macro_trend_change`, `f_macro_gap`, plus the **Phase 11 daily alpha frame**:
  `f_macro_close`, `f_macro_ema20`, `f_macro_atr14`, `f_macro_atr_ratio`, `f_daily_regime`,
  `f_daily_dist_atr`
- **Funding/OI (when available):** `f_funding*`, `f_oi*`
- **Label:** `f_fwd_ret` = next-bar return (the ML target; features are causal, label is shifted)

**HMM features removed:** `f_regime_highvol`, `f_regime_highvol_proba`, and `f_dyn_z_thresh` were
removed from the active matrix because they were NaN-degenerate in walk-forward test windows.
`compute_feature_matrix()` still accepts `hmm` / `hmm_regime` for API compatibility but ignores them.

NaN policy: warm-up NaNs are admitted, then rows that are all-NaN across features are dropped.
`feature_columns()` returns all `f_*` except the label. The Phase 11 signal generator adds
`f_high_vol_mode` and `f_sl_atr_mult` to the frame it receives.

---

## 5. HMM Regime (`features/regime.py`) — Legacy/Research

- 2-state **Gaussian HMM** (`hmmlearn`, diag covariance, 500 iters).
- Observations = realized vol + ATR% over `ATR_PERIOD`; **standardized with an in-sample
  scaler stored on the model** so live inference applies the exact same transform (no look-ahead).
- State ordering forced at fit: state with higher mean ATR% = `HIGH_VOL`.
- API: `fit_predict(df)` → DataFrame `{regime, p_highvol, p_lowvol}`;
  `predict_regime()` / `predict_regime_prob()` for legacy research windows.

The HMM is no longer used by the active feature matrix, Phase 11 backtest, web engine, or paper
trader. `backtest/engine.py` no longer refits or predicts HMM labels per fold; the module remains
for legacy scripts (`test_phase1.py`, `risk/institutional.py` helpers, etc.).

---

## 6. The Council (`council/agents.py`) — Legacy/Research

`MarketState` carries the causal feature dict + cross-asset context (BTC 5-bar return, funding).

`Council.decide(ms, side, regime)` runs the agent roster; each agent returns
`(vote ∈ {-1,0,+1}, confidence, reason)`.

- **Synthesis:** each vote is weighted by `agent_accuracy_in_current_regime * (0.5 + 0.5*conf)`.
  Accuracy is recorded online per `(agent, regime)` when the Council is actually used.
- **Active pipeline status:** the Council is **not** used by the active Phase 11 backtest, the
  web engine, or the standalone paper trader. `WalkForwardBacktest` still accepts `council`,
  `oracle`, and `ml_min_p` arguments for backwards compatibility but deliberately ignores them.
  The Oracle is no longer a hard execution gate in the active pipeline; it is a standalone
  research artifact.

Agent rosters retained in the legacy module:
- **Default (Phase 4):** `1_LOGIC` (z-statistic), `2_STRATEGY` (EV), `3_FIRST_PRINCPLS` (mean-shift),
  `4_SYSTEMS` (BTC cross-asset), `5_RISK` (drawdown veto), `6_MICROSTRUCTURE` (squeeze), `7_ML_ORACLE`.
- **Derivatives (Phase 8):** `1_LIQUIDATION`, `6_FUNDING`, `7_TREND` + core.
- **Breakout (Phase 9):** `1_VOL_EXP`, `2_TREND_ALIGN`, `4_CORR_BO`, `7_TREND`.
- **Impulse (Phase 10):** `1_LEAD_VOL`, `2_LAG`, `3_LIQUIDITY`, `4_SPREAD` (threshold 0.75).
- **Execution (Phase 11):** `1_REGIME` (daily dist ≥ 1 ATR), `2_PULLBACK`
  (RSI must have crossed 35/65 in last 3 bars), `3_DAILY_VOL` (daily ATR expanding). Threshold `0.65`.

---

## 7. Oracle Transformer (`ml/transformer_model.py`) — Research

- Input: `LOOKBACK` (default 10) candle windows of the causal feature matrix.
- Arch: Linear proj → positional encoding → 2× TransformerEncoder (`d_model=64, nhead=4, d_ff=128,
  dropout=0.4, gelu`) → global average pooling → Dense → sigmoid.
- Labels: `sign(close[t+h] > close[t])` with `h = 6` bars.
- **Chronological purged split:** `split_70_15_15(X, y, purge=...)` splits train/val/test in time
  order (no shuffling) and drops `purge` samples at each boundary so overlapping lookback windows
  cannot leak across splits. `train_oracle()` defaults `purge = LOOKBACK - 1`.
- Scaler fit on **train only**; inputs cast to `float32` for training/eval and for
  `predict_prob()` (which accepts float64 windows safely). Early stopping (patience 10); checkpoint
  at `models/oracle.pt` stores state dict, scaler, and feature list.
- `make_window_dataset()` drops columns <95% observed and skips residual NaN windows (no leakage).
- `scripts/run_phase4.py` trains on each symbol's first walk-forward TRAIN window and evaluates the
  Oracle standalone. The Council-gated backtest comparison was removed because the active engine
  intentionally ignores Council/Oracle gating. `models/oracle.pt` is a stale legacy checkpoint
  (trained on the pre-cleanup feature set including removed HMM columns) and is not loaded by the
  live pipeline.

---

## 8. Backtest Engine (`backtest/engine.py`)

`WalkForwardBacktest` is deliberately **brutal**:

- Walk-forward folds: train `20000` 5m candles, test `2000`, step `2000`. Features are computed
  causally on train+test warm-up and sliced to the test window. No HMM fitting is performed.
- Every indicator at bar `i` uses data `≤ i`; signals evaluated on bar `i`, filled at bar `i` close
  with slippage. The daily macro columns used by the signal/exit logic are causally aligned (see §4).
- **Unified exit simulation (shared model):** when flat and a raw signal fires, entry fills at bar
  close with slippage; the initial hard stop is `sl_mult` × Daily ATR (1.5× base / 2.0× high-vol,
  `sl_atr_col=f_sl_atr_mult`). On a later bar, exits are checked in conservative order:
  1. **stop first** — a bar whose low/high breaches the effective stop exits at the stop (or gap
     open) with slippage;
  2. **first target** — if untaken and the bar reaches entry ± `sl_mult` × Daily ATR, 50% is banked
     at that target (slippage/fee applied to the partial leg) and the runner stop moves to
     breakeven;
  3. **daily-regime flip** (`regime_col=f_daily_regime`, `time_stop=None`) closes the remainder at
     the bar close;
  4. **trailing runner** — once favorable excursion reaches `be_atr` (2.0× Daily ATR), the runner
     stop trails `trail_atr` (2.0× Daily ATR) behind the post-entry high/low extreme. The bar's
     high/low updates the extreme only **after** the exit checks, so bar `i`'s excursion is never
     used to trigger its own stop (look-ahead fix); the trailing stop never loosens.
  A partial close sets `remaining_qty`/`remaining_size` and the runner continues; `Trade` records
  `partial_taken/partial_price/partial_qty/partial_pnl_usd`, with all fees/slippage applied leg by
  leg and compounded into account equity.
- **Fees (0.1% taker per side) + slippage model on every leg.** Results reported exactly as computed.
- Correct SPOT accounting with signed units (+long/−short), compounding across folds. The shared
  stop/target/trailing helpers come from `strategies/execution_rules.py`, keeping the backtest
  aligned with the web tracker and standalone paper trader.

- **Vol-conditioned parity:** `strategies/daily_trend_5m_exec.generate_signals()` computes daily
  ATR% rolling quantiles on one observation per UTC day (native daily series, matching live
  `high_vol_thresholds`), expands flags back to 5M, adds `f_high_vol_mode` / `f_sl_atr_mult`, and
  applies shared 5M touch-trigger semantics (`low <= EMA20` long / `high >= EMA20` short).
- **Portfolio constraints (Phase 14.2):** candidate trades from a simulation pass are screened by a
  constraint pass that rejects entries exceeding `MAX_CONCURRENT_POSITIONS` or whose rolling
  `CORR_RETURN_WINDOW` log-return correlation with an open same-direction position exceeds
  `CORRELATION_VETO_THRESHOLD`. Removing entries opens slots for later candidates, so the engine
  iterates simulate → reject → simulate to a **fixed point** (capped at 100 passes, raising
  `RuntimeError` if it fails to converge). Correlation is computed from the full train+test frame
  (`fmat_full`) so the rolling window is warm at the first test bar.
- **Drawdown circuit breaker:** if the causal fold equity curve breaches `MAX_DD_HALT_PCT`
  (default −15%), the walk-forward halts and reports `halt_cause`.
- Trade metadata: `entry_regime` is `BULL` / `BEAR` from `f_daily_regime`; `council_score` and
  `ml_prob` remain `NULL` and `council_votes_json` is `[]` in active runs. Legacy `council`,
  `oracle`, and `ml_min_p` constructor arguments are accepted but ignored.
- `metrics()`: final equity, return %, max drawdown, profit factor, win rate, expectancy in R, SQN,
  avg hold, long/short counts.

---

## 9. Risk Infrastructure (`risk/institutional.py`)

- `optimal_f()` — Ralph Vince Optimal F (grid search over R-multiples), halved for tail safety, capped at 0.5.
- `dynamic_stop()` — ATR × 2.0, widened ×1.6 in `HIGH_VOL` regime (legacy HMM helper).
- `RiskManager` — rolling 50-period correlation veto (> 0.7 rejects), −3% daily halt, −12% max-DD
  shutdown (standalone risk module; active paper/web risk uses the Phase 14.2 settings in §14).
- `slippage()` — 0.05% base + (order size / 1-min volume) × 0.1%, capped at 1%.

---

## 10. Stat-Arb (`statarb/kalman_spread.py`)

- `KalmanBeta`: online Kalman filter estimating a **time-varying** beta (state-space random walk),
  OLS-seeded; strictly causal.
- Spread = `log(lead) − βₜ · log(quote)`; z-scored; O-U half-life via `half_life_ou()`.
- Trade when `|z| > 2.2` AND half-life < 30 periods.

---

## 11. Tracking (`tracking/`)

- `database.py`: `trades` table persists every backtest trade with its full feature snapshot,
  signal id, council/ML fields (NULL in active Phase 11 runs) and outcome.
- `accuracy.py`: directional accuracy (realized P&L sign), rolling accuracy (50/100), profit factor,
  SQN, and unanimous-vs-split council accuracy (legacy fields).
- `mimir.db`: single SQLite runtime DB (gitignored). `tracking/database.py` writes backtest trades
  to `trades`; `web/core/tracker.py` uses dedicated `paper_positions`, `paper_trades`, and
  `paper_meta` tables (existing backtest schema untouched).

---

## 12. Live Paper Trading (`paper_trader.py`, Phase 12)

Standalone loop replicating the Phase 11 strategy against Binance:

- Every **4 hours**: closed 1D candles only (forming daily bar filtered by timestamp) → Daily
  EMA(20)/ATR(14) → per-alt regime + high-vol thresholds (`strategies/execution_rules.py`).
- Every **5 seconds**: 5M candles → closed 5m bars only drive RSI(14)/EMA(20) and the shared
  touch trigger (`bar_open_time` is the immutable closed-bar identity). The forming candle's last
  close is exposed only as `current_price` for tick-based exits. `_sl_mult` (1.5× or 2.0× Daily
  ATR) is applied in `_open`.
- 10 USDT notional; SL = entry ∓ `sl_mult` × Daily ATR. Positions use the **shared unified exit
  model**: `_manage_position` checks only the fresh `current_price` against the effective stop
  first; when price first reaches entry ± `sl_mult` × Daily ATR it banks 50% and moves the runner
  stop to breakeven; once favorable excursion reaches `EXEC_TRAIL_ACTIVATE_ATR` (2.0×) Daily ATR the
  runner trails `EXEC_TRAIL_DAILY_ATR` (2.0×) Daily ATR behind its extreme (never loosening);
  a daily-regime flip closes the remainder. Exit checks run before the extreme/stop update so a
  single tick can never both extend the extreme and breach the stop it produces.
- **Entry validation and ordering:** `_open` rejects a missing/invalid Daily ATR or `sl_mult`
  (no synthetic `px * 0.03` fallback), enforces `MAX_CONCURRENT_POSITIONS`, blocks re-entry during
  the 1-hour regime-flip cooldown after a flip exit (`REGIME_FLIP_COOLDOWN`), and applies the
  side-aware 5m log-return correlation veto (`CORRELATION_VETO_THRESHOLD`, same-direction
  correlated exposure vetoed; opposite-side offsets allowed). Correlation-fetch errors fail closed
  (entry refused) and are logged.
- **Freshness / dedupe:** scan failures mark the symbol stale without advancing timestamps or
  faking a fresh snapshot; stale or old closed bars block triggers and exit management. One entry
  attempt is allowed per `(symbol, closed 5m bar, direction)`. Phase 16 filter-blocked attempts
  consume that bar's claim; a new attempt needs a new closed bar.
- **Modes:** `TESTNET` (BINANCE_TESTNET_API_KEY/SECRET env vars → real testnet futures orders via
  ccxt, STOP_MARKET reduce-only orders) or `SIM` (no keys → local fills with adverse entry/exit
  slippage `PAPER_SLIPPAGE_RATE` and both-side `FEE_RATE`). Order quantities and prices are rounded
  with the exchange's precision helpers (`amount_to_precision`/`price_to_precision`) when available
  and rejected if non-finite/non-positive.
- **Failure handling:** an entry failure is not tracked; a failed SL placement attempts an
  emergency reduce-only market close and rolls back the entry, or tracks the naked position if the
  emergency close also fails. A failed close keeps the position tracked and leaves the SL intact
  (close order is placed before canceling the SL). Live SL cancel/replace retries every tick while
  live (no-op when the exchange STOP_MARKET already matches): a failed cancel is logged and aborts
  the replacement so duplicate reduce-only stops are not placed, and a failed placement clears
  `sl_order_id` for the next tick.
- Circuit breaker: at paper daily P&L ≤ −$50, flatten open positions and block new entries; a daily
  halt resets on the next UTC day. Positions are still checked for regime flip/SL exits even while
  halted by the daily breaker.
- Terminal UI moved to `archive/terminal_phase12_rich.py` (`python -m archive.terminal_phase12_rich`).

> The live dashboard uses `web/core/*` (no council), which is the Phase 11 strategy ported to
> **public** Binance REST (no keys, no orders — pure paper simulation).

---

## 13. Web Dashboard (`web/`, Phases 13–14.2)

Run:
```
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
```

### 13.1 Engine (`web/core/engine.py`) — Phase 14.1/14.2 locked daily regime

- `fetch_klines()` hits `https://api.binance.com/api/v3/klines` — **zero API keys**.
- `_refresh_daily()` computes the regime from CLOSED 1D candles only via `closed_bars_only()`
  (timestamp check rather than positional slicing), raising on insufficient history or invalid
  ATR. It adds high-vol mode via shared `high_vol_thresholds()` on closed daily ATR% and stores
  `sl_atr_mult` / `exec_rsi_long` / `exec_rsi_short`.
- The regime is **locked**: recomputed at most once per hour (`DAILY_REFRESH_SECONDS =
  getattr(cfg, "REGIME_LOCK_SECONDS", 3600)`), held in `current_regimes`. A failed daily refresh
  keeps the last good locked regime, marks `daily_stale=True`, and retries next tick until success.
- `_refresh_5m()` filters to CLOSED 5m bars via `closed_bars_only()` and enforces
  `MARKET_DATA_MAX_BAR_AGE_SECONDS`; indicators/signals never consume the forming candle. The
  forming candle's latest close becomes `current_price` (tick-based exits only); the last closed
  bar's OHLC is retained for strategy inputs alongside immutable `bar_open_time` /
  `bar_close_time` epoch seconds. Uses shared `features.indicators` + `execution_rules`.
- **Failure semantics:** a failed refresh marks `stale=True`, zeros `signal` with an explicit
  `stale_reason`, and never advances `updated` or `last_market_data_at`. Daily failures set
  `daily_stale=True` and block entries. `is_market_data_stale(sym)` is True on stale flags,
  missing timestamps, or when `last_market_data_at` is older than `MARKET_DATA_STALE_SECONDS`.
- State per symbol: `{symbol, regime, daily_close, daily_ema20, daily_atr14, daily_dist_atr,
  high_vol, sl_atr_mult, exec_rsi_long, exec_rsi_short, close, current_price, bar_close, open,
  high, low, bar_open_time, bar_close_time, rsi_5m, ema20_5m, ema_dist_pct, signal, signal_reason,
  stale, daily_stale, stale_reason, last_market_data_at, updated}`.

### 13.2 Tracker (`web/core/tracker.py`) — Phase 14 scale-out & trailing stop

- **Shared unified exit model:** initial SL = entry ∓ `sl_mult` × Daily ATR (1.5× base / 2.0×
  high-vol, passed from the engine). At entry ± `sl_mult` × Daily ATR the tracker banks 50%
  (`remaining_qty/remaining_size`, `partial_pnl`) and moves the runner stop to **breakeven**; once
  favorable excursion reaches `EXEC_TRAIL_ACTIVATE_ATR` (2.0×) Daily ATR the runner trails
  `EXEC_TRAIL_DAILY_ATR` (2.0×) Daily ATR behind its post-entry extreme, never looser than the
  initial stop (or breakeven). A regime flip closes the remainder. Stop/target/trailing/correlation
  math is shared with the backtest and standalone paper trader via `strategies/execution_rules.py`.
- **Accounting mirrors the backtest assumptions:** `settings.FEE_RATE` charged on BOTH entry and
  exit legs (including each partial leg), plus `PAPER_SLIPPAGE_RATE` adverse slippage on entry and
  exit fills. `Trade` rows record partial-leg metadata (`partial_taken/partial_price/partial_qty/
  partial_pnl_usd`) and `metrics()` counts a full trade once using `total_pnl` (partial + runner).
- **Tick-based stops/targets:** `manage()` evaluates ONLY the fresh live `current_price` from
  engine state (never historical bar open/high/low, so a 5s poll cannot replay an old candle's
  wick). Exits check stop first, then first target, then regime flip; the extreme/trailing stop is
  updated after those checks for the next tick. Stale snapshots are skipped entirely (no exits
  priced during a data outage). Closed-bar excursion/gap-fill simulation remains in the backtest
  engine only.
- **Entry vetoes:** halted session, symbol already open, 1-hour regime-flip cooldown (restored
  from persisted history on restart), `MAX_CONCURRENT_POSITIONS`, and side-aware correlation veto
  using CLOSED 5m log-returns timestamp-aligned on a common UTC index (≥10 overlap, threshold
  `CORRELATION_VETO_THRESHOLD`). Same-direction correlated exposure is vetoed; opposite-side
  positively correlated exposure is allowed (offsetting); opposite-side negative correlation is
  vetoed. Correlation/network fetches run OUTSIDE `self._lock`; open state is revalidated under
  the lock after fetching and fetch errors fail closed (entry refused).
- **Entry dedupe:** `claim_entry_bar()` allows one attempt per `(symbol, bar_open_time, side)`;
  opened positions record `entry_bar_open_time`.
- **Persistence:** `paper_positions` (open/partial/closed state), `paper_trades` (closed and
  partial leg history), and `paper_meta` (peak equity, UTC day/day-start equity, halt flags/reason).
  On startup the tracker reloads open/partial positions, closed trade history, realized P&L, peak
  equity, halt state, cooldowns, and trailing state (`trail_extreme`/`sl_mult`); legacy rows are
  seeded/migrated (dedicated columns/tables so the existing backtest schema is untouched). Uses
  `RLock` and `check_same_thread=False`.
- **Halts:** daily P&L is scoped to the UTC day (day-start equity persisted). Circuit breakers
  (Phase 14.2): ≤ −$50 daily USD, ≤ −5% daily, ≤ −15% peak-to-trough drawdown. Halted sessions
  still manage/flatten open positions; daily halts reset next UTC day, max-DD halts persist.
- `manage(state)` → `(closures, partials)`. `metrics()` counts a full trade once using `total_pnl`
  (partial + runner legs); realized P&L and history now survive restarts.

### 13.3 HTTP / WebSocket API (`web/main.py`)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Dashboard HTML |
| `/api/state` | GET | Latest full state (state, positions, metrics, signals, intelligence) |
| `/api/intelligence` | GET | Read-only Phase 15 intelligence snapshot (all symbols + portfolio/attribution/data-quality) |
| `/api/intelligence/{symbol}` | GET | Read-only Phase 15 intelligence card for `SOL`/`SOLUSDT` etc. |
| `/api/klines/{symbol}` | GET | 300× 5M candles + EMA, volume, BB upper/lower, RSI, z-score |
| `/api/partial/{symbol}` | POST | Manual **50%** bank at live price (mirrors auto target logic) |
| `/api/close/{symbol}` | POST | Manual full close of remaining position |
| `/ws` | WS | Pushes state every 5 s to browsers |

- Background loop (`lifespan` task) runs `_run_tick()` every 5 s: refresh engine (in a worker
  thread) → paper cycle (open only when state is fresh and not daily-stale with valid
  `current_price`/`bar_open_time` and a finite positive `daily_atr14`, claim the closed bar per
  direction, apply Phase 16 filters, `manage()`, metrics, active positions; also in a worker
  thread) → log closures/partials → concurrent WebSocket broadcast via `asyncio.gather`. A
  missing/invalid Daily ATR rejects the entry without consuming the bar claim and without any
  synthetic fallback (the old `px * 0.03` fallback was removed).
- `/api/partial/{symbol}` and `/api/close/{symbol}` reject stale market data and price fills from
  the fresh `current_price` only.
- The first background tick is guarded like subsequent ticks so a startup outage cannot kill the
  task; entry logs use the actual slipped fill price `pos['entry']`.
- `/api/klines/{symbol}` validates the symbol against the supported set (404 unknown) and returns
  502 on market-data failure; it carefully skips NaN warm-up bars (`to_series`) so JSON
  serialization never 500s on NaN.
- Runtime trade history/metrics now come from persisted `paper_trades`/`paper_meta` (realized P&L,
  win rate, peak equity, halts survive restart). The in-memory `TRADE_SIGNALS` log resets on restart.

### 13.4 Frontend (`web/static/`)

- `index.html`: top bar (brand, status badge, clock), left chart pane, right panels (REGIME,
  5M SCANNER, MARKET INTELLIGENCE, ACTIVE POSITIONS, SIGNAL LOG), sticky footer metrics +
  circuit-breaker banner.
- `dashboard.js`: renders the read-only intelligence panel (trigger state, regime, high-vol,
  data-quality/stale tags, evidence tooltips, change count); self-hosted **lightweight-charts v5**
  multi-pane chart — candles + EMA + BB + volume
  in the main pane, RSI pane with 35/65 lines, z-score pane with ±2 lines; pair switcher (SOL/XRP/ADA/XLM);
  WebSocket reconnection; **flash** on a new newest-signal text (works after the 50-item log cap);
  volume mapped by timestamp so NaN-skipped series stay aligned; chart auto-refreshes every 30 s
  without resetting zoom/pan (fit only on initial load/pair switch); per-row **50%** (bank half) and
  **CLOSE** buttons.
- `style.css`: dark Bloomberg theme; `.pos-wrap` horizontal scroll so the wide positions table
  (Entry/Price/SL/TP/Size/PnL + two action columns) never overflows the 30% sidebar.

---

## 14. Market Intelligence & Research Layer (`intelligence/`, Phase 15)

`intelligence/market_intelligence.py` is a **pure read-only** snapshot builder. It consumes
existing read models (engine state, paper metrics, active positions) and returns deterministic,
versioned JSON; it never places orders, never mutates strategy/risk/Council/Oracle/HMM settings,
never writes to SQLite, and never modifies its inputs.

- **Schema:** `schema_version = "mimir.intelligence.v1"`, `mode = "read_only"`, `as_of` UTC ISO,
  `informational_only = true`, explicit `disclaimer`.
- **Per-symbol card:** regime, high-vol mode, thresholds (`rsi_long`, `rsi_short`, `sl_atr_mult`),
  numbers (`daily_atr_pct`, distances, RSI/EMA), transparent boolean `checks`, descriptive
  `trigger` re-evaluated with the shared `execution_signal()` rule (`action = "none"`), and
  deterministic evidence codes/text. No opaque composite score or buy/sell recommendation.
- **Data quality/missing inputs:** core fields missing from engine state are listed in
  `missing_core_fields` with status `ok` / `partial` / `unavailable`; research inputs
  (`funding_rate`, `open_interest`, `orderbook_imbalance`, `onchain_flows`, `news_events`,
  `liquidations`) are explicitly `unavailable`/`null` unless supplied. Staleness is reported from
  `updated` with `STALE_AFTER_SECONDS = 90`.
- **Public research context (`intelligence/research_context.py`):** best-effort, keyless public
  sources supply real data for all research fields:
  - `funding_rate` - Binance futures premium index.
  - `open_interest` - Binance futures open-interest value in USD.
  - `orderbook_imbalance` - Binance spot top-50 depth notional imbalance in `[-1, 1]`.
  - `onchain_flows` - native public-chain activity/flows: Solana RPC 60-second transaction
    sample, XRPL latest validated ledger payments/volume, Blockchair Cardano 24h transactions,
    Blockchair Stellar 24h transactions/operations. Each value carries its explicit `source`,
    `metric`, and `window`/ledger fields so the differing native windows are transparent.
  - `news_events` - recent CoinDesk / Cointelegraph / Decrypt public RSS plus per-asset Google
    News RSS items matched to the asset by title/summary aliases.
  - `liquidations` - rolling Binance futures public `!forceOrder@arr` stream aggregated per
    symbol (long/short/total notional over `LIQUIDATION_WINDOW_SECONDS`).
  A TTL cache (`RESEARCH_CONTEXT_REFRESH_SECONDS = 300`,
  `RESEARCH_CONTEXT_TIMEOUT_SECONDS = 8`) refreshes REST/RSS context in a dedicated background
  task; the liquidation stream runs independently. Failed/slow endpoints can never delay or alter
  the trading tick, and missing values stay explicitly `unavailable` (never fabricated).
- **Portfolio/research attribution:** copies existing paper metrics/position symbols without
  mutation; Council and Oracle attribution are explicitly `unavailable` because active Phase 11
  trades store `council_score`/`ml_prob` as NULL.
- **What changed:** `compute_changes(previous, current)` compares regime, high-vol mode, and
  trigger state between snapshots (in-memory diff, no persistence).
- **Web integration:** `_run_tick` builds the snapshot (using the read-only research-context cache)
  and includes it in `/api/state`/WebSocket; `/api/intelligence` and `/api/intelligence/{symbol}`
  return the latest snapshot with no trading side effects. The dashboard shows a compact read-only
  panel.

### Phase 16: Research-Conditioned Entry Risk Filters (`risk/research_filters.py`)

Config-gated **vetoes on new entries only** layered on the Phase 11/14.2 strategy. They never
generate signals, never resize positions, and never alter exits/stops/circuit breakers/Phase 15
output. With the master switch off, behavior is identical to the existing system.

- **Master switch:** `PHASE16_ENABLED` gates everything. Missing/non-finite research data always
  fails **open** (an outage never blocks trading or silently halts the system).
- **Funding-regime alignment (walk-forward validated):** new LONG entries require latest Binance
  funding rate `>= PHASE16_FUNDING_LONG_MIN` (default `0.0`); new SHORT entries require
  `<= PHASE16_FUNDING_SHORT_MAX` (default `0.0`). Rates are settled/per-8h Binance USDT-M rates.
  Rationale: don't take longs while the perpetual carry is negative, or shorts while it is positive.
  - Backtest: `WalkForwardBacktest(research_filter=...)` fetches real settled funding history via
    `data.fetcher.fetch_funding_history` (public keyless `/fapi/v1/fundingRate`), forward-fills
    causally to the 5m grid (`fundingTime <= bar timestamp`), and excludes vetoed entries before
    the portfolio constraint pass. Funding outages fail open per symbol.
  - Live: the web tick reads the Phase 15 public `funding_rate` context and logs blocked entries to
    `TRADE_SIGNALS` (throttled); standalone `paper_trader.py` refreshes funding context on the
    Phase 15 TTL and applies the same guard. Exits/management continue untouched.
- **Liquidation-cascade veto (live-only, disabled by default):** optional `PHASE16_LIQUIDATION_FILTER_ENABLED`
  blocks new LONGs when rolling LONG liquidations exceed `PHASE16_LIQUIDATION_CASCADE_USD` or new
  SHORTs on a SHORT squeeze, using the Phase 15 force-order stream; requires `stream_connected`
  and fails open otherwise. No keyless historical liquidation tape exists, so this filter is
  **not** walk-forward validated and stays off by default.
- **Observability:** `BacktestResult.filter_blocked` reports vetoed signal bars per symbol;
  blocked live entries are visible in the signal log and never placed.
- **Walk-forward validation (freshly fetched real data, 10 folds, net fees; `scripts/run_phase16.py`):**

  | Metric | Baseline | Phase 16 funding alignment |
  |--------|----------|----------------------------|
  | trades | 32 | 28 |
  | total return | -2.14% | +1.34% |
  | max drawdown | -7.13% | -5.27% |
  | profit factor | 0.75 | 1.141 |
  | win rate | 46.88% | 46.43% |
  | expectancy R | 0.008 | 0.104 |
  | SQN | 0.07 | 0.79 |

  Filtered blocked-bar counts: SOL 668, XRP 532, ADA 439, XLM 538 (cached real 5m data +
  real settled funding history, unified scale-out/trailing execution model).
  Because it passed the walk-forward comparison (higher return/PF/expectancy/SQN with lower
  drawdown), the funding-alignment filter is enabled by default (`PHASE16_ENABLED=True`); setting
  it to `False` restores the exact baseline. Caveat: the validation window has only 28 filtered
  trades, so this remains a modest-sample result.
- **Phase 11 baseline runner:** `scripts/run_phase11.py` passes an explicit
  `BASELINE_FILTER = {"enabled": False}` to `WalkForwardBacktest`, so the raw Phase 11/14.2
  baseline stays filter-free even while `PHASE16_ENABLED=True`.

---

## 15. Key Parameters (`config/settings.py`)

| Group | Values |
|-------|--------|
| Symbols | `SOL/USDT`, `XRP/USDT`, `ADA/USDT`, `XLM/USDT` |
| Timeframes | primary `5m`, macro `1d` |
| Indicators | BB(20, 2), ATR(10), RSI(14), EMA set [8,21,50,100,200], macro EMA 50/200 |
| Phase 11 | `DAILY_EMA=20`, `DAILY_ATR_PERIOD=14`, `EXEC_RSI_LONG=35`, `EXEC_RSI_SHORT=65`, `EXEC_EMA=20`, `EXEC_SL_DAILY_ATR=1.5`, `EXEC_SCALE_OUT_FRACTION=0.5`, `EXEC_TRAIL_DAILY_ATR=2.0`, `EXEC_TRAIL_ACTIVATE_ATR=2.0`, `EXEC_CONSENSUS=0.65` |
| Phase 14.2 vol-conditioned | `ATR_HIGHVOL_LOOKBACK=20`, `ATR_HIGHVOL_QUANTILE=0.80`, `ATR_HIGHVOL_WINDOW_5M=5760` (legacy grid constant), `EXEC_RSI_LONG_HIGHVOL=30`, `EXEC_RSI_SHORT_HIGHVOL=70`, `EXEC_SL_DAILY_ATR_HIGHVOL=2.0` |
| Portfolio / halts | `MAX_CONCURRENT_POSITIONS=2`, `CORRELATION_VETO_THRESHOLD=0.7`, `CORR_RETURN_WINDOW=20`, `DAILY_HALT_PCT=-0.05`, `MAX_DD_HALT_PCT=-0.15` |
| Oracle (research) | `LOOKBACK=10`, horizon 6, `d_model=64`, `nhead=4`, `d_ff=128`, `drop=0.4`, 2 layers, 200 epochs, patience 10, chronological purged split |
| Walk-forward | train 20000, test 2000, step 2000 |
| Risk (legacy module) | slippage base 0.05%, correlation 0.7, daily halt -3%, max DD -12% |
| Phase 15 research context | `RESEARCH_CONTEXT_REFRESH_SECONDS=300`, `RESEARCH_CONTEXT_TIMEOUT_SECONDS=8.0`, `LIQUIDATION_WINDOW_SECONDS=3600`, `LIQUIDATION_RECONNECT_SECONDS=5`, `LIQUIDATION_STREAM_URL=wss://fstream.binance.com/ws/!forceOrder@arr` (read-only, best-effort public sources) |
| Phase 16 entry filters | `PHASE16_ENABLED=True` (enabled after walk-forward validation; set `False` to restore exact baseline), `PHASE16_FUNDING_FILTER_ENABLED=True`, `PHASE16_FUNDING_LONG_MIN=0.0`, `PHASE16_FUNDING_SHORT_MAX=0.0`, `PHASE16_LIQUIDATION_FILTER_ENABLED=False` (live-only, unvalidated), `PHASE16_LIQUIDATION_CASCADE_USD=5000000` |
| Fees/costs | `FEE_RATE=0.001` (0.1% taker/side), `BASE_SLIPPAGE=0.0005`, `PAPER_SLIPPAGE_RATE=0.0005` |
| Paper (Phase 12) | `PAPER_POSITION_USD=10`, start $10k, scan 5 s, daily regime 4 h, breaker −$50 |
| Phase 14/14.1 | `PAPER_SL_DAILY_ATR=1.5`, `REGIME_FLIP_COOLDOWN=3600` (web tracker + paper trader), `REGIME_LOCK_SECONDS=3600`, `DAILY_REFRESH_SECONDS=14400` |
| Live data freshness | `MARKET_DATA_STALE_SECONDS=60`, `MARKET_DATA_MAX_BAR_AGE_SECONDS=900` |

---

## 16. How to Run

```bash
# install (exact pinned versions; requirements-dev adds pytest)
pip install -r requirements-dev.txt

# import / smoke check (fast)
python scripts/run_all.py --smoke

# full pipeline (data + features + HMM + backtest + tracking + oracle research, ~6-8 min cached)
python scripts/run_all.py

# Phase 11 gate: GROSS vs NET walk-forward (raw Phase 11 signals + Phase 14.2 constraints)
python scripts/run_phase11.py
python scripts/run_phase11.py --smoke   # single short fold via constructor args

# Phase 16 entry-filter walk-forward validation (baseline vs funding alignment)
python scripts/run_phase16.py
python scripts/run_phase16.py --offline-cache   # read existing data/*.csv as-is

# refresh data for SOL/XRP/ADA/XLM
python scripts/fetch_phase11.py

# standalone paper trader (sim if no testnet keys)
python paper_trader.py
python paper_trader.py --once

# live web dashboard
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload

# tests (offline, temporary SQLite DBs, no network; also run in GitHub Actions CI)
python -m pytest -q -p no:cacheprovider -W ignore
```

CI (`.github/workflows/tests.yml`) installs the pinned requirements, runs `scripts/run_all.py --smoke`,
and runs the offline pytest suite on push/pull request. Runtime pins live in `requirements.txt`
(`ccxt==4.1.100`, `pandas==2.0.3`, `numpy==1.26.4`, `torch==2.2.2`, `scipy==1.14.0`,
`hmmlearn==0.3.3`, `rich==13.7.1`, `fastapi==0.111.0`, `uvicorn[standard]==0.48.0`,
`websockets==11.0.3`, `requests==2.32.5`); `requirements-dev.txt` adds `pytest==8.3.3`.

---

## 17. Git History

```
6b6f1f0  Phase 14.2: Risk hardening - dead code removal, portfolio constraints, vol-conditioned execution
969d522  Critical Whipsaw Fix  (Phase 14 scale-out + Phase 14.1 locked regime/cooldown)
d6cc839  Phase 13.3-13.8: self-hosted charts, paper persistence, indicator stack
51a3114  Phase 13: Web Dashboard - FastAPI + TradingView, chart fix, live positions & P&L
9922219  Phase 12: Live Paper Deployment
6f5d2d6  Phase 11: Institutional Execution Model - daily alpha + 5M pullback execution
1d51429  Phase A: closed-bar live signals, tick-only exits, stale-data guards
```

Working-tree follow-up (committed as the review remediation): unified execution model shared by
backtest/tracker/paper trader, data-layer fetcher fixes, iterative portfolio constraints, Phase 16
revalidation, and testnet/dependency/CI hardening.

`tracking/mimir.db` (and its journal/WAL/SHM files), data caches, models, and logs are runtime
artifacts ignored by git.

---

## 18. Known Behaviors & Notes

- Open positions, closed/partial trade history, realized P&L, metrics, peak equity, and halt flags
  survive server restarts via SQLite (`paper_positions`, `paper_trades`, `paper_meta`). Only the
  in-memory `TRADE_SIGNALS` display log resets on restart.
- There is **no take-profit** beyond the Phase 14 50% bank at entry ± `sl_mult` × Daily ATR; the
  runner's stop moves to breakeven, then trails 2× Daily ATR behind its extreme once 2× ATR in
  favor, and rides until the trailing/initial stop or regime flip. Live/paper tick exits evaluate
  only the fresh `current_price`; historical closed-bar wicks cannot trigger live exits. The
  backtest still simulates intrabar high/low paths on bars (stop-first conservative fills,
  gap-open fills) and applies both-side fees/slippage per leg.
- Market-data failures mark state stale (zero `signal`, explicit `stale_reason`) without advancing
  `updated`/`last_market_data_at`; entries and tick exit management are blocked/skipped while
  stale or when the latest closed 5m bar exceeds `MARKET_DATA_MAX_BAR_AGE_SECONDS`. Missing or
  invalid Daily ATR / SL multiplier rejects entries on both the web and paper-trader paths (no
  synthetic fallback). Live entries are deduped per `(symbol, closed 5m bar, side)` and use
  `bar_open_time` as the immutable closed-bar identity. `paper_trader.py` applies the same
  closed-bar, freshness, and dedupe rules.
- Live correlation vetoes align CLOSED 5m log-returns on UTC timestamps and are side-aware
  (same-direction correlated exposure vetoed; opposite-side offsets allowed); market data is
  fetched outside the tracker lock and entry limits are revalidated under the lock.
  `paper_trader.py` applies the same side-aware veto and fails closed on correlation-fetch errors;
  the backtest iterates portfolio constraints to a fixed point and computes rolling correlation
  from the full train+test frame so the warm-up is complete.
- The active backtest does not use HMM, Council, or Oracle gating; those layers remain legacy
  research code. `models/oracle.pt` is stale and unused by the live path.
- The live engine/tracker run on public spot data; paper only — no real orders are ever placed
  without Binance testnet keys.
- `paper_trader.py` and the web tracker share `strategies/execution_rules.py` and 1.5×/2.0× Daily
  ATR risk thresholds, but remain separate execution implementations (standalone TESTNET/SIM vs
  public-data web dashboard with persistence and portfolio constraints). The web stack is the
  current deployment.
- Phase 15 intelligence is deliberately read-only and informational: missing research inputs are
  reported as unavailable rather than filled with placeholder numbers, and trigger labels describe
  objective market conditions only - the layer never places or recommends trades. All six research
  fields are wired to real keyless public sources (Binance derivatives/depth, native Solana/XRPL
  and Blockchair Cardano/Stellar on-chain endpoints, CoinDesk/Cointelegraph/Decrypt RSS, and the
  Binance forced-order WebSocket); any endpoint outage leaves that field explicitly unavailable.
  The dashboard intelligence rows expose a `DATA n/6` coverage tag and show the real research
  values (funding, open interest, orderbook imbalance, on-chain activity, headlines,
  liquidations) in the row tooltip.
- Phase 16 research-conditioned entry vetoes are config-gated and layered on top of the active
  Phase 11/14.2 rules: funding-regime alignment withdraws new LONGs on negative funding and new
  SHORTs on positive funding; exits/stops/sizing/portfolio limits/circuit breakers are unchanged.
  It is enabled after a walk-forward comparison against baseline on real cached data + real
  settled Binance funding history with the unified execution model (28 vs 32 trades, +1.34% vs
  -2.14% return, PF 1.141 vs 0.75, max DD -5.27% vs -7.13%); set `PHASE16_ENABLED=False` to
  restore the exact baseline. Missing funding data fails open. The live-only liquidation-cascade
  veto is disabled by default because no keyless historical liquidation tape exists to validate
  it. `scripts/run_phase11.py` explicitly disables filters (`BASELINE_FILTER={"enabled": False}`)
  for raw baseline runs.
- `data/fetcher.py` paginates in pages of at most 1000 bars and includes an explicit `since` in the
  cache key so different historical windows never alias each other. Dependencies are pinned exactly
  in `requirements.txt`/`requirements-dev.txt`; CI runs the smoke check and offline tests.
- Tests use temporary SQLite databases and avoid network calls; cached data under `data/` may be
  stale, so offline validation should read cached CSVs directly rather than invoking a fetch.
