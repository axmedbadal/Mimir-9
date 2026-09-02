# MIMIR-9 — System Report

> Full documentation of the MIMIR-9 trading platform: real-data feature engineering,
> HMM volatility regimes, a Council of voting agents, a Transformer "Oracle", brutal
> walk-forward backtesting, persistent paper trading, and a self-hosted live web dashboard.

---

## 1. What MIMIR-9 Is

MIMIR-9 is an end-to-end quantitative trading platform for crypto **spot** markets.
It was built in discrete phases (1 → 14.1), each adding a layer:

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
| 14 | Scale-out & trailing stop: 50% partial close, SL to breakeven, runner |
| 14.1 | **Whipsaw fix**: locked daily regime + 1h flip cooldown |

**The final, live strategy** (Phase 11 rules) is deliberately simple:

- **ALPHA (1D chart):** Daily close above Daily EMA(20) → `BULL` (long-only hunting ground);
  below → `BEAR` (short-only). Risk = 1.5 × Daily ATR(14).
- **EXECUTION (5M chart):** `BULL` + 5M RSI(14) < 35 + price touches/pierces 5M EMA(20) → **LONG**.
  `BEAR` + 5M RSI(14) > 65 + price touches 5M EMA(20) → **SHORT**.
- **Exit:** no time stop; hold while the daily regime is intact; SL at entry ∓ 1.5 × Daily ATR.
- **Phase 14:** when price first reaches entry ± 1.5 × Daily ATR, **50% is banked** and SL moves
  to breakeven; the remaining 50% runner closes on SL or daily-regime flip.

---

## 2. Repository Layout

```
Mimir-9/
├── config/settings.py            # Central config (paths, params, fees, paper settings)
├── requirements.txt
├── paper_trader.py               # Phase 12 standalone paper trader (testnet/sim)
├── system_report.md              # this file
├── data/
│   ├── fetcher.py                # ccxt real-data layer, CSV cache, funding/OI
│   └── *_USDT_*.csv              # cached candles (5m/1h/1d)
├── features/
│   ├── indicators.py             # ema, sma, rsi, atr, bollinger, zscore, chandelier, OU
│   ├── regime.py                 # 2-state Gaussian HMM (causal, standardized)
│   └── microstructure.py         # 30+ feature matrix, macro/TF alignment, labels
├── strategies/
│   └── daily_trend_5m_exec.py    # Phase 11 signal generator (alpha/exec split)
├── council/
│   └── agents.py                 # MarketState + 20+ agents + Council + accuracy weights
├── ml/
│   └── transformer_model.py      # Oracle Transformer encoder + training/inference
├── backtest/
│   └── engine.py                 # Walk-forward engine, Trade, metrics, report
├── risk/
│   └── institutional.py          # Optimal F, dynamic stops, correlation, breakers
├── statarb/
│   └── kalman_spread.py          # Kalman dynamic beta + z-score + half-life pair arb
├── tracking/
│   ├── database.py               # SQLite trades table (backtest outcomes)
│   ├── accuracy.py               # win rate, PF, SQN, rolling accuracy analytics
│   └── mimir.db                  # SQLite runtime DB (positions persist here; untracked)
├── web/
│   ├── main.py                   # FastAPI app + WebSocket + endpoints
│   ├── core/
│   │   ├── engine.py             # Phase 14.1 locked daily regime engine (public Binance)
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
│   ├── run_phase4.py             # Council + Oracle comparison
│   ├── run_phase11.py            # Phase 11 gross/net x raw/council gate
│   └── run_all.py                # master runner (--smoke = import check)
├── models/
│   └── oracle.pt                 # trained Oracle checkpoint
├── archive/
│   └── terminal_phase12_rich.py  # Phase 12 Rich terminal dashboard (legacy)
└── dashboard/                    # legacy package (empty; terminal moved to archive)
```

---

## 3. Data Layer (`data/fetcher.py`)

- **Source:** real Binance OHLCV via `ccxt` — *no synthetic data anywhere*.
- `fetch_ohlcv()` paginates **forward** so it always lands the most recent N candles; caches to
  CSV for 6 hours (`data/{SYMBOL}_{TF}_{LIMIT}.csv`).
- `fetch_funding_rates()` / `fetch_open_interest()` hit the swap endpoint best-effort; return
  `None` when unavailable (feature matrix handles the gap).
- `load_multi_timeframe()` returns `{df: 5m primary, macro: 1d macro}`.

Key settings: `TOTAL_CANDLES = 54000` (5m, ~6.3 months), `MACRO_CANDLES = 450` (1d, ~15 months).

---

## 4. Feature Engineering (`features/microstructure.py`)

`compute_feature_matrix(primary, macro, funding, open_interest, hmm, hmm_regime)` builds a
DataFrame of **30+ causal `f_*` features** per 5M candle. Every computation is strictly causal
(rolling/expanding windows only look back).

Groups:
- **Returns:** `f_ret`, `f_logret`
- **Momentum:** `f_rsi_14`, `f_mom_7/21/50`
- **Bollinger/Z:** `f_bb_mid/up/lo`, `f_bb_width`, `f_bb_pctb`, `f_zscore`
- **Volatility:** `f_atr`, `f_atr_pct`, `f_tr_pct`, `f_vol_10`, `f_vol_30`, `f_vol_ratio`
- **Trend:** `f_ema_8/21/50/100/200`, `f_ema_gap_50_200`, `f_ema_gap_8_21`, `f_price_vs_ema50`, MACD stack
- **Order-flow proxy:** `f_vol_delta`, `f_cum_vol_delta`, `f_vol_delta_20`, `f_vol_delta_ratio`
- **Liquidity proxy:** `f_liq_std_20`, `f_liq_std_ratio`, `f_vol_z`, `f_vol_ma`
- **Multi-timeframe macro (1D → 5M, forward-filled):** `f_macro_ema50/200`, `f_macro_trend`,
  `f_macro_trend_change`, plus the **Phase 11 daily alpha frame**: `f_macro_ema20`,
  `f_macro_atr14`, `f_macro_atr_ratio`, `f_daily_regime`, `f_daily_dist_atr`
- **Funding/OI (when available):** `f_funding*`, `f_oi*`
- **HMM:** `f_regime_highvol`, `f_regime_highvol_proba`, `f_dyn_z_thresh`
- **Label:** `f_fwd_ret` = next-bar return (the ML target; **unshifted**, causal features predict it)

NaN policy: warm-up NaNs are admitted, then rows that are all-NaN across features are dropped.
`feature_columns()` returns all `f_*` except the label.

---

## 5. HMM Regime (`features/regime.py`)

- 2-state **Gaussian HMM** (`hmmlearn`, diag covariance, 500 iters).
- Observations = realized vol + ATR% over `ATR_PERIOD`; **standardized with an in-sample
  scaler stored on the model** so live inference applies the exact same transform (no look-ahead).
- State ordering forced at fit: state with higher mean ATR% = `HIGH_VOL`.
- API: `fit_predict(df)` → DataFrame `{regime, p_highvol, p_lowvol}`;
  `predict_regime()` / `predict_regime_prob()` for walk-forward test windows (model fit on train only).

---

## 6. The Council (`council/agents.py`)

`MarketState` carries the causal feature dict + cross-asset context (BTC 5-bar return, funding).

`Council.decide(ms, side, regime)` runs the agent roster; each agent returns
`(vote ∈ {-1,0,+1}, confidence, reason)`.

- **Synthesis (Agent 8):** each vote is weighted by `agent_accuracy_in_current_regime * (0.5 + 0.5*conf)`.
  Weighted consensus ≥ threshold → execute. Accuracy is recorded online per `(agent, regime)`.
- The Oracle (`7_ML_ORACLE`, Phase 7) is a hard gate: no hypothesis executes without `P(win) ≥ ML_MIN_P`.

Agent rosters:
- **Default (Phase 4):** `1_LOGIC` (z-statistic), `2_STRATEGY` (EV), `3_FIRST_PRINCPLS` (mean-shift),
  `4_SYSTEMS` (BTC cross-asset), `5_RISK` (drawdown veto), `6_MICROSTRUCTURE` (squeeze), `7_ML_ORACLE`.
- **Derivatives (Phase 8):** `1_LIQUIDATION`, `6_FUNDING`, `7_TREND` + core.
- **Breakout (Phase 9):** `1_VOL_EXP`, `2_TREND_ALIGN`, `4_CORR_BO`, `7_TREND`.
- **Impulse (Phase 10):** `1_LEAD_VOL`, `2_LAG`, `3_LIQUIDITY`, `4_SPREAD` (threshold 0.75).
- **Execution (Phase 11, used by live):** `1_REGIME` (daily dist ≥ 1 ATR), `2_PULLBACK`
  (RSI must have crossed 35/65 in last 3 bars), `3_DAILY_VOL` (daily ATR expanding). Threshold `0.65`.

---

## 7. Oracle Transformer (`ml/transformer_model.py`)

- Input: `LOOKBACK` (default 10) candle windows of the causal feature matrix.
- Arch: Linear proj → positional encoding → 2× TransformerEncoder (`d_model=64, nhead=4, d_ff=128,
  dropout=0.4, gelu`) → global average pooling → Dense → sigmoid.
- Labels: `sign(close[t+h] > close[t])` with `h = 6` bars (1-bar sign is noise on 1H).
- Split 70/15/15 with **scaler fit on train only**; early stopping (patience 10); checkpoint at
  `models/oracle.pt` stores state dict, scaler, and feature list.
- `make_window_dataset()` drops columns <95% observed and skips residual NaN windows (no leakage).
- Phase 4 uses the Oracle to predict **trade win probability** (simulate the engine's exit logic on
  signal bars) and feeds it to `Agent7_ML`.

---

## 8. Backtest Engine (`backtest/engine.py`)

`WalkForwardBacktest` is deliberately **brutal**:

- Walk-forward folds: train `20000` 5m candles, test `2000`, step `2000`. HMM refit per train window only.
- Every indicator at bar `i` uses data `≤ i`; signals evaluated on bar `i`, filled at bar `i` close
  with slippage → no look-ahead.
- **Fees (0.1% taker per side) + slippage on every trade.** Results reported exactly as computed.
- Correct SPOT accounting with signed units (+long/−short), compounding across folds.
- Exit modes via `exit_cfg`:
  - `trail_atr` style (Phase 9/11): initial SL 2× ATR (or 1.5× **Daily** ATR), stop to breakeven after
    2× ATR in favor, then trail 2× ATR behind HH/LL, and **regime_exit** on daily-regime flip
    (Phase 11 `atr_col=f_macro_atr14`, `regime_col=f_daily_regime`, `time_stop=None`).
  - fixed SL/TP (`sl_atr`/`tp_atr`) or default chandelier (22, 3.0) bounded by initial risk stop.
- Optional Council gate: weighted consensus ≥ threshold + Oracle `P(win) ≥ 0.55` before execution;
  agent directional accuracy is updated online after each closed trade.
- `metrics()`: final equity, return %, max drawdown, profit factor, win rate, expectancy in R, SQN,
  avg hold, long/short counts.

---

## 9. Risk Infrastructure (`risk/institutional.py`)

- `optimal_f()` — Ralph Vince Optimal F (grid search over R-multiples), halved for tail safety, capped at 0.5.
- `dynamic_stop()` — ATR × 2.0, widened ×1.6 in `HIGH_VOL` regime.
- `RiskManager` — rolling 50-period correlation veto (> 0.7 rejects), −3% daily halt, −12% max-DD shutdown.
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
  signal id, council votes/score, ML prob and outcome.
- `accuracy.py`: directional accuracy (realized P&L sign), rolling accuracy (50/100), profit factor,
  SQN, and **unanimous vs split council** accuracy.
- `mimir.db`: single SQLite runtime DB. `tracking/database.py` writes backtest trades; `web/core/tracker.py`
  writes live **paper positions** to a separate `paper_positions` table. The DB is **untracked** by git
  (runtime state only).

---

## 12. Live Paper Trading (`paper_trader.py`, Phase 12)

Standalone loop replicating the Phase 11 strategy against Binance:

- Every **4 hours**: 1D candles → Daily EMA(20)/ATR(14) → per-alt regime.
- Every **5 seconds**: 5M candles → RSI(14)/EMA(20) → trigger check → open market position.
- 10 USDT notional; SL = entry ∓ 1.5 × Daily ATR; exit on stop or regime flip.
- **Modes:** `TESTNET` (BINANCE_TESTNET_API_KEY/SECRET env vars → real testnet futures orders via ccxt,
  STOP_MARKET reduce-only orders) or `SIM` (no keys → local fills).
- Circuit breaker: halt the session when paper daily P&L < −$50.
- Terminal UI moved to `archive/terminal_phase12_rich.py` (`python -m archive.terminal_phase12_rich`).

> The live dashboard uses `web/core/*` (no council), which is the Phase 11 strategy ported to
> **public** Binance REST (no keys, no orders — pure paper simulation).

---

## 13. Web Dashboard (`web/`, Phases 13–14.1)

Run:
```
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
```

### 13.1 Engine (`web/core/engine.py`) — Phase 14.1 locked daily regime

- `fetch_klines()` hits `https://api.binance.com/api/v3/klines` — **zero API keys**.
- `_refresh_daily()` computes the regime from the last **20 CLOSED 1D candles only**
  (`daily.iloc[:-1]`, the forming "ghost" candle is excluded) — a live 5-second wiggle can never flip
  BULL/BEAR back and forth.
- The regime is **locked**: recomputed at most once per hour (`DAILY_REFRESH_SECONDS = 3600`), held in
  `current_regimes`.
- `_refresh_5m()` recomputes RSI/EMA/signal every tick using the **locked** regime (exact Phase 11 logic).
- State per symbol: `{regime, daily_close, daily_ema20, daily_atr14, daily_dist_atr, close, rsi_5m,
  ema20_5m, ema_dist_pct, signal, signal_reason, updated}`.

### 13.2 Tracker (`web/core/tracker.py`) — Phase 14 scale-out & trailing stop

- One position per symbol, 10 USDT notional, SL = entry ∓ 1.5 × Daily ATR, first **target** = entry ±
  1.5 × Daily ATR.
- **Scale-out:** when the target is hit, 50% is banked (`_partial_close` → `partial_pnl`), remaining
  leg tracked by `remaining_qty/remaining_size`, SL moved to **breakeven**. The runner can no longer lose.
- Runner exits on SL (breakeven, if partially closed) or **REGIME FLIP**; on flip the symbol enters a
  **1-hour hard cooldown** (`REGIME_FLIP_COOLDOWN = 3600`), persisted so a restart can't re-enter early.
- **Persistence:** `paper_positions` table in `tracking/mimir.db`; open/partial positions reload on
  startup; schema migrations add Phase-14 columns to old tables and backfill missing targets.
- `manage(state)` → `(closures, partials)`. `metrics()` counts a full trade once using `total_pnl`
  (partial + runner legs). Circuit breaker at −$50 daily.

### 13.3 HTTP / WebSocket API (`web/main.py`)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Dashboard HTML |
| `/api/state` | GET | Latest full state (state, positions, metrics, signals) |
| `/api/klines/{symbol}` | GET | 300× 5M candles + EMA, volume, BB upper/lower, RSI, z-score |
| `/api/partial/{symbol}` | POST | Manual **50%** bank at live price (mirrors auto target logic) |
| `/api/close/{symbol}` | POST | Manual full close of remaining position |
| `/ws` | WS | Pushes state every 5 s to browsers |

- Background loop (`lifespan` task) runs `_run_tick()` every 5 s: refresh engine → open on fresh
  signals → `manage()` → log closures/partials → broadcast.
- **Known behavior:** `TRADE_SIGNALS`, realized P&L and trade metrics are in-memory and reset on restart;
  **open positions persist** in SQLite.
- `/api/klines` carefully **skips NaN warm-up bars** (`to_series`) so Starlette JSON serialization
  never 500s on NaN.

### 13.4 Frontend (`web/static/`)

- `index.html`: top bar (brand, status badge, clock), left chart pane, right panels (REGIME,
  5M SCANNER, ACTIVE POSITIONS, SIGNAL LOG), sticky footer metrics + circuit-breaker banner.
- `dashboard.js`: self-hosted **lightweight-charts v5** multi-pane chart — candles + EMA + BB + volume
  in the main pane, RSI pane with 35/65 lines, z-score pane with ±2 lines; pair switcher (SOL/XRP/ADA/XLM);
  WebSocket reconnection; **flash** on new signals; per-row **50%** (bank half) and **CLOSE** buttons.
- `style.css`: dark Bloomberg theme; `.pos-wrap` horizontal scroll so the wide positions table
  (Entry/Price/SL/TP/Size/PnL + two action columns) never overflows the 30% sidebar.

---

## 14. Key Parameters (`config/settings.py`)

| Group | Values |
|-------|--------|
| Symbols | `SOL/USDT`, `XRP/USDT`, `ADA/USDT`, `XLM/USDT` |
| Timeframes | primary `5m`, macro `1d` |
| Indicators | BB(20, 2), ATR(10), RSI(14), EMA set [8,21,50,100,200], macro EMA 50/200 |
| Phase 11 | `DAILY_EMA=20`, `DAILY_ATR_PERIOD=14`, `EXEC_RSI_LONG=35`, `EXEC_RSI_SHORT=65`, `EXEC_EMA=20`, `EXEC_SL_DAILY_ATR=1.5`, `EXEC_TRAIL_DAILY_ATR=2.0`, `EXEC_CONSENSUS=0.65` |
| Oracle | `LOOKBACK=10`, horizon 6, `d_model=64`, `nhead=4`, `d_ff=128`, `drop=0.4`, 2 layers, 200 epochs, patience 10 |
| Walk-forward | train 20000, test 2000, step 2000 |
| Risk | slippage base 0.05%, correlation 0.7, daily halt −3%, max DD −12% |
| Fees | `FEE_RATE=0.001` (0.1% taker) |
| Paper (Phase 12) | `PAPER_POSITION_USD=10`, start $10k, scan 5 s, daily regime 4 h, breaker −$50 |
| Phase 14/14.1 | `SL_DAILY_ATR=1.5`, `REGIME_FLIP_COOLDOWN=3600`, `DAILY_REFRESH_SECONDS=3600` |

---

## 15. How to Run

```bash
# install
pip install -r requirements.txt

# import / smoke check (fast)
python scripts/run_all.py --smoke

# full pipeline (data + features + HMM + backtest + tracking + council, ~6-8 min cached)
python scripts/run_all.py

# Phase 11 gate: GROSS vs NET × raw vs execution_council
python scripts/run_phase11.py
python scripts/run_phase11.py --smoke

# refresh data for SOL/XRP/ADA/XLM
python scripts/fetch_phase11.py

# standalone paper trader (sim if no testnet keys)
python paper_trader.py
python paper_trader.py --once

# live web dashboard
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 16. Git History

```
51a3114  Phase 13
d6cc839  Phase 13.3-13.8: self-hosted charts, paper persistence, indicator stack
969d522  Critical Whipsaw Fix  (Phase 14 scale-out + Phase 14.1 locked regime/cooldown)
```

`tracking/mimir.db` is intentionally untracked (runtime state).

---

## 17. Known Behaviors & Notes

- Open positions survive server restarts (SQLite). Realized P&L / trade count / win rate / signal log
  are in-memory and reset on restart.
- There is **no take-profit** beyond the Phase 14 50% bank; the runner rides until breakeven SL or regime flip.
- On a gap past the SL, the fill uses the SL price (`pos["sl"]`) for P&L accounting.
- The live engine/tracker run on public spot data; paper only — no real orders are ever placed without
  Binance testnet keys.
- Phase 12's `paper_trader.py` and the Phase 13+ web tracker are independent implementations of the same
  strategy; the web stack is the current deployment.
