"""MIMIR-9: Brutal walk-forward backtest engine.

Discipline:
  * NO full-sample fitting. HMM regime model is re-fit on each TRAIN window only.
  * Every indicator at bar i uses data <= i (causal rolling). Signals evaluated on
    bar i data, filled at the bar i close => no look-ahead.
  * Entry: close[i] * (1 +/- slippage). Exit: chandelier stop or close.
  * Fees (taker 0.1%/side) + slippage model applied to EVERY trade.
  * Results reported EXACTLY as computed - no cosmetic padding.
"""

import numpy as np
import pandas as pd
import uuid
import json
import re

from config import settings
from features.regime import RegimeModel, _build_regime_obs
from features.microstructure import compute_feature_matrix
from strategies.daily_trend_5m_exec import generate_signals
from features.indicators import atr


def _minutes_per_candle():
    """Minutes per primary candle from settings.TIMEFRAME (e.g. '1h' -> 60)."""
    m = re.match(r"(\d+)([smhd])", settings.TIMEFRAME)
    mult = {"s": 1 / 60, "m": 1, "h": 60, "d": 1440}[m.group(2)]
    return int(m.group(1)) * mult

CHANDELIER_PERIOD = settings.CHANDELIER_PERIOD
CHANDELIER_MULT = settings.CHANDELIER_MULT


class Trade:
    __slots__ = ("symbol", "side", "entry_time", "exit_time", "entry_price",
                 "exit_price", "pnl_pct", "pnl_usd", "r_multiple",
                 "hold_candles", "exit_reason", "council_score", "ml_prob",
                 "signal_id", "entry_features_json", "entry_regime",
                 "council_votes_json", "entry_idx", "exit_idx")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def slippage_model(order_units, bar_volume_1m, base=settings.BASE_SLIPPAGE,
                   penalty=settings.SLIPPAGE_VOL_PENALTY, cap=0.01):
    vol = max(bar_volume_1m, 1e-9)
    return min(base + (order_units / vol) * penalty, cap)


def _fit_hmm_on_train(train_df):
    """Fit HMM on a raw OHLCV train frame; returns (model, train_regime_frame)."""
    hmm = RegimeModel()
    train_reg = hmm.fit_predict(train_df)
    return hmm, train_reg


class WalkForwardBacktest:
    def __init__(self, symbols=None, capital=settings.INITIAL_CAPITAL,
                 fee_rate=settings.FEE_RATE, allow_short=True,
                 train_candles=settings.WALK_TRAIN_CANDLES,
                 test_candles=settings.WALK_TEST_CANDLES,
                 step_candles=settings.WALK_STEP_CANDLES,
                 position_fraction=0.5, data_cache=True,
                 council=None, oracle=None, ml_min_p=settings.ML_MIN_P,
                 exit_cfg=None):
        """Raw-signal walk-forward engine.

        ``council`` / ``oracle`` / ``ml_min_p`` are accepted only for API
        compatibility with legacy research scripts and are deliberately IGNORED:
        the active pipeline runs pure Phase 11 signals with no agent or ML gating.
        """
        self.symbols = symbols or settings.SYMBOLS
        self.capital = capital
        self.fee_rate = fee_rate
        self.allow_short = allow_short
        self.train_candles = train_candles
        self.test_candles = test_candles
        self.step_candles = step_candles
        self.position_fraction = position_fraction
        self.data_cache = data_cache
        self.exit_cfg = exit_cfg          # e.g. {"sl_atr":1.5,"tp_atr":2.0,"time_stop":24}
        self.halted = False
        self.halt_cause = None

    # ------------------------------------------------------------------ data
    def _load(self):
        from data.fetcher import load_multi_timeframe
        data = {}
        for sym in self.symbols:
            data[sym] = load_multi_timeframe(sym, cache=self.data_cache)
        return data

    @staticmethod
    def _folds(total_len):
        """Return list of (train_start, test_start, test_end)."""
        folds = []
        t = settings.WALK_TRAIN_CANDLES
        test = settings.WALK_TEST_CANDLES
        step = settings.WALK_STEP_CANDLES
        start = 0
        while start + t + test <= total_len:
            folds.append((start, start + t, start + t + test))
            start += step
        return folds

    # ------------------------------------------------------------ simulation
    def _simulate_symbol(self, fmat, sig, sub_capital, symbol, equity_rec, trades,
                         skip_entries=None):
        """Trade one symbol's test-window frame. Correct SPOT accounting with signed
        units (+long/-short), compounding, fees + slippage on every trade, Chandelier
        trailing stop bounded by an ATR initial risk stop.

        ``skip_entries``: optional set of bar indices (relative to ``fmat``) that
        must NOT be entered - used by the portfolio constraint pass (max concurrent
        positions + correlation veto).
        """
        skip_entries = skip_entries or set()
        close = fmat["close"]
        openp = fmat["open"]
        low = fmat["low"]
        high = fmat["high"]
        volume = fmat["volume"]
        index = fmat.index

        atr_series = atr(fmat, settings.ATR_PERIOD)
        # Phase 11: exits sized on the DAILY ATR (f_macro_atr14, ffill'd down to
        # the 5M grid) instead of the execution-chart ATR, so the daily trend has
        # room to breathe.
        if self.exit_cfg is not None and self.exit_cfg.get("atr_col"):
            if self.exit_cfg["atr_col"] in fmat.columns:
                atr_series = fmat[self.exit_cfg["atr_col"]]

        cash = sub_capital
        units = 0.0
        side = 0
        entry_price = 0.0
        entry_idx = 0
        initial_stop = 0.0
        entry_hh = 0.0
        entry_ll = 0.0
        entry_atr = 0.0
        entry_sl_mult = 0.0
        atr_mult = settings.ATR_INIT_MULT  # initial risk: ATR * atr_mult (spec risk stage)

        def equity_now(px):
            return cash + units * px

        for i in range(len(fmat)):
            ts = index[i]
            sig_i = sig["signal"].iloc[i]
            px = close.iloc[i]
            vol_1m = volume.iloc[i] / max(_minutes_per_candle(), 1.0)

            # ---------- manage existing position ----------
            if units != 0 and side != 0:
                exit_price = None
                reason = None
                time_stop = self.exit_cfg.get("time_stop") if self.exit_cfg is not None else settings.TIME_STOP
                time_hit = (time_stop is not None) and ((i - entry_idx) >= time_stop)
                if self.exit_cfg is not None and "trail_atr" in self.exit_cfg:
                    # asymmetric trend-following stop (Phase 9):
                    # initial SL 2x ATR; once 2x ATR in favor stop -> breakeven,
                    # then trail 3x ATR behind the post-entry HH/LL; 48h time exit.
                    if i > entry_idx:
                        entry_hh = max(entry_hh, high.iloc[i])
                        entry_ll = min(entry_ll, low.iloc[i])
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else entry_atr
                    sl_lvl = entry_price - entry_sl_mult * entry_atr
                    if side == 1:
                        activated = entry_hh >= entry_price + self.exit_cfg.get("be_atr", 2.0) * entry_atr
                        if activated:
                            trail = entry_hh - self.exit_cfg["trail_atr"] * atr_i
                            stop = max(entry_price, trail, sl_lvl)   # breakeven floor + hard SL
                        else:
                            stop = sl_lvl
                        if low.iloc[i] <= stop:
                            exit_price = min(stop, openp.iloc[i])
                            reason = "trailing_stop"
                    else:
                        sl_lvl = entry_price + entry_sl_mult * entry_atr
                        activated = entry_ll <= entry_price - self.exit_cfg.get("be_atr", 2.0) * entry_atr
                        if activated:
                            trail = entry_ll + self.exit_cfg["trail_atr"] * atr_i
                            stop = min(entry_price, trail, sl_lvl)
                        else:
                            stop = sl_lvl
                        if high.iloc[i] >= stop:
                            exit_price = max(stop, openp.iloc[i])
                            reason = "trailing_stop"
                    if exit_price is None and time_hit:
                        exit_price = px
                        reason = "time_stop"
                    # Phase 11: hold as long as the DAILY regime is intact; exit at
                    # the close of the first bar where the daily regime flips against
                    # the position (long needs bullish, short needs bearish).
                    if exit_price is None and self.exit_cfg is not None and self.exit_cfg.get("regime_col"):
                        reg_col = self.exit_cfg["regime_col"]
                        if reg_col in fmat.columns:
                            reg_i = fmat[reg_col].iloc[i]
                            if np.isfinite(reg_i):
                                if side == 1 and reg_i < 0.5:
                                    exit_price = px
                                    reason = "regime_exit"
                                elif side == -1 and reg_i >= 0.5:
                                    exit_price = px
                                    reason = "regime_exit"
                elif self.exit_cfg is not None:                    # fixed SL/TP anchored to entry-bar ATR + time stop
                    sl_dist = entry_sl_mult * entry_atr
                    tp_dist = self.exit_cfg["tp_atr"] * entry_atr
                    if side == 1:
                        sl_lvl = entry_price - sl_dist
                        tp_lvl = entry_price + tp_dist
                        hit_sl = low.iloc[i] <= sl_lvl
                        hit_tp = high.iloc[i] >= tp_lvl
                        if hit_sl:
                            exit_price = sl_lvl if openp.iloc[i] > sl_lvl else openp.iloc[i]
                            reason = "stop_loss"
                        elif hit_tp:
                            exit_price = tp_lvl if openp.iloc[i] < tp_lvl else openp.iloc[i]
                            reason = "take_profit"
                    else:
                        sl_lvl = entry_price + sl_dist
                        tp_lvl = entry_price - tp_dist
                        hit_sl = high.iloc[i] >= sl_lvl
                        hit_tp = low.iloc[i] <= tp_lvl
                        if hit_sl:
                            exit_price = sl_lvl if openp.iloc[i] < sl_lvl else openp.iloc[i]
                            reason = "stop_loss"
                        elif hit_tp:
                            exit_price = tp_lvl if openp.iloc[i] > tp_lvl else openp.iloc[i]
                            reason = "take_profit"
                    if exit_price is None and time_hit:
                        exit_price = px
                        reason = "time_stop"
                else:
                    # trailing chandelier anchored to the trade's own excursion since entry
                    if i > entry_idx:
                        entry_hh = max(entry_hh, high.iloc[i])
                        entry_ll = min(entry_ll, low.iloc[i])
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else 0.0
                    if side == 1:
                        chand = entry_hh - CHANDELIER_MULT * atr_i
                        stop = max(chand, initial_stop)   # never worse than initial risk
                    else:
                        chand = entry_ll + CHANDELIER_MULT * atr_i
                        stop = min(chand, initial_stop)
                    if ((side == 1 and low.iloc[i] <= stop) or
                            (side == -1 and high.iloc[i] >= stop)):
                        if stop > 0:
                            exit_price = min(stop, openp.iloc[i]) if side == 1 else max(stop, openp.iloc[i])
                            reason = "chandelier"
                    elif (i - entry_idx) >= settings.TIME_STOP:
                        exit_price = px
                        reason = "time_stop"
                if exit_price is not None:
                    slip = slippage_model(abs(units), vol_1m)
                    exit_px = exit_price * (1 - side * slip)
                    qty = abs(units) * exit_px
                    exit_fee = qty * self.fee_rate
                    if side == 1:      # long: sell inventory
                        cash += qty - exit_fee
                    else:              # short: buy back
                        cash -= qty + exit_fee
                    gross_pct = (exit_px - entry_price) / entry_price * side * 100.0
                    risk_pct = abs(entry_price - initial_stop) / entry_price
                    r_mult = (gross_pct / 100.0) / risk_pct if risk_pct > 0 else 0.0
                    trade_pnl_usd = entry_notional * (gross_pct / 100.0) - (entry_fee + exit_fee)
                    trades.append(Trade(
                        symbol=symbol, side=side,
                        entry_time=index[entry_idx], exit_time=ts,
                        entry_price=entry_price, exit_price=exit_px,
                        pnl_pct=gross_pct, pnl_usd=trade_pnl_usd,
                        r_multiple=r_mult, hold_candles=i - entry_idx,
                        exit_reason=reason, council_score=None,
                        ml_prob=None, signal_id=entry_signal_id,
                        entry_features_json=entry_features_json,
                        entry_regime=entry_regime,
                        council_votes_json="[]",
                        entry_idx=entry_idx, exit_idx=i))
                    units = 0.0
                    side = 0

            # ---------- new entry ----------
            if units == 0 and sig_i != 0 and i not in skip_entries:
                new_side = int(sig_i)
                if new_side != -1 or self.allow_short:
                    slip = slippage_model(1.0, vol_1m)
                    entry_px = px * (1 + new_side * slip)
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else 0.0
                    if self.exit_cfg is not None:
                        # fixed SL/TP: initial stop IS the stop-loss level (risk = sl_atr * ATR)
                        sl_mult = self.exit_cfg.get("sl_atr", settings.EXEC_SL_DAILY_ATR)
                        sl_mult_col = self.exit_cfg.get("sl_atr_col")
                        if sl_mult_col and sl_mult_col in fmat.columns:
                            v = fmat[sl_mult_col].iloc[i]
                            if np.isfinite(v) and v > 0:
                                sl_mult = float(v)
                        sl_dist = sl_mult * max(atr_i, entry_px * 0.001)
                        init_stop = entry_px - sl_dist if new_side == 1 else entry_px + sl_dist
                        entry_atr = max(atr_i, entry_px * 0.001)
                        entry_sl_mult = sl_mult
                    elif new_side == 1:
                        init_stop = entry_px - atr_mult * max(atr_i, entry_px * 0.003)
                        entry_sl_mult = atr_mult
                    else:
                        init_stop = entry_px + atr_mult * max(atr_i, entry_px * 0.003)
                        entry_sl_mult = atr_mult
                    risk_pct = abs(entry_px - init_stop) / entry_px
                    if risk_pct >= 0.003:  # require at least 0.3% initial risk
                        base = equity_now(px)
                        if base > 0.0:
                            notional = base * self.position_fraction
                            u = notional / entry_px
                            entry_fee = notional * self.fee_rate
                            if new_side == 1:      # long: buy inventory
                                cash -= notional + entry_fee
                                units = u
                            else:                  # short: sell to open
                                cash += notional - entry_fee
                                units = -u
                            side = new_side
                            entry_price = entry_px
                            entry_idx = i
                            initial_stop = init_stop
                            entry_hh = high.iloc[i]
                            entry_ll = low.iloc[i]
                            entry_notional = notional
                            # metadata for tracking DB
                            entry_signal_id = uuid.uuid4().hex
                            entry_regime = sig.get("regime", pd.Series(0, index=index)).iloc[i]
                            feats = {c: (None if pd.isna(fmat.iloc[i][c]) else float(fmat.iloc[i][c]))
                                     for c in fmat.columns if c.startswith("f_") and c != "f_fwd_ret"}
                            entry_features_json = json.dumps(feats)

            # equity mark
            eq = equity_now(px)
            equity_rec[ts] = eq

    # ------------------------------------------------- portfolio constraints
    def _corr_at(self, logret_df, a, b, idx_ts):
        """Rolling CORR_RETURN_WINDOW Pearson correlation of 5m log-returns between
        two symbols, ending at (and including) timestamp ``idx_ts``. Strictly causal.
        Returns None when there are fewer than 10 overlapping observations."""
        try:
            pos = logret_df.index.get_loc(idx_ts)
        except KeyError:
            return None
        if pos < settings.CORR_RETURN_WINDOW - 1:
            return None
        w = logret_df.iloc[pos - settings.CORR_RETURN_WINDOW + 1:pos + 1][[a, b]].dropna()
        if len(w) < 10:
            return None
        c = float(w[a].corr(w[b]))
        return c if np.isfinite(c) else None

    def _apply_portfolio_constraints(self, trades_by_sym, logret_df, test_index):
        """Decide which candidate entries survive:
          1. MAX_CONCURRENT_POSITIONS (hard cap on simultaneous positions)
          2. CORRELATION_VETO_THRESHOLD vs every currently open symbol

        Returns {symbol: set(entry_idx)} of entries to reject. Entries are walked
        in entry-time order so decisions are deterministic and causal."""
        rejected = {}
        open_until = {}                       # symbol -> exit_idx
        events = []
        for sym, trs in trades_by_sym.items():
            for tr in trs:
                events.append((tr.entry_idx, sym, tr))
        events.sort(key=lambda e: (e[0], e[1]))
        for entry_idx, sym, tr in events:
            for s in list(open_until.keys()):      # release closed positions first
                if open_until[s] <= entry_idx:
                    del open_until[s]
            if sym in open_until:
                continue
            if len(open_until) >= settings.MAX_CONCURRENT_POSITIONS:
                rejected.setdefault(sym, set()).add(entry_idx)
                continue
            ts = test_index[entry_idx]
            veto = False
            for other in list(open_until.keys()):
                c = self._corr_at(logret_df, sym, other, ts)
                if c is not None and c > settings.CORRELATION_VETO_THRESHOLD:
                    veto = True
                    break
            if veto:
                rejected.setdefault(sym, set()).add(entry_idx)
                continue
            open_until[sym] = tr.exit_idx
        return rejected

    # ------------------------------------------------------------ orchestrator
    def run(self, progress=None):
        data = self._load()
        results_trades = []
        equity_frames = []

        # running capital carried across folds so the equity curve compounds honestly
        running_capital = self.capital
        peak_equity = self.capital
        lengths = {s: len(data[s]["df"]) for s in self.symbols}
        total_len = min(lengths.values())
        folds = self._folds(total_len)
        self.halted = False
        self.halt_cause = None

        for fnum, (ts, te_start, te_end) in enumerate(folds):
            if self.halted:
                break
            if progress:
                progress(f"fold {fnum + 1}/{len(folds)}  train=[{ts},{te_start}) test=[{te_start},{te_end})")
            sub_cap = running_capital / len(self.symbols)
            prepared = {}                       # sym -> (fmat, sig, logret)

            for sym in self.symbols:
                df5 = data[sym]["df"].iloc[ts:te_end]
                macro = data[sym]["macro"]
                # HMM fit on train portion only (walk-forward discipline)
                train_df = df5.iloc[:te_start - ts]
                hmm, train_reg = _fit_hmm_on_train(train_df)
                test_df = df5.iloc[te_start - ts:]
                # regime on test window uses the TRAIN-FITTED model + stored scaler
                test_obs = _build_regime_obs(test_df)
                test_reg = pd.DataFrame(index=test_obs.index)
                test_reg["regime"] = hmm.predict_regime(test_obs)
                test_reg["p_highvol"] = hmm.predict_regime_prob(test_obs)
                test_reg["p_lowvol"] = 1.0 - test_reg["p_highvol"]

                # features on train+test concatenated (causal warm-up), slice test only
                fmat_full = compute_feature_matrix(df5, macro)
                reg_full = pd.concat([train_reg, test_reg]).sort_index()
                sig_full = generate_signals(fmat_full, regime_series=reg_full["regime"])

                test_mask = fmat_full.index >= test_reg.index[0]
                fmat = fmat_full[test_mask]
                sig = sig_full[test_mask]
                # drop only rows that still have NaN in trading-critical columns
                # (train window is large enough that EMA200/macro features are warm here)
                core = [c for c in ("f_zscore", "f_rsi_14", "f_bb_mid", "f_atr",
                                    "f_macro_ema50", "f_macro_ema200") if c in fmat.columns]
                valid = fmat[core].notna().all(axis=1)
                fmat = fmat[valid]
                sig = sig.loc[fmat.index]
                logret = pd.Series(np.log(fmat["close"]).diff(), index=fmat.index, dtype=float)
                prepared[sym] = (fmat, sig, logret)

            # aligned log-return grid for the correlation veto
            logret_df = pd.concat({s: p[2] for s, p in prepared.items()}, axis=1).sort_index()
            test_index = prepared[self.symbols[0]][0].index

            # ---- pass 1: unconstrained candidate trades (entry/exit windows)
            candidates = {}
            for sym, (fmat, sig, _) in prepared.items():
                trs = []
                self._simulate_symbol(fmat, sig, sub_cap, sym, {}, trs)
                candidates[sym] = trs

            # ---- portfolio constraint pass (max concurrent + correlation veto)
            rejected = self._apply_portfolio_constraints(candidates, logret_df, test_index)

            # ---- pass 2: constrained simulation
            fold_trades = []
            sym_equity = []
            for sym, (fmat, sig, _) in prepared.items():
                eq = {}
                trs = []
                self._simulate_symbol(fmat, sig, sub_cap, sym, eq, trs,
                                      skip_entries=rejected.get(sym, set()))
                fold_trades.extend(trs)
                sym_equity.append(pd.Series(eq).sort_index())

            if sym_equity:
                sym_equity = [s for s in sym_equity if len(s) > 0]
            if sym_equity:
                # sum per-symbol equity ONLY on bars where every symbol has a value
                # (min_count=N), then forward-fill small gaps. Summing partial
                # symbol sets produced phantom head-of-series drawdowns when
                # per-symbol NaN-drops misaligned the union grid.
                combined = pd.concat(sym_equity, axis=1).sum(axis=1, min_count=len(sym_equity))
                combined = combined.ffill().dropna()
                eq_series = combined.sort_index()
                equity_frames.append(eq_series)
                # carry the realized portfolio value into the next fold (compounding)
                running_capital = float(eq_series.iloc[-1])
                # -15% max drawdown circuit breaker (peak-to-trough equity)
                peak_equity = max(peak_equity, float(eq_series.max()))
                dd_min = float(((eq_series - peak_equity) / peak_equity).min())
                if dd_min <= settings.MAX_DD_HALT_PCT:
                    self.halted = True
                    self.halt_cause = (f"max drawdown halt: dd={dd_min * 100:.2f}% "
                                       f"<= {settings.MAX_DD_HALT_PCT * 100:.0f}% at fold {fnum + 1}")
                    if progress:
                        progress(self.halt_cause)
            results_trades.extend(fold_trades)
            if self.halted:
                break

        all_eq = pd.concat(equity_frames).sort_index() if equity_frames else pd.Series(dtype=float)
        all_eq = all_eq[~all_eq.index.duplicated(keep="last")]
        return BacktestResult(results_trades, all_eq, self.capital,
                              halted=self.halted, halt_cause=self.halt_cause)


class BacktestResult:
    def __init__(self, trades, equity, initial_capital, halted=False, halt_cause=None):
        self.trades = trades
        self.equity = equity
        self.initial_capital = initial_capital
        self.halted = halted
        self.halt_cause = halt_cause

    @property
    def final_equity(self):
        return float(self.equity.iloc[-1]) if len(self.equity) else self.initial_capital

    @property
    def total_return_pct(self):
        return (self.final_equity / self.initial_capital - 1.0) * 100.0

    def metrics(self):
        tr = self.trades
        eq = self.equity
        rets = eq.pct_change().dropna()
        wins = [t for t in tr if t.pnl_usd > 0]
        losses = [t for t in tr if t.pnl_usd <= 0]
        gross_profit = sum(t.pnl_usd for t in wins)
        gross_loss = abs(sum(t.pnl_usd for t in losses))
        pf = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
        r = np.array([t.r_multiple for t in tr]) if tr else np.array([], dtype=float)
        expectancy = r.mean() if len(r) else 0.0
        std_r = r.std(ddof=1) if len(r) > 1 else 1.0
        sqn = (expectancy / std_r) * np.sqrt(len(r)) if std_r > 0 else 0.0
        peak = eq.cummax()
        dd = ((eq - peak) / peak).min() if len(eq) else 0.0
        n = len(tr)
        win_rate = (len(wins) / n) if n else 0.0
        return {
            "trades": n,
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "max_drawdown_pct": round(dd * 100, 2),
            "profit_factor": round(pf, 3) if np.isfinite(pf) else float("inf"),
            "win_rate_pct": round(win_rate * 100, 2),
            "expectancy_R": round(float(expectancy), 3),
            "std_R": round(float(std_r), 3),
            "SQN": round(float(sqn), 2),
            "avg_hold_candles": round(float(np.mean([t.hold_candles for t in tr])), 1) if n else 0.0,
            "longs": sum(1 for t in tr if t.side == 1),
            "shorts": sum(1 for t in tr if t.side == -1),
        }

    def report(self):
        from rich.console import Console
        from rich.table import Table
        console = Console()
        m = self.metrics()
        console.print("\n[bold cyan]====== MIMIR-9 WALK-FORWARD BACKTEST — RAW RESULTS ======[/]")
        table = Table(title=f"Portfolio ({len(self.trades)} trades)")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for k, v in m.items():
            table.add_row(str(k), str(v))
        console.print(table)
        if self.trades:
            t = Table(title="Last 20 trades")
            for col in ("Time", "Side", "Entry", "Exit", "P&L%", "Hold", "Reason"):
                t.add_column(col)
            for tr in self.trades[-20:]:
                t.add_row(str(tr.entry_time)[:16], "LONG" if tr.side == 1 else "SHORT",
                          f"{tr.entry_price:.2f}", f"{tr.exit_price:.2f}",
                          f"{tr.pnl_pct:+.2f}", str(tr.hold_candles), tr.exit_reason)
            console.print(t)
        return m