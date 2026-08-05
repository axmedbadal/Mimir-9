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
                 "council_votes_json")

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
        self.symbols = symbols or settings.SYMBOLS
        self.capital = capital
        self.fee_rate = fee_rate
        self.allow_short = allow_short
        self.train_candles = train_candles
        self.test_candles = test_candles
        self.step_candles = step_candles
        self.position_fraction = position_fraction
        self.data_cache = data_cache
        self.council = council
        self.ml_min_p = ml_min_p
        self.oracle = oracle
        self.exit_cfg = exit_cfg          # e.g. {"sl_atr":1.5,"tp_atr":2.0,"time_stop":24}
        self._btc_ret5 = None
        self._cross_ret = {}
        self._last_votes_json = "[]"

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

    # ------------------------------------------------------------- council glue
    def _market_state(self, fmat, sig, i, symbol):
        from council.agents import MarketState
        row = {}
        for c in fmat.columns:
            if c.startswith("f_") and c != "f_fwd_ret":
                v = fmat.iloc[i][c]
                row[c] = float(v) if pd.notna(v) else float("nan")
        ts = fmat.index[i]
        btc_ret5 = 0.0
        if self._btc_ret5 is not None:
            lookup = self._btc_ret5.asof(ts)
            btc_ret5 = float(lookup) if pd.notna(lookup) else 0.0
        funding = row.get("f_funding", np.nan)
        ms = MarketState(row, btc_ret_5=btc_ret5, funding=funding)
        ms.i = i
        ms.fmat = fmat
        ms.symbol = symbol
        return ms

    def _record_council_accuracy(self, side, pnl_usd, regime):
        """Update the Council's per-agent, per-regime directional accuracy registry."""
        try:
            votes = json.loads(self._last_votes_json)
        except Exception:
            votes = []
        for d in votes:
            v = d.get("vote")
            if v in (1, -1) and v == side:
                correct = 1.0 if ((pnl_usd > 0) == (v > 0)) else 0.0
                self.council.record(d["agent"], regime, correct)

    # ------------------------------------------------------------ simulation
    def _simulate_symbol(self, fmat, sig, sub_capital, symbol, equity_rec, trades):
        """Trade one symbol's test-window frame. Correct SPOT accounting with signed
        units (+long/-short), compounding, fees + slippage on every trade, Chandelier
        trailing stop bounded by an ATR initial risk stop."""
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
                    sl_lvl = entry_price - self.exit_cfg["sl_atr"] * entry_atr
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
                        sl_lvl = entry_price + self.exit_cfg["sl_atr"] * entry_atr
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
                    sl_dist = self.exit_cfg["sl_atr"] * entry_atr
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
                        exit_reason=reason, council_score=entry_council_score,
                        ml_prob=entry_ml_prob, signal_id=entry_signal_id,
                        entry_features_json=entry_features_json,
                        entry_regime=entry_regime,
                        council_votes_json=entry_council_votes_json))
                    # update council agent directional-accuracy registry (ongoing learning)
                    if self.council is not None:
                        self._record_council_accuracy(side, trade_pnl_usd, entry_regime)
                    units = 0.0
                    side = 0

            # ---------- new entry ----------
            if units == 0 and sig_i != 0:
                new_side = int(sig_i)
                if new_side != -1 or self.allow_short:
                    # ---- Council gate (weighted consensus > threshold to execute) ----
                    execute = True
                    entry_council_score = None
                    entry_ml_prob = None
                    entry_council_votes_json = "[]"
                    if self.council is not None:
                        ms = self._market_state(fmat, sig, i, symbol)
                        regime = str(sig["regime"].iloc[i])
                        decision = self.council.decide(ms, new_side, regime)
                        entry_council_score = decision["score"]
                        entry_ml_prob = decision["ml_prob"]
                        entry_council_votes_json = json.dumps(decision["votes"])
                        execute = (decision["verdict"] != 0) and (decision["score"] >= self.council.threshold)
                        # Phase 7: hard Oracle approval gate - the Council's ML agent is the
                        # actual strategy, so no hypothesis executes without a high P(win).
                        # Only enforced when the council actually produces an ML probability
                        # (Phase 11's execution_council has no ML agent -> skip).
                        ml_p = decision.get("ml_p")
                        if execute and self.ml_min_p is not None:
                            if ml_p is None:
                                pass   # no ML oracle in this council; no hard gate
                            elif ml_p < self.ml_min_p:
                                execute = False
                        if execute:
                            new_side = int(decision["verdict"])
                    slip = slippage_model(1.0, vol_1m)
                    entry_px = px * (1 + new_side * slip)
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else 0.0
                    if self.exit_cfg is not None:
                        # fixed SL/TP: initial stop IS the stop-loss level (risk = sl_atr * ATR)
                        sl_dist = self.exit_cfg["sl_atr"] * max(atr_i, entry_px * 0.001)
                        init_stop = entry_px - sl_dist if new_side == 1 else entry_px + sl_dist
                        entry_atr = max(atr_i, entry_px * 0.001)
                    elif new_side == 1:
                        init_stop = entry_px - atr_mult * max(atr_i, entry_px * 0.003)
                    else:
                        init_stop = entry_px + atr_mult * max(atr_i, entry_px * 0.003)
                    risk_pct = abs(entry_px - init_stop) / entry_px
                    if execute and risk_pct >= 0.003:  # require at least 0.3% initial risk
                        base = equity_now(px)
                        if base <= 0.0:
                            execute = False  # bankrupt: no capital to deploy
                        if execute:
                            base_equity_at_entry = base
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
                            self._last_votes_json = entry_council_votes_json
                            feats = {c: (None if pd.isna(fmat.iloc[i][c]) else float(fmat.iloc[i][c]))
                                     for c in fmat.columns if c.startswith("f_") and c != "f_fwd_ret"}
                            entry_features_json = json.dumps(feats)

            # equity mark
            eq = equity_now(px)
            equity_rec[ts] = eq

    # ------------------------------------------------------------ orchestrator
    def run(self, progress=None):
        data = self._load()
        results_trades = []
        equity_frames = []

        # cross-asset context: BTC 5-bar return for the SYSTEMS agent
        btc_close = data[settings.SYMBOLS[0]]["df"]["close"]
        self._btc_ret5 = btc_close.pct_change(5)

        # cross-asset direction series (3-bar return sign) per symbol, used for the
        # correlated-breakout feature f_cross_dir (causal: pct_change looks back only)
        self._cross_ret = {s: data[s]["df"]["close"].pct_change(3) for s in self.symbols}

        # running capital carried across folds so the equity curve compounds honestly
        running_capital = self.capital
        # find the max common length for fold alignment
        lengths = {s: len(data[s]["df"]) for s in self.symbols}
        total_len = min(lengths.values())
        folds = self._folds(total_len)

        for fnum, (ts, te_start, te_end) in enumerate(folds):
            if progress:
                progress(f"fold {fnum + 1}/{len(folds)}  train=[{ts},{te_start}) test=[{te_start},{te_end})")
            fold_trades = []
            sym_equity = []
            sub_cap = running_capital / len(self.symbols)

            for sym in self.symbols:
                df5 = data[sym]["df"].iloc[ts:te_end]
                macro = data[sym]["macro"]
                # HMM fit on train portion only (walk-forward discipline)
                train_df = df5.iloc[:te_start - ts]
                hmm, train_reg = _fit_hmm_on_train(train_df)
                test_df = df5.iloc[te_start - ts:]
                # regime on test window uses the TRAIN-FITTED model + stored scaler
                test_obs = _build_regime_obs(test_df)
                test_labels = hmm.predict_regime(test_obs)
                test_p = hmm.predict_regime_prob(test_obs)
                test_reg = pd.DataFrame(index=test_obs.index)
                test_reg["regime"] = test_labels
                test_reg["p_highvol"] = test_p
                test_reg["p_lowvol"] = 1.0 - test_p

                # features on train+test concatenated (causal warm-up), slice test only
                fmat_full = compute_feature_matrix(df5, macro, hmm=hmm, hmm_regime=train_reg)
                fmat_full = fmat_full.join(test_reg[["p_highvol", "p_lowvol"]], rsuffix="_t")
                fmat_full["f_regime_highvol_proba"] = fmat_full["p_highvol"].fillna(
                    fmat_full.get("f_regime_highvol_proba", 0.5))
                fmat_full["f_regime_highvol"] = (fmat_full["f_regime_highvol_proba"] > 0.5).astype(float)

                # correlated-move context: mean sign of OTHER symbols' 3-bar returns
                # (ffill-aligned to this symbol's grid, causal) -> f_cross_dir in [-1,1]
                others = [s for s in self.symbols if s != sym]
                if others:
                    _sum = sum(np.sign(self._cross_ret[s].reindex(fmat_full.index, method="ffill").fillna(0.0))
                               for s in others)
                    fmat_full["f_cross_dir"] = _sum / len(others)
                else:
                    fmat_full["f_cross_dir"] = 0.0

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

                eq = {}
                self._simulate_symbol(fmat, sig, sub_cap, sym, eq, fold_trades)
                sym_equity.append(pd.Series(eq).sort_index())

            if sym_equity:
                # sum per-symbol equity on a union timestamp grid, forward-filling so
                # every bar reflects the FULL portfolio (tail timestamps may not align
                # across symbols, which previously caused phantom fold-end drawdowns)
                combined = pd.concat(sym_equity, axis=1).ffill().sum(axis=1)
                eq_series = combined.sort_index()
                equity_frames.append(eq_series)
                # carry the realized portfolio value into the next fold (compounding)
                running_capital = float(eq_series.iloc[-1])
            results_trades.extend(fold_trades)

        all_eq = pd.concat(equity_frames).sort_index() if equity_frames else pd.Series(dtype=float)
        all_eq = all_eq[~all_eq.index.duplicated(keep="last")]
        return BacktestResult(results_trades, all_eq, self.capital)


class BacktestResult:
    def __init__(self, trades, equity, initial_capital):
        self.trades = trades
        self.equity = equity
        self.initial_capital = initial_capital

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